"""Enhanced Sight: one detector, optional full-frame refinement or SAHI crops."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .config import ConfigurationError
from .vision import VisionEngine

ROAD = (0, 1, 2, 3, 5, 7)
STRATEGIES = ('single', 'adaptive', 'sahi')


@dataclass(frozen=True)
class DetectionFrame:
    image: object
    detections: tuple
    elapsed_ms: float
    passes: int
    tracked: int = 0

    @property
    def objects(self):
        return len(self.detections)

    @property
    def persons(self):
        return sum(r[5] == 0 for r in self.detections)


def parse_classes(value):
    if value == 'all':
        return None
    if value == 'road':
        return ROAD
    try:
        ids = tuple(dict.fromkeys(int(x) for x in value.split(',')))
        if min(ids) >= 0:
            return ids
    except ValueError:
        pass
    raise ConfigurationError('Use road, all or comma-separated nonnegative class IDs.')


def configure(config, args):
    return replace(config, model=args.model if args.model is not None else config.model,
                   imgsz=args.imgsz if args.imgsz is not None else config.imgsz,
                   conf=args.conf if args.conf is not None else config.conf,
                   iou=args.iou if args.iou is not None else config.iou,
                   classes=parse_classes(args.classes) if args.classes is not None else config.classes)


def fuse(rows, threshold):
    if len(rows) < 2:
        return tuple(rows)
    from sahi.postprocess.combine import batched_nms
    keep = batched_nms(np.asarray(rows, dtype=np.float32), match_metric='IOU', match_threshold=threshold)
    return tuple(rows[i] for i in keep)


class Sight(VisionEngine):
    def __init__(self, config, strategy='single', tile=640, overlap=.2, high_size=None,
                 scan_interval=10, merge_iou=.5, tile_batch=4, model_factory=None, device=None):
        if high_size is None:
            high_size = max(1280, config.imgsz+320)
        if strategy not in STRATEGIES or not 128 <= tile <= 4096 or not 0 <= overlap <= .6:
            raise ConfigurationError('Check strategy, tile (128..4096) and overlap (0..0.6).')
        if (scan_interval < 1 or not 0 < merge_iou <= 1 or config.imgsz > 4096
                or strategy == 'adaptive' and (high_size % 32 or not config.imgsz < high_size <= 4096)):
            raise ConfigurationError('Use positive scan interval, valid merge IoU and larger high-size multiple of 32 up to 4096.')
        if not 1 <= tile_batch <= 16:
            raise ConfigurationError('Use --tile-batch between 1 and 16.')
        self.tile_batch = tile_batch
        if strategy != 'single':
            from sahi.slicing import get_slice_bboxes
            self.slices = get_slice_bboxes
        super().__init__(config, 'detect', model_factory, device)
        self.strategy, self.tile, self.overlap = strategy, tile, overlap
        self.high_size, self.scan_interval, self.merge_iou = high_size, scan_interval, merge_iou
        self.reset()

    def reset(self):
        self.index = 0
        self.session = None

    def _predict(self, image, size, offsets=((0,0),)):
        cfg = self.config
        precision = {'quantize': 16} if cfg.fp16 and self.device != 'cpu' else {}
        results = self.model.predict(source=image, imgsz=size, device=self.device,
                                    classes=list(cfg.classes) if cfg.classes is not None else None,
                                    conf=cfg.conf, iou=cfg.iou, verbose=False, save=False, **precision)
        return [(a+x, b+y, c+x, d+y, score, int(label))
                for result, (x,y) in zip(results, offsets, strict=True)
                for a,b,c,d,score,label in result.boxes.data.cpu().tolist()]

    def _infer(self, frame, render):
        if self.model is None:
            self.model = self.factory(self.config.model)
            if self.model.task != 'detect':
                raise ValueError('Expected detection weights')
        if self.session != frame.session:
            self.reset()
            self.session = frame.session
        start = perf_counter()
        image = frame.image
        h, w = image.shape[:2]
        rows = self._predict(image, self.config.imgsz)
        passes = 1
        if self.strategy == 'adaptive':
            # Scheduled sweeps can discover targets missed entirely by the first pass.
            refine = self.index % self.scan_interval == 0 or any(
                (c-a)*(d-b) < .0025*w*h or score < self.config.conf+.10
                for a,b,c,d,score,_ in rows)
            if refine:
                rows.extend(self._predict(image, self.high_size))
                passes += 1
        elif self.strategy == 'sahi' and max(w,h) > self.tile:
            step = self.tile - int(self.tile*self.overlap)
            nx = 1 + (max(w-self.tile, 0)+step-1)//step
            ny = 1 + (max(h-self.tile, 0)+step-1)//step
            if nx*ny > 128:
                raise ConfigurationError('More than 128 slices. Increase --tile or reduce --overlap.')
            tiles = self.slices(h,w,self.tile,self.tile,False,self.overlap,self.overlap)
            for start_idx in range(0, len(tiles), self.tile_batch):
                group = tiles[start_idx:start_idx+self.tile_batch]
                crops = [image[y:y2,x:x2] for x,y,x2,y2 in group]
                rows.extend(self._predict(crops, self.config.imgsz, [(x,y) for x,y,_,_ in group]))
                passes += len(crops)
        self.index += 1
        detections = fuse(rows, self.merge_iou) if passes > 1 else tuple(rows)
        elapsed = (perf_counter()-start)*1000
        if render:
            import cv2
            image = image.copy()
            for a,b,c,d,score,label in detections:
                color = (124,229,86) if label == 0 else (255,197,66)
                cv2.rectangle(image, (round(a),round(b)), (round(c),round(d)), color, 2)
                title = f'{self.model.names[label]} {score:.2f}'
                cv2.putText(image,title,(round(a),max(15,round(b)-5)),0,.5,color,2,cv2.LINE_AA)
        return DetectionFrame(image,detections,elapsed,passes)
