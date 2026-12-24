"""Manual real-model sensitivity smoke; no labels, recall or accuracy claims.

python tests/probe_hybrid.py --model PATH/yolo11s.pt --pose-model PATH/yolo11n-pose.pt --output new.csv
Uses Ultralytics' installed bus image unless an authorized --image is supplied.
"""
import argparse
import csv
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import ultralytics
from ultralytics import YOLO

from kresna.capture import Frame
from kresna.config import Config
from kresna.hybrid import HybridEngine, ROAD_CLASSES
from kresna.vision import VisionEngine, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--pose-model', type=Path, required=True)
    parser.add_argument('--image', type=Path, default=Path(ultralytics.__file__).parent / 'assets/bus.jpg')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output CSV; previous measurements are preserved')
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error('Image could not be decoded')
    device = resolve_device('cuda')
    config = Config('', webcam=0, model=str(args.model.resolve()), pose_model=str(args.pose_model.resolve()),
                    classes=tuple(ROAD_CLASSES.values()), imgsz=960, device='cuda', fp16=device != 'cpu')
    hybrid = HybridEngine(config, device=device)
    sampled, track_ids, pose_ids = [], [], []
    for i in range(1, 5):
        result = hybrid.process(Frame(i, 1, i / 10, image))
        sampled.append(result.pose_updated)
        ids = [d.track_id for d in result.detections if d.track_id is not None]
        assert len(ids) == len(set(ids))
        people = {d.track_id for d in result.detections if d.class_id == 0}
        assert all(p.track_id in people for p in result.poses)
        assert result.image.shape == image.shape
        track_ids.append(ids)
        pose_ids.append([p.track_id for p in result.poses])
    assert sampled == [True, False, False, True]
    print(f'Hybrid {hybrid.device_label}, FP16={config.fp16}: classes={sorted({d.name for d in result.detections})}, '
          f'IDs={track_ids}, pose IDs={pose_ids}, source={image.shape[1]}x{image.shape[0]}')
    hybrid.model = None
    model = YOLO(config.model)
    rows = []
    for scale in (1., .05):
        sample = image
        if scale != 1:
            sample = np.zeros_like(image)
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = small.shape[:2]
            y, x = (image.shape[0]-h)//2, (image.shape[1]-w)//2
            sample[y:y+h, x:x+w] = small
        for size in (640, 960, 1280):
            for confidence in (.10, .25, .40):
                engine = VisionEngine(replace(config, imgsz=size, conf=confidence), 'detect',
                                      model_factory=lambda _: model, device=device)
                result = engine.process(Frame(1, 1, 0., sample), render=False)
                vehicles = [d for d in result.detections if d.class_id in (1, 2, 3, 5, 7)]
                rows.append(dict(scale=scale, imgsz=size, confidence=confidence, objects=result.objects,
                    vehicles=len(vehicles), bus=sum(d.class_id == 5 for d in vehicles),
                    max_vehicle_confidence=max((d.confidence for d in vehicles), default=None),
                    vehicle_boxes_px=';'.join(f'{d.name}:{d.box[2]-d.box[0]:.1f}x{d.box[3]-d.box[1]:.1f}' for d in vehicles),
                    device=engine.device_label, fp16=config.fp16, ultralytics=ultralytics.__version__,
                    image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest()))
    with args.output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} unlabeled image/scale/threshold/size observations: {args.output}')


if __name__ == '__main__':
    main()
