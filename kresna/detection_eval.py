"""Controlled, offline comparison of detection strategies on local images."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from .capture import Frame
from .config import Config


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    overlap = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
               max(0, min(a[3], b[3]) - max(a[1], b[1])))
    return overlap / (area(a) + area(b) - overlap)


def score_frame(counts, boxes, predictions, threshold):
    """Confidence-ordered greedy matching with one assignment per annotation."""
    remaining = dict(enumerate(boxes))
    for b in boxes:
        counts[b[4]]['truth'] += 1
        counts[b[4]]['small'] += int(area(b) < 32**2)
    for pred in sorted(predictions, key=lambda p: -p[4]):
        c = int(pred[5])
        overlap, index = max(((iou(pred, b), i) for i, b in remaining.items()
                              if b[4] == c), default=(0, None))
        if overlap < threshold:
            counts[c]['fp'] += 1
        else:
            matched = remaining.pop(index)
            counts[c]['tp'] += 1
            counts[c]['small_tp'] += int(area(matched) < 32**2)
            counts[c]['iou_sum'] += overlap


def metrics(counts):
    tp, fp, n = counts['tp'], counts['fp'], counts['truth']
    return dict(tp=tp, fp=fp, fn=n-tp,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/n if n else None,
                f1=2*tp/(tp+fp+n) if tp+fp+n else None,
                mean_matched_iou=counts['iou_sum']/tp if tp else None,
                small_truth=counts['small'], small_tp=counts['small_tp'],
                small_recall=counts['small_tp']/counts['small'] if counts['small'] else None)


def transform(image, variant):
    if variant == 'low_light':
        return cv2.convertScaleAbs(image, alpha=.35)
    if variant == 'motion_blur':
        return cv2.blur(image, (11, 1))
    return image


def images(manifest, classes):
    root = manifest.resolve().parent
    rows = json.loads(manifest.read_text(encoding='utf-8-sig'))['images']
    if not isinstance(rows, list) or not rows:
        raise ValueError('Empty image list')
    session = 0
    seen = set()
    previous = None
    for index, row in enumerate(rows, 1):
        group = row.get('sequence')
        if group is None or group != previous:
            if group is not None:
                if not isinstance(group, str) or not group or group in seen:
                    raise ValueError('Keep each named sequence contiguous')
                seen.add(group)
            session += 1
            previous = group
            last = None
        t = row.get('time', 0 if last is None else last + 1/30)
        if type(t) not in (int, float) or not isfinite(t) or t < 0 or (last is not None and t <= last):
            raise ValueError('Invalid time')
        last = t
        file = Path(row['file'])
        if file.anchor or '..' in file.parts or file.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
            raise ValueError('Expected relative image filename')
        path = (root / file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing local image')
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or not isinstance(row['boxes'], list):
            raise ValueError('Invalid image or boxes')
        h, w = image.shape[:2]
        boxes = []
        for b in row['boxes']:
            if (len(b) != 5 or type(b[4]) is not int or b[4] < 0
                    or any(type(x) not in (int, float) for x in b[:4])
                    or not 0 <= b[0] < b[2] <= w or not 0 <= b[1] < b[3] <= h):
                raise ValueError('Invalid annotation')
            if classes is None or b[4] in classes:
                boxes.append(b)
        yield index, session, t, image, boxes


def measure(engine, manifest, variant, classes, match_iou, warmup=0):
    counts = defaultdict(Counter)
    for c in classes or ():
        counts[c] = Counter()
    latencies = []
    previous = None
    passes = 0
    for index, session, t, image, boxes in images(manifest, classes):
        if index == 1 and warmup:
            engine.reset()
            for n in range(warmup):
                engine.process(Frame(n+1, 0, n/30, transform(image, variant)), render=False)
        if session != previous:
            engine.reset()
            previous = session
        frame = Frame(index, session, t, transform(image, variant))
        outcome = engine.process(frame, render=False)
        passes += outcome.passes
        latencies.append(outcome.elapsed_ms)
        detections = [d for d in outcome.detections if classes is None or d[5] in classes]
        score_frame(counts, boxes, detections, match_iou)
    return dict(variant=variant, frames=len(latencies), device=engine.device_label,
                passes=passes, mean_passes=passes/len(latencies),
                mean_ms=mean(latencies), p95_ms=sorted(latencies)[ceil(.95*len(latencies))-1],
                micro=metrics(sum(counts.values(), Counter())),
                per_class={str(c): metrics(v) for c, v in sorted(counts.items())})


def run(args, factory):
    if (not args.model.is_file() or args.model.suffix.lower() != '.pt'
            or not 0 < args.match_iou <= 1 or args.warmup < 0):
        raise ValueError('Check local checkpoint, matching threshold and tile settings')
    classes = tuple(args.classes) if args.classes else None
    results = []
    for strategy in args.strategies:
        for conf in args.conf:
            cfg = Config('', webcam=0, model=str(args.model.resolve()), device=args.device,
                         imgsz=args.imgsz, conf=conf, iou=args.iou, classes=classes, fp16=args.fp16)
            engine = factory(cfg, strategy=strategy, tile=args.tile, overlap=args.overlap, tile_batch=args.tile_batch,
                             scan_interval=args.scan_interval, high_size=args.high_size, merge_iou=args.merge_iou)
            for variant in args.variants:
                row = measure(engine, args.manifest, variant, classes, args.match_iou, args.warmup)
                results.append(dict(strategy=strategy, conf=conf, **row))
            del engine
    return dict(model=args.model.name, classes=classes, imgsz=args.imgsz, iou=args.iou,
                scan_interval=args.scan_interval, high_size=args.high_size, merge_iou=args.merge_iou,
                warmup=args.warmup, fp16_requested=args.fp16,
                match_iou=args.match_iou, tile=args.tile, tile_batch=args.tile_batch, overlap=args.overlap, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model', type=Path, default=Path('yolo11n.pt'))
    parser.add_argument('--output', type=Path, required=True)
    strategies = ['single', 'adaptive', 'sahi']
    variants = ['clean', 'low_light', 'motion_blur']
    parser.add_argument('--strategies', nargs='+', choices=strategies, default=strategies)
    parser.add_argument('--variants', nargs='+', choices=variants, default=variants)
    parser.add_argument('--conf', nargs='+', type=float, default=[.15, .25, .5])
    parser.add_argument('--classes', nargs='+', type=int)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--tile', type=int, default=640)
    parser.add_argument('--tile-batch', type=int, default=4)
    parser.add_argument('--overlap', type=float, default=.2)
    parser.add_argument('--iou', type=float, default=.7)
    parser.add_argument('--match-iou', type=float, default=.5)
    parser.add_argument('--merge-iou', type=float, default=.5)
    parser.add_argument('--scan-interval', type=int, default=10)
    parser.add_argument('--high-size', type=int)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.high_size is None:
        args.high_size = max(1280, args.imgsz + 320)
    if args.output.exists() or args.output.suffix.lower() != '.json':
        parser.error('Choose a new .json output')
    from .sight import Sight
    try:
        report = run(args, Sight)
        payload = json.dumps(report, indent=2, allow_nan=False)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(payload)
    except ImportError:
        parser.error('Check detector dependencies including SAHI for adaptive and sahi')
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, cv2.error):
        parser.error('Check manifest, timestamps, boxes, local model, strategy and output')


if __name__ == '__main__':
    main()
