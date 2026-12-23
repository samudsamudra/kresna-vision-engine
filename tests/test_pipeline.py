"""Integration tests with generated video and synthetic tracker outputs."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from kresna.capture import Frame, open_capture
from kresna.config import Config
from kresna.display import render
from kresna.pipeline import Pipeline
from kresna.vision import VisionEngine, Inference, extract_poses
from test_behavior import person

ROOT = Path(__file__).resolve().parents[1]


class Tensor:
    def __init__(self, rows):
        self.rows = np.asarray(rows)
        self.shape = self.rows.shape

    def __len__(self):
        return len(self.rows)

    def cpu(self):
        return self.rows


class Boxes:
    def __init__(self, ids):
        self.id = Tensor(ids) if ids else None
        self.xyxy = Tensor([[50, 0, 155, 210], [200, 0, 305, 210]])

    def __len__(self):
        return 2


def prediction(ids=(9, 3)):
    points = Tensor([person().points, person(dx=150).points])
    return NS(boxes=Boxes(ids), keypoints=NS(data=points))


def test_pose_uses_same_track_rows_and_resets_on_fallback():
    calls = []

    def track(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError('CUDA error')
        return [prediction()]

    cfg = Config('', webcam=0, fp16=True, classes=(4,))
    model = VisionEngine(cfg, 'pose', lambda name: NS(track=track), device=0)
    packet = Frame(1, 1, 1, np.zeros((240, 320, 3), np.uint8))
    result = model.process(packet)
    assert len(calls) == 1 and calls[0]['classes'] == [0] and calls[0]['quantize'] == 16
    assert [(p.track_id, p.points[0][0]) for p in result.poses] == [(9, 90), (3, 240)]
    assert model.process(packet).tracker_session == 2
    assert model.device == 'cpu' and 'quantize' not in calls[-1]
    assert model.process(Frame(2, 2, 2, packet.image)).tracker_session == 3
    assert all(p.track_id is None for p in extract_poses(prediction(None)))
    broken = prediction()
    broken.keypoints.data = Tensor([person().points])
    with pytest.raises(ValueError):
        extract_poses(broken)


def test_webcam_source(monkeypatch):
    monkeypatch.setattr(cv2, 'VideoCapture', lambda index, *args: index)
    assert open_capture(Config('', webcam=0)) == 0


def test_pipeline_fall_logging_and_ui(tmp_path):
    args = NS(mode='behavior', thresholds=ROOT/'thresholds.example.json', zones=ROOT/'zones.example.json',
              frames=tmp_path/'frames.jsonl', event_log=tmp_path/'events.jsonl', cooldown=10.,
              events_stdout=False, roi=True, trajectory=True, skeleton=True, boxes=True)
    pipe = Pipeline(args, Config('', webcam=0))
    for i in range(71):
        poses = [person('stand' if i < 4 else 'down'), person(ident=2, dx=150)]
        packet = Frame(i+1, 1, i/10, np.zeros((240, 320, 3), np.uint8), i/10)
        outcome = Inference(packet.image, 2, 2, 5., 2, poses, 1)
        pipe.update(packet, outcome, 0)
    view = render(packet, outcome, pipe, Config('', webcam=0), 10., 'CPU', 'online')
    assert view.any() and not packet.image.any()
    pipe.close()
    records = [json.loads(s) for s in args.event_log.read_text().splitlines()]
    assert any(r['event_type'] == 'PROLONGED_IMMOBILITY' for r in records)
    assert all(r['tracking_id'] == 1 for r in records if 'FALL' in r['event_type'])
    rows = [json.loads(s) for s in args.frames.read_text().splitlines()]
    assert rows[-1]['time'] == 7 and rows[-1]['people'][1]['state'] == 'NORMAL'
    assert rows[-1]['people'][0]['state'] == 'ALERT_CANDIDATE'


def test_generated_mp4(tmp_path):
    path = tmp_path/'generated.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (96, 64))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((64, 96, 3), i*15, np.uint8))
    writer.release()
    cap = open_capture(Config('', video=path))
    try:
        assert cap.read()[0]
    finally:
        cap.release()
