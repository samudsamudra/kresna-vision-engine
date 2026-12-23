"""Exercise the installed Ultralytics callback with two permuted COCO rows."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kresna.vision import extract_poses
from test_behavior import person


def test_bytetrack_pose_permutation():
    torch = pytest.importorskip('torch')
    pytest.importorskip('ultralytics')
    from ultralytics.engine.results import Results
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track import on_predict_postprocess_end

    tracker = BYTETracker(NS(track_high_thresh=.25, track_low_thresh=.1,
                             new_track_thresh=.25, track_buffer=30, match_thresh=.8, fuse_score=True))
    predictor = NS(args=NS(mode='track', task='pose'), dataset=NS(mode='image'), trackers=[tracker])
    image = np.zeros((240, 320, 3), np.uint8)
    people = [person(), person(dx=150)]
    mappings = []
    for rows in [people, people[::-1], people]:
        boxes = torch.tensor([(*p.box, .95, 0) for p in rows])
        points = torch.tensor([p.points for p in rows])
        predictor.results = [Results(image, 'synthetic', {0: 'person'}, boxes=boxes, keypoints=points)]
        on_predict_postprocess_end(predictor, persist=True)
        poses = extract_poses(predictor.results[0])
        assert len(poses) == 2
        assert all(p.box[0] < p.points[0][0] < p.box[2] for p in poses)
        mappings.append({p.track_id: p.points[0][0] for p in poses})
    assert len(mappings[0]) == 2 and None not in mappings[0]
    assert mappings[0] == mappings[1] == mappings[2]
