"""Deterministic Hybrid invariants; explicit model doubles, not accuracy claims."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kresna.capture import Frame
from kresna.config import Config
from kresna.hybrid import HybridEngine, ROAD_CLASSES, associate_poses
from kresna.behavior import Pose
from kresna.vision import Detection, VisionEngine
from kresna.studio.sources import parse_classes


class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.shape = self.data.shape
    def cpu(self):
        return self.data
    def __len__(self):
        return len(self.data)
    def __eq__(self, other):
        return self.data == other


class Boxes:
    def __init__(self, rows, ids):
        self.xyxy = Tensor([r[:4] for r in rows])
        self.conf = Tensor([r[4] for r in rows])
        self.cls = Tensor([r[5] for r in rows])
        self.id = Tensor(ids) if ids is not None else None
        self.count = len(rows)
    def __len__(self):
        return self.count


POINTS = tuple((20., 30., .9) for _ in range(17))


def result(rows, ids, image, pose=False):
    return NS(boxes=Boxes(rows, ids), names={value: key for key, value in ROAD_CLASSES.items()},
              keypoints=NS(data=Tensor([POINTS for _ in rows])) if pose else None,
              plot=lambda: np.full_like(image, 17))


def setup_engine(config=None, pose_raises=None):
    calls, made = [], []
    class Detector:
        task = 'detect'
        def track(self, **kwargs):
            calls.append(('track', kwargs))
            return [result([(10, 10, 50, 90, .9, 0), (60, 30, 95, 60, .8, 3),
                            (60, 65, 95, 95, .8, 2)], [42, 7, 9], kwargs['source'])]
    class PoseModel:
        task = 'pose'
        def predict(self, **kwargs):
            calls.append(('pose', kwargs))
            if pose_raises and kwargs['device'] != 'cpu':
                raise RuntimeError(pose_raises)
            return [result([(11, 11, 51, 91, .9, 0)], None, kwargs['source'], True)]
    def factory(name):
        made.append(name)
        return PoseModel() if name == 'pose.pt' else Detector()
    cfg = config or Config('', webcam=0, model='det.pt', pose_model='pose.pt', classes=tuple(ROAD_CLASSES.values()))
    return HybridEngine(cfg, model_factory=factory, device='cpu'), calls, made


def frame(sequence=1, session=1):
    return Frame(sequence, session, float(sequence), np.zeros((100, 120, 3), np.uint8))


def test_single_tracker_vehicles_and_pose_inherit_existing_person_id():
    engine, calls, made = setup_engine()
    outcome = engine.process(frame())
    assert outcome.objects == 3 and outcome.tracked == 3 and outcome.persons == 1
    assert [d.class_id for d in outcome.detections] == [0, 3, 2]
    assert [p.track_id for p in outcome.poses] == [42]
    assert outcome.poses[0].box == outcome.detections[0].box
    assert outcome.objects_overlay and outcome.image.shape == frame().image.shape
    assert np.all(outcome.image == 17)  # native detector overlay remains the base
    assert [method for method, _ in calls] == ['track', 'pose']
    assert calls[0][1]['tracker'] == 'bytetrack.yaml'
    assert calls[1][1]['classes'] == [0]
    assert made == ['det.pt', 'pose.pt']


def test_pose_frequency_has_no_cached_poses_or_double_tracking():
    engine, calls, _ = setup_engine()
    results = [engine.process(frame(i)) for i in range(1, 8)]
    assert [r.pose_updated for r in results] == [True, False, False, True, False, False, True]
    assert [bool(r.poses) for r in results] == [True, False, False, True, False, False, True]
    assert sum(method == 'track' for method, _ in calls) == 7
    assert sum(method == 'pose' for method, _ in calls) == 3


def test_vehicle_only_detection_never_loads_pose_or_creates_behavioral_pose():
    def factory(name):
        assert name == 'det.pt'
        return NS(task='detect', track=lambda **kw: [result(
            [(10, 10, 50, 60, .9, 3)], [7], kw['source'])])
    cfg = Config('', webcam=0, model='det.pt', pose_model='pose.pt', classes=(3,))
    outcome = HybridEngine(cfg, model_factory=factory, device='cpu').process(frame())
    assert outcome.objects == 1 and outcome.poses == () and outcome.persons == 0


def test_source_session_resets_sampling_and_tracker_identity():
    engine, _, made = setup_engine()
    first = engine.process(frame())
    assert not engine.process(frame(2)).pose_updated
    second = engine.process(frame(3, 2))
    assert second.pose_updated and second.tracker_session > first.tracker_session
    assert made.count('det.pt') == 2


def test_ambiguous_unmatched_vehicle_or_untracked_pose_is_never_assigned():
    p = Pose(None, (10., 10., 50., 90.), POINTS)
    person = Detection(p.box, .9, 0, 42, 'person')
    assert associate_poses((person,), (p,))[0].track_id == 42
    assert associate_poses((person, replace(person, track_id=43)), (p,)) == ()
    assert associate_poses((person,), (p, p)) == ()
    assert associate_poses((person,), (p, p), ambiguity_margin=0) == ()
    assert associate_poses((person, person), (p,)) == ()
    assert associate_poses((replace(person, class_id=3),), (p,)) == ()
    assert associate_poses((replace(person, track_id=None),), (p,)) == ()
    assert associate_poses((person,), (replace(p, box=(80., 10., 100., 90.)),)) == ()


@pytest.mark.parametrize('confidence', [.1, .25, .4])
@pytest.mark.parametrize('size', [640, 960, 1280])
def test_confidence_size_and_class_selection_reach_detector(confidence, size):
    cfg = Config('', webcam=0, model='det.pt', pose_model='pose.pt', conf=confidence,
                 imgsz=size, classes=(0, 2, 3), pose_interval=2)
    engine, calls, _ = setup_engine(cfg)
    engine.process(frame())
    assert calls[0][1]['conf'] == confidence and calls[0][1]['imgsz'] == size
    assert calls[0][1]['classes'] == [0, 2, 3]
    assert calls[1][1]['conf'] == confidence and calls[1][1]['imgsz'] == size


def test_cuda_pose_failure_resets_both_models_and_falls_back_once():
    engine, calls, _ = setup_engine(pose_raises='CUDA runtime failure')
    engine.detector.device = 0
    outcome = engine.process(frame())
    assert engine.device_label == 'CPU' and outcome.poses[0].track_id == 42
    assert [args['device'] for method, args in calls if method == 'pose'] == [0, 'cpu']


def test_fp16_requested_only_on_cuda():
    cfg = Config('', webcam=0, model='det.pt', pose_model='pose.pt', fp16=True)
    engine, calls, _ = setup_engine(cfg)
    engine.process(frame())
    assert all('quantize' not in args for _, args in calls)
    engine.detector.device = 0
    engine.model = None
    engine.process(frame(2))
    assert all(args.get('quantize') == 16 for _, args in calls[-2:])


@pytest.mark.parametrize('value', ['person,bicycle,car,motorcycle,bus,truck', '0,1,2,3,5,7'])
def test_supported_coco_classes(value):
    assert parse_classes(value) == (0, 1, 2, 3, 5, 7)


@pytest.mark.parametrize('value', ['', 'cat', '4', '0,100'])
def test_bad_classes_fail_explicitly(value):
    with pytest.raises(ValueError):
        parse_classes(value)


@pytest.mark.parametrize('value', [0, -1, 1.5, True, 121])
def test_bad_pose_interval(value):
    with pytest.raises(ValueError):
        Config('', webcam=0, pose_interval=value)


def test_pose_checkpoint_cannot_silently_replace_general_detector():
    engine = VisionEngine(Config('', webcam=0), 'track', lambda _: NS(task='pose'), device='cpu')
    with pytest.raises(ValueError, match='person-only'):
        engine.process(frame())
