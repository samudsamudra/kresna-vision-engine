"""One object tracker plus periodically sampled, untracked human pose inference."""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from .behavior import Pose
from .vision import VisionEngine, InferenceError, extract_poses

ROAD_CLASSES = {'person': 0, 'bicycle': 1, 'car': 2, 'motorcycle': 3, 'bus': 5, 'truck': 7}


def overlap(a, b):
    if any(not isfinite(v) for v in (*a, *b)):
        return 0.
    areas = [(box[2] - box[0]) * (box[3] - box[1])
             if box[2] > box[0] and box[3] > box[1] else 0. for box in (a, b)]
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = sum(areas) - intersection
    return intersection / union if min(areas) > 0 and union > 0 else 0.


def associate_poses(detections, poses, threshold=.3, ambiguity_margin=.05):
    """Mutual best, unambiguous IoU match; never create IDs or reuse coordinates.

    Ambiguous crowded-person assignments are omitted rather than attaching
    behavioral evidence to the wrong track. Detector IDs/boxes remain authoritative.
    """
    if not 0 < threshold <= 1 or not 0 <= ambiguity_margin <= 1:
        raise ValueError('Association IoU must be in (0,1] and ambiguity margin in [0,1]')
    people = [d for d in detections if d.class_id == 0 and d.track_id is not None]
    people = [d for d in people if sum(p.track_id == d.track_id for p in people) == 1]
    pairs = [(overlap(d.box, p.box), i, j) for i, d in enumerate(people) for j, p in enumerate(poses)]
    output = []
    for score, i, j in pairs:
        if score < threshold:
            continue
        alternatives = [s for s, k, l in pairs if (k == i and l != j) or (l == j and k != i)]
        if alternatives and (max(alternatives) >= score or score - max(alternatives) < ambiguity_margin):
            continue
        output.append(Pose(people[i].track_id, people[i].box, poses[j].points))
    return tuple(output)


class HybridEngine:
    def __init__(self, config, mode='hybrid', model_factory=None, device=None, tracker='bytetrack.yaml'):
        if mode != 'hybrid':
            raise ValueError('HybridEngine requires hybrid mode')
        self.config = config
        self.detector = VisionEngine(config, 'track', model_factory, device, tracker)
        self.pose_model = None
        self._pose_device = None
        self._count = 0
        self._session = None

    @property
    def device_label(self):
        return self.detector.device_label

    @property
    def model(self):
        return self.detector.model

    @model.setter
    def model(self, value):
        self.detector.model = value
        if value is None:
            self.pose_model = None

    def process(self, frame, render=True):
        started = perf_counter()
        try:
            result = self.detector.process(frame, render)
            session = (frame.session, result.tracker_session)
            if session != self._session:
                self._session, self._count = session, 0
            sampled = self._count % self.config.pose_interval == 0
            self._count += 1
            poses = ()
            people = [d for d in result.detections if d.class_id == 0 and d.track_id is not None]
            if sampled and people:
                device = self.detector.device
                if self.pose_model is None or self._pose_device != device:
                    self.pose_model = self.detector.factory(self.config.pose_model)
                    self._pose_device = device
                    if getattr(self.pose_model, 'task', 'pose') != 'pose':
                        raise ValueError('Human pose requires a pose checkpoint')
                options = dict(source=frame.image, device=device, imgsz=self.config.imgsz,
                    conf=self.config.conf, iou=self.config.iou, classes=[0], verbose=False, save=False)
                if self.config.fp16 and device != 'cpu':
                    options['quantize'] = 16
                # predict, never track: pose detections must not invent a second ID space.
                pose_result = self.pose_model.predict(**options)[0]
                poses = associate_poses(result.detections, extract_poses(pose_result))
            return replace(result, poses=poses, elapsed_ms=(perf_counter() - started) * 1000,
                           pose_updated=sampled, objects_overlay=True)
        except Exception as exc:
            if (self.detector.device != 'cpu' and isinstance(exc, RuntimeError)
                    and any(k in str(exc).lower() for k in ('cuda', 'cudnn', 'cublas'))):
                self.detector.device = 'cpu'
                self.model = None
                return self.process(frame, render)
            if isinstance(exc, InferenceError):
                raise
            raise InferenceError('Hybrid detection or pose inference failed.') from exc
