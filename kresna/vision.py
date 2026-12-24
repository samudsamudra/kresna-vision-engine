"""YOLO adapter with per-session tracker state."""
from dataclasses import dataclass
import logging
from time import perf_counter
from typing import Any, Callable

from .capture import Frame
from .config import Config, ConfigurationError
from .observability import event

log = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    """An error occurred while loading or executing the model."""


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float
    class_id: int
    track_id: int | None
    name: str


@dataclass(frozen=True)
class Inference:
    image: Any
    persons: int
    tracked: int
    elapsed_ms: float
    objects: int = 0
    poses: tuple = ()
    tracker_session: int = 0
    detections: tuple = ()
    pose_updated: bool = True
    objects_overlay: bool = False


def extract_detections(result):
    boxes = result.boxes
    if boxes is None or not len(boxes) or any(not hasattr(boxes, k) for k in ('xyxy', 'conf', 'cls')):
        return ()
    coords, scores, classes = (getattr(boxes, k).cpu().tolist() for k in ('xyxy', 'conf', 'cls'))
    ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    names = getattr(result, 'names', {})
    return tuple(Detection(tuple(box), float(score), int(cls), int(i) if i is not None else None,
                           names[int(cls)] if int(cls) in names else str(int(cls)))
                 for box, score, cls, i in zip(coords, scores, classes, ids, strict=True))


def extract_poses(result):
    # Ultralytics slices the entire Results by tracker detection indices.
    # Keep these rows aligned even if ByteTrack has not assigned any IDs yet.
    from .behavior import Pose

    boxes = result.boxes
    if boxes is None or not len(boxes):
        return ()
    data = result.keypoints.data
    if tuple(data.shape) != (len(boxes), 17, 3):
        raise ValueError('Expected COCO pose rows with confidence')
    coords = boxes.xyxy.cpu().tolist()
    ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    return tuple(Pose(int(i) if i is not None else None, tuple(box), tuple(map(tuple, points)))
                 for i, box, points in zip(ids, coords, data.cpu().tolist(), strict=True))



def gpu_ready(torch_module: Any) -> bool:
    if not torch_module.cuda.is_available():
        return False
    try:
        # Verify an actual kernel and the torchvision op used in YOLO postprocessing.
        import torchvision
        boxes = torch_module.tensor([[0., 0., 2., 2.]], device='cuda')
        scores = torch_module.ones(1, device='cuda')
        return torchvision.ops.nms(boxes, scores, .5).cpu().tolist() == [0]
    except (RuntimeError, OSError, ImportError, AttributeError):
        return False


def resolve_device(preference: str, torch_module: Any = None) -> str | int:
    if preference == 'cpu':
        return 'cpu'
    if torch_module is None:
        import torch
        available = gpu_ready(torch)
    else:
        available = torch_module.cuda.is_available()
    if available:
        return 0
    event(log, logging.WARNING, 'device_fallback', 'inference',
          'CUDA probe unavailable or failed; using CPU.')
    return 'cpu'


class VisionEngine:
    def __init__(self, config: Config, mode: str, model_factory: Callable | None = None,
                 device: str | int | None = None, tracker: str = 'bytetrack.yaml') -> None:
        if mode not in ('detect', 'track', 'pose', 'behavior'):
            raise ValueError('Unsupported vision mode')
        if tracker not in ('bytetrack.yaml', 'botsort.yaml'):
            raise ValueError('Unsupported tracker')
        self.tracker = tracker
        if model_factory is None:
            from ultralytics import YOLO
            model_factory = YOLO
        self.config, self.mode, self.factory = config, mode, model_factory
        self.device = resolve_device(config.device) if device is None else device
        self.model = None
        self.pose = mode in ('pose', 'behavior')
        self.tracker_session = 0
        self.session: int | None = None

    @property
    def device_label(self) -> str:
        return 'CPU' if self.device == 'cpu' else f'CUDA:{self.device}'

    def _infer(self, frame: Frame, render: bool) -> Inference:
        if self.model is None or (self.mode != 'detect' and self.session != frame.session):
            # The public wrapper does not expose a cross-session tracker reset.
            self.model = None
            self.model = self.factory(self.config.pose_model if self.pose else self.config.model)
            if self.pose and getattr(self.model, 'task', 'pose') != 'pose':
                raise ValueError('Select a pose checkpoint')
            if not self.pose and getattr(self.model, 'task', 'detect') != 'detect':
                raise ConfigurationError('Detection/Tracking requires an object detection checkpoint, not a person-only pose checkpoint.')
            self.tracker_session += 1
        self.session = frame.session
        options = dict(source=frame.image, device=self.device, imgsz=self.config.imgsz,
                       conf=self.config.conf, iou=self.config.iou,
                       classes=None if self.config.classes is None else list(self.config.classes),
                       verbose=False, save=False)
        if self.pose:
            options['classes'] = [0]
            if self.config.fp16 and self.device != 'cpu':
                options['quantize'] = 16
        elif self.config.fp16 and self.device != 'cpu':
            options['quantize'] = 16
        start = perf_counter()
        if self.mode != 'detect':
            result = self.model.track(**options, persist=True, tracker=self.tracker)[0]
        else:
            result = self.model.predict(**options)[0]
        elapsed_ms = (perf_counter() - start) * 1000
        boxes = result.boxes
        count = len(boxes) if boxes is not None else 0
        labels = getattr(boxes, 'cls', None)
        persons = int((labels == 0).sum().item()) if labels is not None else count
        ids = getattr(boxes, 'id', None)
        poses = extract_poses(result) if self.pose else ()
        return Inference(result.plot() if render and not self.pose else frame.image, persons,
                         len(ids) if ids is not None else 0, elapsed_ms, count, poses, self.tracker_session,
                         extract_detections(result))

    def process(self, frame: Frame, render: bool = True) -> Inference:
        try:
            return self._infer(frame, render)
        except (ModuleNotFoundError, ConfigurationError):
            raise
        except Exception as exc:
            # Runtime backend failures can occur after a successful startup probe.
            if self.device == 'cpu' or not isinstance(exc, RuntimeError) or not any(
                token in str(exc).lower() for token in ('cuda', 'cudnn', 'cublas')
            ):
                raise InferenceError('Model load or inference failed.') from exc
            event(log, logging.WARNING, 'device_fallback', 'inference',
                  'CUDA inference failed; retrying on CPU with fresh tracker state.')
            self.device = 'cpu'
            self.model = None
        return self.process(frame, render)

