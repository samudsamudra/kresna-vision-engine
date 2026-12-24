from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit
import math
import os


class ConfigurationError(ValueError):
    """Settings could not be loaded or validated."""


@dataclass(frozen=True)
class Config:
    url: str = field(repr=False)
    camera_id: str = 'CAM-001'
    model: str = 'yolo11n.pt'
    device: str = 'auto'
    imgsz: int = 640
    conf: float = .25
    open_ms: int = 5000
    read_ms: int = 5000
    retry_min: float = 1.0
    retry_max: float = 15.0
    max_age: float = 2.0
    iou: float = .7
    target_fps: float = 0.0
    classes: tuple[int, ...] | None = (0,)
    video: Path | None = field(default=None, repr=False)

    webcam: int | None = None
    pose_model: str = 'yolo11n-pose.pt'
    fp16: bool = False
    pose_interval: int = 3

    def __post_init__(self) -> None:
        if type(self.pose_interval) is not int or not 1 <= self.pose_interval <= 120:
            raise ConfigurationError('Pose interval must be an integer from 1 to 120 processed frames.')
        if self.webcam is not None:
            if self.video is not None or self.webcam < 0:
                raise ConfigurationError('Use one source and a nonnegative webcam index.')
        elif self.video is None:
            try:
                parsed = urlsplit(self.url)
                valid = (parsed.scheme in ('rtsp', 'rtsps') and bool(parsed.hostname)
                         and parsed.password != 'PASSWORD' and parsed.port != 0
                         and not any(char.isspace() for char in self.url))
            except ValueError:
                valid = False
            if not valid:
                raise ConfigurationError('Set RTSP_URL in .env and URL-encode reserved characters in credentials.')
        elif not self.video.is_file():
            raise ConfigurationError('--video must point to an existing local file.')
        if (not self.camera_id or not all(c.isascii() and (c.isalnum() or c in '._-') for c in self.camera_id)
                or not self.model.strip()):
            raise ConfigurationError('Use a valid CAMERA_ID and nonempty MODEL_PATH.')
        if self.device not in ('auto', 'cpu', 'cuda'):
            raise ConfigurationError('DEVICE must be auto, cpu or cuda.')
        if not (0 < self.conf <= 1 and 0 < self.iou <= 1 and self.imgsz >= 32 and self.imgsz % 32 == 0):
            raise ConfigurationError('Check CONFIDENCE, IOU_THRESHOLD and IMAGE_SIZE (multiple of 32).')
        if not (0 <= self.target_fps and math.isfinite(self.target_fps)):
            raise ConfigurationError('TARGET_FPS must be finite and nonnegative.')
        if (not 0 < min(self.open_ms, self.read_ms) <= max(self.open_ms, self.read_ms) <= 2147483647
                or not 0 < self.retry_min <= self.retry_max < float('inf')
                or not 0 < self.max_age < float('inf')):
            raise ConfigurationError('Timeouts, retry bounds and max frame age must be valid and positive.')
        if self.classes is not None and (not self.classes or min(self.classes) < 0):
            raise ConfigurationError('CLASS_IDS must be nonnegative IDs separated by commas, or all.')

    @classmethod
    def load(cls, video: Path | None = None, webcam: int | None = None) -> 'Config':
        from dotenv import dotenv_values

        # Read configuration without interpolating or logging any secret values.
        env = dotenv_values(Path.cwd() / '.env', interpolate=False, verbose=False)
        values = {**env, **os.environ}

        def number(key: str, default: str, convert):
            try:
                return convert(values.get(key, default))
            except (ValueError, TypeError):
                raise ConfigurationError(f'Invalid numeric setting {key}.') from None

        raw_classes = (values.get('CLASS_IDS') or '0').strip().lower()
        classes = None
        if raw_classes != 'all':
            try:
                classes = tuple(int(item) for item in raw_classes.split(','))
            except ValueError:
                raise ConfigurationError('Invalid CLASS_IDS.') from None
        return cls(
            url=values.get('RTSP_URL') or '', camera_id=values.get('CAMERA_ID') or 'CAM-001',
            model=values.get('MODEL_PATH', 'yolo11n.pt') or '',
            device=(values.get('DEVICE') or 'auto').lower(),
            imgsz=number('IMAGE_SIZE', '640', int), conf=number('CONFIDENCE', '.25', float),
            open_ms=number('OPEN_TIMEOUT_MS', '5000', int), read_ms=number('READ_TIMEOUT_MS', '5000', int),
            retry_min=number('RECONNECT_MIN_S', '1', float), retry_max=number('RECONNECT_MAX_S', '15', float),
            max_age=number('MAX_FRAME_AGE_S', '2', float), iou=number('IOU_THRESHOLD', '.7', float),
            target_fps=number('TARGET_FPS', '0', float), classes=classes, video=video, webcam=webcam,
            pose_model=values.get('POSE_MODEL_PATH') or 'yolo11n-pose.pt',
        )

