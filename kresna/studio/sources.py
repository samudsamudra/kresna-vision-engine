"""Explicit source validation; no website stream extraction or downloading."""
from pathlib import Path
from urllib.parse import urlsplit

from ..config import Config, ConfigurationError
from ..hybrid import ROAD_CLASSES


def source_kind(value):
    value = value.strip()
    if not value:
        raise ConfigurationError('Enter an RTSP URL or choose a local MP4.')
    # Check Windows paths before URL parsing (drive letters are not URL schemes).
    path = Path(value)
    if path.suffix.lower() == '.mp4' and path.is_file():
        return 'local'
    try:
        url = urlsplit(value)
        if (url.scheme == 'https' and url.hostname in
                ('youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be')
                and not url.username and not url.password and url.port in (None, 443)):
            return 'youtube'
        if url.scheme in ('rtsp', 'rtsps'):
            Config(value)  # existing validation, sanitized error text
            return 'rtsp'
    except ValueError:
        pass
    raise ConfigurationError('Use a valid RTSP URL, YouTube watch URL, or existing local MP4.')


def parse_classes(value):
    tokens = value.split(',') if isinstance(value, str) else value
    try:
        classes = tuple(dict.fromkeys(ROAD_CLASSES[token.strip().lower()]
            if isinstance(token, str) and token.strip().lower() in ROAD_CLASSES
            else int(token) for token in tokens))
    except (ValueError, KeyError, TypeError):
        raise ConfigurationError('Use COCO names or IDs: person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7.') from None
    if not classes or any(c not in ROAD_CLASSES.values() for c in classes):
        raise ConfigurationError('Choose at least one supported road object class: 0,1,2,3,5,7.')
    return classes


def build_config(value, model, mode, confidence, resolution, device, *, pose_model=None,
                 classes=tuple(ROAD_CLASSES.values()), pose_interval=3, fp16=False):
    kind = source_kind(value)
    if kind == 'youtube':
        raise ConfigurationError('YouTube frame access is unavailable. Open in browser, then choose an authorized local MP4.')
    model = Path(model).expanduser()
    pose_model = Path(pose_model).expanduser() if pose_model is not None else model
    required = (model, pose_model) if mode == 'hybrid' else (pose_model,) if mode in ('pose', 'behavior') else (model,)
    if any(path.suffix.lower() != '.pt' or not path.is_file() for path in required):
        raise ConfigurationError('Choose an existing trusted YOLO .pt checkpoint for each model required by this mode.')
    return Config('' if kind == 'local' else value.strip(), camera_id='STUDIO',
                  video=Path(value.strip()).resolve() if kind == 'local' else None,
                  model=str(model.resolve()), pose_model=str(pose_model.resolve()),
                  conf=confidence, imgsz=resolution, device=device, classes=parse_classes(classes),
                  pose_interval=pose_interval, fp16=fp16,
                  open_ms=3000, read_ms=3000)
