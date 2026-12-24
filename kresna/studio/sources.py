"""Explicit source validation; no website stream extraction or downloading."""
from pathlib import Path
from urllib.parse import urlsplit

from ..config import Config, ConfigurationError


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


def build_config(value, model, mode, confidence, resolution, device):
    kind = source_kind(value)
    if kind == 'youtube':
        raise ConfigurationError('YouTube frame access is unavailable. Open in browser, then choose an authorized local MP4.')
    model = Path(model).expanduser()
    if model.suffix.lower() != '.pt' or not model.is_file():
        raise ConfigurationError('Choose an existing trusted YOLO .pt checkpoint.')
    return Config('' if kind == 'local' else value.strip(), camera_id='STUDIO',
                  video=Path(value.strip()).resolve() if kind == 'local' else None,
                  model=str(model.resolve()), pose_model=str(model.resolve()),
                  conf=confidence, imgsz=resolution, device=device, classes=None,
                  open_ms=3000, read_ms=3000)
