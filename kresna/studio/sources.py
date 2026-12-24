"""Explicit source validation; no website stream extraction or downloading."""
from pathlib import Path
from urllib.parse import urlsplit

from ..config import Config, ConfigurationError
from ..hybrid import ROAD_CLASSES


def model_roots():
    """Find shared weights in this checkout and its Git common checkout, no copying."""
    project = Path(__file__).resolve().parents[2]
    roots = [Path.cwd(), project]
    git_file = project / '.git'
    if git_file.is_file():
        try:
            line = git_file.read_text(encoding='utf8').strip()
            if line.startswith('gitdir: '):
                git_dir = (project / line[len('gitdir: '):]).resolve()
                common = (git_dir / (git_dir / 'commondir').read_text(encoding='utf8').strip()).resolve()
                roots.append(common.parent)
        except OSError:
            pass  # an ordinary checkout or inaccessible metadata needs no special handling
    return tuple(dict.fromkeys(root.resolve() for root in roots))


def resolve_model(value):
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    if path.parent == Path('.'):
        for root in model_roots():
            candidate = root / path.name
            if candidate.is_file():
                return candidate.resolve()
    return path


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
    model = resolve_model(model)
    pose_model = resolve_model(pose_model) if pose_model is not None else model
    required = ((model, 'deteksi'), (pose_model, 'pose manusia')) if mode == 'hybrid' else (
        ((pose_model, 'pose manusia'),) if mode in ('pose', 'behavior') else ((model, 'deteksi'),))
    for path, label in required:
        if path.suffix.lower() != '.pt' or not path.is_file():
            raise ConfigurationError(f'Model {label} belum ditemukan ({path.name}). Letakkan di folder proyek atau pilih lewat Advanced settings.')
    return Config('' if kind == 'local' else value.strip(), camera_id='STUDIO',
                  video=Path(value.strip()).resolve() if kind == 'local' else None,
                  model=str(model.resolve()), pose_model=str(pose_model.resolve()),
                  conf=confidence, imgsz=resolution, device=device, classes=parse_classes(classes),
                  pose_interval=pose_interval, fp16=fp16,
                  open_ms=3000, read_ms=3000)
