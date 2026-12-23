"""Logging with a fixed schema and no third-party exception messages."""
import json
import logging
from pathlib import Path
import re
import traceback


def protect_native_logging() -> None:
    import os

    # FFmpeg may print the source URL before Python can sanitize it.
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
    os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
    os.environ['OPENCV_LOG_LEVEL'] = 'SILENT'
    os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
    os.environ['OPENCV_VIDEOCAPTURE_DEBUG'] = '0'
    os.environ['OPENCV_FFMPEG_DEBUG'] = '0'


def identifier(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]{0,127}', value):
        return value
    return 'unknown'


def safe_trace(exc: Exception) -> str:
    # No source lines, exception arguments, local variables, absolute paths or chained messages.
    return '\n'.join(
        f'  {identifier(Path(frame.filename).name)}:{frame.lineno} in {identifier(frame.name)}'
        for frame in traceback.extract_tb(exc.__traceback__)
    )


class EventFormatter(logging.Formatter):
    def __init__(self, json_logs: bool) -> None:
        super().__init__()
        self.json_logs = json_logs

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            'timestamp': self.formatTime(record), 'level': record.levelname,
            'event': getattr(record, 'event', 'message'),
            'category': getattr(record, 'category', 'engine'),
            'message': record.getMessage(),
        }
        if self.json_logs:
            return json.dumps(payload, ensure_ascii=True)
        return '{timestamp} | {level} | {category} | {event} | {message}'.format(**payload)


def configure_logging(json_logs: bool) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(EventFormatter(json_logs))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def event(logger: logging.Logger, level: int, name: str, category: str, message: str, *args: object) -> None:
    logger.log(level, message, *args, extra={'event': name, 'category': category})

