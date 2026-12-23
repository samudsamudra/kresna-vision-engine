"""One capture worker per source with a one-slot latest-frame buffer."""
from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import monotonic
from typing import Any, Callable, Protocol
import logging
import sys

from .config import Config
from .observability import event, protect_native_logging

log = logging.getLogger(__name__)


class Capture(Protocol):
    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


@dataclass(frozen=True)
class Frame:
    sequence: int
    session: int
    received_at: float
    image: Any
    media_s: float | None = None


@dataclass(frozen=True)
class Status:
    state: str
    frames: int
    sessions: int
    failures: int


def open_capture(config: Config) -> Capture:
    protect_native_logging()
    import cv2

    if hasattr(cv2, 'setLogLevel'):
        cv2.setLogLevel(0)
    if config.webcam is not None:
        backend = cv2.CAP_MSMF if sys.platform == 'win32' else cv2.CAP_ANY
        return cv2.VideoCapture(config.webcam, backend)
    video = getattr(config, 'video', None)
    source = str(video) if video is not None else config.url
    return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, config.open_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, config.read_ms,
    ])


class CameraWorker:
    def __init__(self, config: Config, factory: Callable[[Config], Capture] = open_capture) -> None:
        self.config, self.factory = config, factory
        self._condition, self._stop = Condition(), Event()
        self._latest: Frame | None = None
        self._state = 'idle'
        self._frames = self._sessions = self._failures = 0
        self.reconnect_times: list[float] = []
        self._thread: Thread | None = None

    def start(self) -> 'CameraWorker':
        if self._thread is not None:
            raise RuntimeError('CameraWorker is single-use')
        self._thread = Thread(target=self._run, name='kresna-capture', daemon=True)
        self._thread.start()
        return self

    def status(self) -> Status:
        with self._condition:
            return Status(self._state, self._frames, self._sessions, self._failures)

    def next_frame(self, after: int = 0, timeout: float = .2) -> Frame | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._stop.is_set() or self._state in ('eof', 'failed', 'stopped')
                or (self._latest is not None and self._latest.sequence > after
                    and monotonic() - self._latest.received_at <= self.config.max_age),
                timeout,
            )
            frame = self._latest
            if (self._stop.is_set() or frame is None or frame.sequence <= after
                    or monotonic() - frame.received_at > self.config.max_age):
                return None
            return frame

    def _set_state(self, state: str, clear: bool = False) -> None:
        with self._condition:
            self._state = state
            if clear:
                self._latest = None
            self._condition.notify_all()

    def _run(self) -> None:
        delay = self.config.retry_min
        disconnected = None
        local = self.config.video is not None
        try:
            while not self._stop.is_set():
                cap = None
                received = False
                ended = False
                category = 'source' if local else 'network'
                self._set_state('connecting', True)
                try:
                    cap = self.factory(self.config)
                    if not cap.isOpened():
                        raise OSError('Source open failed')
                    interval = 0.0
                    if local:
                        # Match the sample's timebase so the latest-frame buffer does not
                        # discard the whole clip before the consumer can process it.
                        fps = cap.get(5)  # OpenCV CAP_PROP_FPS
                        interval = 1 / fps if 0 < fps <= 1000 else 1 / 30
                    next_frame_at = monotonic()
                    category = 'decoding'
                    while not self._stop.is_set():
                        ok, image = cap.read()
                        if not ok and local and received:
                            ended = True
                            break
                        if (not ok or image is None or not getattr(image, 'size', 0)
                                or getattr(image, 'ndim', 0) != 3 or image.shape[2] != 3):
                            raise OSError('Frame missing or invalid')
                        if self._stop.is_set():
                            break
                        with self._condition:
                            if not received:
                                if disconnected is not None:
                                    self.reconnect_times.append(monotonic() - disconnected)
                                    disconnected = None
                                self._sessions += 1
                                received = True
                            self._frames += 1
                            self._latest = Frame(self._frames, self._sessions, monotonic(), image,
                                                 (self._frames - 1) * interval if local else None)
                            self._state = 'online'
                            self._condition.notify_all()
                        if interval:
                            next_frame_at += interval
                            self._stop.wait(max(0, next_frame_at - monotonic()))
                except Exception:
                    if not self._stop.is_set():
                        with self._condition:
                            self._failures += 1
                        if received:
                            disconnected = monotonic()
                            delay = self.config.retry_min
                        self._set_state('failed' if local else 'retrying', True)
                        if local:
                            event(log, logging.ERROR, 'capture_failed', category,
                                  'Could not open or decode local video.')
                        else:
                            event(log, logging.WARNING, 'capture_retry', category,
                                  'Camera %s attempt %d failed; retry in %.2fs.',
                                  self.config.camera_id, self._failures, delay)
                finally:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            event(log, logging.WARNING, 'capture_release_failed', 'source',
                                  'Could not release the capture backend.')
                if local:
                    if ended:
                        self._set_state('eof')
                    return
                self._stop.wait(delay)
                delay = min(delay * 2, self.config.retry_max)
        finally:
            if self._stop.is_set() or self.status().state not in ('eof', 'failed'):
                self._set_state('stopped', True)

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread:
            timeout = (self.config.open_ms + self.config.read_ms) / 1000 + 2
            self._thread.join(timeout)
            if self._thread.is_alive():
                event(log, logging.WARNING, 'capture_shutdown_timeout', 'source',
                      'Capture backend exceeded the shutdown budget.')
        self._set_state('stopped', True)

    def __enter__(self) -> 'CameraWorker':
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


