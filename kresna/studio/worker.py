"""Decode, reuse KRESNA inference and overlays, publish a bounded Qt mailbox."""
from threading import Event, Lock
from time import monotonic
from types import SimpleNamespace

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from ..capture import CameraWorker, Frame, open_capture
from ..pipeline import Pipeline
from ..vision import VisionEngine
from ..hybrid import HybridEngine
from .fusion import BehaviorFusion


class ResearchWorker(QThread):
    status = Signal(str)
    error = Signal(str)

    def __init__(self, config, mode, tracker, fusion_module=None, fusion_name='Off',
                 engine_factory=None, parent=None):
        super().__init__(parent)
        self.config, self.mode, self.tracker = config, mode, tracker
        self.fusion_module, self.fusion_name = fusion_module, fusion_name
        self.engine_factory = engine_factory or (HybridEngine if mode == 'hybrid' else VisionEngine)
        self._stop, self._resume, self._lock = Event(), Event(), Lock()
        self._resume.set()
        self._latest = None
        self.processed = 0

    def pause(self, paused):
        self._resume.clear() if paused else self._resume.set()

    def stop(self):
        self._stop.set()
        self._resume.set()

    def take_frame(self):
        with self._lock:
            frame, self._latest = self._latest, None
            return frame

    def run(self):
        cap = camera = pipeline = engine = None
        try:
            import cv2
            from ..display import render
            self.status.emit('Loading model and opening source…')
            engine = self.engine_factory(self.config, self.mode, tracker=self.tracker)
            args = SimpleNamespace(mode='behavior' if self.mode == 'hybrid' else self.mode, thresholds=None, zones=None, event_log=None,
                cooldown=10., frames=None, events_stdout=False, roi=False, boxes=True,
                skeleton=True, trajectory=False)
            pipeline = Pipeline(args, self.config) if self.mode in ('pose', 'behavior', 'hybrid') else None
            fusion = BehaviorFusion(self.fusion_module, self.fusion_name) if self.fusion_name != 'Off' else None
            start, last_output = monotonic(), None
            last_seq = 0
            if self.config.video:
                # Sequential local capture preserves position during Pause.
                cap = open_capture(self.config)
                if not cap.isOpened():
                    raise OSError('Local capture failed')
                fps = cap.get(cv2.CAP_PROP_FPS)
                interval = 1 / fps if 0 < fps <= 1000 else 1 / 30
            else:
                camera = CameraWorker(self.config).start()
            self.status.emit('Running')
            deadline = monotonic()
            source_state = None
            while not self._stop.is_set():
                if not self._resume.wait(.05):
                    deadline = monotonic()
                    last_output = None
                    continue
                if self._stop.is_set():
                    break
                if cap is not None:
                    ok, image = cap.read()
                    if not ok:
                        if not self.processed:
                            raise OSError('No decodable frames')
                        self.status.emit('End of video — Replay to restart')
                        break
                    last_seq += 1
                    packet = Frame(last_seq, 1, monotonic(), image, (last_seq - 1) * interval)
                else:
                    packet = camera.next_frame(last_seq, timeout=.1)
                    state = camera.status()
                    if state.state != source_state:
                        self.status.emit('Running' if state.state == 'online' else f'Source: {state.state}')
                        source_state = state.state
                    if packet is None:
                        if state.state in ('failed', 'stopped', 'eof'):
                            raise OSError('Capture ended unexpectedly')
                        continue
                    last_seq = packet.sequence
                outcome = engine.process(packet, render=True)
                if self._stop.is_set():
                    break
                if camera is not None:
                    state = camera.status()
                    if (state.state != 'online' or state.sessions != packet.session
                            or monotonic() - packet.received_at > self.config.max_age):
                        continue
                now = monotonic()
                actual_fps = 1 / (now - last_output) if last_output is not None else None
                last_output = now
                if pipeline:
                    if outcome.pose_updated:
                        pipeline.update(packet, outcome, start)
                    else:
                        pipeline.analysis = {}  # preserve history, expose no stale pose scores
                    image = render(packet, outcome, pipeline, self.config, actual_fps or 0.,
                                   engine.device_label, 'online', native=True)
                else:
                    image = outcome.image
                rows = fusion.update(packet.media_s if packet.media_s is not None else now-start,
                                     outcome.tracker_session, pipeline.analysis, self.config.pose_model) if fusion else {}
                scores = {key: dict(score=item.score, state=item.state)
                          for key, item in pipeline.analysis.items()} if pipeline else {}
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
                metrics = dict(fps=actual_fps, latency=outcome.elapsed_ms, objects=outcome.objects,
                               tracked=outcome.tracked, device=engine.device_label,
                               resolution=f'{qimage.width()} × {qimage.height()}', behavior=scores, fusion=rows)
                metrics['pose_updated'] = outcome.pose_updated
                metrics['classes'] = tuple(sorted({d.name for d in outcome.detections}))
                with self._lock:
                    self._latest = qimage, metrics
                self.processed += 1
                if cap is not None:
                    # Pace playback; under load skip waiting, never resize source frames.
                    deadline = max(deadline + interval, monotonic())
                    self._stop.wait(max(0., deadline - monotonic()))
        except Exception:
            # Do not expose URLs, credentials or backend exception strings in Qt dialogs.
            self.error.emit('Source or inference failed. Check the source, trusted model/task and installed runtime. RTSP credentials must be URL-encoded.')
        finally:
            for resource, method in ((cap, 'release'), (camera, 'close'), (pipeline, 'close')):
                if resource is not None:
                    try:
                        getattr(resource, method)()
                    except Exception:
                        self.error.emit('A source resource could not be released cleanly.')
            if engine is not None:
                engine.model = None
