"""Targeted source, worker lifecycle, optional fusion and Qt controls tests."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

pytest.importorskip('PySide6')
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from kresna.config import Config
from kresna.capture import Frame
from kresna.vision import Inference, VisionEngine
from kresna.studio.sources import source_kind, build_config
from kresna.studio.worker import ResearchWorker
from kresna.studio.app import StudioWindow
from kresna.studio.fusion import load_fusion, BehaviorFusion


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def video(tmp_path):
    path = tmp_path / 'fixture.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (96, 64))
    assert writer.isOpened()
    for i in range(16):
        writer.write(np.full((64, 96, 3), i, np.uint8))
    writer.release()
    return path


def until(app, predicate, timeout=4):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        sleep(.01)
    assert predicate(), 'Timed out waiting for worker/UI state'


@pytest.mark.parametrize('url', ['https://youtu.be/example', 'https://www.youtube.com/watch?v=example'])
def test_youtube_is_browser_only(url):
    assert source_kind(url) == 'youtube'
    with pytest.raises(ValueError, match='local MP4'):
        build_config(url, 'unused.pt', 'track', .25, 640, 'auto')


@pytest.mark.parametrize('value', ['', 'https://youtube.com.evil.test/video', 'https://example.com/movie.mp4',
                                   'rtsp://host:wrong/path', 'file:///etc/passwd'])
def test_invalid_sources(value):
    with pytest.raises(ValueError):
        source_kind(value)


def test_build_native_config_and_model_validation(video, tmp_path):
    model = tmp_path / 'model.pt'
    model.touch()
    config = build_config(str(video), str(model), 'track', .4, 1280, 'cuda')
    assert config.video == video and config.imgsz == 1280 and config.device == 'cuda'
    assert config.classes == (0, 1, 2, 3, 5, 7)
    with pytest.raises(ValueError):
        build_config(str(video), str(model), 'track', .4, 641, 'auto')
    with pytest.raises(ValueError, match='Model'):
        build_config(str(video), str(model.with_suffix('.bin')), 'track', .4, 640, 'auto')
    assert source_kind('rtsp://127.0.0.1/stream') == 'rtsp'


class FakeEngine:
    """Explicit test double; never reported as measured model inference."""
    device_label = 'test-double'
    model = None
    def __init__(self, *args, **kwargs):
        pass
    def process(self, packet, render=True):
        return Inference(packet.image, 0, 0, .1, objects=0)


def test_pause_resume_stop_native_mailbox(app, video):
    worker = ResearchWorker(Config('', video=video), 'track', 'bytetrack.yaml', engine_factory=FakeEngine)
    worker.pause(True)
    worker.start()
    try:
        sleep(.1)
        assert worker.processed == 0
        worker.pause(False)
        until(app, lambda: worker.processed >= 2)
        worker.pause(True)
        sleep(.1)  # allow one already-in-flight frame to complete
        count = worker.processed
        sleep(.1)
        assert worker.processed == count
        image, metrics = worker.take_frame()
        assert (image.width(), image.height()) == (96, 64)
        assert metrics['resolution'] == '96 × 64'
        assert worker.take_frame() is None  # bounded one-slot mailbox
        worker.pause(False)
        until(app, lambda: worker.processed > count)
    finally:
        worker.stop()
        assert worker.wait(4000)


def test_eof_releases_capture_and_replay_starts_at_zero(app, video):
    for _ in range(2):
        worker = ResearchWorker(Config('', video=video), 'track', 'bytetrack.yaml', engine_factory=FakeEngine)
        worker.start()
        try:
            until(app, lambda: not worker.isRunning())
            assert worker.processed == 16
        finally:
            worker.stop()
            assert worker.wait(4000)


def test_invalid_media_error_is_sanitized_and_worker_finishes(app, tmp_path):
    path = tmp_path / 'broken.mp4'
    path.write_bytes(b'not a video')
    errors = []
    worker = ResearchWorker(Config('', video=path), 'track', 'bytetrack.yaml', engine_factory=FakeEngine)
    worker.error.connect(errors.append)
    worker.start()
    until(app, lambda: not worker.isRunning())
    app.processEvents()
    assert errors and str(path) not in errors[0]
    assert worker.processed == 0


@pytest.mark.parametrize('failed', [False, True])
def test_rtsp_worker_reuses_latest_capture_and_cleans_up(app, monkeypatch, failed):
    import kresna.studio.worker as worker_module
    class Camera:
        closed = False
        sequence = 0
        def __init__(self, config):
            pass
        def start(self):
            return self
        def next_frame(self, after, timeout):
            sleep(.01)
            self.sequence += 1
            return None if failed else Frame(self.sequence, 1, monotonic(), np.zeros((64, 96, 3), np.uint8))
        def status(self):
            return NS(state='failed' if failed else 'online', sessions=1)
        def close(self):
            Camera.closed = True
    monkeypatch.setattr(worker_module, 'CameraWorker', Camera)
    worker = ResearchWorker(Config('rtsp://test:private@127.0.0.1/video'), 'track',
                            'bytetrack.yaml', engine_factory=FakeEngine)
    errors = []
    worker.error.connect(errors.append)
    worker.start()
    try:
        until(app, lambda: not worker.isRunning() if failed else worker.processed >= 2)
        if failed:
            app.processEvents()
            assert errors and 'private' not in errors[0]
        else:
            assert worker.take_frame()[1]['resolution'] == '96 × 64'
    finally:
        worker.stop()
        assert worker.wait(4000)
    assert Camera.closed


def test_window_validation_and_optional_fusion(app):
    window = StudioWindow()
    try:
        window.source.setText('not a URL')
        window.start_run()
        assert window.worker is None
        assert 'valid' in window.status.text()
        assert window.fusion.count() == 1
        assert load_fusion() is None
    finally:
        window.close()


def test_gui_remains_responsive_during_worker_and_close(app, video, tmp_path, monkeypatch):
    import kresna.studio.app as app_module
    class SlowEngine(FakeEngine):
        def process(self, *args, **kwargs):
            sleep(.15)
            return super().process(*args, **kwargs)
    factory = lambda *args, **kw: ResearchWorker(*args, **kw, engine_factory=SlowEngine)
    monkeypatch.setattr(app_module, 'ResearchWorker', factory)
    model = tmp_path / 'trusted.pt'
    model.touch()
    window = StudioWindow(model=model)
    window.mode.setCurrentIndex(window.mode.findData('track'))
    window.source.setText(str(video))
    window.show()
    ticks = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()
    try:
        window.start_run()
        until(app, lambda: window.worker.processed >= 2)
        assert len(ticks) >= 10
        window.close()
        until(app, lambda: not window.isVisible())
        assert not window.worker.isRunning()
    finally:
        timer.stop()
        if window.worker:
            window.worker.stop()
            assert window.worker.wait(4000)
        window.close()


def test_tracker_option_passed_to_existing_engine():
    calls = []
    model = NS(track=lambda **kw: calls.append(kw) or [NS(boxes=None, plot=lambda: None)])
    engine = VisionEngine(Config('', webcam=0), 'track', lambda _: model, device='cpu', tracker='botsort.yaml')
    engine.process(Frame(1, 1, 0., np.zeros((64, 96, 3), np.uint8)), render=False)
    assert calls[0]['tracker'] == 'botsort.yaml'
    with pytest.raises(ValueError):
        VisionEngine(Config('', webcam=0), 'track', tracker='untrusted.yaml')


def test_native_overlay_keeps_source_shape():
    from kresna.display import render
    packet = Frame(1, 1, 0., np.zeros((120, 160, 3), np.uint8))
    args = NS(mode='pose', roi=False, boxes=True, skeleton=True, trajectory=False)
    pipeline = NS(args=args, events=None, analysis={}, behavior=None, recent=(), confidence=.5)
    output = Inference(packet.image, 0, 0, .1)
    image = render(packet, output, pipeline, Config('', webcam=0), 0., 'CPU', 'online', native=True)
    assert image.shape == packet.image.shape


def test_fusion_uses_one_behavior_channel_without_fabricated_audio():
    captured = []
    class Evidence:
        def __init__(self, modality, score, timestamp, source_id, **kwargs):
            self.modality, self.score, self.metadata = modality, score, kwargs
    class Bundle:
        def __init__(self, incident, timestamp, evidence, **kwargs):
            self.incident_id, self.evidence = incident, evidence
    def update(bundle):
        captured.append(bundle)
        return NS(to_dict=lambda: {'incident_id': bundle.incident_id})
    module = NS(Evidence=Evidence, EvidenceBundle=Bundle, make_algorithm=lambda _: NS(update=update))
    adapter = BehaviorFusion(module, 'M7')
    item = NS(score=.7, generation=1, features={'reliability': .6})
    adapter.update(1., 2, {3: item}, 'pose.pt')
    assert len(captured[0].evidence) == 1
    evidence = captured[0].evidence[0]
    assert evidence.modality == 'V' and evidence.metadata['quality'] == .6
    assert 'validated' not in evidence.metadata
    released = []
    adapter.engine.release = released.append
    adapter.update(2., 2, {}, 'pose.pt')
    assert not released  # short missing-track gap preserves temporal state
    adapter.update(7., 2, {}, 'pose.pt')
    assert released == ['studio-2-1-3']


def test_hybrid_worker_only_updates_behavior_on_fresh_pose_frames(app, video, monkeypatch):
    from dataclasses import replace
    import kresna.studio.worker as worker_module
    from kresna.pipeline import Pipeline
    updates, fusion_inputs = [], []
    class SpyPipeline(Pipeline):
        def update(self, packet, outcome, start):
            updates.append(packet.sequence)
            super().update(packet, outcome, start)
    class SampledEngine(FakeEngine):
        def process(self, packet, render=True):
            return replace(super().process(packet, render),
                           pose_updated=(packet.sequence - 1) % 3 == 0, objects_overlay=True)
    class SpyFusion:
        def __init__(self, *args):
            pass
        def update(self, t, session, analysis, model):
            fusion_inputs.append(dict(analysis))
            return {}
    monkeypatch.setattr(worker_module, 'Pipeline', SpyPipeline)
    monkeypatch.setattr(worker_module, 'BehaviorFusion', SpyFusion)
    worker = ResearchWorker(Config('', video=video), 'hybrid', 'bytetrack.yaml',
        fusion_module=object(), fusion_name='M7', engine_factory=SampledEngine)
    worker.start()
    try:
        until(app, lambda: not worker.isRunning())
        assert updates == [1, 4, 7, 10, 13, 16]
        assert worker.processed == 16
        assert all(not entries for entries in fusion_inputs)  # no people, no emergency evidence
    finally:
        worker.stop()
        assert worker.wait(4000)


def test_hybrid_gui_defaults_are_separate_models_and_road_classes(app):
    window = StudioWindow()
    try:
        assert window.mode.currentData() == 'hybrid'
        assert Path(window.model.text()).name == 'yolo11s.pt'
        assert Path(window.pose_model.text()).name == 'yolo11n-pose.pt'
        assert window.resolution.value() == 960 and window.confidence.value() == .25
        assert window.pose_interval.value() == 3
        assert window.device.currentText() == 'cuda'
        assert {window.mode.itemText(i) for i in range(window.mode.count())} >= {
            'Detection', 'Tracking', 'Pose', 'Hybrid'}
    finally:
        window.close()


def test_model_discovery_reuses_common_worktree_weights(tmp_path, monkeypatch):
    import kresna.studio.sources as sources
    main = tmp_path / 'original'
    metadata = main / '.git/worktrees/studio'
    metadata.mkdir(parents=True)
    (metadata / 'commondir').write_text('../..', encoding='utf8')
    studio = tmp_path / 'studio'
    studio.mkdir()
    (studio / '.git').write_text(f'gitdir: {metadata}', encoding='utf8')
    for name in ('yolo11s.pt', 'yolo11n-pose.pt'):
        (main / name).touch()
    monkeypatch.setattr(sources, '__file__', str(studio / 'kresna/studio/sources.py'))
    monkeypatch.chdir(studio)
    assert sources.resolve_model('yolo11s.pt') == main / 'yolo11s.pt'
    assert sources.resolve_model('yolo11n-pose.pt') == main / 'yolo11n-pose.pt'
    assert sources.resolve_model('custom/missing.pt') == Path('custom/missing.pt')


def test_advanced_hidden_until_requested_preserves_defaults(app):
    window = StudioWindow()
    window.show()
    app.processEvents()
    try:
        assert not window.advanced.isVisible()
        assert not window.model.isVisible()
        assert window.mode.isVisible() and window.confidence.isVisible()
        before = (window.model.text(), window.pose_model.text(), window.pose_interval.value())
        window.advanced_button.setChecked(True)
        assert window.model.isVisible() and window.pose_model.isVisible()
        window.advanced_button.setChecked(False)
        assert not window.advanced.isVisible()
        assert before == (window.model.text(), window.pose_model.text(), window.pose_interval.value())
    finally:
        window.close()


def test_start_without_model_arguments_uses_discovered_weights(app, video, tmp_path, monkeypatch):
    import kresna.studio.app as app_module
    import kresna.studio.sources as sources
    for name in ('yolo11s.pt', 'yolo11n-pose.pt'):
        (tmp_path / name).touch()
    monkeypatch.setattr(sources, 'model_roots', lambda: (tmp_path,))
    monkeypatch.setattr(app_module, 'ResearchWorker', lambda *args, **kwargs:
        ResearchWorker(*args, **kwargs, engine_factory=FakeEngine))
    window = StudioWindow()
    window.source.setText(str(video))
    try:
        window.start_run()
        assert window.worker is not None
        until(app, lambda: window.worker.processed > 0)
        assert window.worker.config.model == str(tmp_path / 'yolo11s.pt')
        assert window.worker.config.pose_model == str(tmp_path / 'yolo11n-pose.pt')
    finally:
        if window.worker:
            window.worker.stop()
            assert window.worker.wait(4000)
        window.close()


def test_missing_model_explains_which_file_and_opens_advanced(app, video, tmp_path, monkeypatch):
    import kresna.studio.sources as sources
    monkeypatch.setattr(sources, 'model_roots', lambda: (tmp_path,))
    monkeypatch.chdir(tmp_path)
    window = StudioWindow()
    window.source.setText(str(video))
    try:
        window.start_run()
        assert window.worker is None
        assert 'yolo11s.pt' in window.status.text()
        assert 'checkpoint' not in window.status.text()
        assert window.advanced_button.isChecked()
    finally:
        window.close()
