"""Small PySide6 window; all capture/model work remains in ResearchWorker."""
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFontDatabase, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from .sources import build_config, resolve_model, source_kind
from .worker import ResearchWorker


class StudioWindow(QMainWindow):
    def __init__(self, fusion_module=None, model=None, pose_model=None):
        super().__init__()
        # Qt's offscreen Windows backend has no system font database by default.
        # Register the installed OS font only when no fonts are discoverable.
        if not QFontDatabase.families():
            import os
            font = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/segoeui.ttf'
            if font.is_file():
                QFontDatabase.addApplicationFont(str(font))
        self.fusion_module = fusion_module
        self.worker = None
        self.paused = self.closing = self.replaying = False
        self.stopping = False
        self.pixmap = None
        self.setWindowTitle('KRESNA · Research Studio')
        self.resize(1280, 820)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(10)
        title = QLabel('KRESNA  /  RESEARCH STUDIO')
        title.setObjectName('title')
        layout.addWidget(title)
        subtitle = QLabel('VISION RESEARCH  /  LOCAL PROCESSING  /  HUMAN VERIFICATION')
        subtitle.setObjectName('subtitle')
        layout.addWidget(subtitle)
        source_row = QHBoxLayout()
        self.source = QLineEdit()
        self.source.setPlaceholderText('Authorized RTSP URL, YouTube watch URL, or local MP4 path')
        self.browse = QPushButton('Choose MP4')
        self.youtube = QPushButton('Open YouTube')
        self.browse.clicked.connect(self.choose_video)
        self.youtube.clicked.connect(self.open_youtube)
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self.browse)
        source_row.addWidget(self.youtube)
        layout.addLayout(source_row)
        self.video = QLabel('Choose a video, then press Start.')
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(480, 270)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setObjectName('video')
        self.video.setToolTip('Source pixels stay at native resolution. Preview scales proportionally to fit this window.')
        splitter = QSplitter()
        splitter.addWidget(self.video)
        panel = QWidget()
        panel.setObjectName('settings')
        form = QFormLayout(panel)
        form.setVerticalSpacing(10)
        self.mode = QComboBox()
        for label, value in [('Detection', 'detect'), ('Tracking', 'track'), ('Pose', 'pose'),
                             ('Hybrid', 'hybrid'), ('Behavior', 'behavior')]:
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(self.mode.findData('hybrid'))
        self.model = QLineEdit(str(resolve_model(model or 'yolo11s.pt')))
        self.model_button = QPushButton('Browse detection model')
        self.model_button.clicked.connect(self.choose_model)
        self.pose_model = QLineEdit(str(resolve_model(pose_model or 'yolo11n-pose.pt')))
        self.pose_button = QPushButton('Browse pose model')
        self.pose_button.clicked.connect(self.choose_pose_model)
        self.classes = QLineEdit('0,1,2,3,5,7')
        self.classes.setToolTip('Comma-separated COCO names or IDs: 0,1,2,3,5,7. Person must be enabled for Hybrid human pose analysis.')
        self.pose_interval = QSpinBox()
        self.pose_interval.setRange(1, 120)
        self.pose_interval.setValue(3)
        self.pose_interval.setToolTip('Hybrid pose sampling interval in processed frames; detection/tracking still runs every frame. Skipped pose frames produce no new behavioral evidence.')
        self.fp16 = QCheckBox('FP16 on CUDA')
        self.fp16.setChecked(True)
        self.tracker = QComboBox()
        self.tracker.addItems(['ByteTrack', 'BoT-SORT'])
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(.01, 1.)
        self.confidence.setSingleStep(.05)
        self.confidence.setValue(.25)
        self.resolution = QSpinBox()
        self.resolution.setRange(32, 4096)
        self.resolution.setSingleStep(32)
        self.resolution.setValue(960)
        self.device = QComboBox()
        self.device.addItems(['auto', 'cuda', 'cpu'])
        self.device.setCurrentText('cuda')
        self.fusion = QComboBox()
        self.fusion.addItem('Off')
        if fusion_module is not None:
            for name, label in [('M0', 'Visual only'), ('M1', 'Audio only'), ('M2', 'Linear'),
                                ('M3', 'Maximum'), ('M4', 'Noisy-OR'), ('M5', 'Adaptive'), ('M7', 'ARETA')]:
                self.fusion.addItem(f'{name} · {label}', name)
        self.fusion.setToolTip('Optional experimental package. Hybrid/Behavior supplies fresh human behavioral V only; vehicles never create emergency evidence.')
        for label, widget in [('Mode', self.mode), ('Confidence', self.confidence),
                              ('Inference size', self.resolution)]:
            form.addRow(label, widget)
        preset = QLabel('Models are selected automatically.\nChoose a video, then Start.')
        preset.setWordWrap(True)
        form.addRow(preset)
        self.advanced_button = QPushButton('Advanced settings')
        self.advanced_button.setCheckable(True)
        self.advanced = QWidget()
        advanced_form = QFormLayout(self.advanced)
        advanced_form.setContentsMargins(0, 8, 0, 0)
        advanced_form.setVerticalSpacing(10)
        self.advanced_button.toggled.connect(self.advanced.setVisible)
        self.advanced_button.toggled.connect(lambda opened: self.advanced_button.setText(
            'Hide advanced settings' if opened else 'Advanced settings'))
        form.addRow(self.advanced_button)
        form.addRow(self.advanced)
        self.advanced.hide()
        for label, widget in [('Detection model', self.model), ('', self.model_button),
                              ('Pose model', self.pose_model), ('', self.pose_button), ('Object classes', self.classes),
                              ('Tracker', self.tracker), ('Pose every N', self.pose_interval),
                              ('Device', self.device), ('Precision', self.fp16),
                              ('Fusion', self.fusion)]:
            advanced_form.addRow(label, widget)
        self.fusion_note = QLabel('Fusion package available · opt-in' if fusion_module else
                                 'Optional fusion module is not loaded.')
        self.fusion_note.setWordWrap(True)
        self.fusion_note.setObjectName('note')
        advanced_form.addRow(self.fusion_note)
        self.metrics = QLabel('FPS —   ·   Latency —\nObjects —   ·   Tracked —\nDevice —   ·   Source pixels —')
        self.metrics.setWordWrap(True)
        self.metrics.setObjectName('metrics')
        self.indications = QLabel('Behavior / fusion indications: unavailable until observed.\nAudio and keywords: unavailable.')
        self.indications.setWordWrap(True)
        indications_scroll = QScrollArea()
        indications_scroll.setWidgetResizable(True)
        indications_scroll.setWidget(self.indications)
        indications_scroll.setMinimumHeight(110)
        indications_scroll.setMaximumHeight(180)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(panel)
        settings_scroll.setMinimumWidth(330)
        settings_scroll.setMaximumWidth(400)
        side = QWidget()
        side.setMinimumWidth(330)
        side.setMaximumWidth(400)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(8, 0, 0, 0)
        side_layout.addWidget(settings_scroll, 1)
        side_layout.addWidget(self.metrics)
        side_layout.addWidget(indications_scroll)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.splitterMoved.connect(lambda *_: self.fit_preview())
        layout.addWidget(splitter, 1)
        buttons = QHBoxLayout()
        self.start = QPushButton('Start')
        self.start.setObjectName('start')
        self.pause = QPushButton('Pause')
        self.stop = QPushButton('Stop')
        self.stop.setObjectName('stop')
        self.replay = QPushButton('Replay')
        for button, callback in [(self.start, self.start_run), (self.pause, self.toggle_pause),
                                 (self.stop, self.stop_run), (self.replay, self.replay_run)]:
            buttons.addWidget(button)
            button.clicked.connect(callback)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.status = QLabel('Ready · YouTube uses browser playback and a local MP4 fallback for inference.')
        self.status.setWordWrap(True)
        self.status.setObjectName('status')
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.present)
        self.timer.start()
        self.controls(False)
        self.setStyleSheet('''
            QMainWindow, QWidget {
                background: #0b0b0b; color: #f5f5f5;
                font-family: "Segoe UI"; font-size: 13px;
                selection-background-color: #c62828; selection-color: #ffffff;
            }
            QLabel#title {
                color: #ffffff; font-size: 22px; font-weight: 700;
                border-left: 4px solid #e53935; padding: 2px 0 2px 12px;
            }
            QLabel#subtitle { color: #b5b5b5; font-size: 11px; font-weight: 600; padding: 2px 0 6px 16px; }
            QLabel#video { background: #000000; border: 1px solid #292929; border-radius: 2px; color: #aaaaaa; }
            QWidget#settings { border: none; }
            QLabel#note, QLabel#status { color: #aaaaaa; font-size: 12px; }
            QLabel#metrics { border-top: 1px solid #303030; padding-top: 12px; font-weight: 600; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background: #141414; color: #ffffff; border: 1px solid #373737;
                padding: 8px; border-radius: 2px;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #e53935; }
            QComboBox::drop-down { background: #141414; border: none; border-left: 1px solid #373737; width: 22px; }
            QComboBox QAbstractItemView { background: #141414; border: 1px solid #373737; selection-background-color: #c62828; }
            QSpinBox::up-button, QSpinBox::down-button,
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { background: #202020; border: none; }
            QPushButton {
                background: #141414; color: #ffffff; border: 1px solid #424242;
                border-radius: 2px; padding: 9px 16px; font-weight: 600;
            }
            QPushButton:hover { background: #202020; border-color: #ffffff; }
            QPushButton:pressed { background: #303030; }
            QPushButton#start { background: #c62828; border-color: #c62828; }
            QPushButton#start:hover { background: #e53935; border-color: #e53935; }
            QPushButton#stop { color: #ff6868; border-color: #943333; }
            QPushButton#stop:hover { background: #291111; border-color: #e53935; }
            QPushButton:disabled, QPushButton#start:disabled, QPushButton#stop:disabled {
                color: #777777; background: #111111; border-color: #292929;
            }
            QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: #888888; }
            QScrollArea { border: none; background: #0b0b0b; }
            QSplitter::handle { background: #292929; width: 1px; }
            QScrollBar:vertical { background: #111111; width: 8px; }
            QScrollBar::handle:vertical { background: #444444; min-height: 24px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: #111111; }
            QToolTip { background: #141414; color: #ffffff; border: 1px solid #e53935; padding: 5px; }
        ''')

    def controls(self, running):
        for widget in (self.source, self.browse, self.mode, self.model, self.model_button,
                       self.pose_model, self.pose_button, self.classes, self.pose_interval, self.fp16,
                       self.tracker, self.confidence, self.resolution, self.device, self.fusion):
            widget.setEnabled(not running)
        self.start.setEnabled(not running or self.paused)
        self.pause.setEnabled(running)
        self.stop.setEnabled(running)
        self.replay.setEnabled(not running or bool(self.worker and self.worker.config.video))

    def choose_video(self):
        value, _ = QFileDialog.getOpenFileName(self, 'Choose authorized local video', '', 'MP4 video (*.mp4)')
        if value:
            self.source.setText(value)

    def choose_model(self):
        value, _ = QFileDialog.getOpenFileName(self, 'Choose trusted YOLO checkpoint', '', 'YOLO checkpoint (*.pt)')
        if value:
            self.model.setText(value)

    def choose_pose_model(self):
        value, _ = QFileDialog.getOpenFileName(self, 'Choose trusted human pose checkpoint', '', 'YOLO checkpoint (*.pt)')
        if value:
            self.pose_model.setText(value)

    def open_youtube(self):
        try:
            if source_kind(self.source.text()) != 'youtube':
                raise ValueError('Enter an HTTPS YouTube watch URL to open it in your browser.')
            if not QDesktopServices.openUrl(QUrl(self.source.text().strip())):
                raise ValueError('Could not open the browser. Choose an authorized local MP4 instead.')
            self.status.setText('YouTube opened in browser. Choose an authorized local MP4 for inference; no stream is extracted.')
        except ValueError as exc:
            self.status.setText(str(exc))

    def start_run(self):
        if self.worker and self.worker.isRunning():
            if self.paused:
                self.toggle_pause()
            return
        try:
            mode = self.mode.currentData()
            config = build_config(self.source.text(), self.model.text(), mode,
                self.confidence.value(), self.resolution.value(), self.device.currentText(),
                pose_model=self.pose_model.text(), classes=self.classes.text(),
                pose_interval=self.pose_interval.value(), fp16=self.fp16.isChecked())
            fusion_name = self.fusion.currentData() or 'Off'
            if fusion_name != 'Off' and mode not in ('behavior', 'hybrid'):
                raise ValueError('Fusion requires Hybrid or Behavior mode with fresh human behavioral evidence.')
        except ValueError as exc:
            self.status.setText(str(exc))
            if str(exc).startswith('Model '):
                self.advanced_button.setChecked(True)
            return
        if self.worker:
            self.worker.deleteLater()
        self.paused = False
        self.stopping = False
        self.pixmap = None
        self.video.clear()
        self.video.setText('Opening source and loading inference…')
        self.metrics.setText('Waiting for measured inference metrics…')
        self.indications.setText('No observations yet. Audio and keywords unavailable.')
        self.worker = ResearchWorker(config, mode,
            'bytetrack.yaml' if self.tracker.currentIndex() == 0 else 'botsort.yaml',
            self.fusion_module, fusion_name, parent=self)
        self.worker.status.connect(self.status.setText)
        self.worker.error.connect(self.status.setText)
        self.worker.finished.connect(self.ended)
        self.controls(True)
        self.worker.start()

    def toggle_pause(self):
        if self.worker and self.worker.isRunning():
            self.paused = not self.paused
            self.worker.pause(self.paused)
            self.pause.setText('Resume' if self.paused else 'Pause')
            self.start.setEnabled(self.paused)
            self.status.setText('Paused · RTSP resumes at the latest live frame' if self.paused else 'Running')

    def stop_run(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.stopping = True
            self.status.setText('Stopping · waiting for capture and current inference to release…')
            for button in (self.start, self.pause, self.stop, self.replay):
                button.setEnabled(False)

    def replay_run(self):
        if self.worker and self.worker.isRunning():
            if self.worker.config.video:
                self.replaying = True
                self.stop_run()
        else:
            try:
                if source_kind(self.source.text()) != 'local':
                    raise ValueError('Replay requires a local MP4. Live sources cannot rewind.')
                self.start_run()
            except ValueError as exc:
                self.status.setText(str(exc))

    def ended(self):
        self.present()
        self.paused = False
        self.pause.setText('Pause')
        self.controls(False)
        if self.stopping:
            self.status.setText('Stopped · source and inference resources released')
            self.stopping = False
        if self.closing:
            self.close()
        elif self.replaying:
            self.replaying = False
            self.start_run()

    def present(self):
        packet = self.worker.take_frame() if self.worker else None
        if packet is None:
            return
        image, metrics = packet
        self.pixmap = QPixmap.fromImage(image)
        self.fit_preview()
        fps = f"{metrics['fps']:.1f}" if metrics['fps'] is not None else '—'
        self.metrics.setText(f"FPS {fps}  ·  Inference {metrics['latency']:.1f} ms\n"
            f"Objects {metrics['objects']}  ·  Tracked {metrics['tracked']}\n"
            f"{metrics['device']}  ·  Source pixels {metrics['resolution']}")
        lines = ['Experimental indications · human review', 'Audio / keywords: unavailable']
        if metrics.get('classes'):
            lines.append('Detected: ' + ', '.join(metrics['classes']))
        if not metrics.get('pose_updated', True):
            lines.append('Pose not sampled this frame; no new behavioral evidence.')
        for track, row in metrics['behavior'].items():
            lines.append(f"Track {track}: behavior {row['score']:.2f} · {row['state']}")
        for track, row in metrics['fusion'].items():
            score = row['temporal_score']
            score_text = 'unknown' if score is None else f'{score:.2f}'
            lines.append(f"Track {track}: fusion {score_text} · {row['decision']} · coverage {row['evidence_coverage']:.2f}")
        if not metrics['behavior']:
            lines.append('No behavioral observations available.')
        self.indications.setText('\n'.join(lines))

    def fit_preview(self):
        if self.pixmap is not None:
            self.video.setPixmap(self.pixmap.scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_preview()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.closing = True
            self.replaying = False
            self.stop_run()
            event.ignore()
        else:
            self.timer.stop()
            event.accept()
