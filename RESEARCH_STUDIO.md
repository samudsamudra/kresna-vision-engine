# Research Studio MVP

Run from the feature checkout using the existing KRESNA Python environment:

```powershell
python -m pip install -r requirements-studio.txt
python -m kresna.studio --model C:\path\to\yolo11n-pose.pt
```

Install the normal KRESNA inference requirements first. `PySide6-Essentials`
supplies PySide6 Core/Gui/Widgets without the larger WebEngine dependency.
Choose an existing trusted YOLO checkpoint: pose/behavior need a pose checkpoint;
detect/track need a detection checkpoint. No model download is initiated by the UI.

1. Enter an authorized RTSP URL or choose a local MP4.
2. Choose mode, model, tracker, confidence, inference size and device.
3. Start; Pause/Resume; Stop; Replay a local file from its beginning.

Local playback is sequential and pauses at its current position. RTSP capture
continues while inference is paused, and resumes with the latest fresh frame.
Stop and window close finish the current backend call asynchronously before
releasing resources. An unresponsive native inference call cannot be forcibly
cancelled safely; the window stays responsive while waiting. Failed RTSP sources
use the existing reconnect policy and can be stopped.

YouTube watch links open in the system browser using normal website playback.
This MVP does not extract, download, bypass restrictions or process YouTube
website streams. For inference, choose a local MP4 you are authorized to use.
The application does not record video or persist entered RTSP credentials.

The original frame size enters `VisionEngine` and native-size overlays; only
the on-screen preview scales to fit, keeping its aspect ratio. Inference size
controls YOLO's tensor size, not the source resolution. CUDA auto-probing and CPU
fallback remain the existing engine's behavior. FPS is measured processed-frame
throughput; latency is the engine's inference-call time, not end-to-end latency.
Initial or unavailable values show a dash rather than invented measurements.

## Optional experimental fusion

Fusion is Off by default. This branch contains no ARETA engine or experimental
algorithm code. To opt in, supply a trusted, separate `experiment/areta` checkout:

```powershell
python -m kresna.studio --model C:\models\yolo11n-pose.pt --fusion-package C:\areta-checkout\kresna\fusion
```

This explicitly loads local Python code. The selector exposes M0–M5 and M7 when
the package is available; M6 needs a trained model and is not exposed in this MVP.
Fusion requires Behavior mode. Each anonymous track receives its own incident:
only the existing combined behavioral score becomes V, and measured keypoint
reliability becomes its quality. T, A and K remain missing; the behavioral score
is not duplicated into a second channel. No detector confidence is interpreted as
an emergency score, no audio evidence is fabricated, and no override validation
is asserted. Outputs remain experimental indications for human verification.
No emergency services are contacted. Fusion is a research view and does not
change stable behavioral event decisions.

## Verification

```powershell
python -m pytest tests/test_studio.py -q
python -m pytest -q
```

Qt tests run offscreen and use explicit engine test doubles for lifecycle tests.
Verification on Python 3.14.6, PySide6 6.12.1, Windows:

- Final full regression: **92 passed in 12.02 s** (74 existing + 18 Studio cases),
  including RTSP cleanup and terminal connection failure tests.
- Real pose-model smoke: all eight frames of a generated silent blank MP4 were
  processed on **CUDA:0**, preserving **320 × 240** pixels. Zero detections were
  observed. The separate ARETA package loaded and the selector was available;
  no incident fusion scores were emitted because there were no tracked people.
- Offscreen layout inspected; UI remained responsive during simulated slow
  inference and asynchronous close. Physical RTSP/CCTV and real distress
  recognition were not exercised. This is no accuracy or throughput benchmark.
