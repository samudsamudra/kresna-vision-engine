# Research Studio MVP

Run from the feature checkout using the existing KRESNA Python environment:

```powershell
python -m pip install -r requirements-studio.txt
python -m kresna.studio
```

Install the normal KRESNA inference requirements first. `PySide6-Essentials`
supplies PySide6 Core/Gui/Widgets without the larger WebEngine dependency.
Hybrid is selected automatically. Studio finds `yolo11s.pt` and `yolo11n-pose.pt`
in the project folder (including the main checkout when launched in a Git
worktree), reusing the files without copying them. Choose a video, then Start.
Model paths, tracker, classes, pose frequency, device, precision and fusion are
under **Advanced settings**, collapsed by default. Optional `--model` and
`--pose-model` arguments still override the defaults. The UI does not download models.

1. Enter an authorized RTSP URL or choose a local MP4.
2. Keep the Hybrid defaults, or adjust Mode, Confidence and Inference size.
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
python -m kresna.studio --model C:\models\yolo11s.pt --pose-model C:\models\yolo11n-pose.pt --fusion-package C:\areta-checkout\kresna\fusion
```

This explicitly loads local Python code. The selector exposes M0–M5 and M7 when
the package is available; M6 needs a trained model and is not exposed in this MVP.
Fusion requires Hybrid or Behavior mode. Each anonymous human track receives its own incident:
only the existing combined behavioral score becomes V, and measured keypoint
reliability becomes its quality. T, A and K remain missing; the behavioral score
is not duplicated into a second channel. No detector confidence is interpreted as
an emergency score, no audio evidence is fabricated, and no override validation
is asserted. Outputs remain experimental indications for human verification.
No emergency services are contacted. Fusion is a research view and does not
change stable behavioral event decisions.

## Verification

```powershell
python -m pytest tests/test_hybrid.py tests/test_studio.py -q
python -m pytest -q
```

Qt tests run offscreen and use explicit engine test doubles for lifecycle tests.
Verification on Python 3.14.6, PySide6 6.12.1, Windows:

- Full Hybrid regression: **122 passed in 28.48 s**, including association,
  duplicate-ID/ambiguity rejection, sampling, CUDA fallback, class/configuration,
  vehicle-only evidence exclusion, RTSP cleanup and prior application regressions.
- Final focused Hybrid/Studio check after the layout and strict tie guard:
  **48 passed in 3.83 s**.
- Simplified-startup/model-discovery check: **52 passed in 3.96 s**, including
  shared worktree model reuse, no-model-argument startup and Advanced controls.
- Actual Hybrid/ARETA Studio smoke (also verified without model arguments): four frames of a silent clip generated from
  the installed Ultralytics bus fixture, **CUDA:0 + FP16**, native **810 × 1080**.
  Five object tracks (bus and people); four human pose IDs inherited existing
  person tracks, with pose updates on frames 1/4 only. The bus had no behavioral
  or emergency score. Separate ARETA loading and native object/pose overlays worked.
- Offscreen layout inspected; UI remained responsive during simulated slow
  inference and asynchronous close. Physical RTSP/CCTV and real distress
  recognition were not exercised. This is no accuracy or throughput benchmark.

## Hybrid detection patch

The prior Studio defaulted to a person-only pose model; the pose path explicitly
filters class 0. Confidence/resolution changes cannot make that model detect cars
or motorcycles. Studio now defaults to Hybrid: `yolo11s.pt`, `yolo11n-pose.pt`,
ByteTrack, confidence .25, inference size 960, pose every 3 processed frames,
CUDA with FP16 where supported. These remain experimental starting parameters.

Classes accept comma-separated names or IDs: person=0, bicycle=1, car=2,
motorcycle=3, bus=5, truck=7. Object detection/tracking runs every processed frame.
Pose uses `predict`, never its own tracker; unambiguous mutual-best IoU matching
attaches fresh keypoints only to existing person IDs. Ambiguous/unmatched poses
are omitted. Pose boxes are not added as extra object detections. Skipped pose
frames preserve behavioral history but provide no cached pose or new fusion score.
Long sampling gaps can reset existing behavioral continuity safeguards.

Actual sensitivity probe: [18 measured rows](hybrid-probe.csv), installed bus
image and a 5%-scale copy on the same-size black canvas. This simulates small
targets, not real distance, and has no independent labels or accuracy metrics.

| Inference size | Small-fixture bus at conf .10 / .25 / .40 | Bus confidence |
| --- | --- | --- |
| 640 | detected / missed / missed | .216 |
| 960 | detected / detected / missed | .294 |
| 1280 | detected / detected / detected | .615 |

Larger size is not universally better: the full-size fixture at 1280/.10 produced
multiple bus proposals; at 1280/.40 it missed the bus. Fresh FP32/FP16 checks at
1280/.25 both gave bus confidence .372, so that observation was not FP16-specific.
ByteTrack also has .25 high/new-track thresholds; lowering detector confidence
alone does not guarantee new low-confidence tracks. No authorized car/motorcycle
recording was supplied, so their field effectiveness remains unverified.

Reproduce without overwriting prior measurements:
`python tests/probe_hybrid.py --model C:\models\yolo11s.pt --pose-model C:\models\yolo11n-pose.pt --output new-probe.csv`.
An authorized `--image` can replace the installed fixture. No model weights,
private recordings, new project copies or ZIP archives are committed.
