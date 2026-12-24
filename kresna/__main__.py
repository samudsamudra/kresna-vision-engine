import argparse
from dataclasses import replace
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import logging
from pathlib import Path
import sys
from time import monotonic

from . import __version__
from .capture import CameraWorker
from .config import Config, ConfigurationError
from .observability import configure_logging, event, identifier, protect_native_logging, safe_trace

log = logging.getLogger(__name__)
PACKAGES = {'cv2': 'opencv-python', 'dotenv': 'python-dotenv', 'numpy': 'numpy',
            'sahi': 'sahi', 'torch': 'torch', 'torchvision': 'torchvision', 'ultralytics': 'ultralytics', 'lap': 'lap'}


class DependencyError(RuntimeError):
    """A required package failed to load or lacks a required backend."""


def dependencies(mode: str) -> dict:
    modules = ['cv2', 'numpy', 'dotenv']
    if mode != 'raw':
        modules.extend(('torch', 'torchvision', 'ultralytics'))
    if mode == 'sight':
        modules.append('sahi')
    if mode in ('track', 'pose', 'behavior'):
        modules.append('lap')
    loaded = {}
    for name in modules:
        try:
            loaded[name] = import_module(name)
        except ModuleNotFoundError:
            raise
        except (OSError, ImportError, RuntimeError, AttributeError) as exc:
            raise DependencyError(f'Could not import {name}. Check installed wheels and DLLs.') from exc
    cv2 = loaded['cv2']
    if hasattr(cv2, 'setLogLevel'):
        cv2.setLogLevel(0)
    if not any(line.strip().startswith('FFMPEG:') and line.split(':', 1)[1].strip().split()[:1] == ['YES']
               for line in cv2.getBuildInformation().splitlines()):
        raise DependencyError('OpenCV build does not provide the FFmpeg backend.')
    return loaded


def doctor(args: argparse.Namespace) -> int:
    print(f'Python {sys.version.split()[0]} | {sys.executable}', flush=True)
    print(f'Environment: {"venv" if sys.prefix != sys.base_prefix else "base interpreter"}', flush=True)
    for package in PACKAGES.values():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = 'missing distribution metadata'
        print(f'{package}: {installed}', flush=True)
    error = None
    try:
        loaded = dependencies(args.mode)
    except (ModuleNotFoundError, DependencyError) as exc:
        error = exc
    if error is None:
        print('OpenCV FFmpeg: available | RTSP transport: TCP')
        if args.mode != 'raw':
            from .vision import gpu_ready

            torch = loaded['torch']
            available = gpu_ready(torch)
            print(f'CUDA build: {torch.version.cuda} | CUDA/NMS probe: {"passed" if available else "unavailable"}')
            if available:
                print(f'GPU: {torch.cuda.get_device_name(0)} | capability: {torch.cuda.get_device_capability(0)}')
    try:
        config = Config.load(args.video, args.webcam)
    except ConfigurationError:
        print('Source configuration: invalid')
        if error is None:
            raise
    else:
        print(f'Source configuration: valid | {config.camera_id} | {"local file" if args.video else "webcam" if args.webcam is not None else "RTSP"}')
        print(f'Open/read timeouts: {config.open_ms}/{config.read_ms} ms | device setting: {config.device}')
    if error is not None:
        raise error
    return 0


def draw_preview(cv2, window: str, image, lines: list[str]) -> None:
    for index, line in enumerate(lines):
        position = (12, 25 + index * 24)
        cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
        cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 255, 160), 1)
    cv2.imshow(window, image)


def run(args: argparse.Namespace) -> int:
    loaded = dependencies(args.mode)
    cv2, np = loaded['cv2'], loaded['numpy']
    config = Config.load(args.video, args.webcam)
    config = replace(config, fp16=args.fp16)
    engine = pipeline = benchmark = None
    if args.mode in ('detect', 'track', 'sight'):
        from .sight import configure
        config = configure(config, args)
    if args.mode == 'sight':
        from .sight import Sight
        from .capture import Frame
        engine = Sight(config, args.strategy, args.tile, args.overlap, args.high_size,
                       args.scan_interval, args.merge_iou, args.tile_batch)
        if not args.no_warmup:
            engine.process(Frame(0, 0, 0, np.zeros((360, 640, 3), np.uint8)), False)
            engine.reset()
    elif args.mode != 'raw':
        from .vision import VisionEngine

        engine = VisionEngine(config, args.mode)
    if args.mode in ('pose', 'behavior'):
        from .pipeline import Pipeline
        from .capture import Frame
        if not args.no_warmup:
            # Empty image, no retained human tracks. Load weights before capture.
            engine.process(Frame(0, 1, monotonic(), np.zeros((360, 640, 3), np.uint8)), False)
        pipeline = Pipeline(args, config)
    if args.benchmark:
        from .benchmark import Benchmark
        benchmark = Benchmark()
    start = monotonic()
    sight_stats = None
    if args.mode == 'sight':
        sight_stats = dict(model=Path(config.model).name, strategy=args.strategy, imgsz=config.imgsz, confidence=config.conf,
                           iou=config.iou, classes=config.classes, tile=args.tile, tile_batch=args.tile_batch,
                           overlap=args.overlap, high_size=engine.high_size, merge_iou=args.merge_iou,
                           scan_interval=args.scan_interval, fp16_requested=args.fp16, passes=0, boxes=0, small_boxes=0, by_class={})
    peak_tracks = 0
    service = 0.
    last_report, last_state = start, None
    total = last_seq = skipped = 0
    fps = latency_ms = 0.0
    last_processed = displayed_at = None
    next_due = start
    interval = 1 / config.target_fps if config.target_fps else 0
    window = 'KRESNA | Enhanced Sight v0.2.1 (Q to quit)'
    camera = CameraWorker(config)
    try:
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1152, 720)
        with camera:
            while not args.seconds or monotonic() - start < args.seconds:
                now = monotonic()
                packet = camera.next_frame(last_seq, timeout=.05) if now >= next_due else None
                if now < next_due:
                    # Keep the GUI and deadline responsive while inference is rate-limited.
                    import time
                    time.sleep(min(.02, next_due - now))
                status = camera.status()
                if status.state != last_state:
                    event(log, logging.INFO, 'camera_state', 'source', 'Camera %s: %s.',
                          config.camera_id, status.state)
                    last_state = status.state
                if packet is None:
                    if status.state in ('eof', 'failed') and (now >= next_due or status.state == 'failed'):
                        break
                    if not args.headless and (status.state != 'online' or displayed_at is None
                                             or monotonic() - displayed_at > config.max_age):
                        draw_preview(cv2, window, np.zeros((360, 640, 3), dtype=np.uint8),
                                     [f'KRESNA | {config.camera_id} | {status.state}'])
                else:
                    skipped += max(0, packet.sequence - last_seq - 1)
                    last_seq = packet.sequence
                    started = monotonic()
                    next_due = started + interval
                    outcome = engine.process(packet, render=not args.headless) if engine else None
                    now = monotonic()
                    current = camera.status()
                    if (current.state in ('online', 'eof') and current.sessions == packet.session
                            and now - packet.received_at <= config.max_age):
                        if pipeline:
                            pipeline.update(packet, outcome, start)
                        if sight_stats:
                            sight_stats['passes'] += outcome.passes
                            sight_stats['boxes'] += outcome.objects
                            counts = sight_stats['by_class']
                            for x,y,x2,y2,_,cls in outcome.detections:
                                counts[cls] = counts.get(cls, 0) + 1
                                sight_stats['small_boxes'] += int((x2-x)*(y2-y) < 1024)
                        if benchmark:
                            benchmark.sample(now, outcome.elapsed_ms if outcome else 0.)
                        if outcome:
                            peak_tracks = max(peak_tracks, outcome.tracked)
                        total += 1
                        latency_ms += outcome.elapsed_ms if outcome else 0
                        if last_processed is not None:
                            rate = 1 / max(now - last_processed, 1e-6)
                            fps = rate if not fps else .9 * fps + .1 * rate
                        last_processed = now
                        if not args.headless:
                            device = engine.device_label if engine else 'CPU decode'
                            lines = [f'KRESNA | {config.camera_id} | {args.mode.upper()} | {device}',
                                     f'FPS {fps:.1f} | session {packet.session} | skipped {skipped}']
                            if sight_stats:
                                lines.append(f'{args.strategy} | {config.imgsz}px | {outcome.passes} passes | '
                                             f'{outcome.objects} boxes | {outcome.persons} person | {outcome.elapsed_ms:.0f} ms')
                            elif outcome:
                                lines.append(f'Objects {outcome.objects} | tracked {outcome.tracked} | {outcome.elapsed_ms:.0f} ms')
                            if pipeline:
                                from .display import render
                                cv2.imshow(window, render(packet, outcome, pipeline, config, fps, device, current.state))
                            else:
                                draw_preview(cv2, window, outcome.image if outcome else packet.image.copy(), lines)
                            displayed_at = packet.received_at
                        if args.adaptive:
                            cost = min(.5, monotonic() - started)
                            service = .85 * service + .15 * cost if service else cost
                            next_due = max(next_due, started + service / .85)
                        if args.max_frames and total >= args.max_frames:
                            break
                if monotonic() - last_report >= 5:
                    event(log, logging.INFO, 'stream_metrics', 'source',
                          'processed=%d skipped=%d decoded=%d failures=%d', total, skipped, status.frames, status.failures)
                    last_report = monotonic()
                if not args.headless:
                    if cv2.waitKey(1) & 0xff == ord('q') or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
        elapsed = monotonic() - start
        if pipeline:
            pipeline.close()
        if sight_stats:
            sight_stats['device'] = engine.device_label
            event(log, logging.INFO, 'detection_summary', 'inference',
                  'strategy=%s boxes=%d small_boxes=%d passes=%d', args.strategy,
                  sight_stats['boxes'], sight_stats['small_boxes'], sight_stats['passes'])
        if benchmark:
            benchmark.finish(args.benchmark, elapsed, camera.status().frames, camera.reconnect_times, sight_stats)
    event(log, logging.INFO, 'stream_summary', 'source',
          'processed=%d skipped=%d elapsed=%.2fs throughput=%.1f_fps mean_inference=%.1f_ms device=%s peak_tracks=%d',
          total, skipped, elapsed, total / max(elapsed, 1e-6), latency_ms / max(total, 1),
          engine.device_label if engine else 'CPU decode', peak_tracks)
    return 0 if total else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=f'KRESNA Vision Engine {__version__}')
    parser.add_argument('--version', action='version', version=__version__)
    parser.add_argument('--debug', action='store_true', help='Show sanitized stack locations')
    parser.add_argument('--json-logs', action='store_true', help='Write application log events as JSON lines')
    sub = parser.add_subparsers(dest='command', required=True)
    from .experiments.fusion.cli import add_parser
    add_parser(sub)
    doctor_parser = sub.add_parser('doctor', help='Check Python, packages, GPU and source configuration')
    run_parser = sub.add_parser('run', help='Process an authorized RTSP camera or local video file')
    for command in (doctor_parser, run_parser):
        command.add_argument('--mode', choices=['raw', 'detect', 'track', 'pose', 'behavior', 'sight'], default='track')
        source = command.add_mutually_exclusive_group()
        source.add_argument('--webcam', type=int, help='Local camera index, e.g. 0')
        source.add_argument('--video', type=Path, help='Use an existing local video instead of RTSP')
    run_parser.add_argument('--headless', action='store_true')
    run_parser.add_argument('--seconds', type=int, default=0, help='Stop after N seconds (0: unlimited)')
    run_parser.add_argument('--max-frames', type=int, default=0, help='Stop after N processed frames (0: unlimited)')
    run_parser.add_argument('--adaptive', action='store_true', help='Pace processing from smoothed frame cost')
    run_parser.add_argument('--benchmark', type=Path, help='Create performance JSON')
    run_parser.add_argument('--fp16', action='store_true', help='Half precision for CUDA pose or sight inference')
    run_parser.add_argument('--no-warmup', action='store_true', help='Include model startup in measurement')
    run_parser.add_argument('--thresholds', type=Path, help='Behavior settings JSON')
    run_parser.add_argument('--zones', type=Path, help='ROI polygon JSON')
    run_parser.add_argument('--event-log', type=Path, help='Create private event JSONL')
    run_parser.add_argument('--frames', type=Path, help='Create evaluation JSONL without images')
    run_parser.add_argument('--events-stdout', action='store_true', help='Print event JSON')
    run_parser.add_argument('--cooldown', type=float, default=10., help='Seconds between recurring candidates')
    for name in ('boxes', 'skeleton', 'trajectory', 'roi'):
        run_parser.add_argument('--' + name, action=argparse.BooleanOptionalAction, default=name != 'trajectory')
    detector = run_parser.add_argument_group('YOLO object detector (detect, track, sight)')
    detector.add_argument('--model', help='Trusted YOLO detection checkpoint')
    detector.add_argument('--imgsz', type=int, help='Inference size, multiple of 32')
    detector.add_argument('--conf', type=float)
    detector.add_argument('--iou', type=float)
    detector.add_argument('--classes', help='road, all or class IDs e.g. 0,2,3')
    sight = run_parser.add_argument_group('Enhanced Sight')
    sight.add_argument('--strategy', choices=['single','adaptive','sahi'])
    sight.add_argument('--tile', type=int)
    sight.add_argument('--tile-batch', type=int)
    sight.add_argument('--overlap', type=float)
    sight.add_argument('--high-size', type=int)
    sight.add_argument('--scan-interval', type=int)
    sight.add_argument('--merge-iou', type=float)
    args = parser.parse_args()
    if args.command == 'fusion':
        from .experiments.fusion.cli import run as fusion_run
        try:
            return fusion_run(args)
        except (ValueError, TypeError, OSError) as exc:
            parser.error(str(exc))
    if args.command == 'run':
        if args.mode != 'behavior' and (args.frames or args.event_log or args.events_stdout or args.zones):
            parser.error('Event, zone and frame export options require --mode behavior')
        if args.thresholds and args.mode not in ('pose', 'behavior'):
            parser.error('Threshold JSON requires pose or behavior')
        if args.mode not in ('pose','behavior','sight') and (args.fp16 or args.no_warmup):
            parser.error('Precision and warm-up options require pose, behavior or sight')
        if args.mode not in ('detect','track','sight') and any(
                x is not None for x in (args.model,args.imgsz,args.conf,args.iou,args.classes)):
            parser.error('Object detector options require detect, track or sight')
        if args.mode == 'sight':
            if args.classes is None:
                args.classes = 'road'
            args.strategy = args.strategy or 'adaptive'
            for name, default in [('tile',640),('tile_batch',4),('overlap',.2),('scan_interval',10),('merge_iou',.5)]:
                if getattr(args,name) is None:
                    setattr(args,name,default)
        elif any(x is not None for x in (args.strategy,args.tile,args.tile_batch,args.overlap,args.high_size,args.scan_interval,args.merge_iou)):
            parser.error('Slicing and multi-scale options require sight')
        outputs = set()
        for path, ext in ((args.frames, '.jsonl'), (args.event_log, '.jsonl'), (args.benchmark, '.json')):
            if path is None:
                continue
            if (path.suffix.lower() != ext or path.drive.startswith(chr(92)) or ':' in str(path)[len(path.drive):]
                    or path.exists() or not path.parent.is_dir() or path.resolve() in outputs):
                parser.error('Use distinct new local JSON/JSONL files in existing directories')
            outputs.add(path.resolve())
    if args.command == 'run' and (args.seconds < 0 or args.max_frames < 0):
        parser.error('Limits must be non-negative')
    protect_native_logging()
    configure_logging(args.json_logs)
    try:
        return doctor(args) if args.command == 'doctor' else run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        from .vision import InferenceError

        category = 'engine'
        message = f'Unexpected {identifier(type(exc).__name__)}. Use --debug for stack locations.'
        if isinstance(exc, ModuleNotFoundError):
            name = identifier(exc.name)
            package = PACKAGES.get(name.split('.')[0], name)
            category = 'dependency'
            message = f'Missing module {name} ({package}). Run setup.cmd and use run.cmd with .venv-ai.'
        elif isinstance(exc, DependencyError):
            category, message = 'dependency', str(exc)
        elif isinstance(exc, ConfigurationError):
            category, message = 'configuration', str(exc)
        elif isinstance(exc, InferenceError):
            category, message = 'inference', 'Model load or inference failed. Check MODEL_PATH or POSE_MODEL_PATH and run doctor.'
        event(log, logging.ERROR, 'execution_failed', category, '%s', message)
        if args.debug:
            event(log, logging.ERROR, 'stack_trace', category, '%s', safe_trace(exc))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())


