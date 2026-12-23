"""Regression checks for command-line behavior and capture boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from kresna.capture import CameraWorker, open_capture
from kresna.config import Config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECRET = "secret%40with%3Areserved"
DECODED_SECRET = "secret@with:reserved"
SYNTHETIC_URL = f"rtsp://demo:{SECRET}@127.0.0.1:554/ch1/main"


def invoke_cli(*arguments, test_hook=None):
    environment = os.environ.copy()
    for key in (
        "RTSP_URL", "CAMERA_ID", "MODEL_PATH", "DEVICE", "IMAGE_SIZE", "CONFIDENCE",
        "IOU_THRESHOLD", "TARGET_FPS", "OPEN_TIMEOUT_MS", "READ_TIMEOUT_MS",
        "RECONNECT_MIN_S", "RECONNECT_MAX_S", "MAX_FRAME_AGE_S", "CLASS_IDS",
    ):
        environment.pop(key, None)
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    if test_hook is None:
        command = [sys.executable, "-m", "kresna"]
    else:
        command = [sys.executable, "-c", test_hook]
    with TemporaryDirectory() as directory:
        return subprocess.run(
            [*command, *arguments],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
        )


def event_logs(result):
    output = result.stdout + "\n" + result.stderr
    records = []
    for line in output.splitlines():
        if line.lstrip().startswith("{"):
            records.append(json.loads(line))
    assert records, output
    return records


def test_cli_reports_missing_python_module():
    result = invoke_cli(
        "--json-logs", "run", "--mode", "raw",
        test_hook="""
from kresna import __main__ as cli

def fail(args):
    raise ModuleNotFoundError("cannot import cv2", name="cv2")

cli.run = fail
raise SystemExit(cli.main())
""",
    )
    assert result.returncode == 1
    failure = next(record for record in event_logs(result) if record["event"] == "execution_failed")
    assert failure["category"] == "dependency"
    assert "cv2" in json.dumps(failure)


def test_cli_debug_does_not_leak_rtsp_credentials():
    result = invoke_cli(
        "--debug", "--json-logs", "run", "--mode", "raw",
        test_hook=f"""
import os
from kresna import __main__ as cli

os.environ["RTSP_URL"] = {SYNTHETIC_URL!r}

def fail(args):
    raise RuntimeError("simulated decoder error " + os.environ["RTSP_URL"] + " " + {DECODED_SECRET!r})

cli.run = fail
raise SystemExit(cli.main())
""",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert SECRET not in output
    assert DECODED_SECRET not in output
    assert SYNTHETIC_URL not in output
    assert any(record["event"] == "execution_failed" for record in event_logs(result))


def test_capture_uses_ffmpeg_tcp_and_bounded_timeouts(monkeypatch):
    calls = []

    def create_capture(source, backend, options):
        calls.append((source, backend, options))
        return object()

    fake_cv2 = SimpleNamespace(
        CAP_FFMPEG=1900,
        CAP_PROP_OPEN_TIMEOUT_MSEC=53,
        CAP_PROP_READ_TIMEOUT_MSEC=54,
        VideoCapture=create_capture,
        setLogLevel=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;udp")
    monkeypatch.setenv("OPENCV_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("OPENCV_FFMPEG_LOGLEVEL", "48")
    open_capture(Config(SYNTHETIC_URL, open_ms=250, read_ms=500))
    assert calls == [(SYNTHETIC_URL, 1900, [53, 250, 54, 500])]
    assert "rtsp_transport;tcp" in os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]
    assert os.environ["OPENCV_FFMPEG_LOGLEVEL"] == "-8"


def test_capture_failure_does_not_log_backend_exception(caplog):
    released = Event()

    class BadCapture:
        def isOpened(self):
            return True

        def read(self):
            raise RuntimeError(f"backend rejected {SYNTHETIC_URL} ({DECODED_SECRET})")

        def release(self):
            released.set()

    with CameraWorker(Config(SYNTHETIC_URL), lambda _: BadCapture()) as worker:
        assert released.wait(2)
        assert worker.status().failures == 1
    assert worker.status().state == "stopped"
    assert any(getattr(record, "category", None) == "decoding" for record in caplog.records)
    assert SECRET not in caplog.text
    assert DECODED_SECRET not in caplog.text


def test_raw_cli_reads_local_video_end_to_end(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "test video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    try:
        assert writer.isOpened()
        for shade in range(30):
            writer.write(np.full((48, 64, 3), shade * 6, dtype=np.uint8))
    finally:
        writer.release()

    doctor = invoke_cli("doctor", "--mode", "raw", "--video", str(path))
    assert doctor.returncode == 0, doctor.stdout + doctor.stderr
    result = invoke_cli(
        "--json-logs", "run", "--mode", "raw", "--headless", "--video", str(path),
        "--seconds", "3", "--max-frames", "3",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    event_logs(result)


def test_real_opencv_negotiates_rtsp_with_local_server(capfd):
    from socket import AF_INET, SOCK_STREAM, socket
    from threading import Thread

    pytest.importorskip("cv2")
    requests = []
    server_errors = []

    def deny_rtsp(listener):
        try:
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(2)
                request = b""
                while b"\r\n\r\n" not in request:
                    part = connection.recv(4096)
                    if not part:
                        break
                    request += part
                requests.append(request)
                cseq = next(
                    line.split(b":", 1)[1].strip()
                    for line in request.split(b"\r\n")
                    if line.lower().startswith(b"cseq:")
                )
                connection.sendall(
                    b"RTSP/1.0 404 Not Found\r\nCSeq: " + cseq + b"\r\n\r\n"
                )
        except (OSError, StopIteration) as exc:
            server_errors.append(exc)

    with socket(AF_INET, SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(3)
        port = listener.getsockname()[1]
        server = Thread(target=deny_rtsp, args=(listener,), daemon=True)
        server.start()
        config = Config(f"rtsp://demo:{SECRET}@127.0.0.1:{port}/synthetic", open_ms=1500, read_ms=1500)
        capture = open_capture(config)
        try:
            assert not capture.isOpened()
        finally:
            capture.release()
            server.join(4)

    assert not server.is_alive()
    assert not server_errors
    assert requests and requests[0].startswith(b"OPTIONS rtsp://127.0.0.1:")
    assert b"/synthetic RTSP/1.0" in requests[0]
    captured = capfd.readouterr()
    assert SECRET not in captured.out + captured.err
    assert DECODED_SECRET not in captured.out + captured.err


def test_capture_open_failures_back_off_to_configured_limit(caplog):
    delays = []

    class BackoffProbe(Event):
        def wait(self, timeout=None):
            delays.append(timeout)
            if len(delays) == 4:
                self.set()
            return self.is_set()

    def cant_open(_):
        raise OSError("synthetic connection failure")

    config = Config(SYNTHETIC_URL, retry_min=0.125, retry_max=0.375)
    worker = CameraWorker(config, cant_open)
    worker._stop = BackoffProbe()
    worker._run()

    assert delays == [0.125, 0.25, 0.375, 0.375]
    assert worker.status().failures == 4
    assert worker.status().state == "stopped"
    events = [record for record in caplog.records if getattr(record, "event", None) == "capture_retry"]
    assert len(events) == 4
    assert all(record.category == "network" for record in events)
