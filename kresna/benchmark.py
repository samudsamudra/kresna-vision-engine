"""Opt-in performance measurements. Nothing here retains frames or source names."""
from collections import Counter
from contextlib import suppress
from math import ceil
from pathlib import Path
import json


class Benchmark:
    def __init__(self):
        self.count = 0
        self.total_ms = 0.0
        self.histogram = Counter()
        self.next_sample = 0.0
        self.sums, self.samples = Counter(), Counter()
        self.cpu = self.nvml = self.gpu = None
        # Telemetry is optional, including on the raw-only profile.
        with suppress(Exception):
            import psutil
            psutil.cpu_percent()
            self.cpu = psutil.cpu_percent
        with suppress(Exception):
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def _record(self, name, value):
        self.sums[name] += value
        self.samples[name] += 1

    def sample(self, t: float, latency_ms: float):
        self.count += 1
        self.total_ms += latency_ms
        self.histogram[ceil(latency_ms * 10)] += 1
        if t < self.next_sample:
            return
        self.next_sample = t + 1
        if self.cpu:
            with suppress(Exception):
                self._record('cpu_percent', self.cpu())
        if self.gpu is not None:
            with suppress(Exception):
                self._record('gpu_percent', self.nvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu)
            with suppress(Exception):
                self._record('vram_mib', self.nvml.nvmlDeviceGetMemoryInfo(self.gpu).used / 2**20)

    def _p95(self):
        rank = ceil(self.count * .95)
        for bucket in sorted(self.histogram):
            rank -= self.histogram[bucket]
            if rank <= 0:
                return bucket / 10
        return None

    def finish(self, path: Path, elapsed: float, decoded: int, reconnect_times: list[float], sight=None):
        if self.nvml is not None:
            with suppress(Exception):
                self.nvml.nvmlShutdown()
            self.nvml = None
        report = dict(
            elapsed_s=elapsed, decoded=decoded, processed=self.count,
            capture_fps=decoded / elapsed if elapsed else None,
            processing_fps=self.count / elapsed if elapsed else None,
            mean_inference_ms=self.total_ms / self.count if self.count else None,
            p95_inference_ms=self._p95(),
            frame_drop_rate=(decoded - self.count) / decoded if decoded else None,
            reconnection_s=reconnect_times, telemetry_samples=self.samples,
        )
        for name in ('cpu_percent', 'gpu_percent', 'vram_mib'):
            n = self.samples[name]
            report[name] = self.sums[name] / n if n else None
        if sight is not None:
            report["detection"] = sight
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        return report
