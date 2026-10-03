from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from statistics import fmean
from typing import Any

import psutil

log = logging.getLogger(__name__)

try:
    import pynvml
except Exception:  # noqa: BLE001
    pynvml = None  # type: ignore[assignment]


class GpuTelemetry:
    def __init__(self, gpus: list[int], interval_s: float = 0.5, out_path: str | Path | None = None):
        self.gpus = gpus
        self.interval_s = interval_s
        self.out_path = Path(out_path) if out_path else None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._fh = None
        self._nvml_ok = False

    def __enter__(self) -> "GpuTelemetry":
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self._nvml_ok = True
            except Exception:  # noqa: BLE001
                log.warning("NVML init failed", exc_info=True)
        if self.out_path:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.out_path.open("a", encoding="utf-8")
        self._thread = threading.Thread(target=self._loop, name="gpu-telemetry", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=max(1.0, self.interval_s * 2))
        if self._fh:
            self._fh.close()
        if self._nvml_ok and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            sample = self._sample()
            self.samples.append(sample)
            if self._fh:
                self._fh.write(json.dumps(sample, default=str) + "\n")
                self._fh.flush()
            self._stop.wait(self.interval_s)

    def _sample(self) -> dict[str, Any]:
        sample: dict[str, Any] = {"time": time.time(), "cpu_percent": psutil.cpu_percent(interval=None), "gpus": {}}
        if not self._nvml_ok or pynvml is None:
            return sample
        for idx in self.gpus:
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(idx)
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                entry: dict[str, Any] = {
                    "utilization_gpu": util.gpu,
                    "utilization_memory": util.memory,
                    "memory_used": mem.used,
                    "memory_total": mem.total,
                    "vram_gb": mem.used / (1024**3),
                }
                for key, func in {
                    "temperature_gpu": lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                    "power_w": lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                    "clock_sm": lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                    "clock_mem": lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
                    "pcie_tx_bytes": lambda: pynvml.nvmlDeviceGetPcieThroughput(h, pynvml.NVML_PCIE_UTIL_TX_BYTES) * 1024,
                    "pcie_rx_bytes": lambda: pynvml.nvmlDeviceGetPcieThroughput(h, pynvml.NVML_PCIE_UTIL_RX_BYTES) * 1024,
                }.items():
                    try:
                        entry[key] = func()
                    except Exception:  # noqa: BLE001
                        entry[key] = None
                sample["gpus"][str(idx)] = entry
            except Exception as exc:  # noqa: BLE001
                sample["gpus"][str(idx)] = {"error": str(exc)}
        return sample

    def summary(self) -> dict[str, Any]:
        per_gpu: dict[str, Any] = {}
        util_means: list[float] = []
        vram_peaks: list[float] = []
        power_means: list[float] = []
        for idx in self.gpus:
            rows = [s.get("gpus", {}).get(str(idx), {}) for s in self.samples]
            util = [r.get("utilization_gpu") for r in rows if isinstance(r.get("utilization_gpu"), (int, float))]
            vram = [r.get("vram_gb") for r in rows if isinstance(r.get("vram_gb"), (int, float))]
            power = [r.get("power_w") for r in rows if isinstance(r.get("power_w"), (int, float))]
            entry = {
                "gpu_utilization_mean": fmean(util) if util else None,
                "vram_gb_peak": max(vram) if vram else None,
                "power_w_mean": fmean(power) if power else None,
            }
            per_gpu[str(idx)] = entry
            util_means.append(entry["gpu_utilization_mean"] or 0.0)
            vram_peaks.append(entry["vram_gb_peak"] or 0.0)
            power_means.append(entry["power_w_mean"] or 0.0)
        return {"gpu_utilization": util_means, "vram_gb": vram_peaks, "power_w": power_means, "per_gpu": per_gpu}
