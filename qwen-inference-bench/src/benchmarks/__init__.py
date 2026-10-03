"""Benchmark workload helpers.

Convention for workload modules in this package:
``run(app_cfg, engine_cfg, ctx, base_url) -> list[BenchmarkResult]``.

The caller owns server lifetime (typically via ``src.runners.server.ServerHandle``)
and passes the already-running OpenAI-compatible endpoint as ``base_url``. Workloads
must not launch or stop servers themselves; they should return skipped/unsupported/
failed ``BenchmarkResult`` objects instead of raising for expected capability limits.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunContext:
    app: Any
    raw_dir: Path
    log_dir: Path
    telemetry_dir: Path
    quick: bool
    provenance: dict[str, Any]
    model_path: str
    model_name: str


def measure_with_telemetry(gpus: list[int], out_path: Path | None = None, interval_s: float = 0.5):
    """Return a GPU telemetry context manager, or a no-op if telemetry is unavailable."""
    try:
        from src.metrics.gpu import GpuTelemetry

        return GpuTelemetry(gpus, interval_s=interval_s, out_path=out_path)
    except Exception:
        return nullcontext(None)


def effective_request_ctx(engine_cfg: Any) -> int:
    """Usable context for one request: per slot unless unified KV is enabled."""
    total = int(getattr(engine_cfg, "ctx_size", 32768))
    if bool(getattr(engine_cfg, "kv_unified", False)):
        return total
    return total // max(1, int(getattr(engine_cfg, "parallel", 1) or 1))


def load_error_summary(requests: list[Any]) -> tuple[int, str | None]:
    """Count request errors and return the first error message."""
    errors: list[str] = []
    for req in requests:
        err = req.get("error") if isinstance(req, dict) else getattr(req, "error", None)
        if err:
            errors.append(str(err))
    return len(errors), errors[0] if errors else None