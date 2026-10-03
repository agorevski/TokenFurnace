from __future__ import annotations

import math
import statistics
from typing import Iterable


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(float(v) for v in values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def summarize(values: Iterable[float]) -> dict[str, float | int | None]:
    vals = [float(v) for v in values]
    if not vals:
        return {"mean": None, "median": None, "p50": None, "p95": None, "p99": None, "stdev": None, "min": None, "max": None, "n": 0}
    return {
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "p50": percentile(vals, 50),
        "p95": percentile(vals, 95),
        "p99": percentile(vals, 99),
        "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "n": len(vals),
    }
