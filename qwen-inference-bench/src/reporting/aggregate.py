"""Aggregate raw benchmark results into JSON and CSV summaries."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

from src.results import BenchmarkResult, STATUS_SUCCESS, load_results

BENCHMARK_CSVS = [
    "prefill",
    "decode",
    "native_prefill",
    "native_decode",
    "concurrency",
    "mixed",
    "prefix_cache",
    "disaggregated",
    "speculative",
]
KEY_FIELDS = (
    "benchmark",
    "engine",
    "config_id",
    "architecture",
    "gpus",
    "prompt_tokens",
    "generation_tokens",
    "concurrency",
)
METRIC_FIELDS = (
    "ttft_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "prompt_tokens_per_second",
    "decode_tokens_per_second",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "e2e_latency_p50_ms",
    "e2e_latency_p95_ms",
    "e2e_latency_p99_ms",
    "aggregate_output_tokens_per_second",
    "aggregate_input_tokens_per_second",
    "requests_per_second",
)
CSV_FIELDS = [
    "benchmark",
    "engine",
    "config_id",
    "architecture",
    "gpus",
    "gpu_count",
    "model",
    "status",
    "reason",
    "prompt_tokens",
    "generation_tokens",
    "concurrency",
    "repetitions",
    "sample_count",
    "latest_run_id",
    "latest_timestamp",
    "run_ids",
    "provenance_model_sha",
    "provenance_model_shas",
    "model_artifact_conflict",
    "vram_gb_peak_total",
    "gpu_utilization_mean",
    "workload",
    "config",
    "extra",
    "log_files",
]
for _m in METRIC_FIELDS:
    CSV_FIELDS.extend([_m, f"{_m}_stdev", f"{_m}_n"])


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _summary(values: Iterable[Any]) -> dict[str, Any]:
    nums = [_number(v) for v in values]
    nums = [v for v in nums if v is not None]
    if not nums:
        return {"mean": None, "stdev": None, "min": None, "max": None, "n": 0}
    return {
        "mean": mean(nums),
        "stdev": stdev(nums) if len(nums) > 1 else None,
        "min": min(nums),
        "max": max(nums),
        "n": len(nums),
    }


def _stat_dict_for_metric(result: BenchmarkResult, metric: str) -> dict[str, Any] | None:
    stats = result.stats if isinstance(result.stats, dict) else {}
    stat = stats.get(metric)
    if isinstance(stat, dict):
        return stat
    # llama-bench parser emits compact avg_ts/stddev_ts fields. Map those to
    # the benchmark's public metric while preserving the measured stddev.
    native_map = {
        "prompt_tokens_per_second": "native_prefill",
        "decode_tokens_per_second": "native_decode",
    }
    if result.benchmark == native_map.get(metric) and _number(stats.get("avg_ts")) is not None:
        return {
            "mean": _number(stats.get("avg_ts")),
            "stdev": _number(stats.get("stddev_ts")),
            "n": result.repetitions,
        }
    # Some modules summarize ITL/TTFT without the exact public suffix.
    aliases = {
        "itl_p50_ms": "itl_ms",
        "itl_p95_ms": "itl_ms",
        "itl_p99_ms": "itl_ms",
        "ttft_p50_ms": "ttft_ms",
        "ttft_p95_ms": "ttft_ms",
        "ttft_p99_ms": "ttft_ms",
        "e2e_latency_p50_ms": "e2e_ms",
        "e2e_latency_p95_ms": "e2e_ms",
        "e2e_latency_p99_ms": "e2e_ms",
    }
    alias = aliases.get(metric)
    stat = stats.get(alias) if alias else None
    return stat if isinstance(stat, dict) else None


def _get_metric(result: BenchmarkResult, metric: str) -> Any:
    direct = getattr(result, metric, None)
    if direct is not None:
        return direct
    stat = _stat_dict_for_metric(result, metric)
    if isinstance(stat, dict):
        key = "p95" if metric.endswith("_p95_ms") else "p99" if metric.endswith("_p99_ms") else "p50" if metric.endswith("_p50_ms") else "mean"
        return stat.get(key) or stat.get("mean") or stat.get("median") or stat.get("p50")
    return None


def _metric_stat_from_single(result: BenchmarkResult, metric: str) -> dict[str, Any] | None:
    stats = result.stats if isinstance(result.stats, dict) else {}
    if metric.endswith(("_p50_ms", "_p95_ms", "_p99_ms")) and metric not in stats:
        # An aliased distribution (e.g. stats["ttft_ms"]) describes per-request
        # samples; its mean/stdev are not the mean/stdev of this percentile.
        return None
    stat = _stat_dict_for_metric(result, metric)
    if not isinstance(stat, dict):
        return None
    out = dict(stat)
    if out.get("n") is None and result.repetitions is not None:
        out["n"] = result.repetitions
    return out


def _metric_stdev_from_runs(results: list[BenchmarkResult], metric: str) -> float | None:
    vals = []
    for r in results:
        stat = _stat_dict_for_metric(r, metric)
        if isinstance(stat, dict) and _number(stat.get("stdev")) is not None:
            vals.append(float(stat["stdev"]))
    if not vals:
        return None
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def _model_sha(result: BenchmarkResult) -> str | None:
    prov = result.provenance or {}
    model = prov.get("model") if isinstance(prov, dict) else None
    if isinstance(model, dict):
        return model.get("sha256") or model.get("full_sha256") or model.get("partial_sha256_64MiB")
    for key in ("model_sha256", "model_sha", "partial_sha256_64MiB"):
        if isinstance(prov, dict) and prov.get(key):
            return prov.get(key)
    return None


def _workload_value(result: BenchmarkResult, field: str) -> Any:
    value = getattr(result, field, None)
    if value is not None:
        return value
    workload = result.workload or {}
    aliases = {
        "prompt_tokens": ("prompt_tokens", "prompt_length", "n_prompt"),
        "generation_tokens": ("generation_tokens", "decode_tokens", "output_tokens", "max_tokens", "n_gen"),
        "concurrency": ("concurrency", "parallel", "clients"),
    }
    for key in aliases.get(field, (field,)):
        if isinstance(workload, dict) and workload.get(key) is not None:
            return workload[key]
    return None


def _key(result: BenchmarkResult) -> tuple[Any, ...]:
    return (
        result.benchmark,
        result.engine,
        result.config_id,
        result.architecture,
        tuple(result.gpus or []),
        _workload_value(result, "prompt_tokens"),
        _workload_value(result, "generation_tokens"),
        _workload_value(result, "concurrency"),
        # e.g. prefix_cache vs no_prefix_cache runs share a config but are different experiments.
        str((result.extra or {}).get("mode") or ""),
    )


def _latest(results: list[BenchmarkResult]) -> BenchmarkResult:
    return sorted(results, key=lambda r: (r.timestamp or "", r.run_id or ""))[-1]


def _flatten_group(results: list[BenchmarkResult]) -> dict[str, Any]:
    latest = _latest(results)
    success = [r for r in results if r.status == STATUS_SUCCESS]
    metric_source = success or results
    shas = sorted({sha for r in results for sha in [_model_sha(r)] if sha})
    row: dict[str, Any] = {
        "benchmark": latest.benchmark,
        "engine": latest.engine,
        "config_id": latest.config_id,
        "architecture": latest.architecture,
        "gpus": list(latest.gpus or []),
        "gpu_count": len(latest.gpus or []),
        "model": latest.model,
        "config": latest.config or {},
        "status": STATUS_SUCCESS if success else latest.status,
        "reason": latest.reason,
        "prompt_tokens": _workload_value(latest, "prompt_tokens"),
        "generation_tokens": _workload_value(latest, "generation_tokens"),
        "concurrency": _workload_value(latest, "concurrency"),
        "repetitions": latest.repetitions,
        "workload": latest.workload or {},
        "sample_count": len(results),
        "success_count": len(success),
        "latest_run_id": latest.run_id,
        "latest_timestamp": latest.timestamp,
        "run_ids": [r.run_id for r in results],
        "latest_run_marked": {r.run_id: r is latest for r in results},
        "provenance_model_sha": shas[0] if len(shas) == 1 else _model_sha(latest),
        "provenance_model_shas": shas,
        "model_artifact_conflict": len(shas) > 1,
        "provenance": latest.provenance or {},
        "telemetry_file": latest.telemetry_file,
        "log_files": latest.log_files,
        "extra": latest.extra or {},
        "stats": latest.stats or {},
    }
    if latest.vram_gb:
        nums = [_number(v) for v in latest.vram_gb]
        nums = [v for v in nums if v is not None]
        row["vram_gb_peak_total"] = sum(nums) if nums else None
        row["vram_gb_peak_per_gpu"] = nums
    else:
        row["vram_gb_peak_total"] = None
        row["vram_gb_peak_per_gpu"] = []
    if latest.gpu_utilization:
        nums = [_number(v) for v in latest.gpu_utilization]
        nums = [v for v in nums if v is not None]
        row["gpu_utilization_mean"] = mean(nums) if nums else None
    else:
        row["gpu_utilization_mean"] = None
    row["metrics"] = {}
    for metric in METRIC_FIELDS:
        stat = _summary(_get_metric(r, metric) for r in metric_source)
        if len(metric_source) == 1:
            single_stat = _metric_stat_from_single(metric_source[0], metric)
            if single_stat:
                if single_stat.get("mean") is not None:
                    stat["mean"] = single_stat.get("mean")
                if single_stat.get("stdev") is not None:
                    stat["stdev"] = single_stat.get("stdev")
                if single_stat.get("min") is not None:
                    stat["min"] = single_stat.get("min")
                if single_stat.get("max") is not None:
                    stat["max"] = single_stat.get("max")
                if single_stat.get("n") is not None:
                    stat["n"] = single_stat.get("n")
        else:
            fallback_stdev = _metric_stdev_from_runs(metric_source, metric)
            if stat["n"] <= 1 and fallback_stdev is not None:
                stat["stdev"] = fallback_stdev
        row["metrics"][metric] = stat
        row[metric] = stat["mean"]
        row[f"{metric}_stdev"] = stat["stdev"]
        row[f"{metric}_n"] = stat["n"]
    return row


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] = CSV_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fields})


def _scaling_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    comparable = defaultdict(list)
    for row in rows:
        if row.get("status") != STATUS_SUCCESS:
            continue
        if row.get("benchmark") == "api_baseline":
            continue
        if not any(row.get(metric) is not None for metric in METRIC_FIELDS):
            continue
        cfg = dict(row.get("config") or {})
        for volatile in ("gpus", "config_id", "tensor_split", "port"):
            cfg.pop(volatile, None)
        key = (
            row.get("benchmark"), row.get("engine"), row.get("architecture"), row.get("model"),
            row.get("prompt_tokens"), row.get("generation_tokens"), row.get("concurrency"),
            json.dumps(cfg, sort_keys=True, default=str), row.get("provenance_model_sha"),
        )
        comparable[key].append(row)
    for group in comparable.values():
        counts = {r.get("gpu_count") for r in group}
        if len(counts) < 2:
            continue
        for r in sorted(group, key=lambda x: (x.get("gpu_count") or 0, x.get("config_id") or "")):
            s = dict(r)
            s["scaling_group"] = f"{r.get('benchmark')}:{r.get('engine')}:{r.get('prompt_tokens')}:{r.get('generation_tokens')}:{r.get('concurrency')}"
            out.append(s)
    return out


def aggregate_results(results_dir: str | Path, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Load ``results_dir/raw/*.json`` and write aggregate JSON/CSV outputs.

    Returns the in-memory summary dictionary written to ``summary.json``.
    """
    results_dir = Path(results_dir)
    raw_dir = results_dir / "raw"
    out_dir = Path(out_dir) if out_dir else results_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_results = load_results(raw_dir)
    grouped: dict[tuple[Any, ...], list[BenchmarkResult]] = defaultdict(list)
    for result in raw_results:
        grouped[_key(result)].append(result)

    rows = [_flatten_group(group) for group in grouped.values()]
    rows.sort(key=lambda r: (r.get("benchmark") or "", r.get("engine") or "", r.get("config_id") or "", r.get("prompt_tokens") or -1, r.get("generation_tokens") or -1, r.get("concurrency") or -1))

    status_rows = []
    for r in raw_results:
        if r.status != STATUS_SUCCESS:
            status_rows.append({
                "benchmark": r.benchmark,
                "engine": r.engine,
                "config_id": r.config_id,
                "architecture": r.architecture,
                "gpus": r.gpus,
                "gpu_count": len(r.gpus or []),
                "model": r.model,
                "status": r.status,
                "reason": r.reason,
                "prompt_tokens": r.prompt_tokens,
                "generation_tokens": r.generation_tokens,
                "concurrency": r.concurrency,
                "sample_count": 1,
                "latest_run_id": r.run_id,
                "latest_timestamp": r.timestamp,
                "run_ids": [r.run_id],
                "provenance_model_sha": _model_sha(r),
                "log_files": r.log_files,
                "workload": r.workload,
                "extra": r.extra,
            })

    summary = {
        "schema_version": 1,
        "raw_count": len(raw_results),
        "group_count": len(rows),
        "rows": rows,
        "status": status_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    for bench in BENCHMARK_CSVS:
        _write_csv(out_dir / f"{bench}.csv", [r for r in rows if r.get("benchmark") == bench])
    _write_csv(out_dir / "native.csv", [r for r in rows if r.get("benchmark") in {"native_prefill", "native_decode"}])
    _write_csv(out_dir / "scaling.csv", _scaling_rows(rows), fields=CSV_FIELDS + ["scaling_group"])
    _write_csv(out_dir / "status.csv", status_rows)
    return summary


# Alias used by CLI-style callers.
def main(results_dir: str | Path = "results", out_dir: str | Path | None = None) -> dict[str, Any]:
    return aggregate_results(results_dir, out_dir)
