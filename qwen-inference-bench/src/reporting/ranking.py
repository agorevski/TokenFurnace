"""Rank measured benchmark configurations by category without a combined score."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from src.results import STATUS_SUCCESS

DEFAULT_TTFT_SLO_MS = 10_000.0
DEFAULT_ITL_SLO_MS = 100.0


def _load_summary(data_or_dir: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(data_or_dir, dict):
        return data_or_dir
    p = Path(data_or_dir)
    if p.is_dir():
        p = p / "aggregated" / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _metric(row: dict[str, Any], name: str) -> float | None:
    val = row.get(name)
    if val is None:
        val = ((row.get("metrics") or {}).get(name) or {}).get("mean")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _stdev(row: dict[str, Any], name: str) -> float:
    val = row.get(f"{name}_stdev")
    if val is None:
        val = ((row.get("metrics") or {}).get(name) or {}).get("stdev")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


def _has_any_metric(row: dict[str, Any]) -> bool:
    metrics = row.get("metrics") or {}
    for key, val in row.items():
        if key.endswith(("_stdev", "_n")):
            continue
        if _metric(row, key) is not None and (key in metrics or key.endswith("_ms") or key.endswith("_second")):
            return True
    return any(isinstance(v, dict) and _metric({"metrics": {k: v}}, k) is not None for k, v in metrics.items())


def _eligible(rows: list[dict[str, Any]], benchmark: str | None = None) -> list[dict[str, Any]]:
    out = [
        r for r in rows
        if r.get("status") == STATUS_SUCCESS
        and r.get("benchmark") != "api_baseline"
        and not r.get("model_artifact_conflict")
        and _has_any_metric(r)
    ]
    if benchmark:
        out = [r for r in out if r.get("benchmark") == benchmark]
    return out


def _model_key(row: dict[str, Any]) -> str:
    return str(row.get("provenance_model_sha") or row.get("model") or "unknown-model")


def _row_ref(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "config_id": row.get("config_id"),
        "engine": row.get("engine"),
        "architecture": row.get("architecture"),
        "gpus": row.get("gpus"),
        "gpu_count": row.get("gpu_count"),
        "prompt_tokens": row.get("prompt_tokens"),
        "generation_tokens": row.get("generation_tokens"),
        "concurrency": row.get("concurrency"),
        "run_ids": row.get("run_ids") or [],
        "latest_run_id": row.get("latest_run_id"),
        "sample_count": row.get("sample_count", 0),
        "model": row.get("model"),
        "provenance_model_sha": row.get("provenance_model_sha"),
    }


def _winner(name: str, candidates: list[dict[str, Any]], metric: str, higher_is_better: bool = True) -> dict[str, Any] | None:
    vals = [(r, _metric(r, metric)) for r in candidates]
    vals = [(r, v) for r, v in vals if v is not None]
    if not vals:
        return None
    vals.sort(key=lambda rv: rv[1], reverse=higher_is_better)
    best, best_v = vals[0]
    runners = []
    for r, v in vals[1:4]:
        if best_v == 0:
            margin = None
        elif higher_is_better:
            margin = (best_v - v) / abs(v) * 100.0 if v else None
        else:
            margin = (v - best_v) / abs(v) * 100.0 if v else None
        runners.append({**_row_ref(r), "value": v, "margin_percent": margin})
    runner_v = vals[1][1] if len(vals) > 1 else None
    combined = math.sqrt(_stdev(best, metric) ** 2 + (_stdev(vals[1][0], metric) ** 2 if len(vals) > 1 else 0.0))
    diff = abs(best_v - runner_v) if runner_v is not None else None
    return {
        "name": name,
        "metric": metric,
        "higher_is_better": higher_is_better,
        **_row_ref(best),
        "value": best_v,
        "stdev": _stdev(best, metric),
        "runner_ups": runners,
        "margin_percent": runners[0]["margin_percent"] if runners else None,
        "sample_count": best.get("sample_count", 0),
        "statistically_distinguishable": bool(diff is not None and diff > combined),
    }


def _largest_common_prompt(rows: list[dict[str, Any]]) -> int | None:
    by_cfg: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        if r.get("prompt_tokens") is not None:
            by_cfg[str(r.get("config_id"))].add(int(r["prompt_tokens"]))
    if not by_cfg:
        return None
    common = set.intersection(*by_cfg.values()) if len(by_cfg) > 1 else next(iter(by_cfg.values()))
    return max(common) if common else None


def _best_concurrency(rows: list[dict[str, Any]], ttft_slo_ms: float, itl_slo_ms: float) -> dict[str, Any] | None:
    candidates = [r for r in rows if _metric(r, "ttft_p95_ms") is not None and _metric(r, "itl_p95_ms") is not None and (r.get("concurrency") is not None)]
    candidates = [r for r in candidates if _metric(r, "ttft_p95_ms") <= ttft_slo_ms and _metric(r, "itl_p95_ms") <= itl_slo_ms]
    return _winner("best_concurrency_slo", candidates, "concurrency", True)


def _memory_efficiency(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched = []
    for r in rows:
        base = _metric(r, "decode_tokens_per_second") or _metric(r, "aggregate_output_tokens_per_second")
        if base is None:
            continue
        total_vram = r.get("vram_gb_peak_total")
        try:
            total_vram_f = float(total_vram) if total_vram is not None else None
        except (TypeError, ValueError):
            total_vram_f = None
        clone = dict(r)
        if total_vram_f and total_vram_f > 0:
            clone["decode_tokens_per_second_per_gb_vram"] = base / total_vram_f
        gpu_count = r.get("gpu_count") or len(r.get("gpus") or [])
        if gpu_count:
            clone["tokens_per_second_per_gpu"] = base / float(gpu_count)
        enriched.append(clone)
    out = []
    for metric in ("decode_tokens_per_second_per_gb_vram", "tokens_per_second_per_gpu"):
        win = _winner(f"best_{metric}", enriched, metric, True)
        if win:
            out.append(win)
    return out


def _profiles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    profiles: dict[str, Any] = {}
    interactive = [r for r in rows if r.get("benchmark") in {"decode", "concurrency", "mixed"}]
    wins = []
    for name, metric, high in (("interactive_ttft", "ttft_p95_ms", False), ("interactive_itl_p50", "itl_p50_ms", False), ("interactive_itl_p95", "itl_p95_ms", False), ("interactive_itl_p99", "itl_p99_ms", False)):
        w = _winner(name, interactive, metric, high)
        if w:
            wins.append(w)
    profiles["interactive"] = wins
    batch = [r for r in rows if r.get("benchmark") in {"concurrency", "mixed"}]
    profiles["batch_throughput"] = [w for w in (
        _winner("batch_aggregate_output_tokens_per_second", batch, "aggregate_output_tokens_per_second", True),
        _winner("batch_requests_per_second", batch, "requests_per_second", True),
        _winner("batch_gpu_utilization", batch, "gpu_utilization_mean", True),
    ) if w]
    long_rows = [r for r in rows if (r.get("prompt_tokens") or 0) >= 32768]
    profiles["long_context"] = [w for w in (
        _winner("long_context_ttft", long_rows, "ttft_p95_ms", False),
        _winner("long_context_prefill", long_rows, "prompt_tokens_per_second", True),
        _winner("long_context_kv_efficiency", long_rows, "decode_tokens_per_second_per_gb_vram", True),
    ) if w]
    mixed = [r for r in rows if r.get("benchmark") == "mixed"]
    profiles["mixed_production"] = [w for w in (
        _winner("mixed_p95_latency", mixed, "e2e_latency_p95_ms", False),
        _winner("mixed_p99_latency", mixed, "e2e_latency_p99_ms", False),
        _winner("mixed_aggregate_throughput", mixed, "aggregate_output_tokens_per_second", True),
    ) if w]
    return profiles


def _pareto_tradeoff(rows: list[dict[str, Any]], profiles: dict[str, Any]) -> dict[str, Any] | None:
    candidates = []
    for r in rows:
        i = _metric(r, "itl_p95_ms") or _metric(r, "ttft_p95_ms")
        t = _metric(r, "aggregate_output_tokens_per_second") or _metric(r, "decode_tokens_per_second") or _metric(r, "prompt_tokens_per_second")
        if i is not None and t is not None:
            candidates.append((r, i, t))
    if not candidates:
        return None
    front = []
    for r, i, t in candidates:
        dominated = False
        for _, oi, ot in candidates:
            if oi <= i and ot >= t and (oi < i or ot > t):
                dominated = True
                break
        if not dominated:
            front.append((r, i, t))
    profile_wins: dict[str, int] = defaultdict(int)
    for winners in profiles.values():
        for w in winners:
            if w.get("config_id"):
                profile_wins[w["config_id"]] += 1
    front.sort(key=lambda x: (-profile_wins.get(x[0].get("config_id"), 0), x[1], -x[2], x[0].get("config_id") or ""))
    chosen, latency, throughput = front[0]
    return {
        **_row_ref(chosen),
        "pareto_front": [_row_ref(r) | {"interactive_latency_ms": i, "throughput_tokens_per_second": t, "profile_wins": profile_wins.get(r.get("config_id"), 0)} for r, i, t in front],
        "profile_wins": profile_wins.get(chosen.get("config_id"), 0),
        "explanation": f"Selected {chosen.get('config_id')} from the Pareto front: p95 interactive latency {latency:.3f} ms and throughput {throughput:.3f} tok/s; it won {profile_wins.get(chosen.get('config_id'), 0)} workload profile categories.",
    }


def rank_results(aggregated: dict[str, Any] | str | Path, *, ttft_slo_ms: float = DEFAULT_TTFT_SLO_MS, itl_slo_ms: float = DEFAULT_ITL_SLO_MS, out_path: str | Path | None = None) -> dict[str, Any]:
    """Compute per-category winners from aggregate summary data."""
    summary = _load_summary(aggregated)
    rows = _eligible(list(summary.get("rows") or []))
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_model[_model_key(row)].append(row)
    result: dict[str, Any] = {"schema_version": 1, "slo": {"ttft_ms": ttft_slo_ms, "itl_ms": itl_slo_ms}, "model_groups": {}}
    for model_key, model_rows in by_model.items():
        # Add synthetic efficiency metrics before profile/ranking calculations.
        eff_rows = []
        for r in model_rows:
            c = dict(r)
            base = _metric(c, "decode_tokens_per_second") or _metric(c, "aggregate_output_tokens_per_second")
            total_vram = c.get("vram_gb_peak_total")
            try:
                total_vram = float(total_vram) if total_vram is not None else None
            except (TypeError, ValueError):
                total_vram = None
            if base is not None and total_vram and total_vram > 0:
                c["decode_tokens_per_second_per_gb_vram"] = base / total_vram
            gpu_count = c.get("gpu_count") or len(c.get("gpus") or [])
            if base is not None and gpu_count:
                c["tokens_per_second_per_gpu"] = base / float(gpu_count)
            eff_rows.append(c)
        categories: dict[str, Any] = {}
        categories["fastest_ttft"] = _winner("fastest_ttft", model_rows, "ttft_ms", False) or _winner("fastest_ttft", model_rows, "ttft_p95_ms", False)
        ttft_by_prompt = {}
        for length in sorted({r.get("prompt_tokens") for r in model_rows if r.get("prompt_tokens") is not None}):
            ttft_by_prompt[str(length)] = _winner(f"fastest_ttft_{length}", [r for r in model_rows if r.get("prompt_tokens") == length], "ttft_ms", False) or _winner(f"fastest_ttft_{length}", [r for r in model_rows if r.get("prompt_tokens") == length], "ttft_p95_ms", False)
        categories["fastest_ttft_by_prompt"] = ttft_by_prompt
        prefill_by_len = {}
        for length in sorted({r.get("prompt_tokens") for r in model_rows if r.get("benchmark") == "prefill" and r.get("prompt_tokens") is not None}):
            prefill_by_len[str(length)] = _winner(f"fastest_prefill_{length}", [r for r in model_rows if r.get("benchmark") == "prefill" and r.get("prompt_tokens") == length], "prompt_tokens_per_second", True)
        common = _largest_common_prompt([r for r in model_rows if r.get("benchmark") == "prefill"])
        categories["fastest_prefill_by_length"] = prefill_by_len
        categories["long_context_common_prefill"] = _winner("long_context_common_prefill", [r for r in model_rows if r.get("benchmark") == "prefill" and r.get("prompt_tokens") == common], "prompt_tokens_per_second", True) if common is not None else None
        categories["fastest_decode_single_stream"] = _winner("fastest_decode_single_stream", [r for r in model_rows if r.get("benchmark") == "decode" and (r.get("concurrency") in (None, 1))], "decode_tokens_per_second", True)
        categories["best_p95_itl"] = _winner("best_p95_itl", model_rows, "itl_p95_ms", False)
        categories["best_p99_itl"] = _winner("best_p99_itl", model_rows, "itl_p99_ms", False)
        categories["best_aggregate_throughput"] = _winner("best_aggregate_throughput", model_rows, "aggregate_output_tokens_per_second", True)
        categories["best_concurrency"] = _best_concurrency(model_rows, ttft_slo_ms, itl_slo_ms)
        categories["memory_efficiency"] = _memory_efficiency(eff_rows)
        profiles = _profiles(eff_rows)
        tradeoff = _pareto_tradeoff(eff_rows, profiles)
        result["model_groups"][model_key] = {"categories": categories, "workload_profiles": profiles, "best_overall_engineering_tradeoff": tradeoff}
    if len(result["model_groups"]) == 1:
        only = next(iter(result["model_groups"].values()))
        result.update(only)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main(results_dir: str | Path = "results") -> dict[str, Any]:
    results_dir = Path(results_dir)
    return rank_results(results_dir, out_path=results_dir / "aggregated" / "ranking.json")
