from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any

from src.engines.base import EngineConfig
from src.results import BenchmarkResult, STATUS_FAILED, STATUS_SKIPPED, STATUS_SUCCESS
from src.benchmarks import effective_request_ctx, load_error_summary, measure_with_telemetry

try:
    from src.metrics.latency import summarize
except Exception:  # pragma: no cover
    def summarize(values):
        vals = list(values)
        return {"mean": sum(vals) / len(vals) if vals else None, "p50": None, "p95": None, "p99": None, "n": len(vals)}


@dataclass(frozen=True)
class WorkloadClass:
    name: str
    prompt_tokens: int
    decode_tokens: int
    weight: float = 1.0

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens) + int(self.decode_tokens)


def _classes_from_config(app_cfg: Any, quick: bool = False) -> list[WorkloadClass]:
    raw = getattr(getattr(app_cfg, "bench", app_cfg), "mixed_workload_classes", {}) or {}
    weights = (((getattr(app_cfg, "raw", {}) or {}).get("bench", {}) or {}).get("mixed_workload_weights", {}) or {})
    defaults = {"small": 50.0, "medium": 30.0, "large": 15.0, "very_large": 5.0}
    out = []
    for name, spec in raw.items():
        if quick and name != "small":
            continue
        out.append(WorkloadClass(name, int(spec["prompt_tokens"]), int(spec["decode_tokens"]), float(weights.get(name, defaults.get(name, 1.0)))))
    if not out:
        out = [WorkloadClass("small", 2048, 256, 1.0), WorkloadClass("medium", 8192, 512, 1.0)]
    return out


def plan_mixed_levels(ctx_budget_tokens: int, classes: list[WorkloadClass] | list[dict[str, Any]], levels: list[int], *, kv_unified: bool = False) -> list[dict[str, Any]]:
    """Plan feasible mixed-workload classes by concurrency level.

    Without unified KV, ctx_budget_tokens is a per-slot request budget. With
    unified KV, it is a total budget: the largest class must fit and the
    weighted concurrent footprint must fit.
    """
    normalized: list[WorkloadClass] = []
    for item in classes:
        if isinstance(item, WorkloadClass):
            normalized.append(item)
        else:
            normalized.append(WorkloadClass(str(item.get("name")), int(item["prompt_tokens"]), int(item["decode_tokens"]), float(item.get("weight", 1.0))))
    plans = []
    total_weight = sum(max(0.0, c.weight) for c in normalized) or float(len(normalized) or 1)
    mean_tokens = sum(c.total_tokens * max(0.0, c.weight) for c in normalized) / total_weight
    for level in levels:
        if kv_unified:
            feasible = [c for c in normalized if c.total_tokens <= int(ctx_budget_tokens)]
            expected = int(level) * mean_tokens
            if expected > int(ctx_budget_tokens):
                feasible = []
            reason = None if feasible else f"expected concurrent tokens {expected:.0f} or largest class exceeds unified ctx_budget_tokens={ctx_budget_tokens} at concurrency={level}"
        else:
            feasible = [c for c in normalized if c.total_tokens <= int(ctx_budget_tokens)]
            reason = None if feasible else f"no classes fit per-slot ctx_budget_tokens={ctx_budget_tokens} at concurrency={level}"
        dropped = [c for c in normalized if c not in feasible]
        plans.append({
            "level": int(level),
            "status": STATUS_SUCCESS if feasible else STATUS_SKIPPED,
            "classes": [c.__dict__ for c in feasible],
            "dropped_classes": [c.__dict__ for c in dropped],
            "reason": reason,
            "expected_concurrent_tokens": expected if kv_unified else None,
        })
    return plans


def _make_prompt(tokens: int, seed: int, cls: str, base_url: str | list[str] | None = None) -> str:
    """Unique prompt with exactly `tokens` tokens, calibrated with the server tokenizer when available."""
    from src.benchmarks.prompts import build_prompt
    url = base_url[0] if isinstance(base_url, list) else base_url
    text, _actual = build_prompt(url, int(tokens), seed=int(seed), prefix=f"[{cls} request {seed}] ")
    return text


def _result(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, benchmark: str, status: str = STATUS_SUCCESS, reason: str | None = None) -> BenchmarkResult:
    return BenchmarkResult(
        benchmark=benchmark,
        engine=engine_cfg.engine,
        model=getattr(ctx, "model_name", getattr(getattr(app_cfg, "model", None), "name", "unknown")),
        gpus=list(engine_cfg.gpus),
        config_id=engine_cfg.config_id,
        config=engine_cfg.to_dict(),
        status=status,
        reason=reason,
        provenance=getattr(ctx, "provenance", {}),
    )


async def _run_requests(base_url: str | list[str], specs: list[dict[str, Any]], concurrency: int, timeout: float = 3600.0) -> dict[str, Any]:
    if isinstance(base_url, list):
        urls = [u for u in base_url if u]
        if not urls:
            raise ValueError("at least one base_url is required")
        # Total in-flight requests across replicas must equal `concurrency`, so use at most that many replicas.
        urls = urls[: max(1, min(len(urls), int(concurrency)))]
        parts: list[list[dict[str, Any]]] = [[] for _ in urls]
        for i, spec in enumerate(specs):
            parts[i % len(urls)].append(spec)
        sub_concs = [concurrency // len(urls) + (1 if i < concurrency % len(urls) else 0) for i in range(len(urls))]
        loads = await asyncio.gather(*(_run_requests(url, part, c, timeout=timeout) for url, part, c in zip(urls, parts, sub_concs) if part))
        requests = [r for load in loads for r in _requests_from_load(load)]
        wall = max((float(load.get("wall_time_s", load.get("wall_s", 0.0)) or 0.0) for load in loads), default=0.0)
        in_tok = sum((_metric(r, "prompt_tokens") or 0) for r in requests)
        out_tok = sum((_metric(r, "completion_tokens") or 0) for r in requests)
        ok = [r for r in requests if not _metric(r, "error")]
        return {
            "requests": requests,
            "wall_time_s": wall,
            "aggregate_output_tokens_per_second": out_tok / max(wall, 1e-9),
            "aggregate_input_tokens_per_second": in_tok / max(wall, 1e-9),
            "requests_per_second": len(ok) / max(wall, 1e-9),
        }
    try:
        from src.metrics.throughput import RequestSpec, run_load  # type: ignore
        reqs = [
            RequestSpec(
                prompt=s["prompt"],
                max_tokens=s["max_tokens"],
                tag=str(s.get("class", "")),
                cache_prompt=s.get("cache_prompt"),
                extra={k: v for k, v in s.items() if k not in {"prompt", "max_tokens", "prompt_tokens", "class", "cache_prompt"}},
            )
            for s in specs
        ]
        return (await run_load(base_url, reqs, concurrency, timeout=timeout)).__dict__
    except Exception:
        import httpx
        sem = asyncio.Semaphore(concurrency)
        rows = []
        async with httpx.AsyncClient(timeout=timeout) as client:
            async def one(spec: dict[str, Any]) -> None:
                async with sem:
                    start = time.perf_counter()
                    r = await client.post(f"{base_url.rstrip('/')}/v1/completions", json={
                        "model": "default", "prompt": spec["prompt"], "max_tokens": spec["max_tokens"], "temperature": 0, "stream": False,
                    })
                    elapsed = (time.perf_counter() - start) * 1000
                    r.raise_for_status()
                    data = r.json()
                    usage = data.get("usage", {})
                    rows.append({"e2e_ms": elapsed, "ttft_ms": elapsed, "itl_ms": [], "prompt_tokens": usage.get("prompt_tokens", spec["prompt_tokens"]), "completion_tokens": usage.get("completion_tokens", spec["max_tokens"]), "metadata": spec, "server_timings": data.get("timings", {})})
            await asyncio.gather(*(one(s) for s in specs))
        wall = sum(r["e2e_ms"] for r in rows) / max(1, concurrency) / 1000.0
        return {"requests": rows, "wall_s": wall, "aggregate_output_tokens_per_second": sum(r["completion_tokens"] for r in rows) / max(wall, 1e-9), "aggregate_input_tokens_per_second": sum(r["prompt_tokens"] for r in rows) / max(wall, 1e-9), "requests_per_second": len(rows) / max(wall, 1e-9)}


def _requests_from_load(load: dict[str, Any]) -> list[dict[str, Any]]:
    return list(load.get("requests") or load.get("request_metrics") or [])


def _metric(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _populate_from_load(res: BenchmarkResult, load: dict[str, Any], telemetry: Any = None) -> BenchmarkResult:
    rows = _requests_from_load(load)
    n_errors, first_error = load_error_summary(rows)
    ttft = [_metric(r, "ttft_ms") for r in rows if _metric(r, "ttft_ms") is not None]
    e2e = [_metric(r, "e2e_ms") for r in rows if _metric(r, "e2e_ms") is not None]
    itl = []
    for r in rows:
        itl.extend(_metric(r, "itl_ms", []) or [])
    res.stats = {"ttft_ms": summarize(ttft), "e2e_ms": summarize(e2e), "itl_ms": summarize(itl)}
    res.ttft_p50_ms = res.stats["ttft_ms"].get("p50")
    res.ttft_p95_ms = res.stats["ttft_ms"].get("p95")
    res.ttft_p99_ms = res.stats["ttft_ms"].get("p99")
    res.itl_p50_ms = res.stats["itl_ms"].get("p50")
    res.itl_p95_ms = res.stats["itl_ms"].get("p95")
    res.itl_p99_ms = res.stats["itl_ms"].get("p99")
    res.e2e_latency_p50_ms = res.stats["e2e_ms"].get("p50")
    res.e2e_latency_p95_ms = res.stats["e2e_ms"].get("p95")
    res.e2e_latency_p99_ms = res.stats["e2e_ms"].get("p99")
    res.aggregate_output_tokens_per_second = load.get("aggregate_output_tokens_per_second")
    res.aggregate_input_tokens_per_second = load.get("aggregate_input_tokens_per_second")
    res.requests_per_second = load.get("requests_per_second")
    total = len(rows)
    error_rate = (n_errors / total) if total else 1.0
    res.extra["n_errors"] = n_errors
    res.extra["error_rate"] = error_rate
    res.extra["error_samples"] = [(_metric(r, "error")) for r in rows if _metric(r, "error")][:5]
    if error_rate > 0.05 or (total and n_errors == total):
        res.status = STATUS_FAILED
        res.reason = first_error or f"error rate {error_rate:.1%} exceeded 5%"
        res.aggregate_output_tokens_per_second = None
        res.aggregate_input_tokens_per_second = None
        res.requests_per_second = None
    if telemetry is not None and hasattr(telemetry, "summary"):
        summary = telemetry.summary()
        res.gpu_utilization = summary.get("gpu_utilization")
        res.vram_gb = summary.get("vram_gb")
        res.power_w = summary.get("power_w")
        res.extra["gpu_telemetry"] = summary
    return res


def run(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, base_url: str) -> list[BenchmarkResult]:
    levels = list(getattr(app_cfg.bench, "concurrency_levels", []) or [1, 2, 4, 8, 16, 32])
    if getattr(ctx, "quick", False):
        levels = [x for x in levels if x <= 2] or [1]
    out: list[BenchmarkResult] = []
    prompt_tokens = int((getattr(app_cfg.bench, "quick", {}) or {}).get("prompt_tokens", 2048) if getattr(ctx, "quick", False) else 2048)
    output_tokens = int((getattr(app_cfg.bench, "quick", {}) or {}).get("output_tokens", 128) if getattr(ctx, "quick", False) else 256)
    for level in levels:
        res = _result(app_cfg, engine_cfg, ctx, "concurrency")
        res.prompt_tokens = prompt_tokens; res.generation_tokens = output_tokens; res.concurrency = level
        res.workload = {"kind": "uniform", "prompt_tokens": prompt_tokens, "generation_tokens": output_tokens, "concurrency": level, "ctx_budget_tokens": effective_request_ctx(engine_cfg), "kv_unified": bool(getattr(engine_cfg, "kv_unified", False))}
        if prompt_tokens + output_tokens > effective_request_ctx(engine_cfg):
            res.status = STATUS_SKIPPED; res.reason = f"request footprint {prompt_tokens + output_tokens} exceeds context budget {effective_request_ctx(engine_cfg)}"; out.append(res); continue
        if int(engine_cfg.parallel) < int(level):
            res.status = STATUS_SKIPPED; res.reason = f"engine parallel slots {engine_cfg.parallel} < concurrency {level}"; out.append(res); continue
        if getattr(engine_cfg, "kv_unified", False) and level * (prompt_tokens + output_tokens) > effective_request_ctx(engine_cfg):
            res.status = STATUS_SKIPPED; res.reason = f"concurrent footprint {level * (prompt_tokens + output_tokens)} exceeds unified KV budget {effective_request_ctx(engine_cfg)}"; out.append(res); continue
        specs = [{"prompt": _make_prompt(prompt_tokens, 1000 + i, "uniform", base_url), "max_tokens": output_tokens, "prompt_tokens": prompt_tokens, "class": "uniform"} for i in range(max(level, 2 * level))]
        telemetry_path = getattr(ctx, "telemetry_dir", getattr(ctx, "log_dir", None))
        tel_path = telemetry_path / f"concurrency_{level}.jsonl" if telemetry_path else None
        try:
            with measure_with_telemetry(engine_cfg.gpus, tel_path) as tel:
                load = asyncio.run(_run_requests(base_url, specs, level, timeout=float((getattr(app_cfg.bench, "timeouts", {}) or {}).get("mixed_s", 3600))))
            _populate_from_load(res, load, tel)
        except Exception as exc:  # noqa: BLE001
            res.status = STATUS_FAILED; res.reason = str(exc)
        out.append(res)
    return out


def mixed_request_specs(app_cfg: Any, level: int, feasible: list[WorkloadClass], base_url: str | list[str] | None) -> list[dict[str, Any]]:
    """Deterministic mixed request list for one concurrency level.

    Seeded per level so every architecture (monolithic, replicas, PD) receives the
    identical request sequence for the same level and feasible class set.
    """
    rng = random.Random(1337 + int(level))
    weights = [c.weight for c in feasible]
    n_requests = max(level * int(getattr(app_cfg.bench, "mixed_requests_per_slot", 2) or 2), int(getattr(app_cfg.bench, "mixed_min_requests", 6) or 6))
    specs = []
    for i in range(n_requests):
        cls = rng.choices(feasible, weights=weights, k=1)[0]
        seed = 900000 + level * 10000 + i
        specs.append({"prompt": _make_prompt(cls.prompt_tokens, seed, cls.name, base_url), "max_tokens": cls.decode_tokens, "prompt_tokens": cls.prompt_tokens, "class": cls.name})
    return specs


def run_mixed(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, base_url: str, *, request_rate: float | None = None) -> list[BenchmarkResult]:
    levels = list(getattr(app_cfg.bench, "concurrency_levels", []) or [1, 2, 4, 8, 16, 32])
    classes = _classes_from_config(app_cfg, quick=getattr(ctx, "quick", False))
    plans = plan_mixed_levels(effective_request_ctx(engine_cfg), classes, levels, kv_unified=bool(getattr(engine_cfg, "kv_unified", False)))
    out: list[BenchmarkResult] = []
    for plan in plans:
        level = int(plan["level"])
        res = _result(app_cfg, engine_cfg, ctx, "mixed", status=plan["status"], reason=plan["reason"])
        res.concurrency = level
        res.workload = {"kind": "mixed", "concurrency": level, "classes": plan["classes"], "dropped_classes": plan["dropped_classes"], "request_rate": request_rate, "ctx_budget_tokens": effective_request_ctx(engine_cfg), "kv_unified": bool(getattr(engine_cfg, "kv_unified", False)), "expected_concurrent_tokens": plan.get("expected_concurrent_tokens")}
        if res.status == STATUS_SKIPPED:
            out.append(res); continue
        if int(engine_cfg.parallel) < level:
            res.status = STATUS_SKIPPED; res.reason = f"engine parallel slots {engine_cfg.parallel} < concurrency {level}"; out.append(res); continue
        feasible = [WorkloadClass(**c) for c in plan["classes"]]
        specs = mixed_request_specs(app_cfg, level, feasible, base_url)
        res.workload["request_classes"] = [sp["class"] for sp in specs]
        try:
            with measure_with_telemetry(engine_cfg.gpus, getattr(ctx, "telemetry_dir", ctx.log_dir) / f"mixed_{level}.jsonl") as tel:
                load = asyncio.run(_run_requests(base_url, specs, level, timeout=float((getattr(app_cfg.bench, "timeouts", {}) or {}).get("mixed_s", 3600))))
            _populate_from_load(res, load, tel)
            per_class: dict[str, dict[str, Any]] = {}
            for cls in feasible:
                rows = [r for r in _requests_from_load(load) if _metric(r, "tag") == cls.name or ((_metric(r, "metadata", {}) or {}).get("class") == cls.name)]
                per_class[cls.name] = {"requests": len(rows), "ttft_ms": summarize([_metric(r, "ttft_ms") for r in rows if _metric(r, "ttft_ms") is not None]), "e2e_ms": summarize([_metric(r, "e2e_ms") for r in rows if _metric(r, "e2e_ms") is not None])}
            res.extra["per_class"] = per_class
        except Exception as exc:  # noqa: BLE001
            res.status = STATUS_FAILED; res.reason = str(exc)
        out.append(res)
    return out
