"""Cold prefill benchmark. Caller must pass an already-running server base_url."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import psutil

from src.benchmarks import RunContext, effective_request_ctx, load_error_summary, measure_with_telemetry
from src.benchmarks.prompts import build_prompt
from src.engines.llama_cpp import LlamaCppEngine, run_llama_bench
from src.metrics.throughput import RequestSpec, run_load
from src.results import BenchmarkResult, STATUS_FAILED, STATUS_SKIPPED

try:
    from src.metrics.latency import summarize
except Exception:
    from src.metrics.throughput import summarize


def _get(obj: Any, name: str, default: Any) -> Any:
    return getattr(obj, name, default) if obj is not None else default


def _bench_cfg(app_cfg: Any) -> Any:
    return getattr(app_cfg, "bench", app_cfg)


def _timeout(bench: Any, name: str, default: int) -> int:
    timeouts = getattr(bench, "timeouts", {}) or {}
    return int(timeouts.get(name, timeouts.get("api", default)))


async def run(app_cfg: Any, engine_cfg: Any, ctx: RunContext, base_url: str, *, lengths: list[int] | None = None, reps: int | None = None) -> list[BenchmarkResult]:
    bench = _bench_cfg(app_cfg)
    explicit_lengths = lengths is not None
    lengths = list(lengths if explicit_lengths else (_get(bench, "prefill_lengths", None) or _get(bench, "prompt_lengths", None) or [512, 2048, 4096]))
    if ctx.quick and not explicit_lengths:
        quick_prompt = int((_get(bench, "quick", {}) or {}).get("prompt_tokens", 8192))
        lengths = sorted({512, quick_prompt})
    reps = int(reps if reps is not None else _get(bench, "repetitions", 3 if not ctx.quick else 2))
    warmup = int(_get(bench, "warmup", 1))
    out: list[BenchmarkResult] = []
    engine = getattr(engine_cfg, "engine", "llama.cpp")
    gpus = list(getattr(engine_cfg, "gpus", []))
    ctx_size = effective_request_ctx(engine_cfg)
    for n in lengths:
        long_warmup = n >= 32768
        common = dict(benchmark="prefill", engine=engine, model=ctx.model_name, gpus=gpus, config_id=getattr(engine_cfg, "config_id", ""), config=getattr(engine_cfg, "to_dict", lambda: {})(), provenance=ctx.provenance, prompt_tokens=n, generation_tokens=1, repetitions=reps, workload={"prompt_tokens": n, "max_tokens": 1, "cache_prompt": False, "warmup_prompt_tokens": 512 if long_warmup else n, "warmup_note": "long prompt runs use a short warmup to avoid timing an extra 32K+ prefill" if long_warmup else None})
        if n + 1 > ctx_size:
            out.append(BenchmarkResult(**common, status=STATUS_SKIPPED, reason=f"prompt {n} exceeds ctx_size {ctx_size}"))
            continue
        try:
            for i in range(warmup):
                warm_n = 512 if long_warmup else n
                prompt, _ = build_prompt(base_url, warm_n, seed=10_000 + n + i)
                await run_load(base_url, [RequestSpec(prompt, 1, cache_prompt=False, tag="warmup")], 1, timeout=float(_timeout(bench, "prefill", 300)))
            specs = []
            for r in range(reps):
                prompt, actual = build_prompt(base_url, n, seed=20_000 + n * 31 + r)
                specs.append(RequestSpec(prompt, 1, cache_prompt=False, tag=f"rep{r}", extra={"__actual_prompt_tokens": actual}))
            tel_path = ctx.telemetry_dir / f"prefill-{n}-{int(time.time())}.jsonl"
            psutil.cpu_percent(interval=None)
            with measure_with_telemetry(gpus, tel_path) as tel:
                load = await run_load(base_url, specs, 1, timeout=float(_timeout(bench, "prefill", 300)))
            cpu_percent = psutil.cpu_percent(interval=None)
            ok = [r for r in load.requests if r.error is None]
            n_errors, first_error = load_error_summary(load.requests)
            ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
            e2e = [r.e2e_ms for r in ok]
            prompt_rates = [(r.prompt_tokens or n) / (r.ttft_ms / 1000) for r in ok if r.ttft_ms]
            server_rates = [r.server_timings.get("prompt_per_second") for r in ok if r.server_timings.get("prompt_per_second")]
            telem = tel.summary() if tel and hasattr(tel, "summary") else {}
            status = STATUS_FAILED if n_errors or not prompt_rates else "success"
            reason = first_error if n_errors else ("no successful prompt throughput measurements" if not prompt_rates else None)
            out.append(BenchmarkResult(**common, status=status, reason=reason, ttft_ms=(sum(ttft) / len(ttft) if ttft else None), ttft_p50_ms=summarize(ttft).get("p50"), ttft_p95_ms=summarize(ttft).get("p95"), ttft_p99_ms=summarize(ttft).get("p99"), e2e_latency_p50_ms=summarize(e2e).get("p50"), e2e_latency_p95_ms=summarize(e2e).get("p95"), e2e_latency_p99_ms=summarize(e2e).get("p99"), prompt_tokens_per_second=(sum(prompt_rates) / len(prompt_rates) if prompt_rates else None), stats={"ttft_ms": summarize(ttft), "e2e_ms": summarize(e2e), "prompt_tokens_per_second": summarize(prompt_rates), "server_prompt_per_second": summarize(server_rates)}, samples={"requests": [r.__dict__ for r in load.requests]}, aggregate_input_tokens_per_second=load.aggregate_input_tokens_per_second if prompt_rates else None, requests_per_second=load.requests_per_second if ok else None, gpu_utilization=telem.get("gpu_utilization"), vram_gb=telem.get("vram_gb"), power_w=telem.get("power_w"), telemetry_file=str(tel_path), extra={"cpu_percent": cpu_percent, "telemetry": telem, "n_errors": n_errors, "error_samples": [r.error for r in load.requests if r.error][:3]}))
        except Exception as exc:  # noqa: BLE001
            out.append(BenchmarkResult(**common, status=STATUS_FAILED, reason=str(exc)))
    if engine == "llama.cpp":
        try:
            ok, reason = LlamaCppEngine().supports("native_bench")
            if ok:
                rows = run_llama_bench(engine_cfg, ctx.model_path, lengths, [0], reps, ctx.log_dir / "native-prefill", timeout=int(_timeout(bench, "native", 600)))
                for row in rows:
                    n = int(row.get("n_prompt") or row.get("pp") or 0)
                    rate = row.get("avg_ts")
                    status = "success" if rate is not None else STATUS_FAILED
                    reason = None if rate is not None else "llama-bench row did not include avg_ts"
                    out.append(BenchmarkResult(benchmark="native_prefill", engine=engine, model=ctx.model_name, gpus=gpus, config_id=getattr(engine_cfg, "config_id", ""), config=getattr(engine_cfg, "to_dict", lambda: {})(), provenance=ctx.provenance, prompt_tokens=n, repetitions=reps, status=status, reason=reason, prompt_tokens_per_second=rate, stats={"avg_ts": rate, "stddev_ts": row.get("stddev_ts")}, samples={"llama_bench": row}))
        except Exception as exc:  # noqa: BLE001
            out.append(BenchmarkResult(benchmark="native_prefill", engine=engine, model=ctx.model_name, gpus=gpus, status=STATUS_FAILED, reason=str(exc)))
    return out
