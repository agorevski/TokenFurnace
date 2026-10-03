"""Decode benchmark. Caller must pass an already-running server base_url."""
from __future__ import annotations

import time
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


async def run(app_cfg: Any, engine_cfg: Any, ctx: RunContext, base_url: str, *, lengths: list[int] | None = None, prompt_tokens: int | None = None, reps: int | None = None) -> list[BenchmarkResult]:
    bench = _bench_cfg(app_cfg)
    explicit_lengths = lengths is not None
    lengths = list(lengths if explicit_lengths else _get(bench, "decode_lengths", [128, 512, 1024, 2048]))
    if ctx.quick and not explicit_lengths:
        quick_cfg = _get(bench, "quick", {}) or {}
        lengths = [int(quick_cfg.get("output_tokens", lengths[0] if lengths else 512))]
    reps = int(reps if reps is not None else ((_get(bench, "quick", {}) or {}).get("repetitions", 3) if ctx.quick else _get(bench, "repetitions", 3)))
    prompt_n = int(prompt_tokens if prompt_tokens is not None else (((_get(bench, "quick", {}) or {}).get("prompt_tokens", 8192)) if ctx.quick else _get(bench, "decode_prompt_tokens", 512)))
    out: list[BenchmarkResult] = []
    engine = getattr(engine_cfg, "engine", "llama.cpp")
    gpus = list(getattr(engine_cfg, "gpus", []))
    ctx_size = effective_request_ctx(engine_cfg)
    prompt, actual_prompt = build_prompt(base_url, prompt_n, seed=42)
    for gen in lengths:
        common = dict(benchmark="decode", engine=engine, model=ctx.model_name, gpus=gpus, config_id=getattr(engine_cfg, "config_id", ""), config=getattr(engine_cfg, "to_dict", lambda: {})(), provenance=ctx.provenance, prompt_tokens=actual_prompt, generation_tokens=gen, repetitions=reps, workload={"prompt_tokens": actual_prompt, "max_tokens": gen, "ignore_eos": True})
        if actual_prompt + gen > ctx_size:
            out.append(BenchmarkResult(**common, status=STATUS_SKIPPED, reason=f"prompt+generation {actual_prompt + gen} exceeds ctx_size {ctx_size}"))
            continue
        try:
            specs = [RequestSpec(prompt, gen, ignore_eos=True, cache_prompt=False, tag=f"rep{r}") for r in range(reps)]
            tel_path = ctx.telemetry_dir / f"decode-{gen}-{int(time.time())}.jsonl"
            psutil.cpu_percent(interval=None)
            with measure_with_telemetry(gpus, tel_path) as tel:
                load = await run_load(base_url, specs, 1, timeout=float(_timeout(bench, "decode", 600)))
            cpu_percent = psutil.cpu_percent(interval=None)
            ok = [r for r in load.requests if r.error is None]
            n_errors, first_error = load_error_summary(load.requests)
            ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
            e2e = [r.e2e_ms for r in ok]
            itl = [v for r in ok for v in r.itl_ms]
            rates = [max(0, (r.completion_tokens or gen) - 1) / ((r.e2e_ms - r.ttft_ms) / 1000) for r in ok if r.ttft_ms is not None and r.e2e_ms > r.ttft_ms]
            server_rates = [r.server_timings.get("predicted_per_second") for r in ok if r.server_timings.get("predicted_per_second")]
            telem = tel.summary() if tel and hasattr(tel, "summary") else {}
            status = STATUS_FAILED if n_errors or not rates else "success"
            reason = first_error if n_errors else ("no successful decode throughput measurements" if not rates else None)
            out.append(BenchmarkResult(**common, status=status, reason=reason, ttft_ms=(sum(ttft) / len(ttft) if ttft else None), ttft_p50_ms=summarize(ttft).get("p50"), ttft_p95_ms=summarize(ttft).get("p95"), ttft_p99_ms=summarize(ttft).get("p99"), decode_tokens_per_second=(sum(rates) / len(rates) if rates else None), itl_p50_ms=summarize(itl).get("p50"), itl_p95_ms=summarize(itl).get("p95"), itl_p99_ms=summarize(itl).get("p99"), e2e_latency_p50_ms=summarize(e2e).get("p50"), e2e_latency_p95_ms=summarize(e2e).get("p95"), e2e_latency_p99_ms=summarize(e2e).get("p99"), aggregate_output_tokens_per_second=load.aggregate_output_tokens_per_second if ok else None, requests_per_second=load.requests_per_second if ok else None, stats={"decode_tokens_per_second": summarize(rates), "server_predicted_per_second": summarize(server_rates), "ttft_ms": summarize(ttft), "itl_ms": summarize(itl), "e2e_ms": summarize(e2e)}, samples={"requests": [r.__dict__ for r in load.requests]}, gpu_utilization=telem.get("gpu_utilization"), vram_gb=telem.get("vram_gb"), power_w=telem.get("power_w"), telemetry_file=str(tel_path), extra={"cpu_percent": cpu_percent, "telemetry": telem, "n_errors": n_errors, "error_samples": [r.error for r in load.requests if r.error][:3]}))
        except Exception as exc:  # noqa: BLE001
            out.append(BenchmarkResult(**common, status=STATUS_FAILED, reason=str(exc)))
    if engine == "llama.cpp":
        try:
            ok, _ = LlamaCppEngine().supports("native_bench")
            if ok:
                rows = run_llama_bench(engine_cfg, ctx.model_path, [prompt_n], lengths, reps, ctx.log_dir / "native-decode", timeout=int(_timeout(bench, "native", 600)))
                for row in rows:
                    rate = row.get("avg_ts")
                    n_gen = int(row.get("n_gen") or row.get("tg") or 0)
                    native_benchmark = "native_decode" if n_gen else "native_prefill"
                    status = "success" if rate is not None else STATUS_FAILED
                    reason = None if rate is not None else "llama-bench row did not include avg_ts"
                    out.append(BenchmarkResult(benchmark=native_benchmark, engine=engine, model=ctx.model_name, gpus=gpus, config_id=getattr(engine_cfg, "config_id", ""), config=getattr(engine_cfg, "to_dict", lambda: {})(), provenance=ctx.provenance, prompt_tokens=int(row.get("n_prompt") or row.get("pp") or prompt_n), generation_tokens=n_gen or None, repetitions=reps, status=status, reason=reason, prompt_tokens_per_second=rate if not n_gen else None, decode_tokens_per_second=rate if n_gen else None, stats={"avg_ts": rate, "stddev_ts": row.get("stddev_ts")}, samples={"llama_bench": row}))
        except Exception as exc:  # noqa: BLE001
            out.append(BenchmarkResult(benchmark="native_decode", engine=engine, model=ctx.model_name, gpus=gpus, status=STATUS_FAILED, reason=str(exc)))
    return out
