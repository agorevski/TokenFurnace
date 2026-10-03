from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.engines.base import EngineConfig
from src.results import BenchmarkResult, STATUS_FAILED, STATUS_SKIPPED, STATUS_SUCCESS, STATUS_UNSUPPORTED
from src.metrics.latency import summarize
from src.router.pd_llama import SlotTransferPD
from src.runners.server import ServerHandle, free_port


def _result(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, status: str = STATUS_SUCCESS, reason: str | None = None) -> BenchmarkResult:
    return BenchmarkResult("disaggregated", engine_cfg.engine, getattr(ctx, "model_name", getattr(app_cfg.model, "name", "unknown")), list(engine_cfg.gpus), architecture="disaggregated", config_id=engine_cfg.config_id, config=engine_cfg.to_dict(), status=status, reason=reason, provenance=getattr(ctx, "provenance", {}))


def _prompt(tokens: int, seed: int) -> str:
    return " ".join(f"pd-{seed}-{i}" for i in range(max(8, tokens // 3)))


def _levels(app_cfg: Any, ctx: Any) -> list[int]:
    levels = list(getattr(app_cfg.bench, "concurrency_levels", []) or [1, 2, 4])
    if getattr(ctx, "quick", False):
        return [x for x in levels if x <= 2] or [1]
    return levels


def _classes(app_cfg: Any, ctx: Any) -> list[dict[str, Any]]:
    raw = getattr(getattr(app_cfg, "bench", app_cfg), "mixed_workload_classes", {}) or {}
    out = [{"name": name, "prompt_tokens": int(spec["prompt_tokens"]), "decode_tokens": int(spec["decode_tokens"])} for name, spec in raw.items()]
    if getattr(ctx, "quick", False):
        out = out[:1]
    return out or [{"name": "small", "prompt_tokens": 2048, "decode_tokens": 256}, {"name": "medium", "prompt_tokens": 8192, "decode_tokens": 512}]


def run(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, base_url: str | None = None, *, prefill_url: str | None = None, decode_url: str | None = None, slot_save_path: str | None = None) -> list[BenchmarkResult]:
    if engine_cfg.engine not in {"llama.cpp", "llama_cpp"}:
        return [_result(app_cfg, engine_cfg, ctx, STATUS_UNSUPPORTED, f"{engine_cfg.engine} disaggregated PD path is not implemented; use engine.supports('disaggregated') when available")]
    if not (prefill_url and decode_url and slot_save_path):
        return [_result(app_cfg, engine_cfg, ctx, STATUS_UNSUPPORTED, "prefill_url, decode_url, and slot_save_path are required for genuine slot-transfer PD")]
    from src.benchmarks import effective_request_ctx
    from src.benchmarks.concurrency import WorkloadClass, _classes_from_config, mixed_request_specs, plan_mixed_levels
    levels = _levels(app_cfg, ctx)
    classes = _classes_from_config(app_cfg, quick=getattr(ctx, "quick", False))
    budget = effective_request_ctx(engine_cfg)
    plans = plan_mixed_levels(budget, classes, levels, kv_unified=True)
    out = []
    mixed_timeout = float((getattr(app_cfg.bench, "timeouts", {}) or {}).get("mixed_s", 3600))
    pd = SlotTransferPD(prefill_url, decode_url, slot_save_path, prefill_slots=list(range(max(1, engine_cfg.parallel))), decode_slots=list(range(max(1, engine_cfg.parallel))), timeout_s=mixed_timeout)
    for plan in plans:
        conc = int(plan["level"])
        res = _result(app_cfg, engine_cfg, ctx, status=plan["status"], reason=plan["reason"])
        res.concurrency = conc
        res.workload = {"kind": "mixed", "concurrency": conc, "classes": plan["classes"], "dropped_classes": plan["dropped_classes"], "ctx_budget_tokens": budget, "kv_unified": True, "pd_transfer": "slot_save_restore_prefix_minus_one_token"}
        if res.status == STATUS_SKIPPED:
            out.append(res); continue
        try:
            feasible = [WorkloadClass(**c) for c in plan["classes"]]
            specs = mixed_request_specs(app_cfg, conc, feasible, prefill_url)
            res.workload["request_classes"] = [sp["class"] for sp in specs]
            sem = asyncio.Semaphore(conc)
            async def one(i: int, spec: dict[str, Any]):
                async with sem:
                    return await pd.transfer_and_decode(spec["prompt"], int(spec["max_tokens"]), request_id=f"pd_{conc}_{i}")
            async def all_rows():
                return await asyncio.gather(*(one(i, sp) for i, sp in enumerate(specs)))
            start = time.perf_counter()
            rows = asyncio.run(all_rows())
            wall_s = time.perf_counter() - start
            failed = [r for r in rows if r.status != "success"]
            if failed:
                res.status = STATUS_FAILED; res.reason = failed[0].reason
            ok = [r for r in rows if r.status == "success"]
            e2e = [r.e2e_ms for r in ok if r.e2e_ms is not None]
            # Decode is non-streaming: TTFT = e2e - decode generation time + one mean token interval (server timings).
            ttft, itl = [], []
            for r in ok:
                dt = r.decode_timings or {}
                pm, per = dt.get("predicted_ms"), dt.get("predicted_per_token_ms")
                if r.e2e_ms is not None and pm is not None and per is not None:
                    ttft.append(float(r.e2e_ms) - float(pm) + float(per))
                if per is not None:
                    itl.append(float(per))
            restore = [r.restore_ms for r in ok if r.restore_ms is not None]
            save = [r.save_ms for r in ok if r.save_ms is not None]
            sizes = [r.transfer_bytes for r in ok if r.transfer_bytes is not None]
            prompt_n = [r.decode_prompt_n for r in ok if r.decode_prompt_n is not None]
            out_tokens = [int((r.decode_timings or {}).get("predicted_n") or 0) for r in ok]
            in_tokens = sum(int(sp["prompt_tokens"]) for sp, r in zip(specs, rows) if r.status == "success")
            res.ttft_ms = (sum(ttft) / len(ttft)) if ttft else None
            res.ttft_p50_ms = summarize(ttft).get("p50"); res.ttft_p95_ms = summarize(ttft).get("p95"); res.ttft_p99_ms = summarize(ttft).get("p99")
            res.itl_p50_ms = summarize(itl).get("p50"); res.itl_p95_ms = summarize(itl).get("p95"); res.itl_p99_ms = summarize(itl).get("p99")
            res.e2e_latency_p50_ms = summarize(e2e).get("p50"); res.e2e_latency_p95_ms = summarize(e2e).get("p95"); res.e2e_latency_p99_ms = summarize(e2e).get("p99")
            res.aggregate_output_tokens_per_second = sum(out_tokens) / max(wall_s, 1e-9)
            res.aggregate_input_tokens_per_second = in_tokens / max(wall_s, 1e-9)
            res.requests_per_second = len(ok) / max(wall_s, 1e-9)
            res.stats = {"ttft_ms_derived": summarize(ttft), "itl_mean_per_request_ms": summarize(itl), "e2e_ms": summarize(e2e), "save_ms": summarize(save), "restore_ms": summarize(restore), "transfer_bytes": summarize(sizes), "decode_prompt_n": summarize(prompt_n)}
            res.samples = {"requests": [r.__dict__ | {"raw_prefill": None, "raw_decode": None} for r in rows]}
            res.extra = {"verification": "decode timings.prompt_n must be <=1; failures are marked failed", "ttft_method": "derived: e2e - decode predicted_ms + predicted_per_token_ms (non-streaming decode)", "itl_method": "per-request mean predicted_per_token_ms; percentiles are across requests", "n_errors": len(failed)}
        except Exception as exc:  # noqa: BLE001
            res.status = STATUS_FAILED; res.reason = str(exc)
        out.append(res)
    return out


def _base_cfg(engine_name: str, gpus: list[int], *, role: str, ctx_size: int, parallel: int, slot_save_path: str | None = None) -> EngineConfig:
    extra = ["--ctx-checkpoints", "32", "--checkpoint-min-step", "0"]
    if slot_save_path:
        extra.extend(["--slot-save-path", slot_save_path])
    if role in {"prefill", "decode"}:
        # With kv-unified, llama.cpp otherwise evicts idle slots to the RAM prompt cache when another
        # task starts, discarding KV that was just prefilled (before save) or restored (before decode).
        extra.append("--no-cache-idle-slots")
    return EngineConfig(
        engine=engine_name,
        gpus=list(gpus),
        ctx_size=ctx_size,
        batch_size=8192,
        ubatch_size=2048,
        split_mode="tensor" if len(gpus) > 1 else "layer",
        tensor_split=[1.0] * len(gpus) if len(gpus) > 1 else None,
        parallel=max(1, parallel),
        kv_unified=True,
        port=free_port(),
        role=role,
        extra_args=extra,
    )


def run_configs(app_cfg: Any, ctx: Any, engine: Any, model_path: str, names: tuple[str, ...] = ("A", "B", "C")) -> list[BenchmarkResult]:
    """Run disaggregation configs from ``bench.disaggregation`` using owned servers.

    ``run()`` follows the package convention and never starts servers. This
    helper is for the stage-8 orchestrator: config A is measured as monolithic
    mixed workload; configs B/C launch prefill and decode servers and then run
    the same mixed workload through ``SlotTransferPD``.
    """

    from src.benchmarks import concurrency as concurrency_bench

    disagg = getattr(app_cfg.bench, "disaggregation", {}) or {}
    levels = _levels(app_cfg, ctx)
    parallel = max(levels) if levels else 1
    per_gpu_ctx = int(getattr(app_cfg.bench, "kv_unified_ctx_per_gpu", 262144) or 262144)
    ctx_size = per_gpu_ctx * 4
    out: list[BenchmarkResult] = []
    log_root = Path(getattr(ctx, "log_dir", "results/logs")) / "pd_configs"
    slot_root = Path(getattr(app_cfg.bench, "results_dir", "results")) / "pd_slots"
    slot_root.mkdir(parents=True, exist_ok=True)

    for name in names:
        spec = disagg.get(name) or {}
        cfg_name = spec.get("name", name)
        if "gpus" in spec:
            cfg = _base_cfg("llama.cpp", list(spec["gpus"]), role="monolithic", ctx_size=per_gpu_ctx * len(spec["gpus"]), parallel=parallel)
            cfg.port = free_port()
            try:
                with ServerHandle(engine, cfg, model_path, log_root / f"{name}_mono") as server:
                    for result in concurrency_bench.run_mixed(app_cfg, cfg, ctx, server.base_url):
                        result.benchmark = "disaggregated"
                        result.architecture = "monolithic"
                        result.extra["disaggregation_config"] = cfg_name
                        result.log_files.extend(server.log_files)
                        out.append(result)
            except Exception as exc:  # noqa: BLE001
                out.append(_result(app_cfg, cfg, ctx, STATUS_FAILED, str(exc)))
            continue

        prefill_gpus = list(spec.get("prefill", []))
        decode_gpus = list(spec.get("decode", []))
        if not prefill_gpus or not decode_gpus:
            dummy = _base_cfg("llama.cpp", [], role="disaggregated", ctx_size=ctx_size, parallel=parallel)
            out.append(_result(app_cfg, dummy, ctx, STATUS_UNSUPPORTED, f"disaggregation config {name} must define prefill/decode GPU lists"))
            continue
        slot_path = slot_root / str(name)
        slot_path.mkdir(parents=True, exist_ok=True)
        pre_cfg = _base_cfg("llama.cpp", prefill_gpus, role="prefill", ctx_size=per_gpu_ctx * len(prefill_gpus), parallel=parallel, slot_save_path=f"{slot_path}/")
        dec_cfg = _base_cfg("llama.cpp", decode_gpus, role="decode", ctx_size=per_gpu_ctx * len(decode_gpus), parallel=parallel, slot_save_path=f"{slot_path}/")
        # Feasibility uses the smaller unified KV pool; both servers must hold every in-flight sequence.
        combined = replace(dec_cfg, gpus=prefill_gpus + decode_gpus, role=f"pd-{name}", ctx_size=min(pre_cfg.ctx_size, dec_cfg.ctx_size))
        try:
            with ServerHandle(engine, pre_cfg, model_path, log_root / f"{name}_prefill") as pre_server:
                with ServerHandle(engine, dec_cfg, model_path, log_root / f"{name}_decode") as dec_server:
                    for result in run(app_cfg, combined, ctx, prefill_url=pre_server.base_url, decode_url=dec_server.base_url, slot_save_path=str(slot_path)):
                        result.extra["disaggregation_config"] = cfg_name
                        result.log_files.extend(pre_server.log_files + dec_server.log_files)
                        out.append(result)
        except Exception as exc:  # noqa: BLE001
            out.append(_result(app_cfg, combined, ctx, STATUS_FAILED, str(exc)))
    return out
