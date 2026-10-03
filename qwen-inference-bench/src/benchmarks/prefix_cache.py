from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from src.engines.base import EngineConfig
from src.benchmarks import effective_request_ctx
from src.results import BenchmarkResult, STATUS_FAILED, STATUS_SKIPPED, STATUS_SUCCESS, STATUS_UNSUPPORTED
from src.metrics.latency import summarize


def cache_hit_rate_from_timings(timings: dict[str, Any] | None, usage: dict[str, Any] | None = None) -> float | None:
    timings = timings or {}
    if timings.get("prompt_n") or timings.get("cache_n"):
        cached = float(timings.get("cache_n", 0) or 0)
        prompt_n = float(timings.get("prompt_n", 0) or 0)
        # llama.cpp prompt_n counts only newly evaluated tokens; cache_n counts reused ones.
        total = cached + prompt_n
        return cached / total if total > 0 else None
    details = ((usage or {}).get("prompt_tokens_details") or {})
    cached_tokens = details.get("cached_tokens")
    prompt_tokens = (usage or {}).get("prompt_tokens")
    if cached_tokens is not None and prompt_tokens:
        return float(cached_tokens) / float(prompt_tokens)
    return None


def _shared_prefix(tokens: int, base_url: str | None = None) -> str:
    """Shared prefix with exactly `tokens` tokens when the server tokenizer is reachable."""
    from src.benchmarks.prompts import build_prompt
    text, _actual = build_prompt(base_url, int(tokens), seed=4242, prefix="Shared prefix document. ")
    return text


def _question(i: int) -> str:
    return f"\n\nQuestion {i}: summarize the implications for request {i} in exactly a few sentences."


async def _one(base_url: str, prompt: str, max_tokens: int, cache_prompt: bool = True) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=600.0) as client:
        start = time.perf_counter()
        r = await client.post(f"{base_url.rstrip('/')}/completion", json={"prompt": prompt, "n_predict": max_tokens, "temperature": 0, "cache_prompt": cache_prompt, "stream": False})
        elapsed = (time.perf_counter() - start) * 1000.0
        if r.status_code == 404:
            r = await client.post(f"{base_url.rstrip('/')}/v1/completions", json={"model": "default", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": False, "cache_prompt": cache_prompt})
        r.raise_for_status()
        data = r.json(); data["_elapsed_ms"] = elapsed
        return data


def _result(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, status: str = STATUS_SUCCESS, reason: str | None = None) -> BenchmarkResult:
    return BenchmarkResult("prefix_cache", engine_cfg.engine, getattr(ctx, "model_name", getattr(app_cfg.model, "name", "unknown")), list(engine_cfg.gpus), config_id=engine_cfg.config_id, config=engine_cfg.to_dict(), status=status, reason=reason, provenance=getattr(ctx, "provenance", {}))


def _content(data: dict[str, Any]) -> str:
    if "content" in data:
        return str(data["content"])
    try:
        return data["choices"][0].get("text", "")
    except Exception:
        return ""


def run(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, base_url: str, *, no_cache_base_url: str | None = None, cache_base_url: str | None = None) -> list[BenchmarkResult]:
    prefix_cfg = getattr(app_cfg.bench, "prefix", {}) or {}
    prefix_tokens = int(prefix_cfg.get("quick_shared_prefix_tokens", 8192) if getattr(ctx, "quick", False) else prefix_cfg.get("shared_prefix_tokens", 16384))
    questions = int(prefix_cfg.get("questions", 3 if getattr(ctx, "quick", False) else 8))
    max_tokens = int(prefix_cfg.get("decode_tokens", 128))
    shared = _shared_prefix(prefix_tokens, base_url)
    prompts = [shared + _question(i) for i in range(questions)]
    out = []
    for mode, url, cache_prompt in (("no_prefix_cache", no_cache_base_url or base_url, False), ("prefix_cache", cache_base_url or base_url, True)):
        res = _result(app_cfg, engine_cfg, ctx)
        footprint = prefix_tokens + max_tokens + 256
        res.workload = {"mode": mode, "shared_prefix_tokens": prefix_tokens, "questions": questions, "generation_tokens": max_tokens, "cache_prompt": cache_prompt, "ctx_budget_tokens": effective_request_ctx(engine_cfg), "kv_unified": bool(getattr(engine_cfg, "kv_unified", False))}
        if footprint > effective_request_ctx(engine_cfg):
            res.status = STATUS_SKIPPED
            res.reason = f"shared prefix footprint {footprint} exceeds context budget {effective_request_ctx(engine_cfg)}"
            out.append(res)
            continue
        try:
            rows = []
            if mode == "prefix_cache":
                prime = asyncio.run(_one(url, prompts[0], 1, cache_prompt=True))
                rows.append({"prime": True, "elapsed_ms": prime.get("_elapsed_ms"), "timings": prime.get("timings", {}), "usage": prime.get("usage", {})})
            for i, prompt in enumerate(prompts):
                data = asyncio.run(_one(url, prompt, max_tokens, cache_prompt=cache_prompt))
                timings = data.get("timings", {})
                usage = data.get("usage", {})
                rows.append({"question": i, "elapsed_ms": data.get("_elapsed_ms"), "timings": timings, "usage": usage, "cache_hit_rate": cache_hit_rate_from_timings(timings, usage), "text_len": len(_content(data))})
            hits = [r["cache_hit_rate"] for r in rows if r.get("cache_hit_rate") is not None and not r.get("prime")]
            ttft = [((r.get("timings") or {}).get("prompt_ms") or r.get("elapsed_ms")) for r in rows if not r.get("prime")]
            res.ttft_p50_ms = summarize(ttft).get("p50")
            res.ttft_p95_ms = summarize(ttft).get("p95")
            res.ttft_p99_ms = summarize(ttft).get("p99")
            res.stats = {"ttft_or_prompt_ms": summarize(ttft), "cache_hit_rate": summarize(hits)}
            res.extra = {"mode": mode, "samples": rows, "cache_hit_rate_mean": summarize(hits).get("mean")}
        except Exception as exc:  # noqa: BLE001
            res.status = STATUS_FAILED; res.reason = str(exc)
        out.append(res)
    return out


def run_persistent_kv(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, base_url: str, slot_save_path: str, *, slot_id: int = 0) -> BenchmarkResult:
    res = _result(app_cfg, engine_cfg, ctx)
    res.workload = {"mode": "persistent_kv", "slot_save_path": slot_save_path, "slot_id": slot_id}
    try:
        from src.router.pd_llama import SlotTransferPD
        pd = SlotTransferPD(base_url, base_url, slot_save_path, prefill_slots=[slot_id], decode_slots=[slot_id])
        r = asyncio.run(pd.transfer_and_decode(_shared_prefix(1024, base_url) + _question(0), 64, request_id="prefix_cache_persistent"))
        res.status = r.status if r.status in {STATUS_SUCCESS, STATUS_FAILED} else STATUS_FAILED
        res.reason = r.reason
        res.ttft_ms = r.e2e_ms
        res.extra = r.__dict__
    except Exception as exc:  # noqa: BLE001
        res.status = STATUS_UNSUPPORTED; res.reason = str(exc)
    return res
