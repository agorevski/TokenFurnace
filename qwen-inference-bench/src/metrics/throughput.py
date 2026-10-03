"""Async OpenAI-compatible streaming throughput client."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

try:
    from src.metrics.latency import summarize
except Exception:  # pragma: no cover - only used until shared module exists
    import statistics

    def summarize(values):
        vals = sorted(float(v) for v in values if v is not None)
        if not vals:
            return {"n": 0}
        def pct(p):
            if len(vals) == 1:
                return vals[0]
            pos = (len(vals) - 1) * p / 100
            lo = int(pos)
            hi = min(lo + 1, len(vals) - 1)
            return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
        return {"mean": statistics.mean(vals), "median": statistics.median(vals), "p50": pct(50), "p95": pct(95), "p99": pct(99), "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0, "min": vals[0], "max": vals[-1], "n": len(vals)}


@dataclass
class RequestSpec:
    prompt: str
    max_tokens: int
    ignore_eos: bool = True
    cache_prompt: bool | None = None
    tag: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RequestMetrics:
    ttft_ms: float | None
    itl_ms: list[float]
    e2e_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    server_timings: dict[str, Any]
    error: str | None
    start_ts: float
    end_ts: float
    chunk_count: int = 0
    content_chars: int = 0
    tag: str = ""


@dataclass
class LoadResult:
    requests: list[RequestMetrics]
    wall_time_s: float
    aggregate_input_tokens_per_second: float
    aggregate_output_tokens_per_second: float
    requests_per_second: float
    summaries: dict[str, Any]


def _completion_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/v1/completions"


def _parse_sse_payload(line: str | bytes) -> dict[str, Any] | str | None:
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    line = line.strip()
    if not line or line.startswith(":"):
        return None
    if line.startswith("data:"):
        line = line[5:].strip()
    if not line:
        return None
    if line == "[DONE]":
        return "[DONE]"
    return json.loads(line)


def _usage_counts(obj: dict[str, Any]) -> tuple[int | None, int | None]:
    usage = obj.get("usage") or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if prompt is None:
        prompt = obj.get("tokens_evaluated") or obj.get("prompt_n")
    if completion is None:
        completion = obj.get("tokens_predicted") or obj.get("predicted_n")
    return prompt, completion


async def stream_completion(
    client: httpx.AsyncClient,
    base_url: str,
    spec: RequestSpec | None = None,
    *,
    prompt: str | None = None,
    max_tokens: int | None = None,
    ignore_eos: bool = True,
    cache_prompt: bool | None = None,
    tag: str = "",
    extra: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> RequestMetrics:
    if spec is None:
        if prompt is None or max_tokens is None:
            raise TypeError("provide RequestSpec or prompt and max_tokens")
        spec = RequestSpec(prompt=prompt, max_tokens=max_tokens, ignore_eos=ignore_eos, cache_prompt=cache_prompt, tag=tag, extra=extra or {})
    payload: dict[str, Any] = {
        "prompt": spec.prompt,
        "max_tokens": spec.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": spec.ignore_eos,
    }
    if spec.cache_prompt is not None:
        payload["cache_prompt"] = spec.cache_prompt
    payload.update(spec.extra)
    start = time.perf_counter()
    start_ts = time.time()
    first_content_at: float | None = None
    prev_content_at: float | None = None
    itl: list[float] = []
    finish_reason = None
    prompt_tokens = None
    completion_tokens = None
    timings: dict[str, Any] = {}
    chunks = 0
    chars = 0
    error = None
    try:
        async with client.stream("POST", _completion_url(base_url), json=payload, timeout=timeout) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                parsed = _parse_sse_payload(raw_line)
                if parsed is None:
                    continue
                if parsed == "[DONE]":
                    break
                obj = parsed
                if not isinstance(obj, dict):
                    continue
                p, c = _usage_counts(obj)
                prompt_tokens = p if p is not None else prompt_tokens
                completion_tokens = c if c is not None else completion_tokens
                if isinstance(obj.get("timings"), dict):
                    timings.update(obj["timings"])
                for key in ("tokens_predicted", "tokens_evaluated", "prompt_n", "prompt_ms", "prompt_per_second", "predicted_per_second", "cache_n"):
                    if key in obj:
                        timings[key] = obj[key]
                choice = (obj.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                text = choice.get("text") or choice.get("delta", {}).get("content") or ""
                if text:
                    now = time.perf_counter()
                    if first_content_at is None:
                        first_content_at = now
                    if prev_content_at is not None:
                        itl.append((now - prev_content_at) * 1000)
                    prev_content_at = now
                    chunks += 1
                    chars += len(text)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    end = time.perf_counter()
    end_ts = time.time()
    return RequestMetrics(
        ttft_ms=((first_content_at - start) * 1000) if first_content_at is not None else None,
        itl_ms=itl,
        e2e_ms=(end - start) * 1000,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        server_timings=timings,
        error=error,
        start_ts=start_ts,
        end_ts=end_ts,
        chunk_count=chunks,
        content_chars=chars,
        tag=spec.tag,
    )


async def run_load(base_url: str, specs: list[RequestSpec], concurrency: int, timeout: float = 300) -> LoadResult:
    start = time.perf_counter()
    sem = asyncio.Semaphore(max(1, concurrency))
    async with httpx.AsyncClient(timeout=timeout) as client:
        async def one(spec: RequestSpec) -> RequestMetrics:
            async with sem:
                return await stream_completion(client, base_url, spec, timeout=timeout)
        results = await asyncio.gather(*(one(s) for s in specs))
    wall = time.perf_counter() - start
    ok = [r for r in results if r.error is None]
    in_tok = sum(r.prompt_tokens or 0 for r in ok)
    out_tok = sum(r.completion_tokens or 0 for r in ok)
    e2e = [r.e2e_ms for r in ok]
    ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    itl = [v for r in ok for v in r.itl_ms]
    per_req_decode = []
    for r in ok:
        if r.ttft_ms is not None and r.completion_tokens and r.e2e_ms > r.ttft_ms:
            per_req_decode.append(max(0, r.completion_tokens - 1) / ((r.e2e_ms - r.ttft_ms) / 1000))
    return LoadResult(
        requests=results,
        wall_time_s=wall,
        aggregate_input_tokens_per_second=in_tok / wall if wall > 0 else 0.0,
        aggregate_output_tokens_per_second=out_tok / wall if wall > 0 else 0.0,
        requests_per_second=len(ok) / wall if wall > 0 else 0.0,
        summaries={"ttft_ms": summarize(ttft), "itl_ms": summarize(itl), "e2e_ms": summarize(e2e), "decode_tokens_per_second": summarize(per_req_decode)},
    )


def run_load_sync(base_url: str, specs: list[RequestSpec], concurrency: int, timeout: float = 300) -> LoadResult:
    return asyncio.run(run_load(base_url, specs, concurrency, timeout))
