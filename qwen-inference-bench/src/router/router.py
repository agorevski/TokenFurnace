from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse
from src.router.pd_llama import SlotTransferPD

LOG = logging.getLogger("qwen_router")

RouteTarget = Literal["monolithic", "pd", "alternate"]


@dataclass
class WorkerState:
    in_flight: int = 0
    free_slots: int | None = None
    healthy: bool = True
    decode_load: int = 0


@dataclass
class RouterState:
    monolithic: WorkerState = field(default_factory=WorkerState)
    pd_prefill: WorkerState = field(default_factory=WorkerState)
    pd_decode: WorkerState = field(default_factory=WorkerState)
    alternate: WorkerState = field(default_factory=WorkerState)


@dataclass(frozen=True)
class RouteDecision:
    target: RouteTarget
    reason: str


@dataclass
class RouterThresholds:
    large_prompt_tokens: int = 16384
    long_output_tokens: int = 1024
    decode_load_threshold: int = 4
    kv_free_slots_min: int = 1
    prefix_cache_min_tokens: int = 2048
    prefix_affinity_slack: int = 2

    @classmethod
    def from_any(cls, value: "RouterThresholds | dict[str, Any] | None") -> "RouterThresholds":
        if isinstance(value, RouterThresholds):
            return value
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in (value or {}).items() if k in known})


def _state_attr(state: Any, name: str) -> Any:
    if isinstance(state, dict):
        value = state.get(name, {})
        if isinstance(value, dict):
            return WorkerState(**{k: v for k, v in value.items() if k in WorkerState.__dataclass_fields__})
        return value
    return getattr(state, name)


def decide(prompt_tokens: int, max_tokens: int, state: RouterState | dict[str, Any], thresholds: RouterThresholds | dict[str, Any] | None = None) -> RouteDecision:
    th = RouterThresholds.from_any(thresholds)
    mono = _state_attr(state, "monolithic")
    pd_decode = _state_attr(state, "pd_decode")
    alt = _state_attr(state, "alternate")
    if not mono.healthy and alt.healthy:
        return RouteDecision("alternate", "monolithic unhealthy")
    pd_ok = pd_decode.healthy and (pd_decode.free_slots is None or pd_decode.free_slots >= th.kv_free_slots_min) and pd_decode.decode_load < th.decode_load_threshold
    if prompt_tokens >= th.large_prompt_tokens and max_tokens < th.long_output_tokens and pd_ok:
        return RouteDecision("pd", f"large prompt {prompt_tokens} with manageable decode {max_tokens}")
    if max_tokens >= th.long_output_tokens and alt.healthy and alt.in_flight < mono.in_flight:
        return RouteDecision("alternate", f"long output {max_tokens} and alternate less loaded")
    return RouteDecision("monolithic", "default monolithic route")


@dataclass
class RouterConfig:
    monolithic_url: str | None = None
    monolithic_urls: list[str] = field(default_factory=list)  # data-parallel replica pool
    slots_per_upstream: int | None = None  # llama-server --parallel per replica (KV slot capacity)
    pd_prefill_url: str | None = None
    pd_decode_url: str | None = None
    alternate_url: str | None = None
    thresholds: dict[str, Any] = field(default_factory=dict)
    slot_save_path: str | None = None

    def __post_init__(self) -> None:
        urls = [u.rstrip("/") for u in (self.monolithic_urls or [])]
        if not urls and self.monolithic_url:
            urls = [self.monolithic_url.rstrip("/")]
        if not urls:
            raise ValueError("router needs monolithic_url or monolithic_urls")
        self.monolithic_urls = urls
        self.monolithic_url = urls[0]


class UpstreamPool:
    """Deterministic least-in-flight balancing over identical replicas.

    Requests whose prompt is long enough to benefit from llama.cpp prompt caching
    stick to the replica chosen by a hash of their leading text, unless that replica
    is more than `slack` requests busier than the least-loaded one.
    """

    def __init__(self, urls: list[str], slots_per_upstream: int | None = None) -> None:
        self.urls = list(urls)
        self.in_flight: dict[str, int] = {u: 0 for u in self.urls}
        self.healthy: dict[str, bool] = {u: True for u in self.urls}
        self.requests: dict[str, int] = {u: 0 for u in self.urls}
        self.slots = slots_per_upstream
        self._rr = 0

    def total_in_flight(self) -> int:
        return sum(self.in_flight.values())

    def free_slots(self) -> int | None:
        if self.slots is None:
            return None
        return sum(max(0, self.slots - self.in_flight[u]) for u in self.urls if self.healthy[u])

    def pick(self, affinity_key: str | None = None, slack: int = 2) -> str:
        candidates = [u for u in self.urls if self.healthy[u]] or list(self.urls)
        least = min(self.in_flight[u] for u in candidates)
        if affinity_key is not None and len(self.urls) > 1:
            digest = int(hashlib.sha1(affinity_key.encode("utf-8", "ignore")).hexdigest()[:8], 16)
            preferred = self.urls[digest % len(self.urls)]
            if preferred in candidates and self.in_flight[preferred] <= least + slack:
                return preferred
        tied = [u for u in candidates if self.in_flight[u] == least]
        choice = tied[self._rr % len(tied)]
        self._rr += 1
        return choice

    def acquire(self, url: str) -> None:
        self.in_flight[url] += 1
        self.requests[url] += 1

    def release(self, url: str) -> None:
        self.in_flight[url] = max(0, self.in_flight[url] - 1)


class Metrics:
    def __init__(self) -> None:
        self.requests: dict[str, int] = {"monolithic": 0, "pd": 0, "alternate": 0}
        self.latencies: dict[str, deque[float]] = {k: deque(maxlen=10000) for k in ("monolithic", "pd", "alternate")}
        self.in_flight: dict[str, int] = {"monolithic": 0, "pd": 0, "alternate": 0}

    def prometheus(self) -> str:
        lines = []
        for route, count in self.requests.items():
            lines.append(f'router_requests_total{{route="{route}"}} {count}')
            lines.append(f'router_in_flight{{route="{route}"}} {self.in_flight[route]}')
            vals = self.latencies[route]
            if vals:
                ordered = sorted(vals)
                for q in (0.5, 0.95, 0.99):
                    idx = min(len(ordered) - 1, int(q * (len(ordered) - 1)))
                    lines.append(f'router_latency_seconds{{route="{route}",quantile="{q}"}} {ordered[idx] / 1000.0}')
        return "\n".join(lines) + "\n"


def estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    if "prompt" in payload:
        p = payload["prompt"]
        text = "\n".join(map(str, p)) if isinstance(p, list) else str(p)
    else:
        messages = payload.get("messages", [])
        text = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    return max(1, len(text) // 4)


def _prompt_text(payload: dict[str, Any]) -> str:
    if "prompt" in payload:
        p = payload["prompt"]
        return "\n".join(map(str, p)) if isinstance(p, list) else str(p)
    return "\n".join(str(m.get("content", "")) for m in payload.get("messages", []) if isinstance(m, dict))


def _url_for(decision: RouteDecision, cfg: RouterConfig) -> str:
    if decision.target == "alternate" and cfg.alternate_url:
        return cfg.alternate_url.rstrip("/")
    if decision.target == "pd" and cfg.pd_decode_url:
        return cfg.pd_decode_url.rstrip("/")
    return cfg.monolithic_urls[0]


def create_app(router_cfg: RouterConfig | dict[str, Any]) -> FastAPI:
    cfg = router_cfg if isinstance(router_cfg, RouterConfig) else RouterConfig(**router_cfg)
    th = RouterThresholds.from_any(cfg.thresholds)
    app = FastAPI(title="qwen-inference-router")
    metrics = Metrics()
    state = RouterState()
    pool = UpstreamPool(cfg.monolithic_urls, cfg.slots_per_upstream)
    client = httpx.AsyncClient(timeout=None)
    pd_client = (
        SlotTransferPD(cfg.pd_prefill_url, cfg.pd_decode_url, cfg.slot_save_path, client=client)
        if cfg.pd_prefill_url and cfg.pd_decode_url and cfg.slot_save_path
        else None
    )

    def _sync_state() -> None:
        state.monolithic.in_flight = pool.total_in_flight()
        state.monolithic.free_slots = pool.free_slots()
        state.monolithic.healthy = any(pool.healthy.values())

    async def proxy(path: str, payload: dict[str, Any]) -> Response:
        prompt_tokens = estimate_prompt_tokens(payload)
        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 16)
        _sync_state()
        decision = decide(prompt_tokens, max_tokens, state, th)
        if decision.target == "pd" and (path.endswith("/chat/completions") or payload.get("stream") or pd_client is None):
            decision = RouteDecision("monolithic", "PD route unavailable for chat/streaming or not configured; using monolithic")
        if decision.target == "alternate" and not cfg.alternate_url:
            decision = RouteDecision("monolithic", "alternate not configured; using monolithic")
        route = decision.target
        upstream_key: str | None = None
        if route == "monolithic":
            affinity = _prompt_text(payload)[: th.prefix_cache_min_tokens * 4] if prompt_tokens >= th.prefix_cache_min_tokens else None
            url = pool.pick(affinity, th.prefix_affinity_slack)
            upstream_key = url
            pool.acquire(url)
        else:
            url = _url_for(decision, cfg)
        headers = {"x-route": route, "x-route-reason": decision.reason, "x-upstream": url}
        metrics.requests[route] += 1
        metrics.in_flight[route] += 1
        start = time.perf_counter()

        def _done() -> None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            metrics.latencies[route].append(elapsed_ms)
            LOG.info(json.dumps({"event": "request", "path": path, "route": route, "upstream": url, "prompt_tokens_est": prompt_tokens, "max_tokens": max_tokens, "stream": bool(payload.get("stream")), "latency_ms": round(elapsed_ms, 1)}))
            metrics.in_flight[route] -= 1
            if upstream_key is not None:
                pool.release(upstream_key)

        streaming = False
        try:
            if route == "pd" and pd_client is not None:
                prompt = payload.get("prompt")
                if isinstance(prompt, list):
                    prompt = "\n".join(map(str, prompt))
                result = await pd_client.transfer_and_decode(str(prompt or ""), max_tokens)
                status_code = 200 if result.status == "success" else 502
                body = {
                    "id": f"pd-{int(time.time() * 1000)}",
                    "object": "text_completion",
                    "choices": [{"index": 0, "text": result.text, "finish_reason": "stop" if result.status == "success" else "error"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": max_tokens, "total_tokens": prompt_tokens + max_tokens},
                    "pd_transfer": result.__dict__,
                }
                return JSONResponse(body, status_code=status_code, headers=headers)
            if payload.get("stream"):
                req = client.build_request("POST", f"{url}{path}", json=payload)
                upstream = await client.send(req, stream=True)
                streaming = True

                async def gen():
                    try:
                        async for chunk in upstream.aiter_raw():
                            yield chunk
                    finally:
                        await upstream.aclose()
                        _done()

                return StreamingResponse(gen(), status_code=upstream.status_code, media_type=upstream.headers.get("content-type", "text/event-stream"), headers=headers)
            r = await client.post(f"{url}{path}", json=payload)
            return Response(content=r.content, status_code=r.status_code, headers=headers, media_type=r.headers.get("content-type", "application/json"))
        except httpx.HTTPError as exc:
            if upstream_key is not None:
                pool.healthy[upstream_key] = False
            return JSONResponse({"error": {"message": f"upstream {url} failed: {type(exc).__name__}: {exc}", "type": "upstream_error"}}, status_code=502, headers=headers)
        finally:
            if not streaming:
                _done()

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await proxy("/v1/completions", await request.json())

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await proxy("/v1/chat/completions", await request.json())

    @app.get("/v1/models")
    async def models() -> Response:
        try:
            r = await client.get(f"{pool.urls[0]}/v1/models")
            return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))
        except Exception:
            return JSONResponse({"object": "list", "data": []})

    @app.get("/health")
    async def health() -> JSONResponse:
        upstreams = {}
        for u in pool.urls:
            try:
                r = await client.get(f"{u}/health", timeout=5.0)
                pool.healthy[u] = r.status_code == 200
            except Exception:  # noqa: BLE001
                pool.healthy[u] = False
            upstreams[u] = {"healthy": pool.healthy[u], "in_flight": pool.in_flight[u], "requests": pool.requests[u]}
        ok = any(pool.healthy.values())
        return JSONResponse({"ok": ok, "routes": metrics.requests, "upstreams": upstreams}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def prometheus() -> PlainTextResponse:
        lines = [metrics.prometheus().rstrip("\n")]
        for u in pool.urls:
            lines.append(f'router_upstream_in_flight{{upstream="{u}"}} {pool.in_flight[u]}')
            lines.append(f'router_upstream_requests_total{{upstream="{u}"}} {pool.requests[u]}')
            lines.append(f'router_upstream_healthy{{upstream="{u}"}} {int(pool.healthy[u])}')
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.on_event("shutdown")
    async def shutdown() -> None:
        await client.aclose()

    app.state.router_state = state
    app.state.router_metrics = metrics
    app.state.upstream_pool = pool
    return app
