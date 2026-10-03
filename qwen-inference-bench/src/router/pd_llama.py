from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx


@dataclass
class SlotLease:
    allocator: "SlotAllocator"
    slot_id: int

    async def __aenter__(self) -> int:
        return self.slot_id

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.allocator.release(self.slot_id)


@dataclass
class SlotAllocator:
    """Small async allocator for llama.cpp slot IDs."""

    slots: list[int]
    _available: asyncio.Queue[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.slots:
            raise ValueError("SlotAllocator requires at least one slot")
        self._available = asyncio.Queue()
        for slot in self.slots:
            self._available.put_nowait(int(slot))

    @property
    def capacity(self) -> int:
        return len(self.slots)

    @property
    def free_count(self) -> int:
        return self._available.qsize()

    async def acquire(self, timeout_s: float | None = None) -> SlotLease:
        try:
            if timeout_s is None:
                slot = await self._available.get()
            else:
                slot = await asyncio.wait_for(self._available.get(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise TimeoutError("timed out waiting for a free llama.cpp slot") from exc
        return SlotLease(self, slot)

    async def release(self, slot_id: int) -> None:
        if int(slot_id) not in self.slots:
            raise ValueError(f"unknown slot id {slot_id}")
        await self._available.put(int(slot_id))


@dataclass
class SlotTransferResult:
    status: str
    text: str = ""
    reason: str | None = None
    prefill_slot: int | None = None
    decode_slot: int | None = None
    save_ms: float | None = None
    restore_ms: float | None = None
    e2e_ms: float | None = None
    transfer_file: str | None = None
    transfer_bytes: int | None = None
    prefill_timings: dict[str, Any] = field(default_factory=dict)
    decode_timings: dict[str, Any] = field(default_factory=dict)
    raw_prefill: dict[str, Any] = field(default_factory=dict)
    raw_decode: dict[str, Any] = field(default_factory=dict)

    @property
    def decode_prompt_n(self) -> int | None:
        value = self.decode_timings.get("prompt_n")
        return int(value) if value is not None else None


class SlotTransferPD:
    """llama.cpp prefill/decode split using slot save/restore KV transfer.

    This intentionally uses llama.cpp native endpoints because OpenAI-compatible
    endpoints do not provide stable slot save/restore controls.

    Important llama.cpp constraint (commit 035e227): slot save/restore persists
    the sequence state and serialized prompt tokens via
    ``tools/server/server-context.cpp`` slot save/restore, but restored slots do
    not carry ``slot.prompt.checkpoints``. In hybrid/SWA/recurrent models the
    server cache path can therefore force full prompt re-processing in
    ``server-context.cpp`` around the "lack of cache data" branch when the new
    request is exactly the restored prompt. To make restored state usable, the
    prefill side intentionally saves a strict token prefix and the decode side
    submits the complete identical token sequence, causing llama.cpp to evaluate
    at least one uncached prompt token instead of resetting the whole prompt.
    """

    def __init__(
        self,
        prefill_url: str,
        decode_url: str,
        slot_save_path: str | Path,
        *,
        prefill_slots: list[int] | None = None,
        decode_slots: list[int] | None = None,
        timeout_s: float = 600.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.prefill_url = prefill_url.rstrip("/")
        self.decode_url = decode_url.rstrip("/")
        self.slot_save_path = Path(slot_save_path)
        self.prefill_allocator = SlotAllocator(prefill_slots or [0])
        self.decode_allocator = SlotAllocator(decode_slots or [0])
        self.timeout_s = timeout_s
        self._client = client

    @asynccontextmanager
    async def _client_ctx(self) -> AsyncIterator[httpx.AsyncClient]:
        if self._client is not None:
            yield self._client
            return
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            yield client

    async def _completion(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        *,
        prompt: str | list[int],
        max_tokens: int,
        slot_id: int,
        cache_prompt: bool = True,
        temperature: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "id_slot": slot_id,
            "stream": False,
        }
        if extra:
            payload.update(extra)
        response = await client.post(f"{base_url}/completion", json=payload)
        response.raise_for_status()
        return response.json()

    async def _tokenize(self, client: httpx.AsyncClient, base_url: str, prompt: str | list[int]) -> list[int]:
        if isinstance(prompt, list):
            return [int(t) for t in prompt]
        response = await client.post(f"{base_url}/tokenize", json={"content": prompt})
        response.raise_for_status()
        data = response.json()
        tokens = data.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("llama.cpp /tokenize returned no tokens; slot transfer requires exact prompt tokens")
        return [int(t) for t in tokens]

    async def _slot_action(self, client: httpx.AsyncClient, base_url: str, slot_id: int, action: str, filename: str) -> float:
        start = time.perf_counter()
        response = await client.post(f"{base_url}/slots/{slot_id}", params={"action": action}, json={"filename": filename})
        response.raise_for_status()
        return (time.perf_counter() - start) * 1000.0

    async def transfer_and_decode(
        self,
        prompt: str | list[int],
        max_tokens: int,
        *,
        request_id: str | None = None,
        prime_tokens: int = 0,
        transfer_suffix_tokens: int = 1,
        verify_prompt_n_max: int = 1,
        temperature: float = 0.0,
    ) -> SlotTransferResult:
        rid = request_id or uuid.uuid4().hex
        filename = f"pd_{rid}.slot"
        file_path = self.slot_save_path / filename
        t0 = time.perf_counter()
        async with self._client_ctx() as client:
            pre_lease = await self.prefill_allocator.acquire(timeout_s=self.timeout_s)
            dec_lease = await self.decode_allocator.acquire(timeout_s=self.timeout_s)
            async with pre_lease as pre_slot, dec_lease as dec_slot:
                try:
                    prompt_tokens = await self._tokenize(client, self.prefill_url, prompt)
                    suffix = max(1, int(transfer_suffix_tokens))
                    if len(prompt_tokens) <= suffix:
                        return SlotTransferResult(
                            status="failed",
                            reason=f"prompt has {len(prompt_tokens)} tokens; slot transfer requires more than {suffix} token(s)",
                            prefill_slot=pre_slot,
                            decode_slot=dec_slot,
                        )
                    prefill_prompt = prompt_tokens[:-suffix]
                    prefill = await self._completion(
                        client,
                        self.prefill_url,
                        prompt=prefill_prompt,
                        max_tokens=max(0, int(prime_tokens)),
                        slot_id=pre_slot,
                        cache_prompt=True,
                        temperature=temperature,
                    )
                    save_ms = await self._slot_action(client, self.prefill_url, pre_slot, "save", filename)
                    restore_ms = await self._slot_action(client, self.decode_url, dec_slot, "restore", filename)
                    decode = await self._completion(
                        client,
                        self.decode_url,
                        prompt=prompt_tokens,
                        max_tokens=max_tokens,
                        slot_id=dec_slot,
                        cache_prompt=True,
                        temperature=temperature,
                    )
                except Exception as exc:  # noqa: BLE001
                    return SlotTransferResult(status="failed", reason=f"{type(exc).__name__}: {exc}", prefill_slot=pre_slot, decode_slot=dec_slot)
        transfer_bytes = file_path.stat().st_size if file_path.exists() else None
        decode_timings = dict(decode.get("timings") or {})
        prefill_timings = dict(prefill.get("timings") or {})
        result = SlotTransferResult(
            status="success",
            text=str(decode.get("content") or decode.get("text") or ""),
            prefill_slot=pre_slot,
            decode_slot=dec_slot,
            save_ms=save_ms,
            restore_ms=restore_ms,
            e2e_ms=(time.perf_counter() - t0) * 1000.0,
            transfer_file=str(file_path),
            transfer_bytes=transfer_bytes,
            prefill_timings=prefill_timings,
            decode_timings=decode_timings,
            raw_prefill=prefill,
            raw_decode=decode,
        )
        prompt_n = result.decode_prompt_n
        if prompt_n is not None and prompt_n > verify_prompt_n_max:
            result.status = "failed"
            result.reason = f"decode server reprocessed prompt_n={prompt_n}; slot transfer not effective"
        return result

    async def health(self) -> dict[str, Any]:
        async with self._client_ctx() as client:
            out: dict[str, Any] = {}
            for name, url in (("prefill", self.prefill_url), ("decode", self.decode_url)):
                try:
                    r = await client.get(f"{url}/health")
                    out[name] = {"ok": r.status_code == 200, "status_code": r.status_code}
                except Exception as exc:  # noqa: BLE001
                    out[name] = {"ok": False, "error": str(exc)}
            return out
