import asyncio
import json
import shutil
from pathlib import Path

import httpx

from src.router.pd_llama import SlotAllocator, SlotTransferPD


def test_slot_allocator_reuses_slots():
    async def main():
        alloc = SlotAllocator([0])
        lease = await alloc.acquire(timeout_s=0.1)
        async with lease as slot:
            assert slot == 0
            assert alloc.free_count == 0
        assert alloc.free_count == 1
    asyncio.run(main())


def test_slot_transfer_with_mocked_http():
    calls = []
    payloads = []
    slot_dir = Path("results/dev/test_pd_slots")
    shutil.rmtree(slot_dir, ignore_errors=True)
    slot_dir.mkdir(parents=True)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, dict(request.url.params)))
        if request.content:
            try:
                payloads.append((request.url.path, request.url.params.get("action"), json.loads(request.content.decode())))
            except Exception:
                pass
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [10, 20, 30, 40]})
        if request.url.path.endswith("/completion"):
            return httpx.Response(200, json={"content": "ok", "timings": {"prompt_n": 1, "predicted_n": 4}})
        if "/slots/" in request.url.path and request.url.params.get("action") == "save":
            # The production class computes size from filesystem if present; create expected file.
            for name in ("pd_req.slot",):
                (slot_dir / name).write_bytes(b"slotdata")
            return httpx.Response(200, json={"ok": True})
        if "/slots/" in request.url.path and request.url.params.get("action") == "restore":
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)

    async def main():
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            pd = SlotTransferPD("http://prefill", "http://decode", slot_dir, client=client)
            result = await pd.transfer_and_decode("hello", 4, request_id="req")
            assert result.status == "success"
            assert result.decode_prompt_n == 1
            assert result.transfer_bytes == 8
    asyncio.run(main())
    assert any(path == "/slots/0" and params.get("action") == "save" for _, path, params in calls)
    assert any(path == "/slots/0" and params.get("action") == "restore" for _, path, params in calls)
    completions = [p for path, _, p in payloads if path.endswith("/completion")]
    assert completions[0]["prompt"] == [10, 20, 30]
    assert completions[0]["n_predict"] == 0
    assert completions[1]["prompt"] == [10, 20, 30, 40]
    shutil.rmtree(slot_dir, ignore_errors=True)
