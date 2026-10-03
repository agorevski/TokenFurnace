import asyncio

from src.benchmarks import concurrency


def test_replica_split_preserves_total_concurrency(monkeypatch):
    calls = []
    real = concurrency._run_requests

    async def fake(base_url, specs, conc, timeout=3600.0):
        if isinstance(base_url, list):
            return await real(base_url, specs, conc, timeout=timeout)
        calls.append((base_url, len(specs), conc))
        return {"requests": [], "wall_s": 1.0}

    monkeypatch.setattr(concurrency, "_run_requests", fake)
    specs = [{"prompt": "x", "max_tokens": 1, "prompt_tokens": 1}] * 8
    for level, n_urls, expect_total in ((1, 2, 1), (2, 4, 2), (6, 4, 6), (32, 4, 32)):
        calls.clear()
        asyncio.run(real([f"u{i}" for i in range(n_urls)], specs, level))
        assert sum(c for _, _, c in calls) == expect_total
        assert sum(n for _, n, _ in calls) == len(specs)
