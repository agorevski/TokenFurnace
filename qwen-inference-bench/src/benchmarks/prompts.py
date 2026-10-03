"""Deterministic synthetic prompt generation with tokenizer-assisted sizing."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import httpx

WORDS = """adaptive benchmark vector matrix scheduler kernel cache prefix decode prefill tensor memory latency throughput deterministic synthetic python function class request response quantum ember river copper lantern galaxy subtle robust concise elaborate tokenize detokenize context slot stream metric telemetry""".split()


def _cache_dir() -> Path:
    p = Path("results/cache/prompts")
    p.mkdir(parents=True, exist_ok=True)
    return p


def synthetic_text(seed: int, min_words: int, prefix: str = "") -> str:
    rng = random.Random(seed)
    parts = [prefix] if prefix else []
    while len(" ".join(parts).split()) < min_words:
        kind = rng.randrange(5)
        if kind == 0:
            parts.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 18))) + ".")
        elif kind == 1:
            name = rng.choice(WORDS) + "_" + str(rng.randrange(1000))
            parts.append(f"def {name}(items):\n    total = 0\n    for value in items:\n        total += (value * {rng.randrange(3, 17)}) % {rng.randrange(19, 97)}\n    return total\n")
        else:
            parts.append(f"Section {rng.randrange(1, 99)}: " + ", ".join(rng.choice(WORDS) for _ in range(rng.randint(10, 24))) + ".")
    return "\n".join(p for p in parts if p)


def _extract_tokens(data: Any) -> list[int]:
    if isinstance(data, dict):
        toks = data.get("tokens") or data.get("input_ids")
    else:
        toks = data
    if toks and isinstance(toks[0], list):
        toks = toks[0]
    return list(toks or [])


def _tokenize(client: httpx.Client, base_url: str, text: str, model: str | None = None) -> list[int]:
    url = base_url.rstrip("/") + "/tokenize"
    payloads = [{"content": text}, {"prompt": text}, {"model": model or "default", "prompt": text}]
    last = None
    for payload in payloads:
        try:
            r = client.post(url, json=payload, timeout=30)
            if r.status_code < 400:
                return _extract_tokens(r.json())
            last = r.text
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
    raise RuntimeError(f"tokenize failed: {last}")


def _detokenize(client: httpx.Client, base_url: str, tokens: list[int], model: str | None = None) -> str | None:
    url = base_url.rstrip("/") + "/detokenize"
    for payload in ({"tokens": tokens}, {"model": model or "default", "tokens": tokens}):
        try:
            r = client.post(url, json=payload, timeout=30)
            if r.status_code < 400:
                data = r.json()
                if isinstance(data, dict):
                    return data.get("content") or data.get("text") or data.get("prompt")
                if isinstance(data, str):
                    return data
        except Exception:
            continue
    return None


def _approx_prompt(n_tokens: int, seed: int, prefix: str) -> tuple[str, int]:
    text = synthetic_text(seed, max(1, int(n_tokens * 0.75)), prefix)
    return text, max(1, int(len(text.split()) * 1.33))


def build_prompt(base_url: str | None, n_tokens: int, seed: int = 0, prefix: str = "", model: str | None = None, cache_dir: Path | None = None) -> tuple[str, int]:
    key = hashlib.sha1(json.dumps({"base": base_url, "n": n_tokens, "seed": seed, "prefix": prefix, "model": model}, sort_keys=True).encode()).hexdigest()[:20]
    path = (cache_dir or _cache_dir()) / f"prompt-{n_tokens}-{seed}-{key}.json"
    if path.exists():
        data = json.loads(path.read_text())
        return data["text"], int(data["actual_tokens"])
    if not base_url:
        text, actual = _approx_prompt(n_tokens, seed, prefix)
    else:
        with httpx.Client() as client:
            text = synthetic_text(seed, max(64, int(n_tokens * 0.9)), prefix)
            toks = _tokenize(client, base_url, text, model)
            tries = 0
            while len(toks) < n_tokens and tries < 20:
                text += "\n" + synthetic_text(seed + 1000 + tries, max(32, int((n_tokens - len(toks)) * 0.9)), "")
                toks = _tokenize(client, base_url, text, model)
                tries += 1
            if len(toks) > n_tokens:
                detok = _detokenize(client, base_url, toks[:n_tokens], model)
                if detok is not None:
                    text = detok
                    toks = _tokenize(client, base_url, text, model)
                else:
                    lo, hi = 0, len(text)
                    best = text
                    best_n = len(toks)
                    for _ in range(24):
                        mid = (lo + hi) // 2
                        cand = text[:mid]
                        n = len(_tokenize(client, base_url, cand, model))
                        if n <= n_tokens:
                            best, best_n, lo = cand, n, mid + 1
                        else:
                            hi = mid - 1
                    text, toks = best, [0] * best_n
            actual = len(toks)
    path.write_text(json.dumps({"text": text, "actual_tokens": actual}, indent=2))
    return text, actual
