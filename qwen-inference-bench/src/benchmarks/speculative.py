from __future__ import annotations

import asyncio
import json
import re
import socket
import statistics
import subprocess
import time
from dataclasses import replace, asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from src.benchmarks import RunContext, measure_with_telemetry
from src.benchmarks.prompts import build_prompt
from src.engines.base import Engine, EngineConfig
from src.engines.llama_cpp import LlamaCppEngine
from src.metrics.latency import summarize
from src.model import _read_exact, _read_str, _read_value, _unpack, read_gguf_metadata
from src.results import BenchmarkResult, STATUS_FAILED, STATUS_SKIPPED, STATUS_SUCCESS, STATUS_UNSUPPORTED
from src.runners.server import ServerHandle


@dataclass
class SpecOption:
    name: str
    mode: str
    flags: list[str] = field(default_factory=list)
    status: str = STATUS_SUCCESS
    reason: str | None = None
    draft_model: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _result(app_cfg: Any, engine_cfg: EngineConfig, ctx: Any, status: str, reason: str | None = None) -> BenchmarkResult:
    return BenchmarkResult(
        "speculative",
        engine_cfg.engine,
        getattr(ctx, "model_name", getattr(app_cfg.model, "name", "unknown")),
        list(engine_cfg.gpus),
        architecture="speculative",
        config_id=engine_cfg.config_id,
        config=engine_cfg.to_dict(),
        status=status,
        reason=reason,
        provenance=getattr(ctx, "provenance", {}),
    )


def _engine_settings(app_cfg: Any) -> dict[str, Any]:
    engines = getattr(app_cfg, "engines", {}) or {}
    return dict(engines.get("llama_cpp") or engines.get("llama.cpp") or {})


def _server_binary(app_cfg: Any, engine: Engine | None = None) -> str:
    if isinstance(engine, LlamaCppEngine):
        return engine.server_bin
    return str(_engine_settings(app_cfg).get("server_binary") or LlamaCppEngine().server_bin)


def _help_text(binary: str | Path) -> str:
    try:
        proc = subprocess.run([str(binary), "--help"], check=False, capture_output=True, text=True, timeout=30)
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def _parse_spec_types(help_text: str) -> list[str]:
    match = re.search(r"--spec-type\s+([^\n]+)", help_text)
    if not match:
        return []
    text = match.group(1).split(" ", 1)[0]
    return [x.strip() for x in text.split(",") if x.strip()]


def llama_help_support(binary: str | Path) -> dict[str, Any]:
    text = _help_text(binary).lower()
    spec_types = _parse_spec_types(text)
    return {
        "mtp": "draft-mtp" in spec_types or "mtp" in text or "nextn" in text,
        "ngram": any(x.startswith("ngram-") for x in spec_types) or "ngram" in text or "lookup" in text,
        "draft_model": "--spec-draft-model" in text or "--model-draft" in text or "-md," in text,
        "speculative": "--spec-type" in text or "speculative" in text,
        "spec_types": spec_types,
    }


def list_gguf_tensor_names(path: str | Path, contains: tuple[str, ...] | None = None, limit: int | None = None) -> list[str]:
    """Read GGUF tensor names without reading tensor data."""
    path = Path(path)
    names: list[str] = []
    needles = tuple(s.lower() for s in contains) if contains else None
    with path.open("rb") as f:
        if _read_exact(f, 4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _version = _unpack(f, "I")
        tensor_count = _unpack(f, "Q")
        kv_count = _unpack(f, "Q")
        for _ in range(kv_count):
            _key = _read_str(f)
            typ = _unpack(f, "I")
            _read_value(f, typ)
        for _ in range(tensor_count):
            name = _read_str(f)
            n_dims = _unpack(f, "I")
            for _ in range(n_dims):
                _unpack(f, "Q")
            _unpack(f, "I")
            _unpack(f, "Q")
            if needles is None or any(n in name.lower() for n in needles):
                names.append(name)
                if limit and len(names) >= limit:
                    break
    return names


def gguf_mtp_info(path: str | Path) -> dict[str, Any]:
    try:
        meta = read_gguf_metadata(path)
        md = meta.get("metadata", {})
        keys = {k: v for k, v in md.items() if "mtp" in k.lower() or "nextn" in k.lower()}
        tensors = list_gguf_tensor_names(path, ("mtp", "nextn", "draft"), limit=100)
        return {"has_mtp": bool(keys or tensors), "metadata_keys": keys, "tensor_names": tensors, "arch": meta.get("arch"), "vocab_size": len(md.get("tokenizer.ggml.tokens", [])) or None}
    except Exception as exc:  # noqa: BLE001
        return {"has_mtp": False, "error": str(exc)}


def scan_draft_models(roots: list[str | Path], target_arch: str | None = None, target_vocab: int | None = None, exclude: str | Path | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[Path] = set()
    exclude_path = Path(exclude).resolve() if exclude else None
    for root in roots:
        root_path = Path(root).expanduser()
        if not root_path.exists():
            continue
        for path in root_path.glob("**/*.gguf"):
            try:
                resolved = path.resolve()
                if resolved in seen or (exclude_path and resolved == exclude_path):
                    continue
                seen.add(resolved)
                if "qwen" not in path.name.lower() and "qwen" not in str(path.parent).lower():
                    continue
                meta = read_gguf_metadata(path)
                md = meta.get("metadata", {})
                arch = meta.get("arch")
                vocab = len(md.get("tokenizer.ggml.tokens", [])) or None
                if target_arch and arch != target_arch:
                    continue
                if target_vocab and vocab and int(vocab) != int(target_vocab):
                    continue
                out.append({"path": str(path), "arch": arch, "vocab_size": vocab, "size": meta.get("size"), "quant": meta.get("quant")})
            except Exception:
                continue
    return sorted(out, key=lambda x: int(x.get("size") or 0))


def detect_options(app_cfg: Any, engine: Engine | None = None) -> list[SpecOption]:
    """Detect speculative decoding modes that are usable or explain why not."""
    name = getattr(engine, "name", "llama.cpp" if engine is None else "")
    if name not in {"llama.cpp", "llama_cpp"}:
        return [SpecOption("unsupported-engine", "unsupported", status=STATUS_UNSUPPORTED, reason=f"{name} speculative detection is not implemented")]

    model_path = Path(getattr(getattr(app_cfg, "model", app_cfg), "path", ""))
    help_info = llama_help_support(_server_binary(app_cfg, engine))
    mtp = gguf_mtp_info(model_path) if model_path.exists() else {"has_mtp": False, "reason": "model path missing"}
    target_vocab = mtp.get("vocab_size")
    target_arch = mtp.get("arch")
    drafts = scan_draft_models(
        [Path("/home/algore/models"), Path("/home/algore/qwen-reasoning"), model_path.parent],
        target_arch=target_arch,
        target_vocab=target_vocab,
        exclude=model_path,
    )
    small_drafts = [d for d in drafts if int(d.get("size") or 0) < 8 * 1024**3]

    options: list[SpecOption] = []
    spec_types = set(help_info.get("spec_types") or [])
    if "draft-mtp" in spec_types and mtp.get("has_mtp"):
        options.append(SpecOption("mtp-self", "mtp", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"], metadata={"mtp": mtp, "help": help_info}))
    else:
        reason = "llama-server lacks --spec-type draft-mtp" if "draft-mtp" not in spec_types else "GGUF has no MTP/nextn tensor metadata"
        options.append(SpecOption("mtp-self", "mtp", status=STATUS_UNSUPPORTED, reason=reason, metadata={"mtp": mtp, "help": help_info}))

    ngram_type = next((t for t in ("ngram-mod", "ngram-map-k", "ngram-map-k4v", "ngram-cache", "ngram-simple") if t in spec_types), None)
    if ngram_type:
        flags = ["--spec-type", ngram_type]
        if ngram_type == "ngram-cache":
            # ngram-cache manages its own cache; unrelated ngram-mod knobs can
            # pessimize acceptance in this llama.cpp fork.
            pass
        elif ngram_type == "ngram-mod":
            flags += ["--spec-ngram-mod-n-max", "4", "--spec-ngram-mod-n-min", "1", "--spec-ngram-mod-n-match", "8"]
        else:
            prefix = f"--spec-{ngram_type}-"
            flags += [prefix + "size-n", "8", prefix + "size-m", "4", prefix + "min-hits", "1"]
        options.append(SpecOption(f"{ngram_type}", "ngram", flags, metadata={"help": help_info}))
    else:
        options.append(SpecOption("ngram", "ngram", status=STATUS_UNSUPPORTED, reason="llama-server lacks n-gram speculative types", metadata={"help": help_info}))

    if small_drafts and help_info.get("draft_model"):
        draft = small_drafts[0]
        options.append(SpecOption("draft-model", "draft-model", ["--spec-type", "draft-simple", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"], draft_model=draft["path"], metadata={"draft_candidates": drafts, "small_draft_candidates": small_drafts, "help": help_info}))
    else:
        reason = "no compatible small Qwen-vocab draft GGUF found" if not small_drafts else "llama-server lacks draft-model flags"
        options.append(SpecOption("draft-model", "draft-model", status=STATUS_UNSUPPORTED, reason=reason, metadata={"draft_candidates": drafts, "small_draft_candidates": small_drafts, "small_size_limit_bytes": 8 * 1024**3, "help": help_info}))
    return options


def _extract_sse(line: str) -> dict[str, Any] | str | None:
    line = line.strip()
    if not line or line.startswith(":"):
        return None
    if line.startswith("data:"):
        line = line[5:].strip()
    if line == "[DONE]":
        return "[DONE]"
    return json.loads(line)


async def _completion(base_url: str, prompt: str, max_tokens: int, tag: str, timeout: float = 900) -> dict[str, Any]:
    payload = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True, "cache_prompt": False}
    text_parts: list[str] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    ttft_ms: float | None = None
    prev_content: float | None = None
    itl: list[float] = []
    finish_reason: str | None = None
    start = time.perf_counter()
    error: str | None = None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", base_url.rstrip("/") + "/v1/completions", json=payload, timeout=timeout) as resp:
                resp.raise_for_status()
                async for raw in resp.aiter_lines():
                    parsed = _extract_sse(raw)
                    if parsed is None:
                        continue
                    if parsed == "[DONE]":
                        break
                    if not isinstance(parsed, dict):
                        continue
                    if isinstance(parsed.get("timings"), dict):
                        timings.update(parsed["timings"])
                    for key in ("tokens_predicted", "tokens_evaluated", "prompt_n", "prompt_ms", "prompt_per_second", "predicted_per_second", "draft_n", "draft_n_accepted", "n_drafted", "n_drafted_accepted"):
                        if key in parsed:
                            timings[key] = parsed[key]
                    if isinstance(parsed.get("usage"), dict):
                        usage.update(parsed["usage"])
                    choice = (parsed.get("choices") or [{}])[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    chunk = choice.get("text") or choice.get("delta", {}).get("content") or ""
                    if chunk:
                        now = time.perf_counter()
                        if ttft_ms is None:
                            ttft_ms = (now - start) * 1000
                        if prev_content is not None:
                            itl.append((now - prev_content) * 1000)
                        prev_content = now
                        text_parts.append(chunk)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    e2e_ms = (time.perf_counter() - start) * 1000
    return {
        "tag": tag,
        "text": "".join(text_parts),
        "ttft_ms": ttft_ms,
        "itl_ms": itl,
        "e2e_ms": e2e_ms,
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("tokens_evaluated") or timings.get("prompt_n"),
        "completion_tokens": usage.get("completion_tokens") or timings.get("tokens_predicted"),
        "finish_reason": finish_reason,
        "server_timings": timings,
        "error": error,
    }


def _spec_counts(samples: list[dict[str, Any]], logs: list[str] | None = None) -> dict[str, Any]:
    drafted = 0
    accepted = 0
    predicted = 0
    for sample in samples:
        timings = sample.get("server_timings") or {}
        predicted += int(sample.get("completion_tokens") or timings.get("tokens_predicted") or 0)
        d = timings.get("draft_n", timings.get("n_drafted"))
        a = timings.get("draft_n_accepted", timings.get("n_drafted_accepted"))
        if d is not None:
            drafted += int(float(d))
        if a is not None:
            accepted += int(float(a))
    if drafted == 0 and logs:
        text = "\n".join(Path(p).read_text(errors="replace")[-200000:] for p in logs if Path(p).exists())
        for d, a in re.findall(r"draft(?:ed)?[_ -]?n[^0-9]*(\d+).*?(?:accepted|accept)[_ -]?n?[^0-9]*(\d+)", text, flags=re.I | re.S):
            drafted += int(d)
            accepted += int(a)
    return {
        "draft_n": drafted or None,
        "draft_n_accepted": accepted or None,
        "acceptance_rate": (accepted / drafted) if drafted else None,
        "draft_tokens_per_step": (drafted / predicted) if drafted and predicted else None,
    }


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _mode_from_cfg(engine_cfg: EngineConfig) -> str:
    args = " ".join(engine_cfg.extra_args)
    if "draft-mtp" in args:
        return "mtp-self"
    if "ngram-" in args:
        match = re.search(r"ngram-[\w-]+", args)
        return match.group(0) if match else "ngram"
    if engine_cfg.draft_model or "draft-simple" in args:
        return "draft-model"
    return "baseline"


async def run(app_cfg: Any, engine_cfg: EngineConfig, ctx: RunContext, base_url: str | None = None) -> list[BenchmarkResult]:
    if engine_cfg.engine not in {"llama.cpp", "llama_cpp"}:
        return [_result(app_cfg, engine_cfg, ctx, STATUS_UNSUPPORTED, f"{engine_cfg.engine} speculative benchmark not implemented here")]
    if not base_url:
        return [_result(app_cfg, engine_cfg, ctx, STATUS_SKIPPED, "speculative.run requires an already-running server base_url")]

    reps = 3 if not ctx.quick else 1
    mode = _mode_from_cfg(engine_cfg)
    code_prefix = (
        "Repeat the following code block exactly. Continue only with copies of the block, no explanation.\n\n"
        "def stable_transform(value):\n"
        "    total = 0\n"
        "    for i in range(8):\n"
        "        total = (total + value + i) % 97\n"
        "    return total\n\n"
        "# copy below\n"
        "def stable_transform(value):\n"
        "    total = 0\n"
        "    for i in range(8):\n"
        "        total = (total + value + i) % 97\n"
        "    return total\n\n"
    )
    workloads = [(256, "synthetic-512", ""), (1024, "synthetic-512", ""), (256, "repetitive-code-512", code_prefix)]
    out: list[BenchmarkResult] = []
    for max_tokens, label, prefix in workloads:
        try:
            prompt, actual_prompt = build_prompt(base_url, 512, seed=777 if prefix else 42, prefix=prefix)
            samples: list[dict[str, Any]] = []
            tel_path = ctx.telemetry_dir / f"spec-{mode}-{label}-{max_tokens}-{int(time.time())}.jsonl"
            with measure_with_telemetry(list(engine_cfg.gpus), tel_path) as tel:
                for rep in range(reps):
                    samples.append(await _completion(base_url, prompt, max_tokens, f"{label}-rep{rep}", timeout=900))
            errors = [s["error"] for s in samples if s.get("error")]
            ok = [s for s in samples if not s.get("error")]
            rates = [(s.get("completion_tokens") or max_tokens) / (s["e2e_ms"] / 1000) for s in ok if s.get("e2e_ms")]
            ttft = [s["ttft_ms"] for s in ok if s.get("ttft_ms") is not None]
            itl = [v for s in ok for v in s.get("itl_ms", [])]
            e2e = [s["e2e_ms"] for s in ok]
            spec = _spec_counts(ok)
            telem = tel.summary() if tel and hasattr(tel, "summary") else {}
            common = dict(
                benchmark="speculative",
                engine=engine_cfg.engine,
                model=ctx.model_name,
                gpus=list(engine_cfg.gpus),
                architecture="speculative",
                config_id=engine_cfg.config_id,
                config=engine_cfg.to_dict(),
                provenance=ctx.provenance,
                prompt_tokens=actual_prompt,
                generation_tokens=max_tokens,
                repetitions=reps,
                workload={"prompt_tokens": actual_prompt, "max_tokens": max_tokens, "prompt_label": label, "spec_mode": mode, "ignore_eos": True},
            )
            status = STATUS_SUCCESS if ok and not errors else STATUS_FAILED
            out.append(
                BenchmarkResult(
                    **common,
                    status=status,
                    reason="; ".join(errors) if errors else None,
                    ttft_ms=_mean(ttft),
                    ttft_p50_ms=summarize(ttft).get("p50"),
                    ttft_p95_ms=summarize(ttft).get("p95"),
                    decode_tokens_per_second=_mean(rates),
                    aggregate_output_tokens_per_second=(sum((s.get("completion_tokens") or max_tokens) for s in ok) / (sum(e2e) / 1000) if e2e else None),
                    itl_p50_ms=summarize(itl).get("p50"),
                    itl_p95_ms=summarize(itl).get("p95"),
                    e2e_latency_p50_ms=summarize(e2e).get("p50"),
                    e2e_latency_p95_ms=summarize(e2e).get("p95"),
                    stats={"decode_tokens_per_second": summarize(rates), "ttft_ms": summarize(ttft), "itl_ms": summarize(itl), "e2e_ms": summarize(e2e)},
                    samples={"requests": samples},
                    gpu_utilization=telem.get("gpu_utilization"),
                    vram_gb=telem.get("vram_gb"),
                    power_w=telem.get("power_w"),
                    telemetry_file=str(tel_path),
                    extra={"speculative": spec, "mode": mode, "telemetry": telem},
                )
            )
        except Exception as exc:  # noqa: BLE001
            res = _result(app_cfg, engine_cfg, ctx, STATUS_FAILED, str(exc))
            res.workload = {"max_tokens": max_tokens, "prompt_label": label, "spec_mode": mode}
            out.append(res)
    return out


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _next_port(start: int = 18400, end: int = 18499) -> int:
    for port in range(start, end + 1):
        if _port_available(port):
            return port
    raise RuntimeError(f"no free port in {start}-{end}")


def _clone_cfg(base: EngineConfig, *, option: SpecOption | None, port: int) -> EngineConfig:
    data = base.to_dict()
    data.pop("config_id", None)
    data["port"] = port
    data["role"] = option.name if option else "baseline"
    data["extra_args"] = list(option.flags if option else [])
    data["draft_model"] = option.draft_model if option else None
    return EngineConfig(**data)


def _save_dev_results(app_cfg: Any, results: list[BenchmarkResult]) -> None:
    out_dir = Path(getattr(getattr(app_cfg, "bench", app_cfg), "results_dir", "results")) / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        stamp = int(time.time() * 1000)
        name = f"spec_{result.extra.get('mode', 'unknown')}_{result.workload.get('prompt_label', 'na')}_{result.generation_tokens or 'na'}_{stamp}.json"
        (out_dir / name).write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")


def _attach_correctness(results: list[BenchmarkResult]) -> None:
    baseline: dict[tuple[str, int], str] = {}
    for r in results:
        if r.extra.get("mode") != "baseline":
            continue
        reqs = r.samples.get("requests") or []
        if reqs:
            baseline[(r.workload.get("prompt_label"), int(r.generation_tokens or 0))] = reqs[0].get("text", "")
            r.extra["correctness"] = {"greedy_identical_to_baseline": True, "baseline": True}
    for r in results:
        if r.extra.get("mode") == "baseline":
            continue
        key = (r.workload.get("prompt_label"), int(r.generation_tokens or 0))
        base = baseline.get(key)
        reqs = r.samples.get("requests") or []
        text = reqs[0].get("text", "") if reqs else ""
        if base is not None:
            r.extra["correctness"] = {"greedy_identical_to_baseline": text == base, "diverged": text != base}


def _attach_speedups(results: list[BenchmarkResult]) -> None:
    baseline: dict[tuple[str, int], float] = {}
    for r in results:
        if r.extra.get("mode") == "baseline" and r.decode_tokens_per_second:
            baseline[(r.workload.get("prompt_label"), int(r.generation_tokens or 0))] = float(r.decode_tokens_per_second)
    for r in results:
        if r.extra.get("mode") == "baseline":
            r.extra["speedup_vs_baseline"] = 1.0
            continue
        base = baseline.get((r.workload.get("prompt_label"), int(r.generation_tokens or 0)))
        if base and r.decode_tokens_per_second:
            r.extra["speedup_vs_baseline"] = float(r.decode_tokens_per_second) / base


def run_all(app_cfg: Any, ctx: RunContext, engine: Engine, model_path: str | Path, gpus: list[int], tuned: EngineConfig | None = None) -> list[BenchmarkResult]:
    """Launch baseline and supported speculative llama-server configs and save dev results."""
    if getattr(engine, "name", "") not in {"llama.cpp", "llama_cpp"}:
        cfg = EngineConfig(engine=getattr(engine, "name", "unknown"), gpus=gpus)
        return [_result(app_cfg, cfg, ctx, STATUS_UNSUPPORTED, "run_all currently supports llama.cpp only")]

    opts = detect_options(app_cfg, engine)
    unsupported: list[BenchmarkResult] = []
    base_cfg = EngineConfig(
        engine="llama.cpp",
        gpus=list(gpus),
        ctx_size=2048,
        batch_size=1024,
        ubatch_size=512,
        flash_attn=True,
        split_mode="none" if len(gpus) == 1 else "layer",
        tensor_split=None if len(gpus) == 1 else [1.0 for _ in gpus],
        parallel=1,
        port=18400,
        prefix_cache=False,
    )
    if tuned is not None:
        # Measure speculation on the tuned serving winner (same split/batch), single slot, small ctx.
        base_cfg = replace(base_cfg, gpus=list(tuned.gpus), split_mode=tuned.split_mode, tensor_split=tuned.tensor_split, batch_size=int(tuned.batch_size), ubatch_size=int(tuned.ubatch_size), flash_attn=bool(tuned.flash_attn), ctx_size=max(base_cfg.ctx_size, 4096))
    for opt in opts:
        if opt.status != STATUS_SUCCESS:
            res = _result(app_cfg, base_cfg, ctx, opt.status, opt.reason)
            res.extra = {"option": opt.to_dict()}
            unsupported.append(res)

    all_results: list[BenchmarkResult] = []
    runnable = [None] + [o for o in opts if o.status == STATUS_SUCCESS]
    for opt in runnable:
        cfg = _clone_cfg(base_cfg, option=opt, port=_next_port())
        log_dir = Path(ctx.log_dir) / f"spec-{cfg.role}-{cfg.port}"
        try:
            with ServerHandle(engine, cfg, str(model_path), log_dir, startup_timeout_s=900) as server:
                measured = asyncio.run(run(app_cfg, cfg, ctx, server.base_url))
                for r in measured:
                    r.log_files = list(server.log_files)
                    if opt:
                        counts = _spec_counts([x for x in (r.samples.get("requests") or []) if not x.get("error")], server.log_files)
                        r.extra["speculative"].update({k: v for k, v in counts.items() if v is not None})
                        r.extra["option"] = opt.to_dict()
                all_results.extend(measured)
        except Exception as exc:  # noqa: BLE001
            res = _result(app_cfg, cfg, ctx, STATUS_FAILED, str(exc))
            res.extra = {"mode": opt.name if opt else "baseline", "option": opt.to_dict() if opt else None}
            all_results.append(res)

    all_results.extend(unsupported)
    _attach_correctness(all_results)
    _attach_speedups(all_results)
    _save_dev_results(app_cfg, all_results)
    return all_results
