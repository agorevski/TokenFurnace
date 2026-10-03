"""Markdown report generation for measured benchmark results."""
from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.reporting.aggregate import METRIC_FIELDS, aggregate_results
from src.reporting.ranking import rank_results

SUCCESS = "success"
MARKER_BENCHMARKS = {"api_baseline"}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _load_json_any(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, list):
        return ",".join(str(v) for v in value)
    return str(value)


def _short(text: Any, limit: int = 200) -> str:
    if text is None:
        return "—"
    s = re.sub(r"\s+", " ", str(text)).strip()
    return s if len(s) <= limit else s[: max(0, limit - 1)] + "…"


def _metric(row: dict[str, Any], metric: str) -> tuple[Any, Any, Any]:
    m = (row.get("metrics") or {}).get(metric) or {}
    return row.get(metric, m.get("mean")), row.get(f"{metric}_stdev", m.get("stdev")), row.get(f"{metric}_n", m.get("n"))


def _has_table_metric(row: dict[str, Any], metrics: Iterable[str]) -> bool:
    return row.get("benchmark") not in MARKER_BENCHMARKS and any(_metric(row, m)[0] is not None for m in metrics)


def _fmt_metric(row: dict[str, Any], metric: str) -> str:
    val, sd, n = _metric(row, metric)
    if val is None:
        return "—"
    base = _fmt(val)
    # Unknown stdev is explicitly unknown. Do not fabricate ±0 for singleton groups.
    if sd is None:
        return f"{base} (n={_fmt(n, 0)})" if n else base
    return f"{base} ± {_fmt(sd)} (n={_fmt(n, 0)})" if n else f"{base} ± {_fmt(sd)}"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "not measured"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(c) for c in row) + " |")
    return "\n".join(lines)


def _metric_table(rows: list[dict[str, Any]], metrics: list[str], *, limit: int = 30, extra_cols: list[tuple[str, str]] | None = None) -> str:
    rows = [r for r in rows if r.get("status") == SUCCESS and _has_table_metric(r, metrics)]
    if not rows:
        return "not measured"
    headers = ["engine", "config", "arch", "gpus", "prompt", "gen", "conc", "reps"]
    if extra_cols:
        headers.extend(h for h, _ in extra_cols)
    headers.extend(metrics)
    body = []
    for row in rows[:limit]:
        cells = [row.get("engine"), row.get("config_id"), row.get("architecture"), _fmt(row.get("gpus")), row.get("prompt_tokens"), row.get("generation_tokens"), row.get("concurrency"), row.get("repetitions") or row.get("sample_count")]
        for _, key in extra_cols or []:
            cells.append(_extra_value(row, key))
        cells.extend(_fmt_metric(row, m) for m in metrics)
        body.append(cells)
    return _md_table(headers, body)


def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body.strip()}\n"


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def _command_stdout(system: dict[str, Any] | None, key: str) -> str:
    cmd = ((system or {}).get("commands") or {}).get(key) or {}
    return str(cmd.get("stdout") or "")


def _cmd_text(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("stdout") or value.get("stderr") or value.get("version") or "")
    return str(value or "")


def _hardware_section(system: dict[str, Any] | None) -> str:
    if system is None:
        return "results/system_info.json was not found; not measured."
    smi = _command_stdout(system, "nvidia_smi_L") or _command_stdout(system, "nvidia_smi")
    driver = None; cuda = None
    text = _command_stdout(system, "nvidia_smi")
    md = re.search(r"Driver Version:\s*([0-9.]+)", text)
    mc = re.search(r"CUDA Version:\s*([0-9.]+)", text)
    driver = md.group(1) if md else None
    cuda = mc.group(1) if mc else None
    gpus = []
    for line in smi.splitlines():
        m = re.search(r"GPU (\d+):\s*(.*?)\s*\(", line)
        if m:
            gpus.append([m.group(1), m.group(2), "49152 MiB" if "RTX 8000" in m.group(2) else "—"])
    cpu = _command_stdout(system, "lscpu")
    cpu_model = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name:")), "—")
    rows = [["OS", system.get("os")], ["Kernel", system.get("kernel")], ["CPU", cpu_model], ["Driver", driver], ["CUDA driver API", cuda]]
    text = _md_table(["item", "value"], rows)
    if gpus:
        text += "\n\n" + _md_table(["GPU", "name", "memory"], gpus)
    return text


def _software_section(system: dict[str, Any] | None, probes_dir: Path) -> str:
    if system is None:
        return "results/system_info.json was not found; not measured."
    nvcc = _command_stdout(system, "nvcc_version").splitlines()[-1] if _command_stdout(system, "nvcc_version") else "—"
    llama = system.get("llama_cpp") or {}
    server_version = _cmd_text(llama.get("server_version"))
    commit = _cmd_text(llama.get("git_commit")).strip()
    rows = [
        ["Python", f"{(system.get('python') or {}).get('version')} at {(system.get('python') or {}).get('executable')}"],
        ["nvcc", nvcc],
        ["llama.cpp", f"{llama.get('dir')} commit {commit or '—'}; {server_version.splitlines()[0] if server_version else '—'}"],
    ]
    flags = (llama.get("cmake_cache") or {}) if isinstance(llama.get("cmake_cache"), dict) else {}
    if flags and all(isinstance(v, dict) for v in flags.values()):
        flags = next((v for k, v in flags.items() if "peer2048" in k), next(iter(flags.values())))
    flag_text = ", ".join(f"{k.split(':', 1)[0]}={v}" for k, v in flags.items() if k.startswith("GGML_CUDA") or k.startswith("CMAKE_CUDA_ARCHITECTURES")) or "—"
    rows.append(["llama.cpp CUDA flags", flag_text])
    for name in ("vllm", "sglang"):
        probe = _load_json(probes_dir / f"{name}.json") or {}
        base = system.get(name)
        if isinstance(base, list):
            versions = "; ".join(f"{x.get('vllm_version')} py {x.get('python_version', '').split()[0]} at {x.get('python')}" for x in base)
        elif isinstance(base, dict):
            versions = f"{base.get('version') or base.get('error')} py {str(base.get('python_version') or '').split()[0]} at {base.get('python')}"
        else:
            versions = "—"
        status = "supported" if probe.get("supported") else ("unsupported" if probe else "not probed")
        reason = probe.get("reason") or (((probe.get("probe") or {}).get("probe") or {}).get("reason"))
        rows.append([name, f"{versions}; probe {status}: {_short(reason)}"])
    return _md_table(["component", "version / status"], rows)


def _model_section(system: dict[str, Any] | None) -> str:
    if system is None:
        return "results/system_info.json was not found; not measured."
    models = system.get("models") or {}
    configured = models.get("configured") or {}
    discovered = models.get("discovered_qwen_gguf") or []
    model = configured if configured.get("path") else (discovered[0] if discovered else {})
    gguf = model.get("gguf") or model.get("metadata") or {}
    md = gguf.get("metadata") or {}
    rows = [
        ["path", model.get("path")],
        ["size", model.get("size") or gguf.get("size")],
        ["partial sha256 (64MiB)", model.get("partial_sha256_64MiB")],
        ["quant", model.get("quant") or gguf.get("quant") or md.get("general.file_type")],
        ["architecture", model.get("arch") or gguf.get("arch") or md.get("general.architecture")],
        ["GGUF context", gguf.get("ctx_length") or md.get("qwen35.context_length") or md.get("qwen3.context_length") or md.get("qwen.context_length") or md.get("llama.context_length")],
        ["GGUF layers", gguf.get("n_layers") or md.get("qwen35.block_count") or md.get("qwen3.block_count") or md.get("qwen.block_count") or md.get("llama.block_count")],
    ]
    return _md_table(["field", "value"], rows)


def _topology_section(system: dict[str, Any] | None) -> str:
    if system is None:
        return "results/system_info.json was not found; not measured."
    topo = _command_stdout(system, "topo_m") or ((system.get("topology") or {}).get("stdout") if isinstance(system.get("topology"), dict) else "")
    pairs = []
    matrix = []
    for line in topo.splitlines():
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        if clean.startswith("GPU") and "\t" in clean:
            parts = [p.strip() for p in clean.split("\t") if p.strip()]
            if parts and parts[0].startswith("GPU") and not (len(parts) > 1 and parts[1] == "GPU1"):
                matrix.append(parts[:5])
    for row in matrix:
        if not re.match(r"GPU\d+", row[0]):
            continue
        i = int(row[0][3:])
        for j, link in enumerate(row[1:5]):
            if j > i and link.startswith("NV"):
                pairs.append(f"({i},{j}) {link}")
    text = _md_table(["row", "GPU0", "GPU1", "GPU2", "GPU3"], matrix) if matrix else "topology matrix unavailable"
    text += f"\n\nNVLink pairs: {', '.join(pairs) if pairs else 'none detected'}."
    return text


def _winner_line(win: dict[str, Any] | None) -> list[Any] | None:
    if not win:
        return None
    runner = (win.get("runner_ups") or [{}])[0]
    margin = win.get("margin_percent")
    distinguishable = "yes" if win.get("statistically_distinguishable") else "no/unknown"
    return [win.get("name"), win.get("metric"), win.get("config_id"), _fmt(win.get("value")), runner.get("config_id", "—"), _fmt(margin), distinguishable]


def _ranking_section(ranking: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    cats = ranking.get("categories") or {}
    wanted = ["fastest_ttft", "long_context_common_prefill", "fastest_decode_single_stream", "best_p95_itl", "best_p99_itl", "best_aggregate_throughput", "best_concurrency"]
    rows = []
    for key in wanted:
        line = _winner_line(cats.get(key))
        if line:
            rows.append(line)
    for key, win in (cats.get("fastest_prefill_by_length") or {}).items():
        line = _winner_line(win)
        if line:
            line[0] = f"prefill {key} tokens"
            rows.append(line)
    body = _md_table(["category", "metric", "winner", "value", "runner-up", "margin %", "distinguishable"], rows)
    profile_rows = []
    for profile, wins in (ranking.get("workload_profiles") or {}).items():
        for win in wins or []:
            profile_rows.append([profile, win.get("name"), win.get("config_id"), _fmt(win.get("value")), win.get("metric")])
    body += "\n\n### Workload profile winners\n\n" + _md_table(["profile", "category", "winner", "value", "metric"], profile_rows)
    trade = ranking.get("best_overall_engineering_tradeoff")
    if trade:
        row = next((r for r in summary_rows if r.get("config_id") == trade.get("config_id")), {})
        flags = row.get("config") or {}
        cited = []
        for m in ("ttft_p95_ms", "itl_p95_ms", "decode_tokens_per_second", "aggregate_output_tokens_per_second", "prompt_tokens_per_second"):
            if row.get(m) is not None:
                cited.append(f"{m}={_fmt(row.get(m))}")
        body += "\n\n### Best overall engineering tradeoff (single-instance Pareto view)\n\n"
        body += "Pareto front over uniform-prompt rows only; for deployment use the per-workload selections above.\n\n"
        body += (trade.get("explanation") or f"Selected {trade.get('config_id')} from measured winners.")
        body += f"\n\nRecommended configuration `{trade.get('config_id')}` uses engine `{row.get('engine')}`, GPUs `{_fmt(row.get('gpus'))}`, split `{flags.get('split_mode')}`, tensor split `{flags.get('tensor_split')}`, batch `{flags.get('batch_size')}`, ubatch `{flags.get('ubatch_size')}`, flash attention `{flags.get('flash_attn')}`. Measured numbers: {', '.join(cited) or 'see tables below'}."
    else:
        body += "\n\nNo successful measured result supports an overall recommendation yet."
    return body


def _extra_value(row: dict[str, Any], dotted: str) -> Any:
    cur: Any = row
    for part in dotted.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    if isinstance(cur, dict):
        return json.dumps(cur, sort_keys=True)[:180]
    if isinstance(cur, list):
        return json.dumps(cur, sort_keys=True)[:180]
    return cur


def _pivot_scaling(rows: list[dict[str, Any]]) -> str:
    valid = [r for r in rows if r.get("status") == SUCCESS and r.get("benchmark") not in MARKER_BENCHMARKS]
    by_cfg: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in valid:
        key = (tuple(r.get("gpus") or []), (r.get("config") or {}).get("split_mode"), r.get("config_id"))
        item = by_cfg.setdefault(key, {"gpu_count": r.get("gpu_count"), "gpus": r.get("gpus"), "split": (r.get("config") or {}).get("split_mode"), "config": r.get("config_id")})
        if r.get("benchmark") == "native_prefill" and r.get("prompt_tokens") == 512:
            item["native_pp512"] = r.get("prompt_tokens_per_second")
        if r.get("benchmark") == "native_prefill" and r.get("prompt_tokens") == 4096:
            item["native_pp4096"] = r.get("prompt_tokens_per_second")
        if r.get("benchmark") == "native_decode" and (r.get("generation_tokens") in (128, None, 512)):
            item["native_tg128"] = r.get("decode_tokens_per_second")
        if r.get("benchmark") == "prefill" and r.get("prompt_tokens") in (8192, 8000, 8191):
            item["api_ttft_8k"] = r.get("ttft_ms") or r.get("ttft_p95_ms")
        if r.get("benchmark") == "decode":
            if r.get("prompt_tokens") in (8192, 8000, 8191):
                item["api_ttft_8k"] = r.get("ttft_ms") or r.get("ttft_p95_ms")
            item["api_decode"] = r.get("decode_tokens_per_second")
    items = list(by_cfg.values())
    metrics = ["native_pp512", "native_pp4096", "native_tg128", "api_ttft_8k", "api_decode"]
    baselines: dict[str, float] = {}
    for m in metrics:
        one = [x for x in items if x.get("gpu_count") == 1 and x.get(m) not in (None, 0)]
        if one:
            baselines[m] = float(one[0][m])
    def cell(item: dict[str, Any], metric: str, lower_better: bool = False) -> str:
        v = item.get(metric)
        if v is None:
            return "—"
        base = baselines.get(metric)
        if base:
            speed = (base / float(v)) if lower_better else (float(v) / base)
            return f"{_fmt(v)} ({speed:.2f}×)"
        return _fmt(v)
    table_rows = []
    for item in sorted(items, key=lambda x: (x.get("gpu_count") or 0, str(x.get("gpus")))):
        if not any(item.get(m) is not None for m in metrics):
            continue
        table_rows.append([item.get("gpu_count"), _fmt(item.get("gpus")), item.get("split"), item.get("config"), cell(item, "native_pp512"), cell(item, "native_pp4096"), cell(item, "native_tg128"), cell(item, "api_ttft_8k", True), cell(item, "api_decode")])
    text = "Speedup is metric / matching 1-GPU metric; for latency (API TTFT@8K), speedup is 1-GPU latency / metric. Baselines are matched by measured metric when present.\n\n"
    text += _md_table(["GPU count", "gpus", "split", "config", "native pp512 tok/s", "native pp4096 tok/s", "native tg128 tok/s", "API TTFT@8K ms", "API decode tok/s"], table_rows)
    return text


def _disagg_section(rows: list[dict[str, Any]], status_rows: list[dict[str, Any]]) -> str:
    body = _metric_table(rows, ["aggregate_output_tokens_per_second", "ttft_p95_ms", "itl_p95_ms", "requests_per_second"], extra_cols=[("config", "extra.disaggregation_config"), ("restore_ms", "stats.restore_ms.mean"), ("transfer_bytes", "stats.transfer_bytes.mean")])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        w = r.get("workload") or {}
        key = json.dumps({"conc": r.get("concurrency"), "classes": w.get("classes")}, sort_keys=True, default=str)
        groups[key].append(r)
    verdicts = []
    for group in groups.values():
        named = {str(_extra_value(r, "extra.disaggregation_config") or r.get("architecture")): r for r in group if r.get("status") == SUCCESS}
        mono = next((r for n, r in named.items() if n.startswith("A") or r.get("architecture") == "monolithic"), None)
        for name, r in named.items():
            if r is mono:
                continue
            base = mono.get("aggregate_output_tokens_per_second") if mono else None
            cur = r.get("aggregate_output_tokens_per_second")
            verdicts.append([r.get("concurrency"), name, _fmt(cur), _fmt(base), "helped" if base and cur and cur > base else "did not help / inconclusive"])
    if verdicts:
        body += "\n\nComparison of A vs B vs C under identical workload (higher aggregate output tok/s is better):\n\n" + _md_table(["concurrency", "config", "output tok/s", "A/monolithic tok/s", "verdict"], verdicts)
    elif not rows:
        body = f"not measured: {_status_reason(status_rows, 'disaggregated')}"
    return body


def _speculative_section(rows: list[dict[str, Any]], status_rows: list[dict[str, Any]]) -> str:
    body = _metric_table(rows, ["decode_tokens_per_second", "aggregate_output_tokens_per_second", "itl_p95_ms"], extra_cols=[("mode", "extra.mode"), ("acceptance", "extra.speculative.acceptance_rate"), ("speedup", "extra.speedup_vs_baseline")])
    flags = []
    for r in rows:
        corr = (r.get("extra") or {}).get("correctness") or {}
        if corr.get("diverged") or corr.get("greedy_identical_to_baseline") is False:
            flags.append([r.get("config_id"), r.get("workload", {}).get("prompt_label"), r.get("generation_tokens"), "greedy output diverged"])
    if flags:
        body += "\n\n" + _md_table(["config", "prompt", "gen", "correctness flag"], flags)
    elif not rows:
        body = f"not measured: {_status_reason(status_rows, 'speculative')}"
    return body


def _status_reason(status_rows: list[dict[str, Any]], benchmark: str) -> str:
    reasons = [r.get("reason") for r in status_rows if (benchmark == "all" or r.get("benchmark") == benchmark) and r.get("reason")]
    return "; ".join(dict.fromkeys(_short(r) for r in reasons)) or "no matching records were present"


def _status_table(status_rows: list[dict[str, Any]]) -> str:
    rows = []
    for r in status_rows:
        logs = r.get("log_files") or []
        log_text = ", ".join(f"`{p}`" for p in logs[:2]) if logs else "—"
        rows.append([r.get("benchmark"), r.get("engine"), r.get("config_id"), r.get("status"), _short(r.get("reason")), log_text])
    return _md_table(["benchmark", "engine", "config", "status", "reason", "logs"], rows) if rows else "No failed, unsupported, or skipped tests recorded."


def _repro_section(results_dir: Path, summary: dict[str, Any], system: dict[str, Any] | None) -> str:
    run_ids = sorted({rid for r in summary.get("rows", []) for rid in (r.get("run_ids") or []) if rid})
    manifests = sorted(str(p) for p in (results_dir / "runs").glob("*/manifest.json"))
    commit = _git_commit()
    if system:
        prov_commit = (((system.get("repo") or {}).get("commit") or {}).get("stdout"))
        commit = (prov_commit or commit or "").strip() or commit
    lines = [
        "- Discover: `.venv/bin/python -m src.cli discover`",
        "- Quick benchmark: `.venv/bin/python -m src.cli benchmark --quick`",
        "- Full benchmark: `.venv/bin/python -m src.cli benchmark --all`",
        "- Report: `.venv/bin/python -m src.cli report`",
        "- Best: `.venv/bin/python -m src.cli best`",
        "- Serve generated best: `.venv/bin/python -m src.cli serve -- --config src/generated_best/config.yaml`",
        f"- Git commit: `{commit or 'unknown'}`",
        f"- Run IDs: {', '.join(f'`{x}`' for x in run_ids) if run_ids else '—'}",
        f"- Config snapshot / manifests: {', '.join(f'`{x}`' for x in manifests) if manifests else '`results/runs/<run_id>/manifest.json` not present'}",
        "- Raw evidence: `results/raw/*.json`; aggregated CSV/JSON: `results/aggregated/`.",
    ]
    return "\n".join(lines)


def _engine_probe_status(probes_dir: Path) -> str:
    rows = []
    for p in sorted(probes_dir.glob("*.json")):
        d = _load_json(p) or {}
        if p.name.endswith("_probe_run.json"):
            status = "healthy" if d.get("healthy") else "failed"
            reason = d.get("error") or f"returncode={d.get('returncode')} elapsed={d.get('elapsed_s')}s"
        else:
            status = "supported" if d.get("supported") else ("available" if d.get("available") else "unsupported")
            reason = d.get("reason") or (((d.get("probe") or {}).get("probe") or {}).get("reason"))
        rows.append([p.name, status, _short(reason), f"`{p}`"])
    return _md_table(["probe", "status", "reason", "file"], rows)


def _workload_recommendations(rows: list[dict[str, Any]]) -> str:
    from src.best import select_profiles

    sel = select_profiles(rows)
    out = ["These are the selections `python -m src.cli best` writes to `src/generated_best/` (no weighted score).", ""]
    mixed = sel["mixed_rows"]
    if mixed:
        m = mixed[-1]
        out.append(f"**Mixed production (default profile):** `{m.get('architecture')}` (`{m.get('config_id')}`). Rule: {sel['mixed_selection'].get('rule')}. Category wins: {sel['mixed_selection'].get('wins')}.")
        out.append("")
        out.append(_md_table(["concurrency", "agg output tok/s", "p95 TTFT ms", "p95 ITL ms", "p95 e2e ms"], [[r.get("concurrency"), _fmt(r.get("aggregate_output_tokens_per_second")), _fmt(r.get("ttft_p95_ms")), _fmt(r.get("itl_p95_ms")), _fmt(r.get("e2e_latency_p95_ms"))] for r in mixed]))
        out.append("")
        cats = sel["mixed_selection"].get("categories") or []
        if cats:
            out.append(_md_table(["concurrency", "metric", "winner", "value"], [[c["concurrency"], c["metric"], c["winner"], _fmt(c["value"])] for c in cats]))
            out.append("")
    i = sel["interactive"]
    if i:
        out.append(f"**Interactive single stream:** `{i.get('config_id')}` GPUs {_fmt(i.get('gpus'))}: decode {_fmt(i.get('decode_tokens_per_second'))} tok/s ({i.get('prompt_tokens')}-token prompt, {i.get('generation_tokens')} output), TTFT p50 {_fmt(i.get('ttft_p50_ms'))} ms, ITL p95/p99 {_fmt(i.get('itl_p95_ms'))}/{_fmt(i.get('itl_p99_ms'))} ms (served context >= 32768 required).")
        out.append("")
    sp, base = sel["speculative"], sel["speculative_baseline"]
    if sp:
        out.append(f"**Opt-in speculative:** `{sp.get('config_id')}` mode `{(sp.get('extra') or {}).get('mode')}`: {_fmt(sp.get('decode_tokens_per_second'))} tok/s vs same-config baseline {_fmt((base or {}).get('decode_tokens_per_second'))} tok/s ({sp.get('generation_tokens')} output tokens, single stream). Not measured under concurrency; see the correctness flags in the Speculative decoding section.")
    return "\n".join(out)


def generate_report(results_dir: str | Path, out_path: str | Path | None = None) -> str:
    """Generate ``results/report.md`` from aggregate/ranking/system-info inputs."""
    results_dir = Path(results_dir)
    out_path = Path(out_path) if out_path else results_dir / "report.md"
    summary_path = results_dir / "aggregated" / "summary.json"
    summary = _load_json(summary_path) or aggregate_results(results_dir)
    ranking_path = results_dir / "aggregated" / "ranking.json"
    ranking = _load_json(ranking_path) or rank_results(summary, out_path=ranking_path)
    system = _load_json(results_dir / "system_info.json")
    rows = [r for r in summary.get("rows", []) if r.get("status") == SUCCESS and r.get("benchmark") not in MARKER_BENCHMARKS]
    status_rows = summary.get("status", [])

    def bench(name: str) -> list[dict[str, Any]]:
        return [r for r in rows if r.get("benchmark") == name]

    parts = ["# Qwen3 Multi-GPU Inference Benchmark Report\n"]
    parts.append(_section("Benchmark methodology", "Raw `BenchmarkResult` JSON files under `results/raw` are grouped by benchmark, engine, config, architecture, GPU set, prompt length, generation length, concurrency, and mode (e.g. prefix cache on/off). Percentile columns (p50/p95/p99) are per-request percentiles within a run. Repeated successful result groups are shown as mean ± measured stdev; when a group has one raw result, per-repetition stats embedded in that result are used and the repetition count is shown. `api_baseline` marker rows are excluded from metric tables. Native llama-bench kernel measurements are reported separately from API/server measurements."))
    notes = results_dir / "run_notes.md"
    if notes.exists():
        parts.append(_section("Run conditions and caveats", notes.read_text(encoding="utf-8").strip()))
    parts.append(_section("Recommended configuration by workload (measured)", _workload_recommendations(rows)))
    parts.append(_section("Ranking and winners", _ranking_section(ranking, rows)))
    parts.append(_section("Hardware", _hardware_section(system)))
    parts.append(_section("Software versions and engine probes", _software_section(system, results_dir / "engine_probes") + "\n\n" + _engine_probe_status(results_dir / "engine_probes")))
    parts.append(_section("Model", _model_section(system)))
    parts.append(_section("GPU topology", _topology_section(system)))
    parts.append(_section("Native llama-bench prefill (kernel-level)", _metric_table(bench("native_prefill"), ["prompt_tokens_per_second"])))
    parts.append(_section("Native llama-bench decode (kernel-level)", _metric_table(bench("native_decode"), ["decode_tokens_per_second"])))
    parts.append(_section("API/server prefill", _metric_table(bench("prefill"), ["prompt_tokens_per_second", "ttft_ms", "ttft_p95_ms"])))
    parts.append(_section("Decode results (API/server)", _metric_table(bench("decode"), ["decode_tokens_per_second", "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "ttft_p95_ms"])))
    parts.append(_section("GPU scaling", _pivot_scaling(rows) + f"\n\nCSV: `{results_dir / 'aggregated' / 'scaling.csv'}`"))
    parts.append(_section("Concurrency", _metric_table(bench("concurrency"), ["aggregate_output_tokens_per_second", "requests_per_second", "ttft_p95_ms", "itl_p95_ms", "e2e_latency_p95_ms"])))
    parts.append(_section("Mixed production workload", _metric_table(bench("mixed"), ["aggregate_output_tokens_per_second", "requests_per_second", "ttft_p95_ms", "itl_p95_ms", "e2e_latency_p95_ms"], extra_cols=[("classes", "workload.classes"), ("per_class", "extra.per_class")])))
    parts.append(_section("Prefix caching", _metric_table(bench("prefix_cache"), ["ttft_ms", "ttft_p50_ms", "ttft_p95_ms"], extra_cols=[("mode", "extra.mode"), ("hit_rate", "extra.cache_hit_rate_mean"), ("prefill_prompt_n", "extra.prefill_timings.prompt_n"), ("slot_save_ms", "extra.save_ms"), ("slot_restore_ms", "extra.restore_ms"), ("slot_bytes", "extra.transfer_bytes")]) + "\n\nRows with mode `—` are the persistent-KV test (llama.cpp slot save to disk + restore into another server), measured on a short prompt (`prefill_prompt_n`); they are not the 16K shared-prefix workload." if bench("prefix_cache") else f"not measured: {_status_reason(status_rows, 'prefix_cache')}"))
    parts.append(_section("Disaggregated serving", _disagg_section(bench("disaggregated"), status_rows)))
    parts.append(_section("Speculative decoding", _speculative_section(bench("speculative"), status_rows)))
    engine_rows = [r for r in rows if r.get("benchmark") in {"prefill", "decode", "concurrency", "mixed"}]
    parts.append(_section("Engine comparison (API/server only)", _metric_table(engine_rows, ["ttft_p95_ms", "decode_tokens_per_second", "aggregate_output_tokens_per_second"])))
    parts.append(_section("Resource utilization", _metric_table(rows, ["gpu_utilization_mean", "vram_gb_peak_total"])))
    parts.append(_section("Unsupported/failed/skipped tests with reasons", _status_table(status_rows)))
    parts.append(_section("Reproducibility", _repro_section(results_dir, summary, system)))
    text = "\n".join(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def main(results_dir: str | Path = "results") -> str:
    return generate_report(results_dir)
