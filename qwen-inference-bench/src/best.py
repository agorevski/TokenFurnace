"""Generate a runnable package for the best measured serving configuration."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from src.engines.base import EngineConfig
from src.reporting.aggregate import aggregate_results
from src.reporting.ranking import rank_results

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def _choose_winner(ranking: dict[str, Any], profile: str, preferred_metric: str | None = None) -> dict[str, Any] | None:
    profiles = ranking.get("workload_profiles") or {}
    wins = profiles.get(profile) or []
    if preferred_metric:
        for w in wins:
            if w.get("metric") == preferred_metric or w.get("name") == preferred_metric:
                return w
    return wins[0] if wins else None


def _find_row(summary: dict[str, Any], winner: dict[str, Any] | None) -> dict[str, Any] | None:
    if not winner:
        return None
    for row in summary.get("rows", []):
        if row.get("config_id") == winner.get("config_id") and row.get("latest_run_id") == winner.get("latest_run_id"):
            return row
    for row in summary.get("rows", []):
        if row.get("config_id") == winner.get("config_id"):
            return row
    return None


def _binary_for(row: dict[str, Any], app_cfg: Any) -> str | None:
    engine = (row.get("engine") or "").replace(".", "_")
    engines = getattr(app_cfg, "engines", {}) if app_cfg is not None else {}
    settings = engines.get(engine) or engines.get(row.get("engine")) or {}
    return settings.get("server_binary") or settings.get("python") or settings.get("binary")


def _model_path(row: dict[str, Any], app_cfg: Any) -> str | None:
    model = getattr(app_cfg, "model", None) if app_cfg is not None else None
    path = getattr(model, "path", None) if model is not None else None
    return str(path) if path else None


def _server_py() -> str:
    return r'''from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

try:
    import uvicorn
except Exception:  # noqa: BLE001
    uvicorn = None
try:
    from src.runners.process import ManagedProcess
except Exception:  # noqa: BLE001
    ManagedProcess = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cmd_for_process(proc_cfg: dict[str, Any], config_path: Path) -> list[str]:
    cmd = list(proc_cfg.get("command") or [])
    if cmd:
        return [str(x) for x in cmd]
    binary = proc_cfg.get("binary_path")
    model = proc_cfg.get("model_path")
    flags = proc_cfg.get("server_flags") or []
    if not binary:
        raise RuntimeError(f"No binary_path or command for process {proc_cfg.get('name')}")
    return [str(binary), "--model", str(model), "--port", str(proc_cfg.get("port"))] + [str(x) for x in flags]


def _health(url: str, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    last = None
    with httpx.Client(timeout=2.0) as client:
        while time.time() < deadline:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return
                last = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001
                last = str(exc)
            time.sleep(0.5)
    raise RuntimeError(f"health check failed for {url}: {last}")


def _start_processes(cfg: dict[str, Any], dry_run: bool) -> list[Any]:
    children = []
    for proc_cfg in cfg.get("engine_processes", []):
        cmd = _cmd_for_process(proc_cfg, Path(cfg.get("config_path", "config.yaml")))
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in (proc_cfg.get("env") or {}).items()})
        gpus = proc_cfg.get("gpus") or cfg.get("gpus") or []
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        print(" ".join(cmd))
        if dry_run:
            continue
        if ManagedProcess is not None:
            child = ManagedProcess(
                command=cmd,
                log_dir=PROJECT_ROOT / "results" / "logs" / "generated_best",
                name=str(proc_cfg.get("name") or "engine"),
                env=env,
                cwd=PROJECT_ROOT,
            ).start()
        else:
            child = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, start_new_session=True)
        children.append(child)
    try:
        for proc_cfg in ([] if dry_run else cfg.get("engine_processes", [])):
            _health(f"http://127.0.0.1:{proc_cfg.get('port')}{proc_cfg.get('health_path', '/health')}", float(proc_cfg.get("startup_timeout_s", 900)))
    except Exception:
        _terminate(children)
        raise
    return children


def _terminate(children: list[Any]) -> None:
    for child in children:
        if hasattr(child, "terminate") and child.__class__.__name__ == "ManagedProcess":
            child.terminate()
            continue
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.time() + 10
    for child in children:
        while child.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--profile", default=None, help="profile name from config.yaml (default: default_profile)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args(argv)
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text())
    cfg["config_path"] = str(config_path)
    profiles = cfg.get("profiles") or {}
    name = args.profile or cfg.get("default_profile")
    if profiles:
        if name not in profiles:
            raise SystemExit(f"unknown profile {name!r}; available: {', '.join(profiles)}")
        cfg = dict(cfg, engine_processes=profiles[name]["engine_processes"], router=profiles[name]["router"])
        print(f"# profile: {name} - {profiles[name].get('description')}")
    children = _start_processes(cfg, args.dry_run)
    if args.dry_run:
        return 0
    if uvicorn is None:
        _terminate(children)
        raise RuntimeError("uvicorn is required to run the generated router")
    try:
        from src.generated_best.router import create_app
        app = create_app(cfg.get("router", {}))
        uvicorn.run(app, host=args.host, port=args.port or int(cfg.get("router", {}).get("port", 18080)))
    finally:
        _terminate(children)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _router_py() -> str:
    return '''"""Generated router configuration shim."""
from __future__ import annotations

from pathlib import Path
import yaml

from src.router.router import create_app as _create_app

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def create_app(router_cfg: dict | None = None):
    cfg = {} if router_cfg else dict(load_config().get("router", {}))
    if router_cfg:
        cfg.update(router_cfg)
    if "monolithic_url" not in cfg:
        upstreams = cfg.get("upstreams") or []
        mono = next((u for u in upstreams if u.get("role") == "monolithic"), upstreams[0] if upstreams else None)
        if mono:
            cfg["monolithic_url"] = mono.get("base_url")
    allowed = {"monolithic_url", "monolithic_urls", "slots_per_upstream", "pd_prefill_url", "pd_decode_url", "alternate_url", "thresholds", "slot_save_path"}
    cfg = {k: v for k, v in cfg.items() if k in allowed and v is not None}
    return _create_app(cfg)
'''


_REPLICA_RE = re.compile(r"^(\d+)x(\d+)gpu_replicas$")
INTERACTIVE_MIN_CTX = 32768
_PERCENTILE_LOWER = ("ttft_p95_ms", "itl_p95_ms", "e2e_latency_p95_ms")


def _replica_layout(row: dict[str, Any]) -> list[list[int]] | None:
    """Return per-replica GPU sets for an ``NxKgpu_replicas`` row."""
    m = _REPLICA_RE.match(str(row.get("architecture") or ""))
    if not m:
        return None
    n, k = int(m.group(1)), int(m.group(2))
    replica_cfgs = (row.get("extra") or {}).get("replica_configs")
    if replica_cfgs:
        return [list(c.get("gpus") or []) for c in replica_cfgs]
    gpus = list(row.get("gpus") or [])
    if len(gpus) != n * k:
        return None
    return [gpus[i * k:(i + 1) * k] for i in range(n)]


def _engine_configs(row: dict[str, Any]) -> list[EngineConfig]:
    """Reconstruct the exact measured engine configs (one per process) for a result row."""
    base = dict(row.get("config") or {})
    base.pop("config_id", None)
    fields = EngineConfig.__dataclass_fields__
    base = {k: v for k, v in base.items() if k in fields}
    base.setdefault("engine", row.get("engine") or "llama.cpp")
    base.setdefault("gpus", list(row.get("gpus") or []))
    replica_cfgs = (row.get("extra") or {}).get("replica_configs")
    if replica_cfgs:
        return [EngineConfig(**{k: v for k, v in c.items() if k in fields}) for c in replica_cfgs]
    layout = _replica_layout(row)
    if layout:
        # Replica rows store the merged pool config: ctx/parallel are summed over replicas.
        n = len(layout)
        out = []
        for gpus in layout:
            c = dict(base, gpus=gpus, ctx_size=int(base.get("ctx_size", 0)) // n, parallel=max(1, int(base.get("parallel", 1)) // n))
            if len(gpus) == 1:
                c["split_mode"] = "layer"
                c["tensor_split"] = None
            out.append(EngineConfig(**c))
        return out
    return [EngineConfig(**base)]


def _processes_for(row: dict[str, Any], app_cfg: Any, base_port: int, name: str) -> list[dict[str, Any]]:
    from src.engines.llama_cpp import LlamaCppEngine

    model_path = _model_path(row, app_cfg) or row.get("model")
    binary = _binary_for(row, app_cfg)
    engine = LlamaCppEngine(server_bin=binary) if binary else LlamaCppEngine()
    procs = []
    for i, cfg in enumerate(_engine_configs(row)):
        cfg.port = base_port + i
        cfg.role = "monolithic"
        if (row.get("engine") or "llama.cpp") != "llama.cpp":
            raise RuntimeError(f"generated serving supports llama.cpp rows only, got {row.get('engine')}")
        cmd = engine.server_command(cfg, str(model_path))
        procs.append({
            "name": f"{name}-{i}",
            "engine": row.get("engine"),
            "gpus": list(cfg.gpus),
            "port": cfg.port,
            "health_path": "/health",
            "startup_timeout_s": 900,
            "parallel": cfg.parallel,
            "command": cmd,
            "env": dict(cfg.env or {}),
        })
    return procs


def _metric_snapshot(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    keys = ("concurrency", "prompt_tokens", "generation_tokens", "aggregate_output_tokens_per_second", "decode_tokens_per_second", "prompt_tokens_per_second", "ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "e2e_latency_p95_ms")
    return {"benchmark": row.get("benchmark"), "architecture": row.get("architecture"), "config_id": row.get("config_id"), "gpus": row.get("gpus"), "run_ids": row.get("run_ids"), **{k: row.get(k) for k in keys if row.get(k) is not None}}


def _arch_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("architecture")), str(row.get("config_id")))


def select_mixed_production(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pick the mixed-workload serving layout without a weighted score.

    Uses the two highest concurrency levels that at least two layouts completed
    successfully. At each level, the best value of aggregate output tok/s
    (higher), p95 TTFT, p95 ITL and p95 end-to-end latency (lower) is a
    category win. The layout with the most category wins is chosen; ties go to
    higher aggregate throughput at the highest level. Returns the chosen layout's
    rows (all levels) and an explanation with the per-category winners.
    """
    mixed = [r for r in rows if r.get("benchmark") == "mixed" and r.get("status") == "success" and r.get("concurrency")]
    by_level: dict[int, dict[tuple[str, str], dict[str, Any]]] = {}
    for r in mixed:
        by_level.setdefault(int(r["concurrency"]), {})[_arch_key(r)] = r
    levels = sorted((lvl for lvl, rs in by_level.items() if len(rs) >= 2), reverse=True)[:2]
    if not levels:
        return [], {"rule": "no mixed level with >=2 successful layouts"}
    wins: dict[tuple[str, str], int] = {}
    categories = []
    for lvl in levels:
        cands = by_level[lvl]
        for metric, higher in (("aggregate_output_tokens_per_second", True), *((m, False) for m in _PERCENTILE_LOWER)):
            vals = {k: r.get(metric) for k, r in cands.items() if r.get(metric) is not None}
            if not vals:
                continue
            best = (max if higher else min)(vals, key=lambda k: vals[k])
            wins[best] = wins.get(best, 0) + 1
            categories.append({"concurrency": lvl, "metric": metric, "winner": best[0], "value": vals[best]})
    top = levels[0]
    chosen = max(wins, key=lambda k: (wins[k], (by_level[top].get(k) or {}).get("aggregate_output_tokens_per_second") or 0.0))
    chosen_rows = sorted((r for r in mixed if _arch_key(r) == chosen), key=lambda r: int(r["concurrency"]))
    explanation = {
        "rule": "most category wins (agg output tok/s, p95 TTFT, p95 ITL, p95 e2e) at the two highest concurrency levels with >=2 successful layouts; tie -> throughput at highest level",
        "levels": levels,
        "wins": {f"{a} [{c}]": n for (a, c), n in sorted(wins.items(), key=lambda kv: -kv[1])},
        "categories": categories,
        "chosen": {"architecture": chosen[0], "config_id": chosen[1]},
    }
    return chosen_rows, explanation


def _best_row(rows: list[dict[str, Any]], pred: Any, metric: str, higher: bool = True) -> dict[str, Any] | None:
    cands = [r for r in rows if r.get("status") == "success" and pred(r) and r.get(metric) is not None]
    if not cands:
        return None
    return (max if higher else min)(cands, key=lambda r: r[metric])


def select_profiles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic per-workload selections shared by ``generate_best`` and the report."""
    mixed_rows, mixed_expl = select_mixed_production(rows)
    # Interactive single stream: highest measured API decode tok/s without speculation,
    # restricted to configs whose measured served context is usable for real requests.
    interactive = _best_row(rows, lambda r: r.get("benchmark") == "decode" and r.get("architecture") == "monolithic" and (r.get("concurrency") in (None, 1)) and int((r.get("config") or {}).get("ctx_size") or 0) >= INTERACTIVE_MIN_CTX, "decode_tokens_per_second")
    # Opt-in speculative profile: fastest measured MTP/ngram row (single stream only).
    spec = _best_row(rows, lambda r: r.get("benchmark") == "speculative" and (r.get("extra") or {}).get("mode") not in (None, "baseline"), "decode_tokens_per_second")
    spec_base = None
    if spec:
        spec_base = _best_row(rows, lambda r: r.get("benchmark") == "speculative" and (r.get("extra") or {}).get("mode") == "baseline" and r.get("gpus") == spec.get("gpus") and r.get("generation_tokens") == spec.get("generation_tokens"), "decode_tokens_per_second")
    return {"mixed_rows": mixed_rows, "mixed_selection": mixed_expl, "interactive": interactive, "speculative": spec, "speculative_baseline": spec_base}


def _router_cfg(procs: list[dict[str, Any]], port: int, thresholds: dict[str, Any]) -> dict[str, Any]:
    urls = [f"http://127.0.0.1:{p['port']}" for p in procs]
    return {
        "port": port,
        "monolithic_urls": urls,
        "slots_per_upstream": procs[0].get("parallel") if procs else None,
        "thresholds": thresholds,
        "latency_logging": True,
    }


def generate_best(results_dir: str | Path, out_dir: str | Path = PROJECT_ROOT / "src" / "generated_best", app_cfg: Any = None) -> dict[str, Any]:
    """Generate ``src/generated_best`` from successful measured benchmark results."""
    results_dir = Path(results_dir)
    summary = aggregate_results(results_dir)
    rows = summary.get("rows", [])
    success_rows = [r for r in rows if r.get("status") == "success"]
    if not success_rows:
        raise RuntimeError("Cannot generate best configuration: no successful measured results were found")
    ranking = _load_json(results_dir / "aggregated" / "ranking.json") or rank_results(summary, out_path=results_dir / "aggregated" / "ranking.json")
    thresholds = dict(getattr(getattr(app_cfg, "bench", None), "router_thresholds", {}) or {}) if app_cfg is not None else {}

    sel = select_profiles(rows)
    mixed_rows, mixed_expl = sel["mixed_rows"], sel["mixed_selection"]
    if mixed_rows:
        default_row = mixed_rows[-1]
    else:
        default_w = _choose_winner(ranking, "mixed_production", "mixed_aggregate_throughput") or ranking.get("best_overall_engineering_tradeoff")
        default_row = _find_row(summary, default_w) or success_rows[0]
        mixed_rows = [default_row]
    interactive_row, spec_row, spec_base = sel["interactive"], sel["speculative"], sel["speculative_baseline"]

    profiles: dict[str, Any] = {}
    profiles["mixed_production"] = {
        "description": f"Measured mixed-workload winner: {default_row.get('architecture')} on GPUs {default_row.get('gpus')}",
        "source": _metric_snapshot(default_row),
        "measured_by_concurrency": [_metric_snapshot(r) for r in mixed_rows],
        "selection": mixed_expl,
        "engine_processes": _processes_for(default_row, app_cfg, 18081, "mixed"),
    }
    if interactive_row:
        profiles["interactive"] = {
            "description": f"Fastest measured single-stream decode without speculation ({interactive_row.get('architecture')} GPUs {interactive_row.get('gpus')})",
            "source": _metric_snapshot(interactive_row),
            "engine_processes": _processes_for(interactive_row, app_cfg, 18091, "interactive"),
        }
    if spec_row:
        profiles["interactive_speculative"] = {
            "description": "Opt-in: fastest measured speculative decode (single stream only; not measured under concurrency; "
                           f"measured with -c {(spec_row.get('config') or {}).get('ctx_size')}, larger contexts unmeasured). "
                           "Greedy output was observed to diverge from the non-speculative baseline on one prompt; validate before production.",
            "source": _metric_snapshot(spec_row) | {"mode": (spec_row.get("extra") or {}).get("mode")},
            "baseline": _metric_snapshot(spec_base),
            "engine_processes": _processes_for(spec_row, app_cfg, 18095, "spec"),
        }
    for prof in profiles.values():
        prof["router"] = _router_cfg(prof["engine_processes"], 18080, thresholds)

    cfg = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git_commit(),
        "provenance": {
            "result_run_ids": sorted({rid for prof in profiles.values() for rid in ((prof.get("source") or {}).get("run_ids") or [])}),
            "source_results_dir": str(results_dir),
            "model_sha": default_row.get("provenance_model_sha"),
        },
        "default_profile": "mixed_production",
        "engine": default_row.get("engine"),
        "config_id": default_row.get("config_id"),
        "architecture": default_row.get("architecture"),
        "gpus": default_row.get("gpus") or [],
        # Top-level copies of the default profile keep older tooling working.
        "engine_processes": profiles["mixed_production"]["engine_processes"],
        "router": profiles["mixed_production"]["router"],
        "profiles": profiles,
        "not_selected": {
            "pd_disaggregated": "PD (slot save/restore) rows were slower than monolithic at every measured level; see results/report.md",
        },
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, width=200), encoding="utf-8")
    (out_dir / "README.md").write_text(_readme(cfg), encoding="utf-8")
    (out_dir / "server.py").write_text(_server_py(), encoding="utf-8")
    (out_dir / "router.py").write_text(_router_py(), encoding="utf-8")
    (out_dir / "__init__.py").write_text("\"\"\"Generated best serving package.\"\"\"\n", encoding="utf-8")
    start = "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")/../..\"\nexec .venv/bin/python -m src.generated_best.server \"$@\"\n"
    start_path = out_dir / "start.sh"
    start_path.write_text(start, encoding="utf-8")
    start_path.chmod(0o755)
    return cfg


def _fmt(v: Any, unit: str = "", scale: float = 1.0, nd: int = 1) -> str:
    return "—" if v is None else f"{float(v) / scale:.{nd}f}{unit}"


def _readme(cfg: dict[str, Any]) -> str:
    lines = [
        "# Generated best Qwen3 serving configuration",
        "",
        f"Generated {cfg['generated_at']} from measured results only (run ids: {', '.join(cfg['provenance']['result_run_ids'])}).",
        f"Model SHA-256: `{cfg['provenance'].get('model_sha')}`.",
        "",
        "## Start",
        "",
        "```bash",
        "./src/generated_best/start.sh --dry-run            # print engine commands",
        "./src/generated_best/start.sh                      # default profile (mixed_production)",
        "./src/generated_best/start.sh --profile interactive",
        "```",
        "",
        "The server launches each llama-server process pinned with `CUDA_VISIBLE_DEVICES`, waits for `/health`,",
        "then serves an OpenAI-compatible router on port 18080: `/v1/completions`, `/v1/chat/completions`",
        "(streaming supported), `/v1/models`, `/health`, `/metrics`. Requests are balanced across replicas by",
        "least in-flight requests, with prefix-hash affinity for long prompts so llama.cpp prompt caching stays effective.",
        "",
        "## Profiles",
        "",
    ]
    for name, prof in cfg["profiles"].items():
        src = prof.get("source") or {}
        lines += [f"### `{name}`" + (" (default)" if name == cfg["default_profile"] else ""), "", prof["description"], ""]
        for p in prof["engine_processes"]:
            lines.append(f"- `{p['name']}` GPUs {p['gpus']} port {p['port']}: `{' '.join(map(str, p['command'][1:]))}`")
        lines.append("")
        if name == "mixed_production":
            lines += ["| Concurrency | Agg output tok/s | p95 TTFT | p95 ITL | p95 e2e |", "|---:|---:|---:|---:|---:|"]
            for r in prof.get("measured_by_concurrency") or []:
                lines.append(f"| {r.get('concurrency')} | {_fmt(r.get('aggregate_output_tokens_per_second'))} | {_fmt(r.get('ttft_p95_ms'), ' s', 1000)} | {_fmt(r.get('itl_p95_ms'), ' ms', 1, 0)} | {_fmt(r.get('e2e_latency_p95_ms'), ' s', 1000)} |")
            sel = prof.get("selection") or {}
            lines += ["", f"Selection rule: {sel.get('rule')}. Category wins: {sel.get('wins')}.", ""]
        else:
            lines.append(f"Measured decode: {_fmt(src.get('decode_tokens_per_second'), ' tok/s')} ({src.get('prompt_tokens')}-token prompt, {src.get('generation_tokens')} output tokens), TTFT p50 {_fmt(src.get('ttft_p50_ms'), ' ms', 1, 0)}, p95 ITL {_fmt(src.get('itl_p95_ms'), ' ms')}, p99 ITL {_fmt(src.get('itl_p99_ms'), ' ms')}.")
            base = prof.get("baseline")
            if base:
                lines.append(f"Same-config non-speculative baseline: {_fmt(base.get('decode_tokens_per_second'), ' tok/s')}.")
            lines.append("")
    lines += ["See `results/report.md` for every measurement, failure and caveat (all at a 200 W per-GPU power limit)."]
    return "\n".join(lines) + "\n"


__all__ = ["generate_best"]
