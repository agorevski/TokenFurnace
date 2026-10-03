from __future__ import annotations

import argparse
import json
import logging
import runpy
import sys
from pathlib import Path

from src.config import load_config
from src.optimizer import format_plan, generate_plan, parse_stages, run_benchmark
from src.system import collect_system_info, system_info_text

log = logging.getLogger(__name__)


def cmd_discover(args: argparse.Namespace) -> int:
    cfg = load_config()
    out_dir = Path(args.output_dir) if args.output_dir else cfg.bench.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    info = collect_system_info()
    json_path = out_dir / "system_info.json"
    txt_path = out_dir / "system_info.txt"
    json_path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    txt_path.write_text(system_info_text(info), encoding="utf-8")
    print(f"wrote {json_path}")
    print(f"wrote {txt_path}")
    return 0


def _engines_from_args(args: argparse.Namespace) -> list[str]:
    return [args.engine]


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config()
    stages = parse_stages(args.stages)
    # Workload switches narrow the staged plan when --all/--quick are not provided.
    if stages is None and not args.all and not args.quick:
        requested = []
        if args.prefill or args.scaling:
            requested.append(4)
        if args.decode:
            requested.append(5)
        if args.concurrency or args.mixed:
            requested.append(6)
        if args.prefix_cache:
            requested.append(7)
        if args.disaggregated:
            requested.append(8)
        if args.speculative:
            requested.append(9)
        if requested:
            stages = [1, 2, 3, *requested, 10]
        else:
            stages = [1, 2, 3, 10]
    engines = _engines_from_args(args)
    if args.gpus:
        overrides = [[int(x) for x in args.gpus.split(",") if x.strip()]]
        cfg.bench.quick["gpus"] = overrides
    quick = bool(args.quick)
    if args.dry_run:
        plan = generate_plan(cfg, quick=quick, engines=engines, stages=stages, max_minutes=args.max_minutes)
        print(format_plan(plan))
        # Still create manifest/run.log for reproducibility of every CLI run.
        run_benchmark(cfg, quick=quick, engines=engines, stages=stages, dry_run=True, max_minutes=args.max_minutes, run_id=plan.run_id, command_line=["python", "-m", "src.cli", *sys.argv[1:]])
        return 0
    plan = run_benchmark(cfg, quick=quick, engines=engines, stages=stages, dry_run=False, max_minutes=args.max_minutes, run_id=args.resume, command_line=["python", "-m", "src.cli", *sys.argv[1:]])
    print(format_plan(plan))
    if quick:
        _print_quick_table(cfg.bench.results_dir, plan.run_id)
    return 0


def _print_quick_table(results_dir: Path, run_id: str) -> None:
    path = Path(results_dir) / "aggregated" / "summary.json"
    if not path.exists():
        return
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    rows = [r for r in summary.get("rows", []) if run_id in (r.get("run_ids") or []) and r.get("status") == "success"]
    if not rows:
        print("Quick preliminary comparison: not measured")
        return
    print("\nQuick preliminary comparison")
    print("| config | gpus | split | prefill tok/s | decode tok/s | output tok/s |")
    print("|---|---|---|---:|---:|---:|")
    best: dict[str, dict[str, object]] = {}
    for row in rows:
        cfg = str(row.get("config_id"))
        cur = best.setdefault(cfg, {"gpus": row.get("gpus"), "split": (row.get("config") or {}).get("split_mode"), "prefill": None, "decode": None, "output": None})
        if row.get("prompt_tokens_per_second") is not None:
            cur["prefill"] = max(float(cur["prefill"] or 0), float(row["prompt_tokens_per_second"]))
        if row.get("decode_tokens_per_second") is not None:
            cur["decode"] = max(float(cur["decode"] or 0), float(row["decode_tokens_per_second"]))
        if row.get("aggregate_output_tokens_per_second") is not None:
            cur["output"] = max(float(cur["output"] or 0), float(row["aggregate_output_tokens_per_second"]))
    def fmt(x: object) -> str:
        return "—" if x in (None, 0) else f"{float(x):.2f}"
    for cfg, data in sorted(best.items()):
        print(f"| {cfg} | {data['gpus']} | {data['split'] or ''} | {fmt(data['prefill'])} | {fmt(data['decode'])} | {fmt(data['output'])} |")


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config()
    results_dir = Path(args.results_dir) if args.results_dir else cfg.bench.results_dir
    from src.reporting.aggregate import aggregate_results
    from src.reporting.ranking import rank_results
    from src.reporting.report import generate_report

    summary = aggregate_results(results_dir)
    ranking = rank_results(summary, out_path=results_dir / "aggregated" / "ranking.json")
    text = generate_report(results_dir)
    print(f"aggregated {summary.get('raw_count', 0)} raw results into {results_dir / 'aggregated'}")
    if not summary.get("rows"):
        print("not measured: no raw BenchmarkResult files were found")
    else:
        print(f"report written to {results_dir / 'report.md'}")
        if not ranking.get("best_overall_engineering_tradeoff"):
            print("no measured recommendation available yet")
    return 0


def cmd_best(args: argparse.Namespace) -> int:
    cfg = load_config()
    from src.best import generate_best
    results_dir = Path(args.results_dir) if args.results_dir else cfg.bench.results_dir
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "generated_best"
    generated = generate_best(results_dir, out_dir=out_dir, app_cfg=cfg)
    print(f"generated {out_dir} from {generated.get('config_id')}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    # Pass-through wrapper around generated_best.server. Preserve remaining args exactly.
    sys.argv = ["python -m src.generated_best.server", *args.server_args]
    runpy.run_module("src.generated_best.server", run_name="__main__")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("discover", help="collect host, model, and engine discovery information")
    p.add_argument("--output-dir", default=None)

    b = sub.add_parser("benchmark", help="run or plan staged benchmarks")
    b.add_argument("--engine", choices=["llama.cpp", "vllm", "sglang"], default="llama.cpp")
    b.add_argument("--all", action="store_true", help="run the full staged optimizer (1-11)")
    b.add_argument("--quick", action="store_true", help="5-15 minute smoke benchmark plan")
    b.add_argument("--prefill", action="store_true")
    b.add_argument("--decode", action="store_true")
    b.add_argument("--concurrency", action="store_true")
    b.add_argument("--mixed", action="store_true")
    b.add_argument("--prefix-cache", action="store_true")
    b.add_argument("--disaggregated", action="store_true")
    b.add_argument("--speculative", action="store_true")
    b.add_argument("--scaling", action="store_true")
    b.add_argument("--gpus", default=None, help="comma-separated physical GPU set, e.g. 2,3")
    b.add_argument("--stages", default=None, help="stage list/ranges such as 1-3,8")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--resume", default=None, metavar="RUN_ID", help="continue an existing run; stages already marked done are skipped")
    b.add_argument("--max-minutes", type=float, default=None)

    r = sub.add_parser("report", help="aggregate raw results, rank, and write report.md")
    r.add_argument("--results-dir", default=None)

    best = sub.add_parser("best", help="generate src/generated_best from measured results")
    best.add_argument("--results-dir", default=None)
    best.add_argument("--out-dir", default=None)

    serve = sub.add_parser("serve", help="run src.generated_best server; remaining args pass through")
    serve.add_argument("server_args", nargs=argparse.REMAINDER)
    return parser


DISPATCH = {"discover": cmd_discover, "benchmark": cmd_benchmark, "report": cmd_report, "best": cmd_best, "serve": cmd_serve}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if "serve" in argv:
        args, unknown = parser.parse_known_args(argv)
        if getattr(args, "command", None) == "serve" and unknown:
            args.server_args = [*(getattr(args, "server_args", []) or []), *unknown]
    else:
        args = parser.parse_args(argv)
    if getattr(args, "server_args", None) and args.server_args[0] == "--":
        args.server_args = args.server_args[1:]
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO), format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    return DISPATCH[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
