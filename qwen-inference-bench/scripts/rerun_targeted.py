"""Re-measure selected pieces of an existing optimizer run without repeating every stage.

Used after fixing a measurement bug: archive the invalid raw results first, then run e.g.

    .venv/bin/python scripts/rerun_targeted.py RUN_ID --replicas --pd B,C --speculative

Results are appended to results/raw with the original run_id; provenance for the rerun is
written to results/runs/RUN_ID/manifest.rerunN.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.engines import create_engine  # noqa: E402
from src.optimizer import Optimizer  # noqa: E402
from src.system import collect_provenance  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("--replicas", action="store_true", help="re-measure replica levels below the replica count")
    ap.add_argument("--pd", default="", help="comma-separated disaggregation configs to re-run, e.g. B,C")
    ap.add_argument("--speculative", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    opt = Optimizer(cfg, run_id=args.run_id)
    if not (opt.run_dir / "state.json").exists():
        print(f"unknown run {args.run_id}", file=sys.stderr)
        return 2
    opt.provenance = collect_provenance(cfg)
    opt.provenance["run_id"] = opt.run_id
    opt.provenance["command_line"] = sys.argv
    n = len(list(opt.run_dir.glob("manifest.rerun*.json"))) + 1
    (opt.run_dir / f"manifest.rerun{n}.json").write_text(json.dumps({"run_id": opt.run_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "args": vars(args), "provenance": opt.provenance}, indent=2, default=str), encoding="utf-8")

    if args.replicas:
        levels = list(cfg.bench.concurrency_levels or [1, 2, 4, 8, 16, 32])
        max_level = max(levels)
        engine = create_engine("llama.cpp", cfg)
        opt._log_event("rerun_replicas", {"levels": "below replica count"})
        opt._run_replicas(engine, max_level, archs=["2x2gpu_replicas"], levels=[lv for lv in levels if lv < 2])
        opt._run_replicas(engine, max_level, archs=["4x1gpu_replicas"], levels=[lv for lv in levels if lv < 4])
    if args.pd:
        names = tuple(x.strip() for x in args.pd.split(",") if x.strip())
        opt._log_event("rerun_disaggregated", {"names": names})
        opt._run_disaggregated(None, names=names)
    if args.speculative:
        opt._log_event("rerun_speculative", {})
        opt._run_speculative(None)
    opt._log_event("rerun_done", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
