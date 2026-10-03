# Results

Measured results for Qwen3.8-27B Q4_K_M (GGUF) on 4× Quadro RTX 8000. Each GPU was power-limited to 200 W. Run `20261002T040100Z-6bf30696`.

## Committed

| Path | Contents |
|---|---|
| `report.md` | Full generated report: methodology, per-benchmark tables, per-workload recommendations, failures, reproducibility |
| `run_notes.md` | Run conditions and caveats (power cap, archived/excluded data, PD and speculative caveats) |
| `system_info.json` / `system_info.txt` | Hardware, driver/CUDA, topology, llama.cpp build, model path and hash |
| `engine_probes/` | Engine support probes; vLLM and SGLang reject the `qwen35` GGUF architecture |
| `aggregated/*.csv` | Per-benchmark aggregated rows for further analysis |
| `aggregated/ranking.json` | Per-category winners |

The serving configuration selected from these results is in [`../src/generated_best/README.md`](../src/generated_best/README.md).

## Kept local only (too large for git, see `../.gitignore`)

| Path | Approx. size | Contents |
|---|---|---|
| `raw/` | 8.8 GB | One JSON per measurement, with per-request samples and GPU telemetry |
| `aggregated/summary.json` | 10 GB | Full aggregation, including embedded samples |
| `pd_slots/` | 122 GB | KV-cache slot files written by disaggregated prefill/decode tests |
| `runs/`, `dev/`, `cache/`, `validation/` | ~2.7 GB | Run manifests, development experiments, prompt cache, validation runs |
| `archive_*` | ~3.1 GB | Excluded runs: 260 W runs, invalid prompt sizing, superseded measurements |
| `logs/`, `telemetry/` | — | Engine stdout/stderr and raw telemetry |

## Regenerate

```bash
.venv/bin/python -m src.cli report   # rebuilds aggregated/ and report.md from raw/
.venv/bin/python -m src.cli best     # rebuilds src/generated_best/
```

Both commands need the local `raw/` directory.
