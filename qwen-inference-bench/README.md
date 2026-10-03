# qwen-inference-bench

Benchmark and serving harness for the local Qwen3.8 27B GGUF target on the 4x Quadro RTX 8000 workstation.  It measures llama.cpp configurations across GPU subsets, split modes, prefill/decode behavior, concurrency, prefix caching, disaggregated prefill/decode, and speculative decoding.  It also records enough provenance to explain and reproduce every result.

See `results/report.md` for the measured recommendation.

## Purpose

This project answers practical serving questions for one model artifact:

- Which physical GPU set and llama.cpp split mode should serve this GGUF?
- How do prefill, decode, mixed workloads, prefix caching, and concurrency differ?
- Are disaggregated prefill/decode or speculative decoding helpful on this host?
- Which measured configuration should be packaged as an OpenAI-compatible local serving stack?

The harness intentionally ranks by workload category rather than inventing a single global score.  Interactive latency, batch throughput, long-context behavior, mixed production load, and memory efficiency can favor different configurations.

## Layout

```text
config/
  benchmark.yaml        Benchmark dimensions, timeouts, quick mode, workload classes, router thresholds.
  hardware.yaml         Static host topology hints: 4 GPUs, preferred GPU 3 and NVLink pair 2,3.
  models.yaml           Target GGUF model path, size, quantization, and family.
scripts/
  discover_system.sh    Convenience wrapper for discovery plus selected system command captures.
  benchmark_all.sh      Runs `python -m src.cli benchmark --all`.
  benchmark_llama.sh    llama.cpp-oriented benchmark wrapper.
  benchmark_vllm.sh     vLLM probe/benchmark helper.
  benchmark_sglang.sh   SGLang probe/benchmark helper.
  setup_sglang.sh       Optional SGLang venv installer at `venvs/sglang`.
  cleanup.sh            Stops only PID files registered by this harness.
src/
  cli.py                `discover`, `benchmark`, `report`, `best`, and `serve` CLI.
  config.py             YAML loading and dataclass config model.
  model.py              Pure-Python GGUF metadata and SHA helpers.
  system.py             Discovery, provenance, and GPU preflight warnings.
  topology.py           Topology parsing and GPU-subset ranking.
  optimizer.py          Staged benchmark planner/runner with resumable state.
  engines/              llama.cpp, vLLM, and SGLang launch/probe integrations.
  benchmarks/           Prefill, decode, concurrency, prefix-cache, PD, and speculative tests.
  metrics/              Streaming throughput, latency summaries, and GPU telemetry.
  reporting/            Raw-result aggregation, ranking, and Markdown report generation.
  router/               OpenAI proxy and llama.cpp slot-transfer PD implementation.
  generated_best/       Generated serving package produced by `python -m src.cli best`.
tests/                  Unit tests for planning, parsing, routing, ranking, metrics, and helpers.
results/
  raw/                  One `BenchmarkResult` JSON per benchmark result.
  aggregated/           Summary JSON plus CSVs generated from raw results.
  report.md             Human-readable benchmark report.
  system_info.*         Discovery output from `discover`.
  telemetry/            Per-run GPU telemetry JSONL.
  runs/<run_id>/        Per-run manifest, logs, state, and dry-run plan files.
```

Do not edit or delete `results/raw/` or `results/runs/` while a benchmark is running.

## Setup

Run commands from the project root:

```bash
cd /home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Optional editable install metadata from pyproject.toml:
.venv/bin/python -m pip install -e '.[dev]'
```

`requirements.txt`/`pyproject.toml` require Python 3.11+ and install `pyyaml`, `nvidia-ml-py`, `httpx`, `psutil`, `fastapi`, `uvicorn`, and `pydantic`; tests use `pytest`.

Optional SGLang environment:

```bash
scripts/setup_sglang.sh
```

That script creates `venvs/sglang` and installs `sglang[all]==0.5.21` using `PYTHON_BIN` if set, otherwise `/home/algore/miniconda3/envs/vllm/bin/python`.  It also keeps temporary build/cache files under the SGLang venv.

## Discovery

```bash
.venv/bin/python -m src.cli discover
```

Discovery writes:

- `results/system_info.json` — structured host, Python, model, engine, topology, and command data.
- `results/system_info.txt` — short text summary.

You can override the output directory:

```bash
.venv/bin/python -m src.cli discover --output-dir results/my-discovery
```

Discovery is read-only with respect to GPUs, but it may run commands such as `nvidia-smi`, inspect configured engine paths, and compute model metadata/provenance.

## Quick benchmark

```bash
.venv/bin/python -m src.cli benchmark --quick
```

Quick mode is a smoke benchmark intended to fit in roughly 5-15 minutes; it was measured at about 11 minutes on this host.  The configured quick GPU sets are:

- `[3]` — preferred single GPU.
- `[2, 3]` — preferred NVLink pair.
- `[0, 1, 2, 3]` — all GPUs.

Quick mode uses an 8192-token prompt, 512 output tokens, 3 repetitions, llama.cpp tensor split for multi-GPU runs, and then aggregates/reporting stages.  The CLI prints a preliminary comparison table if successful rows exist.

## Full benchmark

```bash
.venv/bin/python -m src.cli benchmark --all
# or
scripts/benchmark_all.sh
```

`--all` runs the staged optimizer.  Stages are data-driven: winners from earlier stages seed later stages, failed/OOM/unsupported configurations are marked unusable, and expensive follow-up runs are skipped for known-bad configs.

Stages:

1. **hardware discovery** — records model/GPU discovery and provenance context.
2. **engine discovery** — probes llama.cpp, vLLM, and SGLang and writes `results/engine_probes/*.json`.
3. **baseline GPU/split sweep** — measures baseline llama.cpp configs using native `llama-bench` plus API decode, then selects best measured 1/2/3/4-GPU and multi-GPU seeds.
4. **prefill tuning** — batch/ubatch/FlashAttention sweep, topology sweep, tensor-split fine tuning, and cold prefill curves across prompt lengths.  Increasing curves stop after load/OOM failure for a config.
5. **decode tuning** — measures decode lengths on best per-GPU-count configs.
6. **concurrency and replicas** — uniform and mixed workloads, plus 2x2-GPU and 4x1-GPU replica layouts.
7. **KV/prefix cache** — compares no-cache and cache modes and tests persistent slot restore.
8. **disaggregation** — compares monolithic and split prefill/decode layouts from `bench.disaggregation` using real llama.cpp slot save/restore.
9. **speculative decoding** — tests supported llama.cpp speculative modes and records correctness/speedup versus greedy baseline.
10. **select best per workload** — aggregates raw results and writes rankings by category/profile.
11. **generate best package and report** — writes `results/report.md` and, when possible, regenerates `src/generated_best/`.

Resumability is stored in `results/runs/<run_id>/state.json`.  Completed stages are skipped when the same run state is reused by the optimizer, and `state.json` also records winners and unusable config IDs.

Useful full-run controls:

```bash
# Plan without running GPU workloads; still writes a run manifest and dry-run plan.
.venv/bin/python -m src.cli benchmark --all --dry-run

# Stop adding/running plan items after an estimated/runtime budget.
.venv/bin/python -m src.cli benchmark --all --max-minutes 120

# Run only selected stages or ranges.
.venv/bin/python -m src.cli benchmark --all --stages 1-3,8
```

## Individual benchmark flags

From `python -m src.cli benchmark --help`:

```text
--engine {llama.cpp,vllm,sglang}
--all
--quick
--prefill
--decode
--concurrency
--mixed
--prefix-cache
--disaggregated
--speculative
--scaling
--gpus GPUS           comma-separated physical GPU set, e.g. 2,3
--stages STAGES       stage list/ranges such as 1-3,8
--dry-run
--max-minutes MAX_MINUTES
```

Without `--all` or `--quick`, workload switches narrow the plan.  For example, `--decode` maps to discovery/baseline/decode/reporting stages, while `--prefix-cache` maps to discovery/baseline/prefix-cache/reporting.  `--gpus 2,3` overrides the quick GPU list with one physical GPU set.  llama.cpp `--ctx-size` is total context across `--parallel` slots, so per-slot context is roughly `ctx_size / parallel`; this matters for OOM and long-context sizing.

## Report, best, and serve commands

Aggregate and report existing raw results:

```bash
.venv/bin/python -m src.cli report
.venv/bin/python -m src.cli report --results-dir results
```

This writes/refreshes `results/aggregated/summary.json`, per-benchmark CSVs, `results/aggregated/ranking.json`, and `results/report.md`.

Generate the best measured serving package:

```bash
.venv/bin/python -m src.cli best
.venv/bin/python -m src.cli best --results-dir results --out-dir src/generated_best
```

Run the generated package through the CLI pass-through:

```bash
.venv/bin/python -m src.cli serve -- --dry-run
.venv/bin/python -m src.cli serve -- --host 0.0.0.0 --port 18080
```

You can also call `src/generated_best/start.sh` directly.

## Interpreting results

Every benchmark emits a `BenchmarkResult` JSON file under `results/raw/`.  Aggregation groups compatible raw results and writes:

- `results/aggregated/summary.json` — grouped rows with metrics, provenance, run IDs, config, workload, telemetry, and log references.
- `results/aggregated/*.csv` — benchmark-specific CSVs such as `prefill.csv`, `decode.csv`, `mixed.csv`, `prefix_cache.csv`, `disaggregated.csv`, and `speculative.csv`.
- `results/aggregated/ranking.json` — per-category and per-profile winners.
- `results/report.md` — Markdown tables and recommendations.

There is deliberately no single authoritative score.  Ranking covers categories such as TTFT, prefill throughput, decode throughput, ITL, aggregate throughput, concurrency under SLO, and memory efficiency.  Workload profiles include:

- **interactive** — TTFT and inter-token latency.
- **batch throughput** — aggregate output tokens/sec, requests/sec, and utilization.
- **long context** — long-prompt TTFT/prefill and KV efficiency.
- **mixed production** — mixed workload latency and throughput.

Check `status` and `reason`: unsupported, skipped, and failed rows are preserved so missing numbers are explainable.

## Engine requirements and host status

Target model: `/home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf`, Q4_K_M GGUF, llama.cpp architecture family `qwen35`.

Observed host status:

- **llama.cpp** is the supported measured path.  The configured custom fork is `/home/algore/llama.cpp-dspark-current`, build `build-peer2048`, commit `035e22731a7fd70b9854b3a2d64ec68e9b1a45d3` (shown as commit `035e227`).  The build targets `sm_75`, has CUDA enabled, FlashAttention enabled, NCCL enabled, CUDA graphs enabled, peer max batch size 2048, and supports `none`, `layer`, `row`, and this fork's `tensor` split mode.
- **vLLM** 0.17.1 and 0.21.0 are installed/probed, but both are marked unsupported for this target GGUF because the GGUF loader rejects the model: `GGUF model with architecture qwen35 is not supported yet`.
- **SGLang** 0.5.21 can be installed in `venvs/sglang`, but is marked unsupported for this target GGUF for the same loader error: `GGUF model with architecture qwen35 is not supported yet`.
- The AWQ checkpoint is intentionally not benchmarked as a substitute because it is a different quantization/artifact and would not be comparable to the GGUF target.

The machine has 4x Quadro RTX 8000 GPUs.  Config hints prefer GPU 3 for single-GPU runs and GPUs 2,3 for the preferred NVLink pair.  GPUs 0,1 are another NVLink pair; cross-pair traffic traverses PCIe/host bridges rather than one four-GPU NVLink fabric.

## Disaggregated llama.cpp prefill/decode

The llama.cpp PD path is implemented in `src/router/pd_llama.py` with `SlotTransferPD`, and stage 8 uses `src/benchmarks/disaggregated.py`.

It is a real KV/state transfer, not a simulated split:

1. Start separate prefill and decode llama.cpp servers with a shared `--slot-save-path`.
2. Tokenize the prompt on the prefill server.
3. Prefill `prompt[:-1]` with `n_predict=0` and `cache_prompt=true`.
4. Save the prefill slot to a slot file.
5. Restore that slot into the decode server.
6. Submit the full prompt to decode.  Because the restored slot lacks `slot.prompt.checkpoints` for this hybrid recurrent/SWA model, the decode side intentionally evaluates one uncached prompt token instead of reprocessing the whole prompt; tests assert `decode_prompt_n == 1`.
7. Generate the requested output tokens and record transfer size, save/restore latency, timings, and request metrics.

The prompt-prefix-minus-one behavior is documented in the `SlotTransferPD` docstring.  Speculative correctness helpers verify measured speculative modes against monolithic greedy output; PD tests verify the slot-save/restore call sequence and one-token decode-side prompt processing.

## Prefix caching on the hybrid model

Prefix-cache benchmarks compare `cache_prompt=false` with `cache_prompt=true` for prompts sharing a long deterministic prefix.  For llama.cpp on this hybrid model, persistent KV mode uses slot save/restore plus context-checkpoint-related server flags (`--ctx-checkpoints`, `--checkpoint-min-step`, and `--slot-save-path`) where supported.  Cache hit rate is derived from server timings or OpenAI usage details when exposed.

## Speculative modes

Stage 9 is llama.cpp-only in this harness.  It detects server `--spec-type` support and model metadata before running:

- **MTP/self-draft** uses GGUF MTP/next-token heads when present with `--spec-type draft-mtp`.
- **n-gram** uses supported n-gram modes; this host/fork path includes `--spec-type ngram-mod` when advertised by `llama-server --help`.
- **draft model** is skipped unless a small compatible Qwen GGUF with matching architecture/vocabulary is found.  No small compatible draft model is assumed, so this mode is reported unsupported/skipped rather than compared against the AWQ checkpoint.

Speculative runs include a baseline server, attach draft/accepted counts when available, calculate acceptance rate and speedup versus baseline, and mark whether greedy output matched the baseline.

## GPU telemetry

Benchmarks that use `measure_with_telemetry` sample NVML in a background thread.  Raw samples are JSONL files under `results/telemetry/<run_id>/`.  Summaries are copied into result rows and include mean GPU utilization, peak VRAM, mean power, per-GPU details, CPU utilization samples, temperature, SM/memory clocks, and PCIe TX/RX counters when NVML exposes them.

## Safety behavior

The harness is designed to coexist with other work on the host:

- `gpu_preflight()` warns when foreign compute processes are present on requested GPUs; it does not kill them.
- Engine servers are launched through `ManagedProcess`, which creates its own process group, writes stdout/stderr logs, records pidfiles under `results/run/pids`, and registers `atexit`, SIGINT, and SIGTERM cleanup.
- Cleanup terminates only processes started by this harness and only those recorded in its in-memory registry or pidfile directory.
- `scripts/cleanup.sh` reads `results/run/pids/*.pid` and terminates those process groups; it is not a global GPU/process killer.
- Ctrl-C should clean up managed child processes before exiting.

## Troubleshooting

- **Ports in use:** benchmark/server code normally picks free ports, but generated serving configs may have fixed ports.  Use `python -m src.cli serve -- --dry-run` or `src/generated_best/start.sh --dry-run` to inspect launch commands before starting.
- **OOM or context failures:** remember llama.cpp `--ctx-size` is total context across `--parallel` slots.  Effective per-slot context is `ctx_size / parallel`.  Reduce prompt length, output length, concurrency, `parallel`, batch size, or ubatch size; check skipped rows and OOM reasons in aggregated CSVs.
- **Server unhealthy or startup failure:** inspect `results/runs/<run_id>/logs/` for per-server stdout/stderr logs.  Result rows also include `log_files` and may include the tail of failed logs in `reason`.
- **GPU 0/1 versus 2/3 differences:** the config prefers GPU 3 and pair 2,3 because this host has shown better behavior there.  Full topology stages still test alternatives and label GPU sets.
- **PCIe generation looks low at idle:** `nvidia-smi -q` can show idle downtraining (for example Gen1 current link speed).  Treat current idle speed separately from maximum link capability; links may train up under load.
- **vLLM/SGLang fail to load the model:** current probes show the `qwen35` GGUF architecture rejection.  That is an engine/model compatibility issue, not a benchmark harness failure.

## Reproducibility

Each run writes `results/runs/<run_id>/manifest.json` containing the run ID, timestamp, command line, plan, and provenance.  Each `BenchmarkResult` stores the model name/path details, config ID and full engine config, GPU set, workload, status/reason, metrics, samples, logs, telemetry path, and provenance.  Provenance includes repository command line/environment details, GPU/model discovery, model size and partial SHA256, and engine versions/build metadata where available.

Use `python -m src.cli discover` before a measurement campaign if host software or topology has changed.

## Generated best serving package

`python -m src.cli best` reads measured results, aggregates/ranks them if needed, chooses a measured row (default profile is mixed production), and writes `src/generated_best/`:

- `config.yaml` — selected measured config, engine process command data, router settings, provenance, and embedded measured metrics.
- `server.py` — starts engine processes, waits for health, and runs the generated router.
- `start.sh` — shell entry point for `server.py`.
- `router.py` — shim that loads `config.yaml` and delegates to `src.router.router.create_app`.

`config.yaml` contains several `profiles`, each built from measured rows by deterministic rules (`src.best.select_profiles`, which the report's "Recommended configuration by workload" section also uses):

- `mixed_production` (default): the layout with the most category wins (aggregate output tok/s, p95 TTFT, p95 ITL, p95 e2e) at the two highest concurrency levels that at least two layouts completed. Replica layouts start one llama-server per replica.
- `interactive`: the fastest measured single-stream decode with a served context of at least 32768.
- `interactive_speculative`: opt-in, the fastest measured MTP/ngram row. Measured single stream only. Validate output correctness before using it.

Select a profile with `./start.sh --profile interactive`, or use `--dry-run` to print the commands.

The generated router is OpenAI-compatible for `/v1/completions`, `/v1/chat/completions`, and `/v1/models`. It also:

- proxies streaming responses;
- exposes `/health` (probes upstreams, 503 if none is healthy) and Prometheus-style `/metrics` (per-upstream in-flight, request and health counters);
- logs per-request JSON latency records.

With several replicas, requests go to the least-loaded upstream. Long prompts get prefix-hash affinity so that shared prefixes reuse the same replica's KV cache. Engine stdout/stderr go to `results/logs/generated_best`.

## Why prefill and decode behave differently

Prefill processes many prompt tokens at once.  It is dominated by large batched matrix multiplications, so it is relatively compute-bound and can scale with tensor-parallel FLOPs when batch size, ubatch size, FlashAttention, and GPU topology are favorable.

Decode usually produces one token at a time per sequence.  It is much more memory-bandwidth and latency bound: each token step repeatedly reads model weights, updates KV/recurrent state, and synchronizes across tensor-parallel GPUs layer by layer.  Multi-GPU decode can help capacity and some throughput cases, but it often scales less than prefill because inter-GPU communication and topology matter.  NVLink pairs and cross-pair PCIe paths can behave differently.

This model is also hybrid: attention KV state and recurrent/checkpoint state affect cache reuse, slot restore behavior, and long-context serving.  Measuring prefill and decode separately is therefore essential.  Disaggregating prefill and decode only wins when reduced prefill interference with decode latency/throughput outweighs slot-transfer overhead, restore latency, extra scheduling complexity, and topology costs.  That tradeoff must be established empirically on this host rather than assumed.
