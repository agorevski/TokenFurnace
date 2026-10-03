# Qwen3 Multi-GPU Inference Benchmark Report

## Benchmark methodology

Raw `BenchmarkResult` JSON files under `results/raw` are grouped by benchmark, engine, config, architecture, GPU set, prompt length, generation length, concurrency, and mode (e.g. prefix cache on/off). Percentile columns (p50/p95/p99) are per-request percentiles within a run. Repeated successful result groups are shown as mean ± measured stdev; when a group has one raw result, per-repetition stats embedded in that result are used and the repetition count is shown. `api_baseline` marker rows are excluded from metric tables. Native llama-bench kernel measurements are reported separately from API/server measurements.

## Run conditions and caveats

- **Power limit:** every result in `results/raw` was measured with a **200 W per-GPU power limit** (`nvidia-smi -pl 200`). It was set after the host powered off under load at 260 W. The 260 W partial results are kept in `results/archive_260w/` and excluded from this report. The thermal gate (`QIB_COOLDOWN_TEMP_C=60`) waited for GPUs to cool before each configuration.
- **Run:** `20261002T040100Z-6bf30696` (stages 1–11). It was resumed with `--resume`, and stage 6, 8 and 9 points were re-measured with `scripts/rerun_targeted.py` after the measurement bugs below were fixed. See `results/runs/<run>/manifest*.json`.
- **Excluded data (archived, not deleted):**
  - `results/archive_invalid_prompts/`: 12 stage-6 results whose prompts were sized in words, not tokens, and were therefore too long.
  - `results/archive_superseded/replica_oversubscribed/`: 6 results. Replica tests below the replica count sent one request to every replica, so they ran more concurrent requests than the stated level.
  - `results/archive_superseded/pd_idle_slot_eviction/`: 12 results. The PD decode servers re-processed prompts because `--cache-idle-slots` evicted restored slots. Re-run with `--no-cache-idle-slots`.
  - `results/archive_superseded/speculative_untuned_base/`: 20 results. Speculative tests used an untuned base config. Re-run on the stage-5 tuned config.
- **Repetitions:** prefill, decode, native and speculative rows are repeated (n=3–5). Concurrency, mixed, replica and PD rows are a single load run per level (n=1). Their percentiles are per-request percentiles within that run.
- **Disaggregated (PD):** uses llama.cpp slot save/restore on a shared filesystem, the engine's only supported KV-transfer path; there is no native PD. PD TTFT is derived from prefill time + KV save/restore + first decoded token. PD ITL comes from decode-server timings.
  - The PD B c16/c32 and C c16 failures happened at the PD client's 600 s per-request timeout (monolithic used 3600 s). This was inferred from failure timing, so treat it as an inference. The timeout has since been aligned to `timeouts.mixed_s`.
  - PD was slower than monolithic at every level where it completed.
- **Engines:** vLLM (0.17.1, 0.21.0) and SGLang reject GGUF architecture `qwen35`, so only llama.cpp was benchmarked. No vLLM/SGLang numbers exist, and no cross-artifact comparison was made.
- **GPU selection:** scaling stages used topology-aware subsets: 1-GPU on [0] and [3]; 2-GPU on NVLink pairs [0,1] and [2,3] and on cross-pair [0,2] and [1,3] (native only); 3-GPU on [0,2,3] and [1,2,3]; 4-GPU on [0,1,2,3]. Every row records its physical GPU set. Rows on different physical GPUs are not strictly interchangeable.
- **Speculative decoding:** measured single stream only, never under concurrency. On the repetitive-code prompt, greedy speculative output diverged from the non-speculative baseline. Validate output before relying on MTP/ngram in production. No small draft GGUF exists locally, so draft-model speculation is unsupported.
- **Aggregation fix:** earlier aggregated summaries showed the per-request *mean* in p50/p95/p99 columns for single-run rows, and merged prefix-cache on/off rows. Both are fixed; this report uses the corrected aggregation.

## Recommended configuration by workload (measured)

These are the selections `python -m src.cli best` writes to `src/generated_best/` (no weighted score).

**Mixed production (default profile):** `4x1gpu_replicas` (`llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296`). Rule: most category wins (agg output tok/s, p95 TTFT, p95 ITL, p95 e2e) at the two highest concurrency levels with >=2 successful layouts; tie -> throughput at highest level. Category wins: {'4x1gpu_replicas [llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296]': 7, '2x2gpu_replicas [llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169]': 1}.

| concurrency | agg output tok/s | p95 TTFT ms | p95 ITL ms | p95 e2e ms |
| --- | --- | --- | --- | --- |
| 1 | 12.124 | 53546.869 | 45.520 | 93638.905 |
| 2 | 19.126 | 50118.097 | 43.718 | 88868.262 |
| 4 | 25.724 | 50438.410 | 43.780 | 86556.904 |
| 8 | 23.501 | 65248.257 | 60.958 | 206311.172 |
| 16 | 27.166 | 188859.578 | 107.809 | 440661.004 |
| 32 | 27.526 | 173096.041 | 1031.187 | 651633.002 |

| concurrency | metric | winner | value |
| --- | --- | --- | --- |
| 32 | aggregate_output_tokens_per_second | 4x1gpu_replicas | 27.526 |
| 32 | ttft_p95_ms | 4x1gpu_replicas | 173096.041 |
| 32 | itl_p95_ms | 4x1gpu_replicas | 1031.187 |
| 32 | e2e_latency_p95_ms | 4x1gpu_replicas | 651633.002 |
| 16 | aggregate_output_tokens_per_second | 2x2gpu_replicas | 31.989 |
| 16 | ttft_p95_ms | 4x1gpu_replicas | 188859.578 |
| 16 | itl_p95_ms | 4x1gpu_replicas | 107.809 |
| 16 | e2e_latency_p95_ms | 4x1gpu_replicas | 440661.004 |

**Interactive single stream:** `llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d` GPUs 0,1,2,3: decode 48.830 tok/s (8192-token prompt, 512 output), TTFT p50 6107.568 ms, ITL p95/p99 22.791/24.909 ms (served context >= 32768 required).

**Opt-in speculative:** `llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-mtp-self-1bd9d473` mode `mtp-self`: 98.342 tok/s vs same-config baseline 50.155 tok/s (1024 output tokens, single stream). Not measured under concurrency; see the correctness flags in the Speculative decoding section.

## Ranking and winners

| category | metric | winner | value | runner-up | margin % | distinguishable |
| --- | --- | --- | --- | --- | --- | --- |
| fastest_ttft | ttft_ms | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-00d8f7d2 | 413.586 | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-517c73e2 | 1.836 | no/unknown |
| fastest_decode_single_stream | decode_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | 53.624 | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | 0.447 | no/unknown |
| best_p95_itl | itl_p95_ms | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | 18.835 | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | 1.266 | yes |
| best_p99_itl | itl_p99_ms | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | 19.856 | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-baseline-45caad7b | 9.513 | no/unknown |
| best_aggregate_throughput | aggregate_output_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 139.990 | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 8.740 | yes |
| best_concurrency_slo | concurrency | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 8.000 | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 100.000 | yes |
| prefill 128 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-00d8f7d2 | 311.660 | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-517c73e2 | 2.326 | no/unknown |
| prefill 512 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | 776.671 | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-1ea68306 | 0.735 | no/unknown |
| prefill 1024 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-f1a065fa | 1033.305 | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-8d7333e8 | 19.882 | yes |
| prefill 4096 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-f38eba39 | 1256.299 | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-70f07309 | 24.068 | yes |
| prefill 8192 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-464cfa31 | 1305.053 | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | 1.328 | no/unknown |
| prefill 16384 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-5f29188f | 1282.321 | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-80a56e14 | 29.052 | yes |
| prefill 32768 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-06090673 | 1237.260 | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-bb38eb1d | 32.064 | yes |
| prefill 65536 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-adc460e0 | 1062.588 | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-8a520289 | 32.128 | yes |
| prefill 131072 tokens | prompt_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-195cbdbe | 850.200 | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-2a321b37 | 34.673 | yes |

### Workload profile winners

| profile | category | winner | value | metric |
| --- | --- | --- | --- | --- |
| interactive | interactive_ttft | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | 510.234 | ttft_p95_ms |
| interactive | interactive_itl_p50 | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | 18.234 | itl_p50_ms |
| interactive | interactive_itl_p95 | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | 18.835 | itl_p95_ms |
| interactive | interactive_itl_p99 | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | 19.856 | itl_p99_ms |
| batch_throughput | batch_aggregate_output_tokens_per_second | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 139.990 | aggregate_output_tokens_per_second |
| batch_throughput | batch_requests_per_second | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 0.547 | requests_per_second |
| batch_throughput | batch_gpu_utilization | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | 97.398 | gpu_utilization_mean |
| long_context | long_context_ttft | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-06090673 | 27548.188 | ttft_p95_ms |
| long_context | long_context_prefill | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-06090673 | 1252.942 | prompt_tokens_per_second |
| mixed_production | mixed_p95_latency | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 52232.901 | e2e_latency_p95_ms |
| mixed_production | mixed_p99_latency | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | 59715.656 | e2e_latency_p99_ms |
| mixed_production | mixed_aggregate_throughput | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | 33.781 | aggregate_output_tokens_per_second |

### Best overall engineering tradeoff (single-instance Pareto view)

Pareto front over uniform-prompt rows only; for deployment use the per-workload selections above.

Selected llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 from the Pareto front: p95 interactive latency 24.035 ms and throughput 61.493 tok/s; it won 3 workload profile categories.

Recommended configuration `llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865` uses engine `llama.cpp`, GPUs `0,1,2,3`, split `tensor`, tensor split `[1.0, 1.0, 1.0, 1.0]`, batch `2048`, ubatch `3072`, flash attention `True`. Measured numbers: ttft_p95_ms=1718.016, itl_p95_ms=19.077, aggregate_output_tokens_per_second=39.851.

## Hardware

| item | value |
| --- | --- |
| OS | Linux-6.8.0-139-generic-x86_64-with-glibc2.39 |
| Kernel | 6.8.0-139-generic |
| CPU | Intel(R) Xeon(R) W-2295 CPU @ 3.00GHz |
| Driver | 580.173.02 |
| CUDA driver API | 13.0 |

| GPU | name | memory |
| --- | --- | --- |
| 0 | Quadro RTX 8000 | 49152 MiB |
| 1 | Quadro RTX 8000 | 49152 MiB |
| 2 | Quadro RTX 8000 | 49152 MiB |
| 3 | Quadro RTX 8000 | 49152 MiB |

## Software versions and engine probes

| component | version / status |
| --- | --- |
| Python | 3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0] at /home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/.venv/bin/python |
| nvcc | Build cuda_12.4.r12.4/compiler.34097967_0 |
| llama.cpp | /home/algore/llama.cpp-dspark-current commit 035e22731a7fd70b9854b3a2d64ec68e9b1a45d3; version: 0.3.0-dev (build 359, commit 035e227) |
| llama.cpp CUDA flags | CMAKE_CUDA_ARCHITECTURES=75, GGML_CUDA=ON, GGML_CUDA_COMPRESSION_MODE=size, GGML_CUDA_FA=ON, GGML_CUDA_FA_ALL_QUANTS=OFF, GGML_CUDA_FORCE_CUBLAS=OFF, GGML_CUDA_FORCE_MMQ=OFF, GGML_CUDA_GRAPHS=ON, GGML_CUDA_NCCL=ON, GGML_CUDA_NO_PEER_COPY=OFF, GGML_CUDA_NO_VMM=OFF, GGML_CUDA_PEER_MAX_BATCH_SIZE=2048, GGML_CUDA_COMPRESSION_MODE-STRINGS=none;speed;balance;size |
| vllm | 0.17.1 py 3.11.15 at /home/algore/miniconda3/envs/vllm/bin/python; 0.21.0 py 3.13.9 at /home/algore/miniconda3/bin/python; probe unsupported: vLLM GGUF loader rejects the target GGUF architecture qwen35: ValueError: GGUF model with architecture qwen35 is not supported yet. |
| sglang | ModuleNotFoundError("No module named 'sglang'") py 3.11.15 at /home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/venvs/sglang/bin/python; probe unsupported: SGLang GGUF loader rejects the target GGUF architecture qwen35: ValueError: GGUF model with architecture qwen35 is not supported yet. |

| probe | status | reason | file |
| --- | --- | --- | --- |
| llama_cpp.json | available | — | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/engine_probes/llama_cpp.json` |
| sglang.json | available | SGLang GGUF loader rejects the target GGUF architecture qwen35: ValueError: GGUF model with architecture qwen35 is not supported yet. | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/engine_probes/sglang.json` |
| sglang_probe_run.json | failed | returncode=1 elapsed=30.0s | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/engine_probes/sglang_probe_run.json` |
| vllm.json | available | vLLM GGUF loader rejects the target GGUF architecture qwen35: ValueError: GGUF model with architecture qwen35 is not supported yet. | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/engine_probes/vllm.json` |
| vllm_017_probe_run.json | failed | returncode=1 elapsed=20.1s | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/engine_probes/vllm_017_probe_run.json` |
| vllm_021_probe_run.json | failed | returncode=1 elapsed=20.0s | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/engine_probes/vllm_021_probe_run.json` |

## Model

| field | value |
| --- | --- |
| path | /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf |
| size | 17106773984 |
| partial sha256 (64MiB) | b44bc46a6be89a859576ccc8a72024d80cbbdeb6c8838686d7a25054d4a4f75f |
| quant | Q4_K_M |
| architecture | qwen35 |
| GGUF context | 262144 |
| GGUF layers | 65 |

## GPU topology

| row | GPU0 | GPU1 | GPU2 | GPU3 |
| --- | --- | --- | --- | --- |
| GPU0 | X | NV2 | NODE | NODE |
| GPU1 | NV2 | X | NODE | NODE |
| GPU2 | NODE | NODE | X | NV2 |
| GPU3 | NODE | NODE | NV2 | X |

NVLink pairs: (0,1) NV2, (2,3) NV2.

## Native llama-bench prefill (kernel-level)

| engine | config | arch | gpus | prompt | gen | conc | reps | prompt_tokens_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-2a8c83ff | monolithic | 0 | 128 | — | — | 5 | 578.857 ± 10.758 (n=5) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-4255c139 | monolithic | 0 | 512 | — | — | 5 | 621.917 ± 2.937 (n=5) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-500fbf78 | monolithic | 0 | 32768 | — | — | 3 | 494.837 ± 0.183 (n=3) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-5f53c030 | monolithic | 0 | 16384 | — | — | 5 | 542.843 ± 1.442 (n=5) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-90c3d169 | monolithic | 0 | 1024 | — | — | 5 | 627.242 ± 4.648 (n=5) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-a3a88dac | monolithic | 0 | 8192 | — | — | 5 | 575.953 ± 5.006 (n=5) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-bf5a61be | monolithic | 0 | 4096 | — | — | 5 | 602.139 ± 8.872 (n=5) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-d7d63a75 | monolithic | 0 | 512 | — | — | 1 | 643.138 ± 3.432 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-d7d63a75 | monolithic | 0 | 4096 | — | — | 1 | 615.821 ± 9.893 (n=1) |
| llama.cpp | llama.cpp-g01-layer-b2048-ub2048-fa-np1-monolithic-1d246484 | monolithic | 0,1 | 512 | — | — | 1 | 662.200 ± 3.069 (n=1) |
| llama.cpp | llama.cpp-g01-layer-b2048-ub2048-fa-np1-monolithic-1d246484 | monolithic | 0,1 | 4096 | — | — | 1 | 831.614 ± 8.795 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-069b67af | monolithic | 0,1 | 1024 | — | — | 5 | 1159.181 ± 8.223 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | — | — | 5 | 1130.539 ± 3.852 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-2fdbe6bc | monolithic | 0,1 | 65536 | — | — | 3 | 776.908 ± 2.639 (n=3) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-517c73e2 | monolithic | 0,1 | 128 | — | — | 5 | 982.124 ± 5.494 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-79e52023 | monolithic | 0,1 | 16384 | — | — | 5 | 1008.439 ± 10.261 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-79f6ff92 | monolithic | 0,1 | 32768 | — | — | 3 | 918.625 ± 4.433 (n=3) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-9b67a490 | monolithic | 0,1 | 4096 | — | — | 5 | 1118.524 ± 15.802 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-bfa79b0f | monolithic | 0,1 | 512 | — | — | 5 | 1124.107 ± 5.254 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-c9b8b955 | monolithic | 0,1 | 512 | — | — | 1 | 1136.311 ± 4.316 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-c9b8b955 | monolithic | 0,1 | 4096 | — | — | 1 | 1117.006 ± 12.719 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-eb127624 | monolithic | 0,1 | 8192 | — | — | 5 | 1072.322 ± 15.724 (n=5) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np1-monolithic-93fe959c | monolithic | 0,1,2,3 | 512 | — | — | 1 | 657.875 ± 2.253 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np1-monolithic-93fe959c | monolithic | 0,1,2,3 | 4096 | — | — | 1 | 1017.277 ± 5.196 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 512 | — | — | 5 | 655.426 ± 0.963 (n=5) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 4096 | — | — | 5 | 1001.323 ± 4.607 (n=5) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 8192 | — | — | 5 | 1255.663 ± 14.100 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub1024-fa-np1-monolithic-54178a5f | monolithic | 0,1,2,3 | 512 | — | — | 1 | 1301.490 ± 9.984 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub1024-fa-np1-monolithic-54178a5f | monolithic | 0,1,2,3 | 4096 | — | — | 1 | 1271.599 ± 30.802 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub1024-fa-np1-monolithic-e932540d | monolithic | 0,1,2,3 | 512 | — | — | 1 | 1529.556 ± 5.473 (n=1) |

## Native llama-bench decode (kernel-level)

| engine | config | arch | gpus | prompt | gen | conc | reps | decode_tokens_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-d7d63a75 | monolithic | 0 | — | 128 | — | 1 | 24.992 ± 0.076 (n=1) |
| llama.cpp | llama.cpp-g01-layer-b2048-ub2048-fa-np1-monolithic-1d246484 | monolithic | 0,1 | — | 128 | — | 1 | 29.546 ± 0.038 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 128 | — | 5 | 43.356 ± 0.332 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 512 | — | 5 | 42.108 ± 0.447 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 1024 | — | 5 | 41.342 ± 0.109 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 2048 | — | 5 | 41.086 ± 0.078 (n=5) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-c9b8b955 | monolithic | 0,1 | — | 128 | — | 1 | 42.410 ± 0.077 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np1-monolithic-93fe959c | monolithic | 0,1,2,3 | — | 128 | — | 1 | 28.775 ± 0.089 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | — | 128 | — | 5 | 28.758 ± 0.081 (n=5) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 8192 | 512 | — | 5 | 28.735 ± 0.018 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-72900e16 | monolithic | 0,1,2,3 | — | 128 | — | 1 | 54.056 ± 0.320 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 128 | — | 5 | 55.003 ± 0.714 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 512 | — | 5 | 49.914 ± 2.094 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 1024 | — | 5 | 47.336 ± 0.364 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 2048 | — | 5 | 46.634 ± 0.140 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 128 | — | 5 | 54.975 ± 0.730 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 512 | — | 5 | 50.360 ± 1.854 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 1024 | — | 5 | 47.674 ± 0.521 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 2048 | — | 5 | 46.854 ± 0.212 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | monolithic | 0,1,2,3 | — | 128 | — | 5 | 55.465 ± 0.797 (n=5) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | monolithic | 0,1,2,3 | 8192 | 512 | — | 5 | 50.629 ± 1.119 (n=5) |
| llama.cpp | llama.cpp-g02-layer-b2048-ub2048-fa-np1-monolithic-bc9446c4 | monolithic | 0,2 | — | 128 | — | 1 | 29.284 ± 0.035 (n=1) |
| llama.cpp | llama.cpp-g02-tensor-b2048-ub2048-fa-np1-monolithic-c24ddb57 | monolithic | 0,2 | — | 128 | — | 1 | 40.147 ± 0.012 (n=1) |
| llama.cpp | llama.cpp-g023-layer-b2048-ub2048-fa-np1-monolithic-b3edc875 | monolithic | 0,2,3 | — | 128 | — | 1 | 28.784 ± 0.095 (n=1) |
| llama.cpp | llama.cpp-g023-layer-b8192-ub2048-fa-np1-monolithic-b6a0c79a | monolithic | 0,2,3 | — | 128 | — | 5 | 28.803 ± 0.136 (n=5) |
| llama.cpp | llama.cpp-g023-layer-b8192-ub2048-fa-np1-monolithic-b6a0c79a | monolithic | 0,2,3 | 8192 | 512 | — | 5 | 28.763 ± 0.017 (n=5) |
| llama.cpp | llama.cpp-g023-tensor-b2048-ub2048-fa-np1-monolithic-4212793f | monolithic | 0,2,3 | — | 128 | — | 1 | 47.892 ± 0.065 (n=1) |
| llama.cpp | llama.cpp-g023-tensor-b8192-ub2048-fa-np1-monolithic-0dd90978 | monolithic | 0,2,3 | — | 128 | — | 5 | 48.857 ± 0.259 (n=5) |
| llama.cpp | llama.cpp-g023-tensor-b8192-ub2048-fa-np1-monolithic-0dd90978 | monolithic | 0,2,3 | 8192 | 512 | — | 5 | 47.227 ± 0.249 (n=5) |
| llama.cpp | llama.cpp-g123-layer-b2048-ub2048-fa-np1-monolithic-80839d82 | monolithic | 1,2,3 | — | 128 | — | 1 | 28.788 ± 0.096 (n=1) |

## API/server prefill

| engine | config | arch | gpus | prompt | gen | conc | reps | prompt_tokens_per_second | ttft_ms | ttft_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-00055534 | monolithic | 0 | 131072 | 1 | — | 3 | 323.940 ± 1.293 (n=3) | 404622.977 ± 1611.636 (n=3) | 405697.433 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-2a8c83ff | monolithic | 0 | 128 | 1 | — | 5 | 284.595 ± 4.707 (n=5) | 449.862 ± 7.522 (n=5) | 459.785 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-4255c139 | monolithic | 0 | 512 | 1 | — | 5 | 480.143 ± 4.006 (n=5) | 1066.409 ± 8.974 (n=5) | 1078.706 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-500fbf78 | monolithic | 0 | 32768 | 1 | — | 3 | 490.920 ± 9.724 (n=3) | 66765.477 ± 1307.509 (n=3) | 67534.828 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-5f53c030 | monolithic | 0 | 16384 | 1 | — | 5 | 529.241 ± 3.044 (n=5) | 30958.374 ± 176.788 (n=5) | 31063.700 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-7cb2d9fa | monolithic | 0 | 65536 | 1 | — | 3 | 418.610 ± 4.860 (n=3) | 156570.322 ± 1805.622 (n=3) | 157655.000 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-90c3d169 | monolithic | 0 | 1024 | 1 | — | 5 | 536.412 ± 5.208 (n=5) | 1909.124 ± 18.520 (n=5) | 1929.724 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-a3a88dac | monolithic | 0 | 8192 | 1 | — | 5 | 553.564 ± 4.913 (n=5) | 14799.590 ± 130.528 (n=5) | 14913.438 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-bf5a61be | monolithic | 0 | 4096 | 1 | — | 5 | 568.010 ± 6.931 (n=5) | 7211.996 ± 87.661 (n=5) | 7303.930 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-069b67af | monolithic | 0,1 | 1024 | 1 | — | 5 | 843.520 ± 10.918 (n=5) | 1214.124 ± 15.869 (n=5) | 1235.055 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-169b799c | monolithic | 0,1 | 131072 | 1 | — | 3 | 604.097 ± 6.727 (n=3) | 216989.576 ± 2401.944 (n=3) | 218616.563 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-2fdbe6bc | monolithic | 0,1 | 65536 | 1 | — | 3 | 774.755 ± 20.696 (n=3) | 84628.973 ± 2228.124 (n=3) | 86103.139 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-517c73e2 | monolithic | 0,1 | 128 | 1 | — | 5 | 304.575 ± 16.920 (n=5) | 421.322 ± 23.950 (n=5) | 450.365 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-79e52023 | monolithic | 0,1 | 16384 | 1 | — | 5 | 959.754 ± 10.765 (n=5) | 17072.739 ± 188.975 (n=5) | 17194.028 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-79f6ff92 | monolithic | 0,1 | 32768 | 1 | — | 3 | 908.297 ± 32.871 (n=3) | 36107.197 ± 1280.940 (n=3) | 36939.137 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-9b67a490 | monolithic | 0,1 | 4096 | 1 | — | 5 | 979.334 ± 14.380 (n=5) | 4183.155 ± 61.501 (n=5) | 4254.912 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-bfa79b0f | monolithic | 0,1 | 512 | 1 | — | 5 | 685.189 ± 5.373 (n=5) | 747.276 ± 5.855 (n=5) | 753.643 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-eb127624 | monolithic | 0,1 | 8192 | 1 | — | 5 | 995.000 ± 12.977 (n=5) | 8234.276 ± 106.579 (n=5) | 8333.932 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 512 | 1 | — | 5 | 492.303 ± 4.827 (n=5) | 1040.089 ± 10.230 (n=5) | 1052.737 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 8192 | 1 | — | 5 | 888.508 ± 6.520 (n=5) | 9220.346 ± 67.763 (n=5) | 9294.815 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-00d8f7d2 | monolithic | 0,1,2,3 | 128 | 1 | — | 5 | 311.660 ± 27.398 (n=5) | 413.586 ± 40.986 (n=5) | 469.743 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-06090673 | monolithic | 0,1,2,3 | 32768 | 1 | — | 3 | 1237.260 ± 73.570 (n=3) | 26544.906 ± 1528.197 (n=3) | 27548.188 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-195cbdbe | monolithic | 0,1,2,3 | 131072 | 1 | — | 3 | 850.200 ± 21.102 (n=3) | 154228.558 ± 3778.650 (n=3) | 156822.750 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-1ea68306 | monolithic | 0,1,2,3 | 512 | 1 | — | 5 | 771.004 ± 26.989 (n=5) | 664.736 ± 23.825 (n=5) | 696.265 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-464cfa31 | monolithic | 0,1,2,3 | 8192 | 1 | — | 5 | 1305.053 ± 21.769 (n=5) | 6278.521 ± 103.382 (n=5) | 6365.314 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-5f29188f | monolithic | 0,1,2,3 | 16384 | 1 | — | 5 | 1282.321 ± 17.218 (n=5) | 12778.663 ± 170.233 (n=5) | 12941.546 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-adc460e0 | monolithic | 0,1,2,3 | 65536 | 1 | — | 3 | 1062.588 ± 48.135 (n=3) | 61758.299 ± 2730.115 (n=3) | 63573.796 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-f1a065fa | monolithic | 0,1,2,3 | 1024 | 1 | — | 5 | 1033.305 ± 18.674 (n=5) | 991.258 ± 18.213 (n=5) | 1015.914 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-f38eba39 | monolithic | 0,1,2,3 | 4096 | 1 | — | 5 | 1256.299 ± 13.080 (n=5) | 3260.654 ± 34.111 (n=5) | 3303.789 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | monolithic | 0,1,2,3 | 512 | 1 | — | 5 | 776.671 ± 34.184 (n=5) | 660.308 ± 30.794 (n=5) | 702.642 (n=1) |

## Decode results (API/server)

| engine | config | arch | gpus | prompt | gen | conc | reps | decode_tokens_per_second | itl_p50_ms | itl_p95_ms | itl_p99_ms | ttft_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-74e809e8 | monolithic | 0 | 512 | 128 | — | 5 | 25.680 ± 0.685 (n=5) | 39.091 (n=1) | 40.142 (n=1) | 41.915 (n=1) | 946.767 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-74e809e8 | monolithic | 0 | 512 | 512 | — | 5 | 24.004 ± 0.363 (n=5) | 41.719 (n=1) | 42.539 (n=1) | 43.086 (n=1) | 987.010 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-74e809e8 | monolithic | 0 | 512 | 1024 | — | 5 | 23.543 ± 0.030 (n=5) | 42.409 (n=1) | 43.067 (n=1) | 43.727 (n=1) | 1137.440 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-74e809e8 | monolithic | 0 | 512 | 2048 | — | 5 | 23.539 ± 0.024 (n=5) | 42.432 (n=1) | 43.089 (n=1) | 43.730 (n=1) | 1169.716 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 128 | — | 5 | 43.489 ± 0.211 (n=5) | 22.786 (n=1) | 23.090 (n=1) | 25.399 (n=1) | 597.684 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 512 | — | 5 | 42.347 ± 0.466 (n=5) | 23.557 (n=1) | 23.983 (n=1) | 24.497 (n=1) | 596.854 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 1024 | — | 5 | 41.247 ± 0.249 (n=5) | 24.165 (n=1) | 24.573 (n=1) | 25.208 (n=1) | 770.407 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | monolithic | 0,1 | 512 | 2048 | — | 5 | 40.686 ± 0.075 (n=5) | 24.490 (n=1) | 24.827 (n=1) | 25.347 (n=1) | 822.332 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | monolithic | 0,1,2,3 | 8192 | 512 | — | 5 | 27.546 ± 0.017 (n=5) | 36.291 (n=1) | 36.649 (n=1) | 37.399 (n=1) | 9252.658 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 128 | — | 5 | 53.386 ± 0.681 (n=5) | 18.234 (n=1) | 19.188 (n=1) | 37.617 (n=1) | 577.646 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 512 | — | 5 | 49.309 ± 2.011 (n=5) | 19.870 (n=1) | 23.026 (n=1) | 24.788 (n=1) | 521.662 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 1024 | — | 5 | 46.516 ± 0.344 (n=5) | 21.359 (n=1) | 24.368 (n=1) | 25.680 (n=1) | 705.487 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | monolithic | 0,1,2,3 | 512 | 2048 | — | 5 | 45.622 ± 0.230 (n=5) | 21.761 (n=1) | 24.872 (n=1) | 26.072 (n=1) | 756.864 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 128 | — | 5 | 53.624 ± 0.316 (n=5) | 18.239 (n=1) | 18.835 (n=1) | 37.649 (n=1) | 569.714 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 512 | — | 5 | 51.203 ± 1.324 (n=5) | 18.941 (n=1) | 21.581 (n=1) | 23.210 (n=1) | 510.234 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 1024 | — | 5 | 48.053 ± 0.669 (n=5) | 20.598 (n=1) | 23.370 (n=1) | 24.890 (n=1) | 685.270 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | monolithic | 0,1,2,3 | 512 | 2048 | — | 5 | 46.417 ± 0.279 (n=5) | 21.396 (n=1) | 24.386 (n=1) | 25.728 (n=1) | 743.994 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | monolithic | 0,1,2,3 | 8192 | 512 | — | 5 | 48.830 ± 1.251 (n=5) | 20.020 (n=1) | 22.791 (n=1) | 24.909 (n=1) | 6381.484 (n=1) |
| llama.cpp | llama.cpp-g023-layer-b8192-ub2048-fa-np1-monolithic-b6a0c79a | monolithic | 0,2,3 | 8192 | 512 | — | 5 | 27.641 ± 0.036 (n=5) | 36.187 (n=1) | 36.425 (n=1) | 37.184 (n=1) | 10065.065 (n=1) |
| llama.cpp | llama.cpp-g023-tensor-b8192-ub2048-fa-np1-monolithic-0dd90978 | monolithic | 0,2,3 | 8192 | 512 | — | 5 | 44.992 ± 0.182 (n=5) | 21.932 (n=1) | 23.223 (n=1) | 24.482 (n=1) | 8201.862 (n=1) |
| llama.cpp | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-46f6f9cd | monolithic | 1,2,3 | 512 | 128 | — | 5 | 47.448 ± 0.496 (n=5) | 20.711 (n=1) | 21.811 (n=1) | 29.879 (n=1) | 641.713 (n=1) |
| llama.cpp | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-46f6f9cd | monolithic | 1,2,3 | 512 | 512 | — | 5 | 44.527 ± 0.411 (n=5) | 22.098 (n=1) | 24.866 (n=1) | 26.365 (n=1) | 609.564 (n=1) |
| llama.cpp | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-46f6f9cd | monolithic | 1,2,3 | 512 | 1024 | — | 5 | 43.618 ± 0.150 (n=5) | 22.609 (n=1) | 25.622 (n=1) | 26.918 (n=1) | 775.851 (n=1) |
| llama.cpp | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-46f6f9cd | monolithic | 1,2,3 | 512 | 2048 | — | 5 | 43.304 ± 0.055 (n=5) | 22.813 (n=1) | 25.805 (n=1) | 27.296 (n=1) | 817.668 (n=1) |
| llama.cpp | llama.cpp-g23-layer-b8192-ub2048-fa-np1-monolithic-2c096f39 | monolithic | 2,3 | 8192 | 512 | — | 5 | 28.073 ± 0.017 (n=5) | 35.583 (n=1) | 36.156 (n=1) | 36.856 (n=1) | 10933.312 (n=1) |
| llama.cpp | llama.cpp-g23-tensor-b8192-ub2048-fa-np1-monolithic-e2c18bec | monolithic | 2,3 | 8192 | 512 | — | 5 | 41.131 ± 0.043 (n=5) | 24.208 (n=1) | 24.445 (n=1) | 25.144 (n=1) | 8347.683 (n=1) |
| llama.cpp | llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731 | monolithic | 3 | 512 | 128 | — | 5 | 26.568 ± 0.485 (n=5) | 37.611 (n=1) | 38.675 (n=1) | 41.208 (n=1) | 922.781 (n=1) |
| llama.cpp | llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731 | monolithic | 3 | 512 | 512 | — | 5 | 25.266 ± 0.302 (n=5) | 39.646 (n=1) | 40.234 (n=1) | 41.878 (n=1) | 972.562 (n=1) |
| llama.cpp | llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731 | monolithic | 3 | 512 | 1024 | — | 5 | 25.060 ± 0.008 (n=5) | 39.970 (n=1) | 40.310 (n=1) | 41.000 (n=1) | 1092.204 (n=1) |
| llama.cpp | llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731 | monolithic | 3 | 512 | 2048 | — | 5 | 25.048 ± 0.011 (n=5) | 39.990 (n=1) | 40.370 (n=1) | 41.153 (n=1) | 1146.935 (n=1) |

## GPU scaling

Speedup is metric / matching 1-GPU metric; for latency (API TTFT@8K), speedup is 1-GPU latency / metric. Baselines are matched by measured metric when present.

| GPU count | gpus | split | config | native pp512 tok/s | native pp4096 tok/s | native tg128 tok/s | API TTFT@8K ms | API decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | layer | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-74e809e8 | — | — | — | — | 23.539 (1.00×) |
| 1 | 0 | layer | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-d7d63a75 | 643.138 (1.02×) | 615.821 (0.97×) | 24.992 (0.96×) | — | — |
| 1 | 0 | layer | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-4255c139 | 621.917 (0.99×) | — | — | — | — |
| 1 | 0 | layer | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-a3a88dac | — | — | — | 14799.590 (0.96×) | — |
| 1 | 0 | layer | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-bf5a61be | — | 602.139 (0.95×) | — | — | — |
| 1 | 3 | layer | llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731 | — | — | — | — | 25.048 (1.06×) |
| 1 | 3 | layer | llama.cpp-g3-layer-b8192-ub2048-fa-np1-monolithic-1837059b | 628.422 (1.00×) | 635.406 (1.00×) | 25.903 (1.00×) | 14167.635 (1.00×) | 25.147 (1.07×) |
| 1 | 3 | layer | llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-1eb43cef | 629.752 (1.00×) | 588.337 (0.93×) | 25.409 (0.98×) | — | — |
| 2 | 0,1 | tensor | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-1faad363 | 1130.539 (1.80×) | — | 42.108 (1.63×) | — | 40.686 (1.73×) |
| 2 | 0,1 | layer | llama.cpp-g01-layer-b2048-ub2048-fa-np1-monolithic-1d246484 | 662.200 (1.05×) | 831.614 (1.31×) | 29.546 (1.14×) | — | — |
| 2 | 0,1 | tensor | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-c9b8b955 | 1136.311 (1.81×) | 1117.006 (1.76×) | 42.410 (1.64×) | — | — |
| 2 | 0,1 | tensor | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-9b67a490 | — | 1118.524 (1.76×) | — | — | — |
| 2 | 0,1 | tensor | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-bfa79b0f | 1124.107 (1.79×) | — | — | — | — |
| 2 | 0,1 | tensor | llama.cpp-g01-tensor-b2048-ub2048-fa-np1-monolithic-eb127624 | — | — | — | 8234.276 (1.72×) | — |
| 2 | 0,2 | layer | llama.cpp-g02-layer-b2048-ub2048-fa-np1-monolithic-bc9446c4 | 651.017 (1.04×) | 806.818 (1.27×) | 29.284 (1.13×) | — | — |
| 2 | 0,2 | tensor | llama.cpp-g02-tensor-b2048-ub2048-fa-np1-monolithic-c24ddb57 | 952.690 (1.52×) | 908.923 (1.43×) | 40.147 (1.55×) | — | — |
| 2 | 1,3 | layer | llama.cpp-g13-layer-b2048-ub2048-fa-np1-monolithic-612ce1a9 | 656.784 (1.05×) | 838.334 (1.32×) | 29.468 (1.14×) | — | — |
| 2 | 1,3 | tensor | llama.cpp-g13-tensor-b2048-ub2048-fa-np1-monolithic-1d1e295d | 963.500 (1.53×) | 935.908 (1.47×) | 40.809 (1.58×) | — | — |
| 2 | 2,3 | layer | llama.cpp-g23-layer-b8192-ub2048-fa-np1-monolithic-2c096f39 | 643.957 (1.02×) | 829.485 (1.31×) | 29.243 (1.13×) | 10956.180 (1.29×) | 28.073 (1.19×) |
| 2 | 2,3 | tensor | llama.cpp-g23-tensor-b8192-ub2048-fa-np1-monolithic-e2c18bec | 1120.946 (1.78×) | 1087.936 (1.71×) | 42.538 (1.64×) | 8451.174 (1.68×) | 41.131 (1.75×) |
| 2 | 2,3 | layer | llama.cpp-g23-layer-b2048-ub2048-fa-np1-monolithic-6a2719dd | 650.689 (1.04×) | 811.309 (1.28×) | 29.253 (1.13×) | — | — |
| 2 | 2,3 | tensor | llama.cpp-g23-tensor-b2048-ub2048-fa-np1-monolithic-26e28ff0 | 1123.304 (1.79×) | 1078.174 (1.70×) | 42.341 (1.63×) | — | — |
| 3 | 0,2,3 | layer | llama.cpp-g023-layer-b8192-ub2048-fa-np1-monolithic-b6a0c79a | 650.283 (1.03×) | 945.378 (1.49×) | 28.763 (1.11×) | 10066.006 (1.41×) | 27.641 (1.17×) |
| 3 | 0,2,3 | tensor | llama.cpp-g023-tensor-b8192-ub2048-fa-np1-monolithic-0dd90978 | 1170.493 (1.86×) | 1138.226 (1.79×) | 47.227 (1.82×) | 8163.179 (1.74×) | 44.992 (1.91×) |
| 3 | 0,2,3 | layer | llama.cpp-g023-layer-b2048-ub2048-fa-np1-monolithic-b3edc875 | 658.634 (1.05×) | 942.905 (1.48×) | 28.784 (1.11×) | — | — |
| 3 | 0,2,3 | tensor | llama.cpp-g023-tensor-b2048-ub2048-fa-np1-monolithic-4212793f | 1175.169 (1.87×) | 1144.583 (1.80×) | 47.892 (1.85×) | — | — |
| 3 | 1,2,3 | tensor | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-46f6f9cd | 1172.050 (1.87×) | — | 46.071 (1.78×) | — | 43.304 (1.84×) |
| 3 | 1,2,3 | layer | llama.cpp-g123-layer-b2048-ub2048-fa-np1-monolithic-80839d82 | 652.912 (1.04×) | 947.580 (1.49×) | 28.788 (1.11×) | — | — |
| 3 | 1,2,3 | tensor | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-3adba381 | 1173.954 (1.87×) | 1159.460 (1.82×) | 48.115 (1.86×) | — | — |
| 3 | 1,2,3 | tensor | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-20d60b7d | — | — | — | 7978.807 (1.78×) | — |
| 3 | 1,2,3 | tensor | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-70f07309 | — | 1173.783 (1.85×) | — | — | — |
| 3 | 1,2,3 | tensor | llama.cpp-g123-tensor-b2048-ub2048-fa-np1-monolithic-a4f90b3c | 1174.709 (1.87×) | — | — | — | — |
| 4 | 0,1,2,3 | layer | llama.cpp-g0123-layer-b8192-ub2048-fa-np1-monolithic-e14e1e23 | 655.426 (1.04×) | 1001.323 (1.58×) | 28.735 (1.11×) | 9220.346 (1.54×) | 27.546 (1.17×) |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-cdce1d42 | 1498.263 (2.38×) | — | 49.914 (1.93×) | — | 45.622 (1.94×) |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-b7d7b57c | 1514.854 (2.41×) | — | 50.360 (1.94×) | — | 46.417 (1.97×) |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b8192-ub2048-fa-np1-monolithic-cb1bd71d | 1309.275 (2.08×) | 1372.597 (2.16×) | 50.629 (1.95×) | 6361.583 (2.23×) | 48.830 (2.07×) |
| 4 | 0,1,2,3 | layer | llama.cpp-g0123-layer-b2048-ub2048-fa-np1-monolithic-93fe959c | 657.875 (1.05×) | 1017.277 (1.60×) | 28.775 (1.11×) | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-72900e16 | 1527.171 (2.43×) | 1534.619 (2.42×) | 54.056 (2.09×) | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub1024-fa-np1-monolithic-54178a5f | 1301.490 (2.07×) | 1271.599 (2.00×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub1024-fa-np1-monolithic-e932540d | 1529.556 (2.43×) | 1501.531 (2.36×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub1536-fa-np1-monolithic-4e15ffde | 1307.744 (2.08×) | 1285.842 (2.02×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub1536-fa-np1-monolithic-78b6044d | 1528.001 (2.43×) | 1508.623 (2.37×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub2048-fa-np1-monolithic-78b307d0 | 1278.436 (2.03×) | 1307.782 (2.06×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-1ea68306 | 1448.882 (2.31×) | — | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-2dc36489 | 1530.130 (2.43×) | 1535.407 (2.42×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-464cfa31 | — | — | — | 6278.521 (2.26×) | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-50f85439 | 1309.493 (2.08×) | 1309.483 (2.06×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-f38eba39 | — | 1542.578 (2.43×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b2048-ub512-fa-np1-monolithic-e5e0932e | 1524.383 (2.43×) | 1402.328 (2.21×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b4096-ub1024-fa-np1-monolithic-a5258db0 | 1320.878 (2.10×) | 1325.968 (2.09×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b4096-ub2048-fa-np1-monolithic-a12b8e36 | 1351.756 (2.15×) | 1384.677 (2.18×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b4096-ub512-fa-np1-monolithic-fcdf4809 | 1368.036 (2.18×) | 1268.279 (2.00×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b8192-ub1024-fa-np1-monolithic-c6929160 | 1325.534 (2.11×) | 1311.809 (2.06×) | — | — | — |
| 4 | 0,1,2,3 | tensor | llama.cpp-g0123-tensor-b8192-ub512-fa-np1-monolithic-77aea306 | 1326.217 (2.11×) | 1244.282 (1.96×) | — | — | — |

CSV: `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/aggregated/scaling.csv`

## Concurrency

| engine | config | arch | gpus | prompt | gen | conc | reps | aggregate_output_tokens_per_second | requests_per_second | ttft_p95_ms | itl_p95_ms | e2e_latency_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 1 | 1 | 19.940 (n=1) | 0.078 (n=1) | 3432.569 (n=1) | 38.232 (n=1) | 13089.250 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 2 | 1 | 29.245 (n=1) | 0.114 (n=1) | 7788.759 (n=1) | 53.385 (n=1) | 21264.951 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 4 | 1 | 33.280 (n=1) | 0.130 (n=1) | 16421.363 (n=1) | 87.176 (n=1) | 38501.240 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 8 | 1 | 34.833 (n=1) | 0.136 (n=1) | 35534.387 (n=1) | 159.167 (n=1) | 75331.797 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 16 | 1 | 48.826 (n=1) | 0.191 (n=1) | 77363.345 (n=1) | 150.606 (n=1) | 114602.338 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 32 | 1 | 36.263 (n=1) | 0.142 (n=1) | 110293.323 (n=1) | 5402.075 (n=1) | 263372.438 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 1 | 1 | 31.188 (n=1) | 0.122 (n=1) | 2188.079 (n=1) | 24.689 (n=1) | 8347.812 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 2 | 1 | 47.854 (n=1) | 0.187 (n=1) | 5068.448 (n=1) | 31.522 (n=1) | 13058.506 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 4 | 1 | 54.759 (n=1) | 0.214 (n=1) | 10520.013 (n=1) | 49.150 (n=1) | 22984.854 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 8 | 1 | 57.204 (n=1) | 0.223 (n=1) | 22545.612 (n=1) | 88.143 (n=1) | 44883.737 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 16 | 1 | 77.193 (n=1) | 0.302 (n=1) | 48317.649 (n=1) | 107.561 (n=1) | 71347.676 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 32 | 1 | 59.216 (n=1) | 0.231 (n=1) | 69232.208 (n=1) | 3267.095 (n=1) | 172009.090 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 1 | 1 | 19.355 (n=1) | 0.076 (n=1) | 3527.064 (n=1) | 39.791 (n=1) | 13542.363 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 2 | 1 | 39.900 (n=1) | 0.156 (n=1) | 3675.494 (n=1) | 40.946 (n=1) | 13932.800 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 4 | 1 | 84.581 (n=1) | 0.330 (n=1) | 3947.006 (n=1) | 40.273 (n=1) | 14078.528 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 8 | 1 | 111.247 (n=1) | 0.435 (n=1) | 8567.717 (n=1) | 55.778 (n=1) | 22281.223 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 16 | 1 | 128.381 (n=1) | 0.501 (n=1) | 17692.105 (n=1) | 90.449 (n=1) | 40222.254 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 32 | 1 | 128.738 (n=1) | 0.503 (n=1) | 36702.989 (n=1) | 172.898 (n=1) | 82162.904 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 1 | 1 | 31.887 (n=1) | 0.125 (n=1) | 2117.364 (n=1) | 23.777 (n=1) | 8137.685 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 2 | 1 | 67.869 (n=1) | 0.265 (n=1) | 2389.440 (n=1) | 25.880 (n=1) | 8751.006 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 4 | 1 | 93.469 (n=1) | 0.365 (n=1) | 5349.892 (n=1) | 33.335 (n=1) | 13495.752 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 8 | 1 | 105.971 (n=1) | 0.414 (n=1) | 11263.103 (n=1) | 53.233 (n=1) | 24399.873 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 16 | 1 | 107.163 (n=1) | 0.419 (n=1) | 24147.779 (n=1) | 101.112 (n=1) | 49227.222 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 32 | 1 | 139.990 (n=1) | 0.547 (n=1) | 44401.075 (n=1) | 112.634 (n=1) | 79209.294 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 1 | 1 | 39.851 (n=1) | 0.156 (n=1) | 1718.016 (n=1) | 19.077 (n=1) | 6488.068 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 2 | 1 | 61.493 (n=1) | 0.240 (n=1) | 4324.600 (n=1) | 24.035 (n=1) | 10220.407 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 4 | 1 | 73.368 (n=1) | 0.287 (n=1) | 8931.871 (n=1) | 35.906 (n=1) | 17526.057 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 8 | 1 | 70.388 (n=1) | 0.275 (n=1) | 19071.401 (n=1) | 66.624 (n=1) | 34932.986 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 16 | 1 | 90.455 (n=1) | 0.353 (n=1) | 41171.713 (n=1) | 92.421 (n=1) | 59878.860 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 32 | 1 | 73.528 (n=1) | 0.287 (n=1) | 58556.269 (n=1) | 2473.191 (n=1) | 144668.665 (n=1) |

## Mixed production workload

| engine | config | arch | gpus | prompt | gen | conc | reps | classes | per_class | aggregate_output_tokens_per_second | requests_per_second | ttft_p95_ms | itl_p95_ms | e2e_latency_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | — | — | 1 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 122985.4176689987, "mean": 122985.4176689987, "median": 122985.4176689987, "min": 122985.4176689987, "n": 1, "p50": 122985.4176689987, "p95": 122985.41 | 11.677 (n=1) | 0.023 (n=1) | 61762.261 (n=1) | 45.242 (n=1) | 101596.393 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | — | — | 2 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 132575.00510099635, "mean": 132575.00510099635, "median": 132575.00510099635, "min": 132575.00510099635, "n": 1, "p50": 132575.00510099635, "p95": 1325 | 13.844 (n=1) | 0.032 (n=1) | 72861.686 (n=1) | 60.309 (n=1) | 120713.048 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | — | — | 4 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 219383.14927600004, "mean": 219383.14927600004, "median": 219383.14927600004, "min": 219383.14927600004, "n": 1, "p50": 219383.14927600004, "p95": 2193 | 15.167 (n=1) | 0.036 (n=1) | 77923.158 (n=1) | 96.845 (n=1) | 204876.721 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | — | — | 8 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": null, "mean": null, "median": null, "min": null, "n": 0, "p50": null, "p95": null, "p99": null, "stdev": null}, "requests": 0, "ttft_ms": {"max": null, | 12.523 (n=1) | 0.027 (n=1) | 148506.399 (n=1) | 681.387 (n=1) | 501910.125 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | — | — | 1 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 77602.13699700398, "mean": 77602.13699700398, "median": 77602.13699700398, "min": 77602.13699700398, "n": 1, "p50": 77602.13699700398, "p95": 77602.136 | 19.175 (n=1) | 0.037 (n=1) | 40327.330 (n=1) | 26.476 (n=1) | 63774.426 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | — | — | 2 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 75023.54785399802, "mean": 75023.54785399802, "median": 75023.54785399802, "min": 75023.54785399802, "n": 1, "p50": 75023.54785399802, "p95": 75023.547 | 24.348 (n=1) | 0.057 (n=1) | 40696.869 (n=1) | 34.014 (n=1) | 68603.476 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | — | — | 4 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 124471.46879999491, "mean": 124471.46879999491, "median": 124471.46879999491, "min": 124471.46879999491, "n": 1, "p50": 124471.46879999491, "p95": 1244 | 26.728 (n=1) | 0.064 (n=1) | 44252.973 (n=1) | 54.723 (n=1) | 116097.446 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | — | — | 8 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": null, "mean": null, "median": null, "min": null, "n": 0, "p50": null, "p95": null, "p99": null, "stdev": null}, "requests": 0, "ttft_ms": {"max": null, | 22.102 (n=1) | 0.048 (n=1) | 83530.758 (n=1) | 531.584 (n=1) | 283189.175 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | — | — | 16 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 1308497.8850679982, "mean": 860755.962190598, "median": 912517.5688689996, "min": 297851.30159699474, "n": 5, "p50": 912517.5688689996, "p95": 1308020. | 12.548 (n=1) | 0.023 (n=1) | 403252.758 (n=1) | 6916.891 (n=1) | 1307186.358 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | — | — | 32 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 2285570.521868001, "mean": 1628077.2040964272, "median": 1605235.0172790028, "min": 563560.6997189971, "n": 7, "p50": 1605235.0172790028, "p95": 228401 | 12.655 (n=1) | 0.027 (n=1) | 537284.421 (n=1) | 10325.772 (n=1) | 1979248.806 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | — | — | 1 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 112366.88633500307, "mean": 112366.88633500307, "median": 112366.88633500307, "min": 112366.88633500307, "n": 1, "p50": 112366.88633500307, "p95": 1123 | 12.124 (n=1) | 0.024 (n=1) | 53546.869 (n=1) | 45.520 (n=1) | 93638.905 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | — | — | 2 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 106097.40719399997, "mean": 106097.40719399997, "median": 106097.40719399997, "min": 106097.40719399997, "n": 1, "p50": 106097.40719399997, "p95": 1060 | 19.126 (n=1) | 0.045 (n=1) | 50118.097 (n=1) | 43.718 (n=1) | 88868.262 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | — | — | 4 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 114347.37046099326, "mean": 114347.37046099326, "median": 114347.37046099326, "min": 114347.37046099326, "n": 1, "p50": 114347.37046099326, "p95": 1143 | 25.724 (n=1) | 0.062 (n=1) | 50438.410 (n=1) | 43.780 (n=1) | 86556.904 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | — | — | 8 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": null, "mean": null, "median": null, "min": null, "n": 0, "p50": null, "p95": null, "p99": null, "stdev": null}, "requests": 0, "ttft_ms": {"max": null, | 23.501 (n=1) | 0.051 (n=1) | 65248.257 (n=1) | 60.958 (n=1) | 206311.172 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | — | — | 16 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 572418.3644849982, "mean": 301489.9479585991, "median": 285148.28349399613, "min": 149357.89515399665, "n": 5, "p50": 285148.28349399613, "p95": 520522 | 27.166 (n=1) | 0.050 (n=1) | 188859.578 (n=1) | 107.809 (n=1) | 440661.004 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | — | — | 32 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 996236.578830998, "mean": 575559.1365279979, "median": 531347.8255010123, "min": 200857.70514199976, "n": 7, "p50": 531347.8255010123, "p95": 995376.58 | 27.526 (n=1) | 0.058 (n=1) | 173096.041 (n=1) | 1031.187 (n=1) | 651633.002 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | — | — | 1 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 62283.400675994926, "mean": 62283.400675994926, "median": 62283.400675994926, "min": 62283.400675994926, "n": 1, "p50": 62283.400675994926, "p95": 6228 | 21.260 (n=1) | 0.042 (n=1) | 28874.171 (n=1) | 26.343 (n=1) | 52232.901 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | — | — | 2 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 75515.46461399994, "mean": 75515.46461399994, "median": 75515.46461399994, "min": 75515.46461399994, "n": 1, "p50": 75515.46461399994, "p95": 75515.464 | 26.967 (n=1) | 0.063 (n=1) | 36048.732 (n=1) | 32.053 (n=1) | 62019.073 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | — | — | 4 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 106479.86392900202, "mean": 106479.86392900202, "median": 106479.86392900202, "min": 106479.86392900202, "n": 1, "p50": 106479.86392900202, "p95": 1064 | 29.350 (n=1) | 0.071 (n=1) | 41522.169 (n=1) | 38.167 (n=1) | 95360.150 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | — | — | 8 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": null, "mean": null, "median": null, "min": null, "n": 0, "p50": null, "p95": null, "p99": null, "stdev": null}, "requests": 0, "ttft_ms": {"max": null, | 30.852 (n=1) | 0.066 (n=1) | 55842.166 (n=1) | 57.645 (n=1) | 188585.157 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | — | — | 16 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 500219.188228999, "mean": 355608.1135279994, "median": 369071.02146800025, "min": 145954.5235070036, "n": 5, "p50": 369071.02146800025, "p95": 496904.1 | 31.989 (n=1) | 0.059 (n=1) | 232476.429 (n=1) | 2911.901 (n=1) | 491102.725 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | — | — | 32 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 1199024.168816999, "mean": 744899.2886414303, "median": 639845.1027690026, "min": 301220.0104950025, "n": 7, "p50": 639845.1027690026, "p95": 1198526.5 | 23.740 (n=1) | 0.050 (n=1) | 253502.231 (n=1) | 5477.754 (n=1) | 872916.906 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | — | — | 1 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 69182.32368199824, "mean": 69182.32368199824, "median": 69182.32368199824, "min": 69182.32368199824, "n": 1, "p50": 69182.32368199824, "p95": 69182.323 | 21.961 (n=1) | 0.043 (n=1) | 36601.225 (n=1) | 24.881 (n=1) | 56669.127 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | — | — | 2 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 60895.36596400285, "mean": 60895.36596400285, "median": 60895.36596400285, "min": 60895.36596400285, "n": 1, "p50": 60895.36596400285, "p95": 60895.365 | 29.899 (n=1) | 0.070 (n=1) | 31873.552 (n=1) | 30.447 (n=1) | 54996.815 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | — | — | 4 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 98469.23638699809, "mean": 98469.23638699809, "median": 98469.23638699809, "min": 98469.23638699809, "n": 1, "p50": 98469.23638699809, "p95": 98469.236 | 33.781 (n=1) | 0.081 (n=1) | 35300.368 (n=1) | 45.669 (n=1) | 91704.831 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | — | — | 8 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": null, "mean": null, "median": null, "min": null, "n": 0, "p50": null, "p95": null, "p99": null, "stdev": null}, "requests": 0, "ttft_ms": {"max": null, | 28.429 (n=1) | 0.061 (n=1) | 64579.737 (n=1) | 459.927 (n=1) | 219113.690 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | — | — | 16 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 960216.3890310039, "mean": 625668.9763316012, "median": 655924.4491520002, "min": 211913.40915900219, "n": 5, "p50": 655924.4491520002, "p95": 959872.4 | 17.100 (n=1) | 0.031 (n=1) | 282724.469 (n=1) | 4912.006 (n=1) | 959270.513 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | — | — | 32 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 1668324.9532639966, "mean": 1179296.534329285, "median": 1170887.408661998, "min": 377007.6429699984, "n": 7, "p50": 1170887.408661998, "p95": 1667176. | 17.348 (n=1) | 0.037 (n=1) | 396598.814 (n=1) | 7369.597 (n=1) | 1463914.622 (n=1) |
| llama.cpp | llama.cpp-g123-tensor-b2048-ub2048-fa-np32-monolithic-eb72424c | monolithic | 1,2,3 | — | — | 1 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 76468.30574300111, "mean": 76468.30574300111, "median": 76468.30574300111, "min": 76468.30574300111, "n": 1, "p50": 76468.30574300111, "p95": 76468.305 | 19.918 (n=1) | 0.039 (n=1) | 41091.718 (n=1) | 25.573 (n=1) | 62636.780 (n=1) |
| llama.cpp | llama.cpp-g123-tensor-b2048-ub2048-fa-np32-monolithic-eb72424c | monolithic | 1,2,3 | — | — | 2 | 1 | [{"decode_tokens": 256, "name": "small", "prompt_tokens": 2048, "weight": 50.0}, {"decode_tokens": 512, "name": "medium", "prompt_tokens": 8192, "weight": 30.0}, {"decode_tokens":  | {"large": {"e2e_ms": {"max": 70198.54863700311, "mean": 70198.54863700311, "median": 70198.54863700311, "min": 70198.54863700311, "n": 1, "p50": 70198.54863700311, "p95": 70198.548 | 26.233 (n=1) | 0.061 (n=1) | 39158.541 (n=1) | 30.494 (n=1) | 63821.260 (n=1) |

## Prefix caching

| engine | config | arch | gpus | prompt | gen | conc | reps | mode | hit_rate | prefill_prompt_n | slot_save_ms | slot_restore_ms | slot_bytes | ttft_ms | ttft_p50_ms | ttft_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-61176c0a | monolithic | 0,1,2,3 | — | — | — | 1 | — | — | 1041 | 154.895 | 102.561 | 225142744 | 3566.889 (n=1) | — | — |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-61176c0a | monolithic | 0,1,2,3 | — | 128 | — | 1 | prefix_cache | 0.891 | — | — | — | — | — | 1863.640 (n=1) | 1887.216 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-61176c0a | monolithic | 0,1,2,3 | — | 128 | — | 1 | no_prefix_cache | 0.000 | — | — | — | — | — | 12386.228 (n=1) | 12576.898 (n=1) |

Rows with mode `—` are the persistent-KV test (llama.cpp slot save to disk + restore into another server), measured on a short prompt (`prefill_prompt_n`); they are not the 16K shared-prefix workload.

## Disaggregated serving

| engine | config | arch | gpus | prompt | gen | conc | reps | config | restore_ms | transfer_bytes | aggregate_output_tokens_per_second | ttft_p95_ms | itl_p95_ms | requests_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-monolithic-f05bc037 | monolithic | 0,1,2,3 | — | — | 1 | 1 | mono | — | — | 27.218 (n=1) | 20598.714 (n=1) | 22.878 (n=1) | 0.053 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-monolithic-f05bc037 | monolithic | 0,1,2,3 | — | — | 2 | 1 | mono | — | — | 30.779 (n=1) | 31248.700 (n=1) | 29.623 (n=1) | 0.072 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-monolithic-f05bc037 | monolithic | 0,1,2,3 | — | — | 4 | 1 | mono | — | — | 34.404 (n=1) | 43117.703 (n=1) | 42.574 (n=1) | 0.083 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-monolithic-f05bc037 | monolithic | 0,1,2,3 | — | — | 8 | 1 | mono | — | — | 28.420 (n=1) | 98015.394 (n=1) | 78.333 (n=1) | 0.061 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-monolithic-f05bc037 | monolithic | 0,1,2,3 | — | — | 16 | 1 | mono | — | — | 17.627 (n=1) | 303170.252 (n=1) | 140.315 (n=1) | 0.032 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-monolithic-f05bc037 | monolithic | 0,1,2,3 | — | — | 32 | 1 | mono | — | — | 18.019 (n=1) | 415462.930 (n=1) | 5756.553 (n=1) | 0.038 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-B-b15c25ea | disaggregated | 0,1,2,3 | — | — | 1 | 1 | B | 331.152 | 828163624.000 | 9.155 (n=1) | 31633.204 (n=1) | 27.188 (n=1) | 0.055 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-B-b15c25ea | disaggregated | 0,1,2,3 | — | — | 2 | 1 | B | 263.512 | 693896744.000 | 13.068 (n=1) | 69168.550 (n=1) | 34.150 (n=1) | 0.050 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-B-b15c25ea | disaggregated | 0,1,2,3 | — | — | 4 | 1 | B | 314.178 | 643546664.000 | 7.410 (n=1) | 132814.431 (n=1) | 55.745 (n=1) | 0.049 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-B-b15c25ea | disaggregated | 0,1,2,3 | — | — | 8 | 1 | B | 437.293 | 702288424.000 | 5.393 (n=1) | 326972.977 (n=1) | 82.498 (n=1) | 0.039 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-C-81192029 | disaggregated | 0,1,2,3 | — | — | 1 | 1 | C | 360.813 | 828163624.000 | 8.833 (n=1) | 57388.602 (n=1) | 24.703 (n=1) | 0.032 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-C-81192029 | disaggregated | 0,1,2,3 | — | — | 2 | 1 | C | 279.974 | 693896744.000 | 7.004 (n=1) | 130841.903 (n=1) | 30.879 (n=1) | 0.031 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-C-81192029 | disaggregated | 0,1,2,3 | — | — | 4 | 1 | C | 350.187 | 643546664.000 | 3.987 (n=1) | 246824.912 (n=1) | 44.853 (n=1) | 0.028 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-C-81192029 | disaggregated | 0,1,2,3 | — | — | 8 | 1 | C | 284.202 | 702288424.000 | 6.920 (n=1) | 585422.589 (n=1) | 94.462 (n=1) | 0.023 (n=1) |

Comparison of A vs B vs C under identical workload (higher aggregate output tok/s is better):

| concurrency | config | output tok/s | A/monolithic tok/s | verdict |
| --- | --- | --- | --- | --- |
| 1 | B | 9.155 | 27.218 | did not help / inconclusive |
| 1 | C | 8.833 | 27.218 | did not help / inconclusive |
| 2 | B | 13.068 | 30.779 | did not help / inconclusive |
| 2 | C | 7.004 | 30.779 | did not help / inconclusive |
| 4 | B | 7.410 | 34.404 | did not help / inconclusive |
| 4 | C | 3.987 | 34.404 | did not help / inconclusive |
| 8 | B | 5.393 | 28.420 | did not help / inconclusive |
| 8 | C | 6.920 | 28.420 | did not help / inconclusive |

## Speculative decoding

| engine | config | arch | gpus | prompt | gen | conc | reps | mode | acceptance | speedup | decode_tokens_per_second | aggregate_output_tokens_per_second | itl_p95_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-baseline-d98ccac3 | speculative | 0 | 512 | 256 | — | 3 | baseline | — | 1.000 | 22.391 ± 1.286 (n=2) | 22.384 ± 1.277 (n=2) | 42.008 ± 1.925 (n=2) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-baseline-d98ccac3 | speculative | 0 | 512 | 1024 | — | 3 | baseline | — | 1.000 | 23.235 ± 0.305 (n=3) | 23.233 (n=1) | 42.950 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-mtp-self-49da816b | speculative | 0 | 512 | 256 | — | 3 | mtp-self | 0.868 | 1.585 | 35.643 ± 2.251 (n=2) | 35.635 ± 2.240 (n=2) | 109.528 ± 3.978 (n=2) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-mtp-self-49da816b | speculative | 0 | 512 | 1024 | — | 3 | mtp-self | 0.975 | 1.811 | 42.076 ± 0.485 (n=3) | 42.072 (n=1) | 111.509 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-ngram-mod-5cca3a3d | speculative | 0 | 512 | 256 | — | 3 | ngram-mod | 0.964 | 1.605 | 34.844 ± 0.514 (n=2) | 34.765 ± 0.621 (n=2) | 110.290 ± 2.071 (n=2) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-ngram-mod-5cca3a3d | speculative | 0 | 512 | 1024 | — | 3 | ngram-mod | 0.979 | 1.807 | 41.978 ± 0.261 (n=3) | 41.977 (n=1) | 111.063 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-baseline-45caad7b | speculative | 0,1,2,3 | 512 | 256 | — | 3 | baseline | — | 1.000 | 46.245 ± 2.568 (n=2) | 46.240 ± 2.569 (n=2) | 20.718 ± 2.563 (n=2) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-baseline-45caad7b | speculative | 0,1,2,3 | 512 | 1024 | — | 3 | baseline | — | 1.000 | 50.155 ± 0.655 (n=3) | 50.150 (n=1) | 20.766 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-mtp-self-1bd9d473 | speculative | 0,1,2,3 | 512 | 256 | — | 3 | mtp-self | 0.819 | 1.610 | 76.653 ± 7.243 (n=2) | 76.572 ± 7.138 (n=2) | 46.296 ± 5.176 (n=2) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-mtp-self-1bd9d473 | speculative | 0,1,2,3 | 512 | 1024 | — | 3 | mtp-self | 0.975 | 1.961 | 98.342 ± 2.919 (n=3) | 98.285 (n=1) | 47.059 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-ngram-mod-bf6cc491 | speculative | 0,1,2,3 | 512 | 256 | — | 3 | ngram-mod | 0.926 | 1.107 | 49.593 ± 0.582 (n=2) | 48.811 ± 1.597 (n=2) | 77.260 ± 2.175 (n=2) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-ngram-mod-bf6cc491 | speculative | 0,1,2,3 | 512 | 1024 | — | 3 | ngram-mod | 0.979 | 1.184 | 59.361 ± 0.563 (n=3) | 59.357 (n=1) | 76.944 (n=1) |

| config | prompt | gen | correctness flag |
| --- | --- | --- | --- |
| llama.cpp-g0-layer-b2048-ub2048-fa-np1-mtp-self-49da816b | repetitive-code-512 | 256 | greedy output diverged |
| llama.cpp-g0-layer-b2048-ub2048-fa-np1-ngram-mod-5cca3a3d | repetitive-code-512 | 256 | greedy output diverged |
| llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-mtp-self-1bd9d473 | repetitive-code-512 | 256 | greedy output diverged |

## Engine comparison (API/server only)

| engine | config | arch | gpus | prompt | gen | conc | reps | ttft_p95_ms | decode_tokens_per_second | aggregate_output_tokens_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 1 | 1 | 3432.569 (n=1) | — | 19.940 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 2 | 1 | 7788.759 (n=1) | — | 29.245 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 4 | 1 | 16421.363 (n=1) | — | 33.280 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 8 | 1 | 35534.387 (n=1) | — | 34.833 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 16 | 1 | 77363.345 (n=1) | — | 48.826 (n=1) |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 32 | 1 | 110293.323 (n=1) | — | 36.263 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 1 | 1 | 2188.079 (n=1) | — | 31.188 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 2 | 1 | 5068.448 (n=1) | — | 47.854 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 4 | 1 | 10520.013 (n=1) | — | 54.759 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 8 | 1 | 22545.612 (n=1) | — | 57.204 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 16 | 1 | 48317.649 (n=1) | — | 77.193 (n=1) |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 32 | 1 | 69232.208 (n=1) | — | 59.216 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 1 | 1 | 3527.064 (n=1) | — | 19.355 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 2 | 1 | 3675.494 (n=1) | — | 39.900 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 4 | 1 | 3947.006 (n=1) | — | 84.581 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 8 | 1 | 8567.717 (n=1) | — | 111.247 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 16 | 1 | 17692.105 (n=1) | — | 128.381 (n=1) |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 32 | 1 | 36702.989 (n=1) | — | 128.738 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 1 | 1 | 2117.364 (n=1) | — | 31.887 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 2 | 1 | 2389.440 (n=1) | — | 67.869 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 4 | 1 | 5349.892 (n=1) | — | 93.469 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 8 | 1 | 11263.103 (n=1) | — | 105.971 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 16 | 1 | 24147.779 (n=1) | — | 107.163 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 32 | 1 | 44401.075 (n=1) | — | 139.990 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 1 | 1 | 1718.016 (n=1) | — | 39.851 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 2 | 1 | 4324.600 (n=1) | — | 61.493 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 4 | 1 | 8931.871 (n=1) | — | 73.368 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 8 | 1 | 19071.401 (n=1) | — | 70.388 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 16 | 1 | 41171.713 (n=1) | — | 90.455 (n=1) |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 32 | 1 | 58556.269 (n=1) | — | 73.528 (n=1) |

## Resource utilization

| engine | config | arch | gpus | prompt | gen | conc | reps | gpu_utilization_mean | vram_gb_peak_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 1 | 1 | 96.170 | 38.131 |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 2 | 1 | 94.125 | 38.131 |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 4 | 1 | 93.330 | 38.133 |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 8 | 1 | 93.336 | 38.133 |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 16 | 1 | 89.078 | 38.135 |
| llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | monolithic | 0 | 2048 | 256 | 32 | 1 | 92.084 | 38.135 |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 1 | 1 | 88.946 | 58.972 |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 2 | 1 | 87.486 | 58.976 |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 4 | 1 | 82.929 | 58.980 |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 8 | 1 | 83.317 | 58.980 |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 16 | 1 | 77.441 | 58.988 |
| llama.cpp | llama.cpp-g01-tensor-b2048-ub2048-fa-np32-monolithic-2416b449 | monolithic | 0,1 | 2048 | 256 | 32 | 1 | 81.228 | 58.992 |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 1 | 1 | 23.836 | 138.358 |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 2 | 1 | 47.331 | 138.409 |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 4 | 1 | 93.007 | 138.510 |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 8 | 1 | 91.264 | 138.510 |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 16 | 1 | 91.852 | 138.518 |
| llama.cpp | llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296 | 4x1gpu_replicas | 0,1,2,3 | 2048 | 256 | 32 | 1 | 87.981 | 138.518 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 1 | 1 | 45.219 | 113.100 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 2 | 1 | 88.545 | 113.284 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 4 | 1 | 87.141 | 113.292 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 8 | 1 | 83.045 | 113.299 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 16 | 1 | 81.566 | 113.299 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169 | 2x2gpu_replicas | 0,1,2,3 | 2048 | 256 | 32 | 1 | 74.406 | 113.315 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 1 | 1 | 88.711 | 106.385 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 2 | 1 | 80.896 | 106.393 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 4 | 1 | 72.610 | 106.401 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 8 | 1 | 68.188 | 106.401 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 16 | 1 | 65.815 | 106.424 |
| llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np32-monolithic-7c9ba865 | monolithic | 0,1,2,3 | 2048 | 256 | 32 | 1 | 70.033 | 106.534 |

## Unsupported/failed/skipped tests with reasons

| benchmark | engine | config | status | reason | logs |
| --- | --- | --- | --- | --- | --- |
| disaggregated | llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-B-b15c25ea | failed | 9 request(s) failed with an empty exception message at the PD client's 600 s per-request timeout (monolithic path used 3600 s); timeout since aligned to timeouts.mixed_s | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/B_prefill/server-llama.cpp-34527.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/B_prefill/server-llama.cpp-34527.stderr.log` |
| disaggregated | llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-B-b15c25ea | failed | 28 request(s) failed with an empty exception message at the PD client's 600 s per-request timeout (monolithic path used 3600 s); timeout since aligned to timeouts.mixed_s | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/B_prefill/server-llama.cpp-34527.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/B_prefill/server-llama.cpp-34527.stderr.log` |
| disaggregated | llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-C-81192029 | failed | 16 request(s) failed with an empty exception message at the PD client's 600 s per-request timeout (monolithic path used 3600 s); timeout since aligned to timeouts.mixed_s | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/C_prefill/server-llama.cpp-54455.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/C_prefill/server-llama.cpp-54455.stderr.log` |
| disaggregated | llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-fa-np32-pd-C-81192029 | skipped | expected concurrent tokens 390758 or largest class exceeds unified ctx_budget_tokens=262144 at concurrency=32 | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/C_prefill/server-llama.cpp-54455.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/disaggregated/pd_configs/C_prefill/server-llama.cpp-54455.stderr.log` |
| mixed | llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | skipped | expected concurrent tokens 390758 or largest class exceeds unified ctx_budget_tokens=262144 at concurrency=32 | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage6_concurrency/1gpu/server-llama.cpp-58879.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage6_concurrency/1gpu/server-llama.cpp-58879.stderr.log` |
| mixed | llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np32-monolithic-a4b95c32 | failed | Server error '500 Internal Server Error' for url 'http://127.0.0.1:58879/v1/completions' For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/500 | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage6_concurrency/1gpu/server-llama.cpp-58879.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage6_concurrency/1gpu/server-llama.cpp-58879.stderr.log` |
| native_decode | llama.cpp | — | failed | Command '['/home/algore/llama.cpp-dspark-current/build-peer2048/bin/llama-bench', '-m', '/home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf', '-o', 'json', '-p', '512', '-n', '128,512,1024,… | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage5_decode/1gpu/llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731/server-llama.cpp-58989.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage5_decode/1gpu/llama.cpp-g3-layer-b2048-ub2048-fa-np1-monolithic-28748731/server-llama.cpp-58989.stderr.log` |
| native_prefill | llama.cpp | — | failed | Command '['/home/algore/llama.cpp-dspark-current/build-peer2048/bin/llama-bench', '-m', '/home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf', '-o', 'json', '-p', '131072', '-n', '0', '-r', … | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage4_curve/4gpu_131072/server-llama.cpp-45979.stdout.log`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage4_curve/4gpu_131072/server-llama.cpp-45979.stderr.log` |
| prefill_batch_sweep | llama.cpp | llama.cpp-g0123-tensor-b8192-ub2048-nofa-np1-monolithic-7b914276 | failed | llama-bench failed with 1: ggml_cuda_init: found 4 CUDA devices (Total VRAM: 193602 MiB): Device 0: Quadro RTX 8000, compute capability 7.5, VMM: yes, VRAM: 48401 MiB Device 1: Quadro RTX 8000, compu… | `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/logs/stage4A/fa_off/llama-bench.stderr.log` |
| speculative | llama.cpp | llama.cpp-g0-layer-b2048-ub2048-fa-np1-monolithic-6c99d415 | unsupported | no compatible small Qwen-vocab draft GGUF found | — |
| speculative | llama.cpp | llama.cpp-g0123-tensor-b2048-ub3072-fa-np1-monolithic-f8deb782 | unsupported | no compatible small Qwen-vocab draft GGUF found | — |

## Reproducibility

- Discover: `.venv/bin/python -m src.cli discover`
- Quick benchmark: `.venv/bin/python -m src.cli benchmark --quick`
- Full benchmark: `.venv/bin/python -m src.cli benchmark --all`
- Report: `.venv/bin/python -m src.cli report`
- Best: `.venv/bin/python -m src.cli best`
- Serve generated best: `.venv/bin/python -m src.cli serve -- --config src/generated_best/config.yaml`
- Git commit: `e5eed451ee3ff91baca9e8e1f8d0ca012653b94f`
- Run IDs: `20261002T040100Z-6bf30696`
- Config snapshot / manifests: `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T192726Z-fde24dc8/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T192738Z-1fa5398b/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T192938Z-282bbb10/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T193232Z-3949ffb5/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T193244Z-555a7959/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T193350Z-f2fb53fa/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T201145Z-a74815fd/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T202345Z-efb23a51/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T231823Z-46d66135/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T231836Z-cdb2b7bd/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261001T231852Z-e7da324a/manifest.json`, `/home/algore/GIT/agorevski/TokenFurnace/qwen-inference-bench/results/runs/20261002T040100Z-6bf30696/manifest.json`
- Raw evidence: `results/raw/*.json`; aggregated CSV/JSON: `results/aggregated/`.
