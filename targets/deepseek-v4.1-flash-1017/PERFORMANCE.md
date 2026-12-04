# DeepSeek V4.1 Flash 1017 performance

## Prefill

| Runtime / Checkpoint | Native Workload | Tok/s | Std Deviation |
|---|---|---:|---:|
| [Xolotl / 1017 Q2_K, 4 GPUs, balanced resident gather](#xolotl-q2k-four-gpu-balanced) | 512-token synthetic prefill | 180.92 | 0.00* |
| [Xolotl / 1017 Q2_K, 4 GPUs, persistent experts](#xolotl-q2k-four-gpu) | 512-token synthetic prefill | 147.27 | 0.88 |
| [llama.cpp / 1017 Q2_K, all transformer layers GPU, ub32](#llama-q2k-full-transformer-gpu) | 512-token prefill | 126.201323 | 0.351378 |
| [llama.cpp / 1017 Q2_K, all transformer layers GPU, ub32](#llama-q2k-full-transformer-gpu) | 128-token prefill | 118.073817 | 2.333182 |
| [Xolotl / 1017 Q2_K, 4 GPUs, balanced resident gather](#xolotl-q2k-four-gpu-balanced) | 128-token synthetic prefill | 97.22 | 1.13 |
| [Xolotl / 1017 Q2_K, 4 GPUs, persistent experts](#xolotl-q2k-four-gpu) | 128-token synthetic prefill | 74.14 | 0.89 |
| [llama.cpp / 1017 Q2_K, 4 GPUs / 36 layers](#llama-q2k-four-gpu) | 512-token prefill | 53.032730 | 1.216221 |
| [llama.cpp / 1017 Q2_K, 4 GPUs / 36 layers](#llama-q2k-four-gpu) | 128-token prefill | 51.221155 | 2.571842 |
| [Xolotl / 1017 Q2_K, GPU 3, 120 GiB arena](#xolotl-q2k-turing) | 512-token synthetic prefill | 21.78 | 0.03 |
| [llama.cpp / 1017 Q2_K, 2 GPUs / 17 layers](#llama-q2k-hybrid) | 512-token prefill | 19.071937 | 0.259909 |
| [llama.cpp / 1017 Q2_K, 2 GPUs / 17 layers](#llama-q2k-hybrid) | 128-token prefill | 18.523815 | 0.602242 |
| [Xolotl / 1017 Q2_K, GPU 3, 120 GiB arena](#xolotl-q2k-turing) | 128-token synthetic prefill | 7.35 | 0.02 |

## Decode

| Runtime / Checkpoint | Batch Size | Input Token Length | Aggregate tok/s | Std Deviation | Mean TFTT | Mean TPOT |
|---|---:|---:|---:|---:|---:|---:|
| [llama.cpp / 1017 Q2_K, all transformer layers GPU, ub32, throughput case](#llama-q2k-full-transformer-gpu) | 1 | 61 | 22.173890 | — | — | — |
| [Xolotl / 1017 Q2_K, balanced gather, API throughput case](#xolotl-q2k-four-gpu-balanced) | 1 | 61 | 20.232813 | — | — | — |
| [llama.cpp / 1017 Q2_K, all transformer layers GPU, ub32, decode case](#llama-q2k-full-transformer-gpu) | 1 | 61 | 20.163848 | — | — | — |
| [Xolotl / 1017 Q2_K, balanced gather, API decode case](#xolotl-q2k-four-gpu-balanced) | 1 | 61 | 19.776494 | — | — | — |
| [Xolotl / 1017 Q2_K, 4 GPUs, API throughput case](#xolotl-q2k-four-gpu) | 1 | 61 | 18.593261 | — | — | — |
| [Xolotl / 1017 Q2_K, 4 GPUs, API decode case](#xolotl-q2k-four-gpu) | 1 | 61 | 17.814507 | — | — | — |
| [llama.cpp / 1017 Q2_K, 4 GPUs, API throughput case](#llama-q2k-four-gpu) | 1 | 61 | 10.549189 | — | — | — |
| [llama.cpp / 1017 Q2_K, 4 GPUs, API decode case](#llama-q2k-four-gpu) | 1 | 61 | 10.348544 | — | — | — |
| [llama.cpp / 1017 Q2_K, 2 GPUs, API throughput case](#llama-q2k-hybrid) | 1 | 61 | 4.031175 | — | — | — |
| [llama.cpp / 1017 Q2_K, 2 GPUs, API decode case](#llama-q2k-hybrid) | 1 | 61 | 3.952703 | — | — | — |
| [Xolotl / 1017 Q2_K, GPU 3, API throughput case](#xolotl-q2k-turing) | 1 | 61 | 0.663776 | — | — | — |
| [Xolotl / 1017 Q2_K, GPU 3, API decode case](#xolotl-q2k-turing) | 1 | 61 | 0.646888 | — | — | — |

## Status

**Measured** October 17-18, 2026 local / October 18 UTC. The model loaded,
answered `2 + 2` correctly, and generated coherent compiler-tutorial text.
The API series returned exactly 61 input tokens and 64/1/64 output tokens.
Two-GPU/17-layer, four-GPU/36-layer and independently tuned all-transformer-GPU
configurations were measured. Layer counts in the earlier profiles are
loader `N_GPU_LAYERS` values, not counts of transformer blocks: the output
head consumes one offload slot. The full-transformer profile requests 41.
A corrected four-GPU Xolotl expert-residency configuration was also measured,
with the same 1017 artifact and its separately recorded 4,096-context baseline.
No long-context, concurrent-load or quality-suite measurement is claimed.
Servers were stopped after their API measurements.

The later balanced-gather Xolotl configuration improves native 512-token
prefill by **22.85%** and decode by **4.77%** over the corrected four-GPU
baseline, not the requested 2x. Its separate measurements and unsuccessful
experiments are [recorded below](#xolotl-q2k-four-gpu-balanced).
`*` A zero deviation from rounded native timers does not establish zero
underlying variability.

<a id="llama-q2k-hybrid"></a>
## Two-GPU llama.cpp configuration

Source model: `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`.
Quantized checkpoint: `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF`,
revision `2c97dba3934f27a99767a90830e7519cc7b8b2d9`, ten `Q2_K` shards,
264,515,416,800 bytes in total. Per-shard upstream SHA-256 values are retained
in `.benchmark-runs/deepseek-v4.1-flash-1017/preflight/llama-artifact.json`;
all ten sizes and hashes were verified locally (`verify-shards.log`).
The artifact has no importance-matrix calibration.

The actual inventory (`quantization-inventory.json`) contains 472 Q2_K,
80 Q3_K, 449 F32, 44 BF16 and one Q6_K tensor. All 40 routed gate/up
expert tensors use Q2_K; all 40 routed down expert tensors use Q3_K.
Shared-expert down projections also use Q3_K. Engram tables, embeddings,
attention and most remaining large projections use Q2_K; output uses Q6_K.
Routers and Engram Q/K projections retain BF16 storage; norms and small
bias/scale tensors use F32. Q2_K uses 256-weight superblocks with sixteen
16-weight groups, 4-bit group scales/minima and FP16 superblock scales;
Q3_K uses 256-weight superblocks with 16-weight groups, signed 3-bit
values and 6-bit group scales. This is not a uniform two-bit checkpoint.

Runtime: `vcruz305/llama.cpp` at
`2076412598e99127ea2554467b2b7530856895d3`, the V4.1 support branch.
Successful build: version `0.4.1-dev`, build 1, GNU 13.3.0;
CUDA architecture 75, CUDA 13.4, CUDA/NCCL and Release mode.
This is not the host profile's historical CUDA 12.4 build.
CUDA dispatch was automatic (`GGML_CUDA_FORCE_MMQ=OFF`,
`GGML_CUDA_FORCE_CUBLAS=OFF`), Flash Attention enabled, FP16 KV.
No per-operation kernel trace was retained, so a specific selected
quantized matmul kernel or optimal-tuning claim is not established.
The runtime disabled fused DeepSeek HC pre after detecting unsupported
cross-device placement; the warning is retained in the server log.

Host: four Quadro RTX 8000 cards, 48 GiB per GPU, Turing `sm_75`;
only the physical GPU 2-3 NVLink pair is selected. Intel Xeon W-2295,
251 GiB RAM, local NVMe. Measured placement: 17 GPU layers, equal layer
split, Engram tables forced to CPU, mmap, automatic fitting disabled.
This is hybrid CPU/GPU inference, not fully GPU-resident serving.

Baseline: [`benchmark.env`](benchmark.env); exact fixture:
[`benchmark-prompt.txt`](benchmark-prompt.txt), SHA-256
`85f7108fc0957e2ed90be30cd0dab6ece5ee5ff75de60b18172327a70661d788`.
Baseline SHA-256:
`d79eb846f8af51f66b0d4a6a24b1b1b4233dc6ceecb7d97d25dc443f947ca974`.
Context 2,048; batch token cap 512; microbatch token cap 128.
Native synthetic prefills: 128 and 512 tokens; decode: 32 tokens;
three repetitions. API: 61 rendered input tokens, then 64/1/64 output
token limits in order, concurrency/request count 1/1, temperature zero,
non-thinking, prompt caching disabled. The 61-token count was verified
with the source checkpoint's tokenizer and official chat renderer.
An API usage mismatch invalidates the measurement.
Native llama-bench allocates its own workload-sized context rather than
the server's full 2,048 tokens; its synthetic decode starts at depth zero.
It is not a decode measurement after the API's 61-token prompt.

### Native measurements

| Synthetic workload | Mean tok/s | Std deviation tok/s | Repetitions |
|---|---:|---:|---:|
| 128-token prefill | 18.523815 | 0.602242 | 3 |
| 512-token prefill | 19.071937 | 0.259909 | 3 |
| 32-token decode, zero prompt depth | 7.255681 | 0.015074 | 3 |

### API measurements

| Ordered case | Input / output tokens | Elapsed seconds | End-to-end output tok/s |
|---|---:|---:|---:|
| Decode | 61 / 64 | 16.191453 | 3.952703 |
| Prefill-oriented | 61 / 1 | 5.498154 | Not a decode workload |
| Throughput (one request only) | 61 / 64 | 15.876263 | 4.031175 |

The prefill-oriented request achieved 11.094633 input tok/s end to end,
including HTTP and one generated token. Output rates include full prefill;
they are not isolated decode rates. Server logs for the two 64-token
series cases report approximately 6.11 decode tok/s. No streaming TTFT,
TPOT or repeated-API standard deviation was measured. Both generation
cases ended at the requested output limit, not EOS. A separately retained
64-token correctness response is coherent and on topic but truncated by
that limit; it reports `cached_tokens=0`. The harness does not retain
response text, so exact output bytes for the ordered series are unavailable.
The 18-input/2-output smoke request took 1.326 s and is excluded.

Cache-cold means prompt/KV prefix reuse disabled, not cold OS page cache.
Model pages were read during checksum verification and loading; no disk
cache flush was performed. A separate smoke request preceded timing.
Physical GPUs 2/3 were idle before loading. After API runs they reported
44,963/34,127 MiB VRAM and 62/60 C, with no active clock-event reason.
Only boundary snapshots were retained, not continuous thermal telemetry.
This single configuration is measured, not proven optimal.

Evidence root:
`.benchmark-runs/deepseek-v4.1-flash-1017/`.
`preflight/` retains build, download, hashes, quantization inventory,
resolved workload, source revision and topology artifacts.
`llama-q2k-2gpu-cpu/` retains `native.json` (including individual samples),
`native.stderr.log`, `api-series/` with the three measurements and manifests,
`smoke-response.json`, `correctness-response.json`, GPU snapshots and server
logs. The initial server stopped between CLI turns before any request;
the successful measured server uses `server-restart.log`.
This workload is not comparable to the older V4.1 Q2,
VQ or Qwen reference results.

<a id="llama-q2k-four-gpu"></a>
## Four-GPU llama.cpp configuration

**Measured** October 17 local / October 18, 2026 UTC, explicitly requested
all-four-GPU experiment. Profile:
`llama-cpp-q2k-4gpu-cpu`, physical GPUs `0,1,2,3`, equal `1,1,1,1`
layer splitting, 36 GPU layers rather than the pair's 17.
Engram tables remain on CPU; remaining CPU layers still use host RAM.
This is not a fully GPU-resident checkpoint or a tensor-parallel run.
GPU 0-1 and 2-3 each form an NVLink pair; transfers between pairs cross PCIe.
GPU 0/1 performance is not assumed equivalent to GPU 2/3.

The checkpoint, ten previously verified shard hashes, quantization inventory,
runtime commit `2076412598e99127ea2554467b2b7530856895d3`, binary build 1,
CUDA 13.4 `sm_75` build and automatic kernel dispatch are identical to
the two-GPU configuration above. File sizes were rechecked without repeating
the full 264.5 GB hash scan. The model loaded in approximately 34 seconds.
The same fused-HC cross-device warning occurred; no kernel trace was captured.

The selected `benchmark.env` and exact prompt fixture are unchanged, with
the same SHA-256 values recorded above. Both resolved manifests were checked
for identical `BENCHMARK_*`, checkpoint and backend values before running.
Context 2,048, batch/microbatch token caps 512/128, FP16 KV,
temperature zero, non-thinking, prompt caching disabled, 18 CPU threads,
mmap and fitting disabled. Three native repetitions; API concurrency and
request count 1/1. Native context remains workload-sized as described above.

| Native synthetic workload | Mean tok/s | Std deviation tok/s | Repetitions |
|---|---:|---:|---:|
| 128-token prefill | 51.221155 | 2.571842 | 3 |
| 512-token prefill | 53.032730 | 1.216221 | 3 |
| 32-token decode, zero prompt depth | 16.277466 | 0.464834 | 3 |

| Ordered API case | Input / output tokens | Elapsed seconds | End-to-end output tok/s |
|---|---:|---:|---:|
| Decode | 61 / 64 | 6.184445 | 10.348544 |
| Prefill-oriented | 61 / 1 | 2.140184 | Not a decode workload |
| Throughput (one request only) | 61 / 64 | 6.066817 | 10.549189 |

The prefill-oriented API request achieved 28.502222 input tok/s end to end.
Server logs for the two 64-token series cases report 15.54 and 16.01
decode tok/s. The separate correctness response generated coherent compiler
text, exactly 61/64 tokens and `cached_tokens=0`, ending at the output cap;
it is excluded from the ordered rates. The separate `2 + 2` smoke request
returned `4` and took 0.633 s, also excluded. No TTFT, TPOT or repeated-API
standard deviation was measured. Model/page cache was not flushed; cold
refers only to disabled prompt/KV reuse.

### Configuration comparison

| Identical workload | 2 GPUs, 17 GPU layers | 4 GPUs, 36 GPU layers | Rate ratio |
|---|---:|---:|---:|
| Native 128-token prefill, tok/s | 18.523815 | 51.221155 | 2.765x |
| Native 512-token prefill, tok/s | 19.071937 | 53.032730 | 2.781x |
| Native 32-token decode, tok/s | 7.255681 | 16.277466 | 2.243x |
| API decode case, output tok/s | 3.952703 | 10.348544 | 2.618x |
| API throughput case, output tok/s | 4.031175 | 10.549189 | 2.617x |

Ratio is `four_gpu_rate / two_gpu_rate`; percentage increase is
`100 * (ratio - 1)`. Full calculations are retained in `comparison.json`.
These are same-weight, same-workload **serving-configuration comparisons**.
They change both topology and GPU-resident layer count, so they do not
isolate four-GPU communication scaling. Less CPU work accompanies the extra
VRAM. No optimum, pure-topology speedup or superiority of GPU 0/1 is claimed.
Greedy compiler continuations differ between placements but both are coherent;
bit-identical numerics across CPU/GPU placement were not established.

All GPUs were idle before launch. After the API run, GPUs 0/1/2/3 used
45,067/43,137/43,113/38,889 MiB and reported 53/50/62/61 C at 1,395 MHz,
with no active clock-event reason. Thermal telemetry is boundary-only,
not a continuous guarantee. The pre-existing 173 MiB GPU 0 allocation
was retained; GPU utilization was zero before the benchmark.

Evidence:
`.benchmark-runs/deepseek-v4.1-flash-1017/llama-q2k-4gpu-cpu/`,
including profile/baseline snapshots, manifests, repository status, topology,
`server.log`, `smoke-response.json`, `correctness-response.json`,
`api-series/`, `native.json` with individual samples, stderr, GPU snapshots
and `comparison.json`. The server was stopped before native tests;
all benchmark GPU allocations were released afterward.

<a id="llama-q2k-full-transformer-gpu"></a>
## Tuning: all transformer layers on GPU

**Measured** October 17 local / October 18, 2026 UTC. Same exact Q2_K
artifact, previously verified ten shard hashes, runtime commit
`2076412598e99127ea2554467b2b7530856895d3`, CUDA 13.4 `sm_75` build,
and physical GPUs 0,1,2,3 as the preceding four-GPU test.
Profile: `llama-cpp-q2k-4gpu-41layers-balanced-ub32`.

The loader divides **41 offload slots**, including the output head, rather
than just 40 transformer blocks. Requesting 41 with equal fractions assigns
11 transformer blocks to GPU 0 and runs out of memory. Split fractions
`10,10,10,11` assign ten transformer blocks per GPU and the output head to
GPU 3. The successful log reports `offloaded 41/41 layers to GPU`.
Engram tables remain explicitly on CPU; embedding and other CPU fallback
operations remain, so this does not mean the complete checkpoint or every
operation is GPU resident. The fused-HC fallback remains disabled.

A new immutable baseline, [`benchmark-ub32.env`](benchmark-ub32.env), reduces
the execution microbatch cap from 128 to 32. Its SHA-256 is
`df2c73d331158bfa1cbe0ac90126ef54de6dde9a17c598293cb8417745d89a21`.
All other workload dimensions, including exact 61-token prompt fixture,
2,048 context, 512 batch cap, 128/512-token native prefills, 32-token
native decode, three repetitions, API 64/1/64 limits, temperature zero,
concurrency 1 and no prompt caching are unchanged.
This is **independently tuned**, not a same-baseline controlled comparison:
residency, split fractions and microbatch all change. Native synthetic
context remains workload-sized, not the server's 2K allocation.

| Native synthetic workload | Mean tok/s | Std deviation tok/s | Repetitions |
|---|---:|---:|---:|
| 128-token prefill | 118.073817 | 2.333182 | 3 |
| 512-token prefill | 126.201323 | 0.351378 | 3 |
| 32-token decode, zero prompt depth | 29.805588 | 1.412887 | 3 |

| Ordered API case | Input / output tokens | Elapsed seconds | End-to-end output tok/s |
|---|---:|---:|---:|
| Decode | 61 / 64 | 3.173997 | 20.163848 |
| Prefill-oriented | 61 / 1 | 0.803595 | Not a decode workload |
| Throughput (one request only) | 61 / 64 | 2.886277 | 22.173890 |

The prefill-oriented end-to-end input rate is 75.908904 tok/s, including
one generated token and HTTP. A separately retained 61/64-token response
generated coherent compiler text with `cached_tokens=0`; its server timings
were 792.700 ms prefill and 2,172.008 ms generation, reported decode rate
29.005418 tok/s. It is excluded from the ordered results. All 64-token
requests ended at the output cap; the separate math smoke test returned `4`.
No streaming TTFT, TPOT, repeated-API standard deviation or long-context
performance was measured. Server measurements used verbose logging to retain
placement diagnostics; native measurements did not.

Compared to the previous independently tuned 36-slot/ub128 configuration,
observed native 512-token prefill is 126.20 rather than 53.03 tok/s, and
native decode is 29.81 rather than 16.28 tok/s. These are not pure topology
or kernel speedups. A 1,000+ tok/s prefill path remains **unmeasured**;
the measured result does not reach it. CPU transformer offload was a
material constraint, but per-operation profiling was not performed and no
remaining bottleneck is conclusively identified.

After the API run GPUs 0/1/2/3 used 47,955/47,789/47,741/48,285 MiB at
53/52/64/66 C, 1,395 MHz and no active clock-event reason. VRAM headroom
is extremely tight, particularly GPU 3; larger microbatches or context
are not qualified. Only boundary telemetry was captured. The server was
stopped before the native sweep and all benchmark GPU allocations released.

Evidence directory:
`.benchmark-runs/deepseek-v4.1-flash-1017/tuning-41layers-balanced-ub32/`.
It retains verbose allocation logs, prompt/baseline/profile snapshots,
native JSON with samples, API series, correctness/smoke responses,
GPU snapshot, manifest and `tuning-summary.json`. Kernel dispatch is
automatic as in earlier runs; no exact per-operation kernel trace is retained.

### Failed tuning configurations

| Profile / evidence directory | Baseline | Result |
|---|---|---|
| `llama-cpp-q2k-4gpu-40layers` / `tuning-40layers/` | `benchmark.env` | **Failed:** 40 slots (39 transformer blocks plus output), equal split; CUDA0 compute-buffer allocation of 1,900.75 MiB ran out of memory. |
| `llama-cpp-q2k-4gpu-41layers-ub32` / `tuning-41layers-ub32/` | `benchmark-ub32.env` | **Failed:** equal split assigns 11 transformer blocks to GPU 0; 52,275.08 MiB model allocation exceeds its VRAM. |
| `llama-cpp-q2k-4gpu-36layers-tensor` / `tuning-tensor36/` | `benchmark.env` | **Failed:** tensor-split loader aborts at `llama-model.cpp:472`, `GGML_ASSERT(!suffix_fallback.empty())`. No generation or rate. |
| `llama-cpp-q2k-4gpu-36layers-row` / `tuning-row36/` | `benchmark.env` | **Failed:** loader rejects `device CUDA0 does not support split buffers`. No generation or rate. |

Both split alternatives were real load attempts on the existing build.
No upstream code was patched to bypass their errors. Failed configurations
are retained as diagnostic profiles, not recommended serving commands.

<a id="xolotl-q2k-turing"></a>
## Xolotl: exact 1017 checkpoint on Turing

**Measured** October 17 local / October 18, 2026 UTC. The sibling
`/home/algore/GIT/Xolotl` at `6e4bc8e5c09cf732dfa25ccf3ecfc81e672e6d69`,
plus the retained standard-GGUF adapter patch, now loads the **same ten
previously hash-verified Q2_K shards** described above. No checkpoint
conversion, replacement, dense requantization or skipped Engram was used.
BF16 router/Engram projections are widened exactly to F32 for Turing;
quantized embeddings, expert weights and embedded Engram rows retain
their source values. This is not the older Xolotl GSQ checkpoint.

The adapter reads standard metadata/tensor names, uses the existing
shard-aware expert reader and asynchronously dequantizes embedded Engram
rows. `STRATA_V41_CONFIG` points to `config-1017.json`, fetched from the
pinned official source revision above: candidate-mask parameters are absent
from this GGUF. Existing GSQ files retain their original loader path.
The changes remain uncommitted in the sibling repository, with patches
retained in the evidence directory; the original GSQ artifact, HIP and
SYCL paths were not tested.

Build: system GCC/G++ 13.3, CUDA 13.4.92, Release, architecture 75,
`STRATA_ENABLE_CUDA`, `STRATA_GGML_CUDA`, `STRATA_MMQ_KQUANTS`,
`STRATA_DSV41_FQ_OP` and `STRATA_DSV41_HC_MIX` enabled. Patched ggml base
is `3cf03257f219afbe7334045ff7c6a06ac68c627d`.
`STRATA_GGML_DIR` explicitly points at the fetched patched source;
`CUDAToolkit_rt_LIBRARY=/usr/lib/x86_64-linux-gnu/librt.a` avoids a stale
Conda sysroot library. Measured `ds41_generate` SHA-256:
`f728525fcb197be6a015610438da5b44927fb0a93fbf9ec8a59ab64d1ee925eb`.
The build includes native Q2_K/Q3_K expert MMQ support, but no
per-operation kernel trace was retained; optimal kernel dispatch is not
established.

**Hardware/profile:** physical GPU **3 only**, Quadro RTX 8000 `sm_75`,
with the same W-2295 host. This historical run predates the explicit
four-GPU expert mode described below. Context 4,096, `--prompt-batch 512`,
`--prefill-chunk 32`, pinned arena 120 GiB, explicit 2,048 expert slots,
`--experts gpu --pcie 1 --pf-b 0 --route-bias 0 --route-bias-file 0`,
`--no-enc-skip`, no DSpark and no dense requantization.
The arena holds 10,058 experts; 5,302 remain in the file tier, and the
post-prefill VRAM cache holds 2,048 experts. Arena initialization takes
about 73 seconds and is outside the timed prompt/decode measurements.

Baseline: [`benchmark-xolotl-ctx4096.env`](benchmark-xolotl-ctx4096.env),
SHA-256 `7ed9c7ced1a052ef8a60f7d55e3d2f9d88af1b6cc8430558b2594be1f26f6d0f`.
Batch/microbatch fields map to the engine's prompt-batch/prefill-chunk
controls; the API's short-prompt path actually uses single-token exact
passes below its 96-token threshold. Context differs from the llama.cpp
baselines, topology differs, and the synthetic token sequences differ:
these are **independently configured serving measurements, not a strict
runtime comparison or a runtime speedup claim**.

### Native results

Each repetition starts a fresh process. Synthetic 128-/512-token inputs
repeat and truncate the retained 61-token fixture's token-ID sequence,
not llama-bench's synthetic generator. All runs generated 32 tokens.
Three repetitions were completed for each prompt length.

| Native workload | Mean tok/s | Sample std deviation tok/s |
|---|---:|---:|
| 128-token prefill | 7.35 | 0.02 |
| 512-token prefill | 21.78 | 0.03 |
| 32-token decode after 128-token input | 1.221 | — |
| 32-token decode after 512-token input | 1.222 | 0.001 |

Rates and sample deviations were calculated from the retained **rounded
0.01-second engine timers**, not high-resolution native samples. Prefill
is `input_tokens / prompt_seconds`; decode is
`(generated_tokens - 1) / decode_seconds`, matching the engine's exclusion
of the first token. The three 128-input decode timers all round to 25.39 s;
this does not establish zero underlying variance. Prefill excludes model
load and the approximately 3.6-second deferred VRAM-cache seed.

### API results

The existing non-streaming `scripts/benchmark-api.py` harness was invoked
directly against the healthy Xolotl shim on `127.0.0.1:8092`; no generic
`BACKEND=xolotl` integration is claimed. The exact committed compiler
fixture and its SHA-256 are unchanged. Temperature zero, non-thinking,
concurrency/request count 1/1; ordered limits 64/1/64.

| Ordered API case | Input / output tokens | Elapsed seconds | End-to-end output tok/s |
|---|---:|---:|---:|
| Decode | 61 / 64 | 98.935208 | 0.646888 |
| Prefill-oriented | 61 / 1 | 46.931626 | Not a decode workload |
| Throughput (one request only) | 61 / 64 | 96.418064 | 0.663776 |

The prefill-oriented end-to-end prompt rate is **1.299763 tok/s**.
All usage counts matched and all three requests ended at the output cap.
Both 64-token responses contain coherent compiler explanations and C
examples. Separate native/API math gates returned `4`. This is smoke
validation, not a quality-suite or logits-parity claim.

`--no-prefix-cache` was verified across all repeated identical requests:
engine logs show `hist=0 snap=-1`, `reused=0` and all 61 prompt tokens
recomputed. Expert caches and the adaptive arena remain warm; this is
prefix-cold, not filesystem-cache-cold. The API math warm-up is retained
separately and excluded from the table. No streaming TTFT or TPOT was
measured. API generation logs report about 1.23-1.27 tok/s excluding
prefill; this is different from the table's end-to-end rate.

### Interpretation and limitations

This working single-GPU configuration does **not** achieve thousands of
prefill tokens/s or improve on the existing four-GPU llama.cpp serving
configuration. Native 512-token prefill spends about 22 seconds in the
expert tier versus 1.4-1.5 seconds in dense operations; reported file wait
is about 14.7-14.8 seconds (potentially overlapping, not additive).
Decode has roughly 14% VRAM expert hits and around 13 seconds of file
time per 32 generated tokens. File-tier reads and repeated PCIe expert
movement are prominent costs; this is not evidence of a remaining
Turing architecture rejection.

The FQ test executed on CUDA and found zero bit differences across
2,097,152 values in each FP8/FP4 rounding mode; the fused HC tests also
matched their composite CUDA references bit for bit. Final full-model
geometry/tensor-map and mutation gates passed, as did the quantized
Engram asynchronous test under ASan/UBSan and the API shim tests.
GPU 3's API boundary temperature rose from 51 C to 71 C; native post-run
snapshots were 64-65 C. Only boundary telemetry was captured, not a
sustained throttle trace. All inference processes were stopped and the
final GPU-3 allocation returned to 16 MiB.

### Retained failures and evidence

- The original loader rejected standard metadata with
  `missing deepseek41.hidden_size`; the adapter fixes this.
- Conda compiler/sysroot and then stale Conda `librt` selections prevented
  linking; system compilers and system `librt` fixed the build.
- The first real load exposed a BF16-conversion accounting bug that
  dereferenced an unset requantization label; fixed before valid runs.
- `--slots auto` failed with a 183.25 GiB expert-cache allocation request.
  Unsharded automatic cache sizing for this source geometry is not qualified;
  use the measured explicit slot count.
- The 190 GiB arena attempt ended during seeding without generation;
  its termination cause was not captured. It is not a measured result
  or a supported memory recommendation.

Evidence: `.benchmark-runs/deepseek-v4.1-flash-1017/xolotl-preflight/`.
This contains the resolved manifest and baseline/fixture snapshots,
`server-arena120.json`, `run-native.sh`, all native logs/token outputs,
`native-summary.json`, API JSON/text evidence, complete engine logs,
GPU snapshots, build diagnostics/identity, source config, tokenizer
parity evidence, correctness gates and `xolotl-provenance.sha256`.
`xolotl-tracked.patch` and `xolotl-new-test.patch` preserve the sibling
implementation; the weights were not modified.

<a id="xolotl-q2k-four-gpu"></a>
## Xolotl: four-GPU resident experts, corrected transfer handoff

**Measured** October 17 local / October 18, 2026 UTC.
Runtime: the same Xolotl base `6e4bc8e5c09cf732dfa25ccf3ecfc81e672e6d69`
and patched ggml base `3cf03257f219afbe7334045ff7c6a06ac68c627d`,
with the standard-GGUF adapter and new opt-in expert-layer sharding.
The corrected measured engine SHA-256 is
`4eef1f5697d70592029df38ce3aed7d72f143f4f7eeb6e93bed71c9e5554a7c3`.
Build settings remain system GCC/G++ 13.3, CUDA 13.4.92, Release,
architecture 75, native K-quant MMQ and fused FQ/HC enabled.

The **same ten hash-verified 1017 Q2_K shards** are loaded directly;
quantization, source revisions and source config are those documented
above. Expert gate/up use Q2_K, down uses Q3_K. No replacement checkpoint,
dense requantization, expert pruning, Engram skip or DSpark was used.
BF16 projections are widened exactly to F32. Resident prefill dispatch
logs identify native MMQ types `10/10/11` on each of the four CUDA owners.
MMQ and MMVQ retain their respective existing activation rounding; this
is not a whole-model bitwise-parity claim against another kernel/runtime.

### Placement and workload

Physical GPUs **3,2,1,0**, in that visible order, are explicitly selected.
Logical CUDA 0 keeps dense operations and expert layers 0-9; logical
CUDA 1/2/3 own layers 10-19/20-29/30-39. This includes the host's two
NVLink pairs and cross-pair PCIe, but is **not tensor parallelism**.
Remote expert results return through host memory; there is no NCCL
collective. Dense operations remain on physical GPU 3.

`--expert-gpus 0,1,2,3` enables persistent, free-VRAM-budgeted caches.
More than 98% of experts remain GPU-resident; only the nonresident tail
is pinned in RAM. The first 128-input run holds 15,129 resident / 231
pinned experts; the first 512-input run holds 15,119 / 241. The API holds
15,132 / 228. This is approximately 2.7-2.9 GiB of pinned expert tail,
not the former 120 GiB arena. `--arena-gib 16` caps each device's arena rather than
allocating four 16 GiB arenas unconditionally. `--pcie 1 --pf-b 0`,
zero route biases and disabled adaptive arenas/LRU/prefetch preserve
expert selection. Actual per-run resident/pinned counts are retained
in the logs; they vary slightly with dense scratch allocation.

Baseline: unchanged
[`benchmark-xolotl-ctx4096.env`](benchmark-xolotl-ctx4096.env), SHA-256
`7ed9c7ced1a052ef8a60f7d55e3d2f9d88af1b6cc8430558b2594be1f26f6d0f`.
Context 4,096, prompt-batch cap 512, dense prefill spans 32, native
128/512 input and 32 output tokens, three fresh-process repetitions.
The expert MMQ pieces can span the prompt batch; the dense span control
is not a runtime-independent global microbatch cap.
Native input IDs are byte-identical to the prior single-GPU Xolotl
inputs, repeating/truncating the 61-token fixture sequence.

API: the exact committed compiler fixture, 61 rendered input tokens,
ordered 64/1/64 output limits, temperature zero, non-thinking and
concurrency/request count 1/1. `--no-prefix-cache` disables prefix reuse,
not expert caches or filesystem caching. The sharded path keeps its
caches through prefill and uses layer-major batching, not the earlier
single-GPU short-prompt exact-pass path. Compact sharded buffers bypass
the streaming tier's obsolete 4.3 GiB reserve heuristic; allocation-failure
batch halving remains available.

These are **independently tuned residency/execution configurations**.
They are not a topology-only speedup experiment. The llama.cpp measurements
also use a different context and native token sequence; matching source
weights alone does not make a strict cross-runtime speedup comparison.

### Native results

| Native workload | Mean tok/s | Sample std deviation tok/s | Repetitions |
|---|---:|---:|---:|
| 128-token prefill | 74.14 | 0.89 | 3 |
| 512-token prefill | 147.27 | 0.88 | 3 |
| 32-token decode after 128-token input | 24.61 | 0.34 | 3 |
| 32-token decode after 512-token input | 23.48 | — | 3 |

All six fresh processes generated exactly 32 tokens; all three token-ID
sequences at each prompt length matched exactly. Inputs are synthetic
fixture repetitions, so their continuations repeat fixture text rather
than constituting the separate compiler-answer correctness gate.
All four owner devices dispatch useful MMQ work and report zero file-tier
expert reads during inference. Model loading and cache seeding are excluded.
Rates and sample deviations use the retained **rounded 0.01-second timers**:
`input_tokens / prompt_seconds` and
`(generated_tokens - 1) / decode_seconds`. All three 512-input decode timers
round to 1.32 s; their computed zero deviation does not establish zero
underlying variance, so the table leaves that deviation unreported.

### API results

The non-streaming `scripts/benchmark-api.py` harness ran directly against
the healthy Xolotl shim on `127.0.0.1:8092`, with the unchanged fixture and
baseline. A separately retained math warm-up returned `4`.

| Ordered API case | Input / output tokens | Elapsed seconds | End-to-end output tok/s |
|---|---:|---:|---:|
| Decode | 61 / 64 | 3.592578 | 17.814507 |
| Prefill-oriented | 61 / 1 | 1.035089 | Not a decode workload |
| Throughput (one request only) | 61 / 64 | 3.442107 | 18.593261 |

The prefill-oriented end-to-end prompt rate is **58.932128 tok/s**.
All counts match and all three benchmark requests finish at the output cap.
Repeated 64-token answers are **identical**, coherent compiler explanations;
the one-token answer matches their prefix. The corrected engine-session
log confirms all 61 prompt tokens are recomputed on every request,
`reused=0`, identical routed-expert counts, and zero file-tier expert reads.
Engine-only decode logs report 24.55/24.80 tok/s, excluding prefill;
the API table includes prefill and complete HTTP latency. No TTFT/TPOT
or API standard deviation was measured, and this is not a concurrency sweep.

### Outcome and operating limits

The corrected configuration reaches the requested approximate native
100-126 tok/s prefill / 20-30 tok/s decode range at the 512-token workload:
**147.27 prefill and 23.48 decode tok/s**. Short 128-token prefill is
74.14 tok/s; it should not be replaced by the longer-prompt rate.
API throughput approaches, but does not match, the previously measured
llama.cpp 20.16-22.17 output tok/s. Context, native inputs and execution
controls differ, so these observations are not a strict runtime ranking.
There is still **no measured thousands-of-tokens/s prefill result**.

Only context 4,096 and one active sequence are qualified. Native boundary
temperatures span 36-69 C; after the API series physical GPUs 0/1/2/3
are 50/52/62/75 C and hold 47,267/47,267/47,267/47,625 MiB respectively.
The API boundary samples report no active clock-event reasons, but there
is no continuous thermal/throttling trace. All benchmark processes were
stopped; allocations returned to 7/7/7/16 MiB with zero GPU utilization.

### Correctness and retained failed pilots

The four-device synthetic gate compares scalar/multi-token results with
the original tier, forces resident and pinned-tail execution on each GPU,
checks repeatability after different inputs and buffer release, and
consumes outputs from a nonblocking CUDA stream. Scalar/multi-token
relative error is at most 1e-6; MMQ versus the reference MMVQ path is
within 0.02 (observed 0.0106-0.0151, reflecting activation rounding).
Device restoration, persistent-cache lifetime and statistics also pass.
The CUDA engine, CPU expert library and CPU-only facade compile; ten
API placement tests pass. HIP/SYCL and full-model quality suites remain
unqualified.

The initial API launcher appended unsupported `--layer-split auto`;
explicit expert placement now suppresses this and GPU reordering.
More importantly, early apparently coherent pilot runs exposed a
**pageable H2D handoff race**: `cudaMemcpy` could return before completion,
while the dense graph ran on a separate nonblocking stream.
Tracing found identical layer-0 expert outputs and Engram inputs but
different post-layer-0 dense states. Explicitly synchronizing the copy's
default stream before returning fixed it: sampled intermediate hashes
and repeated 64-token greedy outputs became identical.

Earlier `smoke.log`, `probe512.log`, `pilot-cap32/` and
`failed-unsynchronized/` are **failed correctness configurations**, not
eligible performance measurements, regardless of their reported rates.
The diagnostic traces and token-equality assertions are retained separately;
temporary hash instrumentation was removed from the corrected build.

Evidence: `.benchmark-runs/deepseek-v4.1-flash-1017/xolotl-4gpu/`.
`comparison-manifest-final.txt` identifies the corrected binary, workload,
input hashes and device handoff. `run-native.sh`, per-repetition logs,
token outputs and GPU snapshots preserve the native sweep.
`server.json` preserves the direct API launch; no generic
`BACKEND=xolotl` integration is claimed. Source changes remain uncommitted
in the sibling repository and are preserved in `xolotl-tracked.patch`
and `xolotl-new-files.patch`; `provenance.sha256` covers those patches
and the measured executable.
`native-summary.json`, `native-decoded.txt`, `api-*.json`,
`api-text.log`, `api-engine-corrected.log` and GPU snapshots retain the
final measurements and assertions. The complete `engine.log` appends
multiple server sessions, including failed pilots; use
`api-engine-corrected.log` for the corrected API session.

<a id="xolotl-q2k-four-gpu-balanced"></a>
## Xolotl: balanced resident gather and device-side expert output

**Measured October 18, 2026. The 2x objective was not achieved.** The target
was at least 294.54 native prefill and 46.97 native decode tok/s at 512 input
tokens, relative to the corrected four-GPU baseline above. The final result
is **180.92 / 24.60 tok/s**, respectively. These are same-checkpoint,
same-input Xolotl comparisons, not controlled llama.cpp runtime speedups.

The exact ten-shard 264,515,416,800-byte artifact, source/GGUF revisions,
Q2_K gate/up, Q3_K down, embedded Engram and exact BF16 widening remain
unchanged. No re-quantization, route pruning, speculative decoding or
prefix reuse was enabled. Runtime/build bases remain Xolotl
`6e4bc8e5c09cf732dfa25ccf3ecfc81e672e6d69` and ggml
`3cf03257f219afbe7334045ff7c6a06ac68c627d`, Release, GCC 13.3,
CUDA 13.4.92, `sm_75`, with the additional retained source patches.
Measured executable SHA-256:
`80f9cb3aeaa6c6a1e0c013da5c47f71e8683549a17ce5163f646aab45a7d3d90`.

### Retained changes and controls

- Sharded expert output is summed on the owner GPU and transferred using
  CUDA's peer-copy API instead of application-level parts readback, CPU
  summation and pageable re-upload. Same-device output needs no copy.
  Remote copies complete before the dense nonblocking consumer runs.
  CUDA may internally stage transfers where direct peer access is unavailable.
- Optional `STRATA_RESIDENT_GATHER=1` copies up to eight unchanged resident
  expert blobs into compact MMQ-compatible staging. Resident experts are
  ordered by routed row count before grouping, reducing wasted MMQ work
  for groups containing both popular and rarely selected experts. The
  original cache-efficient slot layout is preserved. Unset the flag or
  set it to `0` to disable gathering; unsupported layouts retain the
  existing path.
- `STRATA_PROFILE_PREFILL=1` adds an opt-in CUDA-profiler capture range.
  Profiling was disabled for the final timed sweep.

The four Quadro RTX 8000 cards use `CUDA_VISIBLE_DEVICES=3,2,1,0`;
dense work stays on physical GPU 3 and expert ownership remains ten
contiguous layers per visible GPU. This is serial layer sharding for
residency, not four concurrent tensor-parallel expert computations.

The unchanged baseline is `benchmark-xolotl-ctx4096.env`, SHA-256
`7ed9c7ced1a052ef8a60f7d55e3d2f9d88af1b6cc8430558b2594be1f26f6d0f`:
context 4096, prompt batch 512, dense span 32, native 128/512 inputs and
32 outputs, three fresh-process repetitions each. Native IDs and API
fixture bytes are unchanged. The API fixture is 61 rendered input tokens,
SHA-256 `85f7108fc0957e2ed90be30cd0dab6ece5ee5ff75de60b18172327a70661d788`,
with 64/1/64 outputs, temperature zero and concurrency/requests 1/1.
The dense span is not a cross-runtime-equivalent microbatch setting.

### Final native measurements

Rates below are recomputed from the retained 0.01-second timers:
input/prompt seconds and `(generated - 1)/decode seconds`.
Deviations are sample standard deviations across three fresh processes.
The printed engine rates use finer internal timing and may differ slightly.

| Native workload | Prefill tok/s | Prefill sample SD | Decode tok/s | Decode sample SD | Prefill gain | Decode gain |
|---|---:|---:|---:|---:|---:|---:|
| 128 input, 32 output | 97.22 | 1.13 | 25.83 | 0.00* | 31.14% | 4.99% |
| 512 input, 32 output | 180.92 | 0.00* | 24.60 | 0.20 | 22.85% | 4.77% |

`*` All three 512-token prompt timers rounded to 2.83 s; all three
128-input decode timers rounded to 1.20 s. The resulting zero sample
deviations reflect timer resolution, not perfect reproducibility.
Gains use `(new mean / corrected baseline mean - 1) * 100`.
All six generated 32-token ID sequences equal the corresponding corrected
baseline output exactly. Every run reports zero file-tier expert reads.
Native before/after snapshots show 36-68 C across the cards; they are
boundary observations, not continuous thermal/throttling measurements.
Model loading and cache seeding are excluded from the timed phases.

### Final API measurements

Arithmetic warm-up returned `4`. The subsequent healthy-server series
disabled prefix reuse and retained zero reused tokens and zero file-tier
expert reads. Both 64-token compiler explanations are identical to each
other and to the earlier corrected response; the one-token answer is their
prefix. All reported input/output counts match the contract.

| Ordered case | Input/output | End-to-end seconds | Output tok/s | End-to-end prompt tok/s |
|---|---:|---:|---:|---:|
| Decode-oriented | 61/64 | 3.236165 | 19.776494 | 18.849471 |
| Prefill-oriented | 61/1 | 0.736784 | 1.357250 | 82.792227 |
| Repeated throughput case | 61/64 | 3.163179 | 20.232813 | 19.284400 |

The two 64-output API rates improve by 11.01% / 8.82% over their matching
earlier cases. These non-streaming rates include prefill and HTTP overhead;
they are not isolated decode rates. No TTFT, TPOT, concurrent-load,
long-context or full quality-suite result is claimed.

### Profiling, unsuccessful experiments and Strata review

Decode profiling placed approximately 20.29 ms/token in dense
attention/router work and 21.75 ms/token in expert execution before tuning.
The unsorted-gather probe reduced these to 19.11 / 19.19 ms/token, with
additional begin/finish overhead. Q2_K gate/up and Q3_K down dominate
standalone expert kernel time. These instrumented probes are not final
unprofiled performance measurements.

The unsorted-gather prefill trace recorded 82,694 kernel-launch API calls
and 4,592 stream synchronizations. Gather copies themselves consumed
approximately 314 ms of traced GPU kernel time. These observations motivate
row-balanced groups but also show why gathering alone cannot remove all
launch, dense-graph and quantized-matmul work.

| Experiment | Observed outcome |
|---|---|
| Sparse-gap MMQ grouping with the original slot layout | About 147.6 prefill / 23.55 decode tok/s; no meaningful gain |
| 256-byte-compatible padded MMQ stride, original budgeting | Failed: `c_out: out of memory` |
| Padded stride with accurate cache budgeting | 151.4 / 21.42 tok/s probe; padding reduced residency and hurt decode |
| Padded stride plus device-side sum/copies | 156.8 / 22.14 tok/s probe; padded cache changes were subsequently removed |
| Original layout plus unsorted resident gather | 157.8 / 24.78 tok/s probe |
| Dense span 64 with unsorted gather | 170.5 / 23.30 tok/s probe; separately tuned, not the span-32 final profile |
| Dense span 128 plus tier-graph request | Failed: 547.95 MiB dense-graph allocation OOM |
| Existing expert-tier CUDA graphs | Capture refused for all four children; explicitly fell back to direct launches |

Successful probes above retain matching first-32 token IDs; they are
single-run diagnostic results, not promoted three-repeat configurations.
The tier-graph implementation supports at most nine format-class entries,
whereas this model retains 40 per-layer layout entries. Enabling it safely
needs further capture/metadata work; it was not silently reported as active.
The sharded cache currently reserves a fixed 1 GiB per GPU; the existing
CLI `--vram-margin` is not wired into that budget.

The requested review of sibling Strata at `477ac13c` (`v0.1.45`) found no
`tools/v41` engine to port. In particular, `bd455008` accelerates **Q2_0,
not Q2_K**; `88a1c23f` targets Qwen small-column Q8_1 projection paths;
`996b9f84`, `33237ff3` and `f116778b` target QSA attention/scoring;
`9512b9c8` concerns other fused IQ expert geometries. None establishes a
drop-in acceleration for this DeepSeek Q2_K/Q3_K path. No unrelated Strata
kernel was copied or claimed as applicable.

Reaching 2x remains unresolved. The measured split leaves substantial dense
and expert work: additional cache alignment or a small copy reduction is
not sufficient. Larger gains would require further measured work on fused
quantized kernels, device-resident routing/metadata and graph scheduling,
or a different parallel execution design. This is not a proof that 2x is
impossible on this hardware.

Evidence: `.benchmark-runs/deepseek-v4.1-flash-1017/xolotl-double/`.
`final-manifest.env`, `final-identity.sha256`, `run-native-final.sh`,
six `final-*-*.log` files, token outputs and GPU snapshots identify the
final native sweep; `native-summary-final.json` retains calculations and
parity assertions. `server-final.json`, `run-api-final.py`,
`api-*-final.json`, `api-engine-final.log`, `api-text-final.log` and
`api-correctness-summary-final.json` retain the API run.
The Nsight reports, unsuccessful executables, build/test logs and OOM
diagnostics remain separate from the final sweep. `xolotl-tracked-final.patch`
and `xolotl-new-files-final.patch` preserve all sibling source changes;
`provenance-final.sha256` records their hashes and measured binary.
The API was stopped and all GPUs released after measurement.

## Failed VQ runtime build

October 17, 2026 (local): `Baekpica/ds4-dfm-rs` at
`81eade8aa3377a040bb852074ab41e9771256710`.
The exact-1017 VQ candidate was
`Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF`; its weights were not downloaded.

```bash
CUDA_VISIBLE_DEVICES=3 make ds4_cuda.o \
  CUDA_ARCH=sm_75 CUDA_HOME=/usr/local/cuda-13.4
```

**Failed:** six compile errors for incomplete
`nvcuda::wmma::fragment<..., __nv_bfloat16, ...>` types, including
`cuda/ds41_attn_mma.cuh:94-95,590-591` and `ds4_cuda.cu:9874-9876`.
These BF16 tensor-core kernels are incompatible with the selected Turing
target. Raw diagnostic: `preflight/build-sm75-cuda13.4.log`.
No load, generation or throughput result is claimed for this runtime.
