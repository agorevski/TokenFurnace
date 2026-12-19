# Qwen4-35B-A3B performance

## Prefill

| Runtime / Checkpoint | Native Workload | Tok/s | Std Deviation |
|---|---|---:|---:|
| [llama.cpp Q4_K_M, 1x GPU 3, nvidia_rs](#nvidia-rs-llama-cpp-q4km-1gpu) | 512-token prefill | 2483.25 | 12.26 |
| [llama.cpp Q4_K_M, 1x GPU 3, stock 580](#llama-cpp-q4km-1gpu) | 512-token prefill | 2479.83 | 7.55 |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, nvidia_rs](#nvidia-rs-llama-cpp-q4km-nvlink-2gpu) | 512-token prefill | 2429.35 | 12.43 |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, stock 580](#llama-cpp-q4km-nvlink-2gpu) | 512-token prefill | 2411.31 | 78.12 |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, stock 580](#llama-cpp-q4km-4gpu) | 512-token prefill | 2095.02 | 48.78 |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, nvidia_rs](#nvidia-rs-llama-cpp-q4km-4gpu) | 512-token prefill | 2069.09 | 53.09 |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, stock 580](#llama-cpp-q4km-4gpu) | 4096-token prefill | 4520.48 | 12.68 |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, nvidia_rs](#nvidia-rs-llama-cpp-q4km-4gpu) | 4096-token prefill | 4517.62 | 4.54 |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, stock 580](#llama-cpp-q4km-nvlink-2gpu) | 4096-token prefill | 3599.12 | 7.26 |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, nvidia_rs](#nvidia-rs-llama-cpp-q4km-nvlink-2gpu) | 4096-token prefill | 3580.67 | 5.47 |
| [llama.cpp Q4_K_M, 1x GPU 3, nvidia_rs](#nvidia-rs-llama-cpp-q4km-1gpu) | 4096-token prefill | 3206.19 | 4.10 |
| [llama.cpp Q4_K_M, 1x GPU 3, stock 580](#llama-cpp-q4km-1gpu) | 4096-token prefill | 3193.52 | 4.80 |

## Decode

| Runtime / Checkpoint | Batch Size | Input Token Length | Aggregate tok/s | Std Deviation | Mean TFTT | Mean TPOT |
|---|---:|---:|---:|---:|---:|---:|
| [llama.cpp Q4_K_M, 1x GPU 3, nvidia_rs](#nvidia-rs-llama-cpp-q4km-1gpu) | 1 | 0 (native synthetic) | 84.76 | 0.56 | — | — |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, nvidia_rs](#nvidia-rs-llama-cpp-q4km-nvlink-2gpu) | 1 | 0 (native synthetic) | 84.74 | 0.12 | — | — |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, stock 580](#llama-cpp-q4km-nvlink-2gpu) | 1 | 0 (native synthetic) | 84.65 | 0.06 | — | — |
| [llama.cpp Q4_K_M, 1x GPU 3, stock 580](#llama-cpp-q4km-1gpu) | 1 | 0 (native synthetic) | 84.29 | 0.54 | — | — |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, nvidia_rs](#nvidia-rs-llama-cpp-q4km-4gpu) | 1 | 0 (native synthetic) | 76.02 | 4.84 | — | — |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, stock 580](#llama-cpp-q4km-4gpu) | 1 | 0 (native synthetic) | 75.68 | 4.76 | — | — |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, nvidia_rs](#nvidia-rs-llama-cpp-q4km-4gpu) | 1 | 32768 (API, 1024 out) | 47.82 | — | — | — |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split, stock 580](#llama-cpp-q4km-4gpu) | 1 | 32768 (API, 1024 out) | 47.67 | — | — | — |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, nvidia_rs](#nvidia-rs-llama-cpp-q4km-nvlink-2gpu) | 1 | 32768 (API, 1024 out) | 46.45 | — | — | — |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair, stock 580](#llama-cpp-q4km-nvlink-2gpu) | 1 | 32768 (API, 1024 out) | 46.11 | — | — | — |
| [llama.cpp Q4_K_M, 1x GPU 3, stock 580](#llama-cpp-q4km-1gpu) | 1 | 32768 (API, 1024 out) | 37.29 | — | — | — |
| [llama.cpp Q4_K_M, 1x GPU 3, nvidia_rs](#nvidia-rs-llama-cpp-q4km-1gpu) | 1 | 32768 (API, 1024 out) | 36.98 | — | — | — |

Decode rows with input length 0 come from `llama-bench` (synthetic tokens,
128 generated, 5 repetitions). API rows are single non-streaming requests
(one run each, so no standard deviation), and their rate is end-to-end
`completion_tokens / elapsed`, which includes the 32,768-token prefill. Neither
harness reports TTFT or TPOT, so those columns are `—`.

"stock 580" rows were measured with NVIDIA's stock 580-series kernel module.
"nvidia_rs" rows were measured with the clean-room Rust kernel driver from
[`agorevski/nvdriver`](https://github.com/agorevski/nvdriver), which is the
recommended kernel driver for this host (see
[hardware notes](../../hardware/4x-rtx8000/README.md#recommended-kernel-driver)).
Everything else is identical between the two runs: the llama.cpp binary, model
bytes, profile settings, baseline, and prompt fixture.

## Kernel driver comparison: nvidia_rs vs stock 580

The two drivers perform the same within measurement noise on every topology.
No case differs by more than 2.4%, and most differ by less than 1%. Delta =
`nvidia_rs / stock − 1`.

| Topology | pp512 | pp4096 | tg128 | API decode tok/s | API prefill elapsed |
|---|---:|---:|---:|---:|---:|
| 1x GPU 3 | +0.1% | +0.4% | +0.6% | −0.8% | +0.2% (slower) |
| GPUs 2,3 NVLink | +0.7% | −0.5% | +0.1% | +0.7% | +0.4% (slower) |
| GPUs 0-3 layer split | −1.2% | −0.1% | +0.4% | +0.3% | +2.4% (slower) |

Each API case is one request, so these API deltas are within run-to-run noise.
`nvidia_rs` caused no correctness, load, or multi-GPU (P2P/NVLink) regression
for this workload.

## Measurement details

<a id="nvidia-rs-run"></a>
### nvidia_rs run (2026-12-19)

Measured 2026-12-19 on this host. Raw artifacts are in
`.benchmark-runs/qwen4-35b-a3b/20261219T180114Z/` (gitignored), including
1 Hz GPU telemetry (`gpu-telemetry.csv`), the module parameters, and the
`modinfo` output.

- Kernel driver: `nvidia_rs.ko` 0.4.0 from `agorevski/nvdriver` commit
  `f92349ca` (`/proc/driver/nvidia/version`: `580.196.07 ... (nvdriver clean-room Rust)`),
  GSP-RM ABI 580, `tu102_nvlink=Y`, `dyn_bar1_p2p=Y`, `NVreg_ForceP2P=17`,
  other parameters at their defaults. Linux 6.8.0-155-generic.
- User space: stock `libcuda.so.580.196.07` and `libnvidia-ml`, unmodified.
- Runtime: the same llama.cpp `59b7165` `build-sm75` binary as the stock run (not rebuilt).
- Profiles: `llama-cpp-q4km-1gpu-ctx262k`, `llama-cpp-q4km-nvlink-2gpu`, and
  `llama-cpp-q4km-4gpu-ctx262k`. The `-ctx262k` profiles are the 2026-12-04
  1-GPU and 4-GPU profiles (context 262144, `PARALLEL=1`). They are kept because
  the default `llama-cpp-q4km-1gpu` (512k context) and `llama-cpp-q4km-4gpu`
  (1M unified KV, 5 slots) profiles no longer match `benchmark.env`. The resolved
  manifests are byte-identical to the 2026-12-04 manifests apart from the profile name.
- Workload, prompt fixture, warm-up, and cache state are the same as the stock run.
  All API responses reported 32,768 prompt tokens and the requested completion
  count (`finish_reason=length`).

<a id="nvidia-rs-llama-cpp-q4km-1gpu"></a>
#### nvidia_rs: llama.cpp Q4_K_M, 1x GPU 3

- API prefill: 14.68 s (2233 tok/s end-to-end). API decode: 27.69 s, 36.98 tok/s.
  Throughput case (same workload, 1/1): 35.37 tok/s.

<a id="nvidia-rs-llama-cpp-q4km-nvlink-2gpu"></a>
#### nvidia_rs: llama.cpp Q4_K_M, GPUs 2,3 NVLink pair

- API prefill: 8.77 s. API decode: 22.05 s, 46.45 tok/s. Throughput case: 45.43 tok/s.

<a id="nvidia-rs-llama-cpp-q4km-4gpu"></a>
#### nvidia_rs: llama.cpp Q4_K_M, GPUs 0-3 layer split

- API prefill: 5.95 s. API decode: 21.41 s, 47.82 tok/s. Throughput case: 48.54 tok/s.

### Stock 580 run (2026-12-04)

Measured 2026-12-04 on this host (4x Quadro RTX 8000, CUDA sm_75). Raw
artifacts are in `.benchmark-runs/qwen4-35b-a3b/20261204T043144Z/` (gitignored).
Kernel driver: NVIDIA's stock 580-series module. The run artifacts did not
capture the exact module version or kernel; the user-space `libcuda` installed
at the time was 580.196.07.

<a id="llama-cpp-q4km-1gpu"></a>
#### stock 580: llama.cpp Q4_K_M, 1x GPU 3

- Profile: `llama-cpp-q4km-1gpu` (`CUDA_VISIBLE_DEVICES=3`, layer split, flash attention on).
- Runtime: llama.cpp `59b7165` (upstream `master`, 2026-12-03), CUDA, `build-sm75`.
- Artifact: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q4_K_M` (2 shards, 32.77 GiB total;
  shard 1 `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` 23,664,328,800 bytes).
- Native: `llama-bench`, 512/4096 prefill and 128 decode, 5 repetitions, batch 8192, ubatch 2048, context 262144.
- API: 32,768 input / 1,024 output, temperature 0, concurrency 1, 1 request, cold (prompt cache off).
- Prefill API result (32,768 input / 1 output): 14.64 s, 2238 tok/s end-to-end.
- Decode API result: 27.46 s, 1,024 tokens, 37.29 tok/s.

<a id="llama-cpp-q4km-nvlink-2gpu"></a>
#### stock 580: llama.cpp Q4_K_M, GPUs 2,3 NVLink pair

- Profile: `llama-cpp-q4km-nvlink-2gpu` (`CUDA_VISIBLE_DEVICES=2,3`, `TENSOR_SPLIT=1,1`, layer split).
- Same runtime, artifact, workload, and cache state as above.
- API prefill (32,768 input / 1 output): 8.73 s. API decode: 22.21 s, 46.11 tok/s. Throughput case (same workload, 1/1): 45.67 tok/s.

<a id="llama-cpp-q4km-4gpu"></a>
#### stock 580: llama.cpp Q4_K_M, GPUs 0-3 layer split

- Profile: `llama-cpp-q4km-4gpu` (`CUDA_VISIBLE_DEVICES=0,1,2,3`, `TENSOR_SPLIT=1,1,1,1`, layer split).
- GPUs 0-1 and 2-3 are NVLink pairs; the traffic between pairs crosses PCIe.
  Treat this as a separate topology, not a GPU 3 baseline.
- API prefill: 5.81 s. API decode: 21.48 s, 47.67 tok/s. Throughput case (same workload, 1/1): 48.71 tok/s.

### Failed attempt: llama.cpp `f0f3fbc` (`/home/algore/GIT/llama.cpp-rtx8000`)

The model loaded on that build failed with `error loading model vocabulary:
unknown pre-tokenizer type: 'qwen4'`. Results above are from upstream
`59b7165`, which supports the tokenizer.

## Configuration rationale

- The Unsloth UD-Q4_K_M GGUF (32.77 GiB) fits on one 48 GiB GPU with 262,144 context.
  Only 10 of 40 layers use full attention (`num_key_value_heads=2`, `head_dim=256`), so the KV cache is small.
- Context, batch, and ubatch match the `qwen3.8-27b` reference workload
  (262144 / 8192 / 2048) and are the same in every profile.
- The NVLink pair (2-3) keeps the layer split inside one NVLink pair. The
  four-GPU split adds PCIe hops between pairs.
- Prompt caching is off (`CACHE_PROMPT=0`) to match the cold baseline.

## Caveats

- **Quantization:** Unsloth UD-Q4_K_M, not Qwen's official BF16 safetensors (106 GiB, not downloaded).
  Results apply to this GGUF only.
- **Vision:** text-only. No `mmproj` was loaded.
- **Single runs:** the API cases are one request each, so no variance is
  reported. The native cases have 5 repetitions.
- **Output validation:** only a smoke test (`smoke-test.json`, valid answer,
  `finish_reason=stop`) was checked. The series harness does not retain
  response text, so generated quality across the 1,024-token runs was not checked
  beyond finish reason and token counts.
- **Prompt fixture:** `benchmark-prompt.txt` is the `qwen3.8-27b` reference text
  trimmed to exactly 32,768 rendered tokens with this model's chat template (SHA-256
  `75eb6931298b2e4c72a5e4f42722420599d16f1af67a4a487a7ada96259612ed`). The
  harness verified the count on every request.
- **Thermals:** the stock 580 run logged GPU temperatures only before each run. The
  nvidia_rs run logged them at 1 Hz. GPU 3 reached 89 °C and reported NVML
  software thermal slowdown (`0x20`) in 102 of 267 samples; GPU 2 reported it in
  11. Because the stock run has no matching data, thermal state is not controlled
  between the two driver runs. The close agreement of the results suggests similar throttling.
- **Warm-up:** a short unrelated request was sent before the API series, so JIT
  and first-touch costs are excluded from the timed cases.
