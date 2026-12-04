# Qwen4-35B-A3B performance

## Prefill

| Runtime / Checkpoint | Native Workload | Tok/s | Std Deviation |
|---|---|---:|---:|
| [llama.cpp Q4_K_M, 1x GPU 3](#llama-cpp-q4km-1gpu) | 512-token prefill | 2479.83 | 7.55 |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair](#llama-cpp-q4km-nvlink-2gpu) | 512-token prefill | 2411.31 | 78.12 |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split](#llama-cpp-q4km-4gpu) | 512-token prefill | 2095.02 | 48.78 |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split](#llama-cpp-q4km-4gpu) | 4096-token prefill | 4520.48 | 12.68 |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair](#llama-cpp-q4km-nvlink-2gpu) | 4096-token prefill | 3599.12 | 7.26 |
| [llama.cpp Q4_K_M, 1x GPU 3](#llama-cpp-q4km-1gpu) | 4096-token prefill | 3193.52 | 4.80 |

## Decode

| Runtime / Checkpoint | Batch Size | Input Token Length | Aggregate tok/s | Std Deviation | Mean TFTT | Mean TPOT |
|---|---:|---:|---:|---:|---:|---:|
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair](#llama-cpp-q4km-nvlink-2gpu) | 1 | 0 (native synthetic) | 84.65 | 0.06 | — | — |
| [llama.cpp Q4_K_M, 1x GPU 3](#llama-cpp-q4km-1gpu) | 1 | 0 (native synthetic) | 84.29 | 0.54 | — | — |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split](#llama-cpp-q4km-4gpu) | 1 | 0 (native synthetic) | 75.68 | 4.76 | — | — |
| [llama.cpp Q4_K_M, GPUs 0-3 layer split](#llama-cpp-q4km-4gpu) | 1 | 32768 (API, 1024 out) | 47.67 | — | — | — |
| [llama.cpp Q4_K_M, GPUs 2,3 NVLink pair](#llama-cpp-q4km-nvlink-2gpu) | 1 | 32768 (API, 1024 out) | 46.11 | — | — | — |
| [llama.cpp Q4_K_M, 1x GPU 3](#llama-cpp-q4km-1gpu) | 1 | 32768 (API, 1024 out) | 37.29 | — | — | — |

Decode rows with input length 0 come from `llama-bench` (synthetic tokens,
128 generated, 5 repetitions). API rows are single non-streaming requests
(one run each, so no standard deviation), and their rate is end-to-end
`completion_tokens / elapsed`, which includes the 32,768-token prefill. Neither
harness reports TTFT or TPOT, so those columns are `—`.

## Measurement details

Measured 2026-12-04 on this host (4x Quadro RTX 8000, CUDA sm_75). Raw
artifacts are in `.benchmark-runs/qwen4-35b-a3b/20261204T043144Z/` (gitignored).

<a id="llama-cpp-q4km-1gpu"></a>
### llama.cpp Q4_K_M, 1x GPU 3

- Profile: `llama-cpp-q4km-1gpu` (`CUDA_VISIBLE_DEVICES=3`, layer split, flash attention on).
- Runtime: llama.cpp `59b7165` (upstream `master`, 2026-12-03), CUDA, `build-sm75`.
- Artifact: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q4_K_M` (2 shards, 32.77 GiB total;
  shard 1 `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` 23,664,328,800 bytes).
- Native: `llama-bench`, 512/4096 prefill and 128 decode, 5 repetitions, batch 8192, ubatch 2048, context 262144.
- API: 32,768 input / 1,024 output, temperature 0, concurrency 1, 1 request, cold (prompt cache off).
- Prefill API result (32,768 input / 1 output): 14.64 s, 2238 tok/s end-to-end.
- Decode API result: 27.46 s, 1,024 tokens, 37.29 tok/s.

<a id="llama-cpp-q4km-nvlink-2gpu"></a>
### llama.cpp Q4_K_M, GPUs 2,3 NVLink pair

- Profile: `llama-cpp-q4km-nvlink-2gpu` (`CUDA_VISIBLE_DEVICES=2,3`, `TENSOR_SPLIT=1,1`, layer split).
- Same runtime, artifact, workload, and cache state as above.
- API prefill (32,768 input / 1 output): 8.73 s. API decode: 22.21 s, 46.11 tok/s. Throughput case (same workload, 1/1): 45.67 tok/s.

<a id="llama-cpp-q4km-4gpu"></a>
### llama.cpp Q4_K_M, GPUs 0-3 layer split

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
- **Thermals:** GPU temperatures were not logged during runs (only before each run).
- **Warm-up:** a short unrelated request was sent before the API series, so JIT
  and first-touch costs are excluded from the timed cases.
