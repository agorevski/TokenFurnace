# Qwen4-35B-A3B

Target for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, hybrid linear/full attention, 256 experts)
using the Unsloth UD-Q4_K_M GGUF on llama.cpp.

## Profiles

| Profile | GPUs | Purpose |
|---|---|---|
| `llama-cpp-q4km-1gpu` (default) | GPU 3 | Single-stream latency baseline, 512k context |
| `llama-cpp-q4km-nvlink-2gpu` | GPUs 2,3 (NVLink pair) | Layer split within one NVLink pair |
| `llama-cpp-q4km-4gpu` | GPUs 0-3 | Layer split across both pairs (PCIe between pairs), 5 slots sharing a 1M-token unified KV pool |
| `llama-cpp-q4km-1gpu-ctx262k` | GPU 3 | Benchmark-baseline variant of the 1-GPU profile (262144 context) |
| `llama-cpp-q4km-4gpu-ctx262k` | GPUs 0-3 | Benchmark-baseline variant of the 4-GPU profile (262144 context, 1 slot) |

The default 1-GPU profile uses context 524288, and the default 4-GPU profile uses
1048576 context shared by `PARALLEL=5`. These do not match `benchmark.env`, so
benchmarks use the `-ctx262k` variants and the NVLink 2-GPU profile (all 262144).
All profiles use batch 8192, ubatch 2048, and prompt cache off (cold baseline).
See [PERFORMANCE.md](PERFORMANCE.md) for measured results.

Use the `nvidia_rs` kernel driver from
[`agorevski/nvdriver`](https://github.com/agorevski/nvdriver)
([hardware notes](../../hardware/4x-rtx8000/README.md#recommended-kernel-driver)).
It matched the stock 580 driver's results on every profile.

## Setup

```bash
./scripts/build-llama-cpp.sh                 # uses LLAMA_DIR/BUILD_DIR from target.env
./scripts/download-model.sh qwen4-35b-a3b llama-cpp-q4km-1gpu
./scripts/serve-model.sh qwen4-35b-a3b llama-cpp-q4km-1gpu   # port 8104
./scripts/benchmark-native.sh qwen4-35b-a3b llama-cpp-q4km-1gpu-ctx262k
```

Requires llama.cpp with the `qwen4` tokenizer and `qwen4exp` architecture. The
build at `f0f3fbc` does not have the tokenizer and fails with
`unknown pre-tokenizer type: 'qwen4'`. `59b7165` (upstream `master`, 2026-12-03)
works. `LLAMA_DIR` points at a separate clone (`/home/algore/GIT/llama.cpp-qwen4`)
so other targets' builds are unchanged.

## Model files

Downloaded to `/home/algore/models/qwen4-35b-a3b-gguf/UD-Q4_K_M/` (2 shards, 32.77 GiB).
Set `MODEL` to shard `00001`.

## Not supported yet

- The official BF16 safetensors (106 GiB) and vLLM were not run. The installed
  vLLM 0.17.1 does not include `qwen4_moe`.
- Vision input (`mmproj`) is not configured.
