# Inkling-2-Mini

## Prefill

| Runtime / Checkpoint | Native Workload | Tok/s | Std Deviation |
|---|---|---:|---:|
| [llama.cpp UD-Q4_K_M, ub512 (FA on)](#q4km-ub512-fa-on-sweep) | 4096-token prefill | 706.72 | 11.73 |
| [llama.cpp NVFP4, ub512 (FA on)](#nvfp4-ub512-fa-on-sweep) | 4096-token prefill | 667.64 | 1.93 |
| [llama.cpp NVFP4, ub512 (FA off)](#nvfp4-fa-off-sweep) | 4096-token prefill | 652.02 | 6.03 |
| [llama.cpp NVFP4, ub2048 baseline (FA on)](#nvfp4-baseline-native) | 4096-token prefill | 547.41 | 4.96 |
| [llama.cpp UD-Q4_K_M, ub2048 (FA on)](#q4km-ub2048-fa-on-sweep) | 4096-token prefill | 542.43 | 2.49 |
| [llama.cpp NVFP4, ub2048 (FA on)](#nvfp4-ub2048-fa-on-sweep) | 4096-token prefill | 538.28 | 0.47 |
| [llama.cpp NVFP4, ub2048 (FA off)](#nvfp4-fa-off-sweep) | 4096-token prefill | 512.57 | 0.07 |
| [llama.cpp UD-Q4_K_M, ub512 (FA on)](#q4km-ub512-fa-on-sweep) | 512-token prefill | 1098.25 | 1.17 |
| [llama.cpp NVFP4, ub2048 baseline (FA on)](#nvfp4-baseline-native) | 512-token prefill | 1080.32 | 5.80 |
| [llama.cpp NVFP4, ub512 (FA off)](#nvfp4-fa-off-sweep) | 512-token prefill | 1052.16 | 1.35 |
| [llama.cpp UD-Q4_K_M, ub2048 (FA on)](#q4km-ub2048-fa-on-sweep) | 512-token prefill | 998.15 | 3.90 |
| [llama.cpp NVFP4, ub512 (FA on)](#nvfp4-ub512-fa-on-sweep) | 512-token prefill | 967.94 | 3.38 |
| [llama.cpp NVFP4, ub2048 (FA on)](#nvfp4-ub2048-fa-on-sweep) | 512-token prefill | 955.64 | 4.19 |
| [llama.cpp NVFP4, ub2048 (FA off)](#nvfp4-fa-off-sweep) | 512-token prefill | 936.23 | 4.67 |

## Decode

Values are the **end-to-end** output tok/s reported by `scripts/benchmark-api.py` for the 32,768-token prompt with 1,024 output tokens. Each includes the full prefill, so these rows rank end-to-end latency rather than isolated decode speed. Decode-only rates are in the detail sections. Each row is a single run (no repetitions), so std deviation and TFTT/TPOT are not available.

| Runtime / Checkpoint | Batch Size | Input Token Length | Aggregate tok/s | Std Deviation | Mean TFTT | Mean TPOT |
|---|---:|---:|---:|---:|---:|---:|
| [llama.cpp NVFP4, ub512 (independently tuned)](#nvfp4-ub512-api) | 1 | 32768 | 9.01 | — | — | — |
| [llama.cpp NVFP4, ub2048 baseline](#nvfp4-baseline-api) | 1 | 32768 | 7.99 | — | — | — |
| [llama.cpp UD-Q4_K_M, ub2048 control](#q4km-control-api) | 1 | 32768 | 7.92 | — | — | — |
| [llama.cpp UD-Q4_K_M + DSpark, ub2048](#q4km-dspark-api) | 1 | 32768 | 7.05 | — | — | — |

## Methodology and caveats

- Host: GPU 3 only (Quadro RTX 8000, `sm_75`, `CUDA_VISIBLE_DEVICES=3`). No other GPU was used.
- Runtime: llama.cpp `f0f3fbc50` (build 12803), built with CUDA `sm_75` in `/home/algore/GIT/llama.cpp-rtx8000/build-sm75`. The checkpoint's `inkling2` architecture support is in that tree; `/home/algore/llama.cpp-dspark-current` named in the repository's hardware profile does not exist on this host.
- Shared baseline: [`benchmark.env`](benchmark.env) (sha256 `c6fa7e04aacd28fdfd10e84a700b10599ad3d0230e0cba01218f3534c6eec8be`), context 65,536, batch 8,192, ubatch 2,048, cold cache, temperature 0. The API prompt is [`benchmark-prompt.txt`](benchmark-prompt.txt) (sha256 `04dc358807be129c4ee851e1a09dc3633f840638b0a3ba57a0a88e27353c0a1a`), verified to produce `prompt_tokens: 32768` through the chat endpoint.
- Independently tuned variant: [`benchmark-ub512.env`](benchmark-ub512.env) (sha256 `2ff8ba362ca1afea2b31ae0ec41440537705f4421b869454fd4f6ee01a2be703`), identical except `UBATCH_SIZE=512`. Its API result is not comparable to the shared baseline as a strict matched comparison.
- Quantization: the `NVFP4` rows use the official `ggml-org/Inkling-2-Mini-GGUF` file, which matches the source checkpoint's NVFP4 recipe. The `UD-Q4_K_M` rows use `unsloth/Inkling-2-Mini-GGUF`. These are **different quantizations of the same model**. Their differences are quantization, not runtime or topology. No speedup is computed across them as a runtime comparison.
- Native results come from `llama-bench` via `scripts/benchmark-native.sh` (5 repetitions, shared baseline) for the baseline profile and from ad-hoc `llama-bench` sweeps (2 repetitions) for the other rows.
- The two ub2048 NVFP4 `pp512` measurements differ by about 13% (1080.32 harness vs 955.64 sweep). Treat sub-15% prefill differences as within run-to-run variation on this host.
- The DSpark draft acceptance and the decode-only numbers were captured on a 512-token probe and from the API series, respectively. Generated text was **not retained** by the series harness. Output correctness was checked with separate probes (`17 * 23` returned `391`; a Python Fibonacci function was valid).
- Thermal state was not controlled between runs. GPU 3 was idle before each run.

## Results and interpretation

**Best measured prefill settings on this host:** NVFP4 with ubatch 512 and FA on. Relative to the baseline's ubatch 2048 (same quant, same FA):

- 32,768-token API prefill: 105.39 s → 90.82 s (−13.8% time; 310.93 → 360.79 tok/s).
- Native 4096-token prefill: 538.28 → 667.64 tok/s in the sweep (+24.0%).
- Native 512-token prefill: 955.64 → 967.94 tok/s (+1.3%, within noise).
- Native decode (tg128) is unchanged within noise (55.97 vs 55.83 tok/s).

Formula used: `(new − old) / old × 100`.

**Decode:** Decode-only throughput at 32K context is about 45 tok/s for NVFP4 (both ubatch settings) and about 42 tok/s for UD-Q4_K_M. Native short-context decode (tg128) is about 56–58 tok/s. Speculative decoding with the DSpark draft **lowers** decode throughput on this host at 32K context (about 26 tok/s, roughly 40% below the Q4_K_M control). The draft acceptance was 279 of 1,617 drafted tokens (17.3%) on a 512-token probe, which is too low to amortize the draft cost.

**Quantization:** UD-Q4_K_M is modestly faster than NVFP4 for native decode (58.0 vs 55.8 tok/s) and prefill, and about 6% slower at 32K API decode. Choose the quant by memory and fidelity; neither is a clear winner on speed.

**Context:** a 262,144-token context does not fit on one 48 GiB RTX 8000 at batch 8,192 (`cudaMalloc` failed for a 102,214 MiB compute buffer). A 65,536-token context loads and uses about 45 GB on GPU 3, which is the reference context for this target.

## Detail sections

<a id="nvfp4-baseline-native"></a>
### NVFP4 baseline, native (`llama-cpp-nvfp4-gpu3`, ub2048, FA on)

- Run: `.benchmark-runs/inkling-2-mini/native-20261128T062112Z/native.json` (repository harness `scripts/benchmark-native.sh`, 5 repetitions).
- Model: `Inkling-2-Mini-NVFP4.gguf`, sha256 `d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37`, 17,627,963,488 bytes.
- 512-token prefill: 1080.32 ± 5.80 tok/s. 4096-token prefill: 547.41 ± 4.96 tok/s. 128-token decode: 56.06 ± 0.06 tok/s.
- Warning: the harness's `pp512` value disagrees with the sweep run below (955.64). See the caveat above.

<a id="nvfp4-ub2048-fa-on-sweep"></a>
### NVFP4, ub2048, FA on (`llama-bench` sweep)

- Run: `.benchmark-runs/inkling-2-mini/sweep-nvfp4-fa-ub/bench.md`, 2 repetitions.
- 512 prefill: 955.64 ± 4.19. 4096 prefill: 538.28 ± 0.47. 128 decode: 55.97 ± 0.01 tok/s.

<a id="nvfp4-ub512-fa-on-sweep"></a>
### NVFP4, ub512, FA on (`llama-bench` sweep)

- Run: same as above.
- 512 prefill: 967.94 ± 3.38. 4096 prefill: 667.64 ± 1.93. 128 decode: 55.83 ± 0.06 tok/s.

<a id="nvfp4-fa-off-sweep"></a>
### NVFP4, flash attention off (`llama-bench` sweep)

- Run: same as above.
- ub2048: 512 prefill 936.23 ± 4.67, 4096 prefill 512.57 ± 0.07, 128 decode 53.81 ± 0.01.
- ub512: 512 prefill 1052.16 ± 1.35, 4096 prefill 652.02 ± 6.03, 128 decode 54.60 ± 0.11.

<a id="q4km-ub2048-fa-on-sweep"></a>
### UD-Q4_K_M, ub2048, FA on (`llama-bench` sweep)

- Run: `.benchmark-runs/inkling-2-mini/sweep-q4km-ub/bench.md`, 2 repetitions.
- Model: `Inkling-2-Mini-UD-Q4_K_M.gguf` (unsloth), sha256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae`, 16,610,544,608 bytes.
- 512 prefill: 998.15 ± 3.90. 4096 prefill: 542.43 ± 2.49. 128 decode: 56.87 ± 0.12 tok/s.

<a id="q4km-ub512-fa-on-sweep"></a>
### UD-Q4_K_M, ub512, FA on (`llama-bench` sweep)

- Run: same as above.
- 512 prefill: 1098.25 ± 1.17. 4096 prefill: 706.72 ± 11.73. 128 decode: 58.00 ± 0.06 tok/s.

<a id="nvfp4-baseline-api"></a>
### NVFP4 baseline, API (ub2048, 32,768 → 1,024)

- Run: `.benchmark-runs/inkling-2-mini/nvfp4/api-series/` (`benchmark-series.sh`, baseline `benchmark.env`, cold cache).
- Prefill case (1 output token): 105.39 s, 310.93 tok/s, `prompt_tokens: 32768`.
- Decode case (1,024 output tokens): 128.22 s total, 7.99 tok/s end-to-end, `finish_reason: length`.
- Derived decode phase (decode case minus prefill case): 22.83 s, about 44.9 tok/s.

<a id="nvfp4-ub512-api"></a>
### NVFP4, ub512, API (independently tuned, 32,768 → 1,024)

- Run: `.benchmark-runs/inkling-2-mini/nvfp4-ub512/api-series/` (baseline `benchmark-ub512.env`).
- Prefill case: 90.82 s, 360.79 tok/s. Decode case: 113.71 s total, 9.01 tok/s end-to-end.
- Derived decode phase: 22.89 s, about 44.7 tok/s.

<a id="q4km-control-api"></a>
### UD-Q4_K_M control, API (ub2048, no speculation, 32,768 → 1,024)

- Run: `.benchmark-runs/inkling-2-mini/q4km/api-series/`.
- Prefill case: 104.92 s, 312.32 tok/s. Decode case: 129.30 s total, 7.92 tok/s end-to-end.
- Derived decode phase: 24.38 s, about 42.0 tok/s.

<a id="q4km-dspark-api"></a>
### UD-Q4_K_M + DSpark, API (ub2048, 7 draft tokens, 32,768 → 1,024)

- Run: `.benchmark-runs/inkling-2-mini/dspark/api-series/`. Draft: `dspark-Inkling-2-Mini-Q8_0.gguf`, sha256 `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0`.
- Prefill case: 105.36 s, 311.02 tok/s. Decode case: 145.28 s total, 7.05 tok/s end-to-end.
- Derived decode phase: 39.92 s, about 25.7 tok/s (about 40% below the control).
- Acceptance on a 512-token probe: 279 accepted of 1,617 drafted (17.3%).

## Failed or unsupported configurations

- **262,144-token context** (`llama-cpp-nvfp4-gpu3` with the reference context): failed to load with `cudaMalloc failed` for a 102,214 MiB compute buffer on GPU 3. Retained in `.benchmark-runs/inkling-2-mini/server/server.log`. Not benchmarked.
- **vLLM**: the model card's vLLM recipe requires vLLM ≥ 0.35 (nightly, CUDA 13.2 wheels). The installed vLLM 0.17.1 has no `inkling2` support, and the recipe verifies only Blackwell, Hopper, and DGX Spark. Not benchmarked on this host.
- **Transformers (Python 3.11 and 3.13 environments)**: no `inkling2` model class in transformers 4.57.6 or 5.6.2.
- **FP4 hardware path not verified**: Turing has no native FP4 or MXFP8 tensor-core execution. The NVFP4 and Q8_0-labeled tensors in the GGUF run through llama.cpp's CUDA kernels; I did not verify which kernel path each tensor type takes on `sm_75`. Treat the NVFP4 numbers as measured for this build, not as evidence of hardware FP4 speed.
