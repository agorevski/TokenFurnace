# DeepSeek V4.1 Flash 1017

Experimental text-only benchmark of the October 17 checkpoint, not the
September V4.1 release. **Measured:** native 128-/512-token prefill
18.52/19.07 tok/s; 32-token native decode 7.26 tok/s. The short API
61-input/64-output workload achieved 3.95–4.03 output tok/s end to end,
including prefill. See [PERFORMANCE.md](PERFORMANCE.md) for limitations.

**All four GPUs, 36 GPU layers:** native prefill 51.22/53.03 tok/s,
native decode 16.28 tok/s, and the same API workload 10.35–10.55 output
tok/s (6.07–6.18 seconds). This is faster with less CPU offload, not a
pure topology comparison; GPU 0/1 are included only in this explicit test.

**Fastest measured llama.cpp configuration:** all 40 transformer blocks and
the output head on the four GPUs, with CPU Engram, balanced placement
and microbatch 32. Native 128-/512-token prefill reaches 118.07/126.20
tok/s; native decode 29.81 tok/s; API 20.16–22.17 output tok/s
(2.89–3.17 s). This changes the microbatch baseline and is independently
tuned, not a strict comparison with the earlier profiles.

```bash
./scripts/serve-model.sh deepseek-v4.1-flash-1017 llama-cpp-q2k-4gpu-41layers-balanced-ub32
# Stop the server before this native sweep:
BASELINE=targets/deepseek-v4.1-flash-1017/benchmark-ub32.env \
  ./scripts/benchmark-native.sh deepseek-v4.1-flash-1017 llama-cpp-q2k-4gpu-41layers-balanced-ub32
```

The `10,10,10,11` fractions account for the output head's offload slot;
equal fractions overload GPU 0. VRAM is almost full, so larger contexts
and microbatches are not qualified. `tensor` split aborts in the loader;
`row` split is rejected by this build. Failure profiles are diagnostic only.

The selected artifact is `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF`,
revision `2c97dba3934f27a99767a90830e7519cc7b8b2d9`, all ten `Q2_K` shards
(264,515,416,800 bytes). This is a lossy quantization, not the official
FP8/FP4 checkpoint. It requires the V4.1 llama.cpp branch at
`2076412598e99127ea2554467b2b7530856895d3`; mainline support is not assumed.

```bash
./scripts/download-model.sh deepseek-v4.1-flash-1017
./scripts/serve-model.sh deepseek-v4.1-flash-1017
```

The profile selects physical GPUs 2,3 with equal layer splitting, fixes
17 GPU layers, disables automatic fitting, and keeps Engram tables on the
CPU. Remaining model weights use host RAM. The default stays on the pair;
select the measured faster four-GPU configuration explicitly when all
four cards are available:

```bash
./scripts/serve-model.sh deepseek-v4.1-flash-1017 llama-cpp-q2k-4gpu-cpu
./scripts/benchmark-native.sh deepseek-v4.1-flash-1017 llama-cpp-q2k-4gpu-cpu
```

Do not run the native sweep while the server is holding GPU memory.
The source and build paths currently reference the retained benchmark run.
This is a measured working configuration, not a proven fastest default.

`benchmark.env` defines a short-context workload: 2,048-token context,
512/128 token batch/microbatch caps, native 128-/512-token prefills and
32-token decode with three repetitions, plus a 61-input-token API fixture
with 64/1/64 output-token limits. The fixture count uses the exact 1017
tokenizer and official non-thinking chat renderer; server usage must agree.
This is not the repository's Qwen 32K/1K workload.

The alternative Baekpica VQ runtime failed to compile for `sm_75` because
its BF16 WMMA kernels require newer GPU hardware. See
[PERFORMANCE.md](PERFORMANCE.md) for provenance and run status.

## Xolotl 1017 support

The sibling `/home/algore/GIT/Xolotl` now loads this exact split Q2_K
checkpoint using an experimental standard-GGUF adapter, without converting
the weights or skipping embedded Engram. It supports the original GPU-3
path and an explicit four-GPU layer-sharded expert path on Turing.
The source config must be provided through `STRATA_V41_CONFIG`.

### Four-GPU resident experts

**Measured with balanced resident gather:** native 128-/512-token prefill
**97.22/180.92 tok/s**, native decode **24.60-25.83 tok/s**, with three
fresh-process repetitions per prompt length. Prefix-cold API 61-to-64
throughput is **19.78-20.23 output tok/s** (3.16-3.24 s end to end).
The 512-token gains over the previous corrected Xolotl build are **22.85%
prefill / 4.77% decode**, not the requested 2x. Repeated greedy responses
and all native generated token IDs match the corrected baseline.
This is not thousands of prefill tokens/s; context/workload
differences preclude a strict llama.cpp runtime speedup claim.

`--expert-gpus 0,1,2,3` assigns ten contiguous expert layers to each visible
GPU. Dense operations remain on logical GPU 0 (physical GPU 3 with the
order below); embedded Engram remains CPU-backed. Budgeted persistent
caches keep almost all experts on the GPUs, with only the remaining tail
pinned in RAM. There is no weight conversion, route pruning, DSpark or
file-tier expert traffic during the measured inference.

Run from this repository root, with all four GPUs free:

```bash
PRE="$PWD/.benchmark-runs/deepseek-v4.1-flash-1017/xolotl-preflight"
export CUDA_VISIBLE_DEVICES=3,2,1,0
export STRATA_V41_CONFIG="$PRE/config-1017.json"
export STRATA_NO_LARGEPAGES=1 STRATA_ARENA_REBAL=0 STRATA_SERVE_PASS_BIAS=0
export STRATA_RESIDENT_GATHER=1
unset STRATA_DENSE_REQUANT STRATA_DSPARK STRATA_SERVE_DSPARK
"$PRE/build-sm75/ds41_generate" \
  -m /home/algore/models/deepseek-v4.1-flash-1017-gguf/Q2_K/DeepSeek-V4.1-Flash-1017-Q2_K-00001-of-00010.gguf \
  --ids-file "$PRE/fixture.i32" -n 64 \
  --backend cuda --experts gpu --expert-gpus 0,1,2,3 \
  --ctx 4096 --prompt-batch 512 --prefill-chunk 32 --arena-gib 16 \
  --pcie 1 --pf-b 0 --route-bias 0 --route-bias-file 0 --no-enc-skip --stop 1
```

For the API, after stopping the native process, use the same environment:

```bash
python3 /home/algore/GIT/Xolotl/tools/v41/serve/serve_ds41.py \
  --engine strata \
  --config "$PWD/.benchmark-runs/deepseek-v4.1-flash-1017/xolotl-double/server-final.json" \
  --port 8092
```

The retained configuration disables prefix reuse. This mode requires CUDA,
distinct visible device IDs, uniform per-role expert formats, `--pcie 1`
and `--pf-b 0`. The original unsharded path remains the default; HIP, SYCL,
larger contexts, concurrent serving and a full quality suite are unqualified.
The gather flag is opt-in (`0` or unset disables it). The sharded cache
currently reserves a fixed 1 GiB per device, independently of
`--vram-margin`. Wider dense spans can run out of VRAM.
See [balanced-gather results and provenance](PERFORMANCE.md#xolotl-q2k-four-gpu-balanced)
and the [previous corrected four-GPU baseline](PERFORMANCE.md#xolotl-q2k-four-gpu).

### Historical single-GPU result

**Measured:** with a 120 GiB pinned expert arena and explicit 2,048 GPU
expert slots, native 128-/512-token prefill is 7.35/21.78 tok/s and native
decode about 1.22 tok/s. The exact 61-input/64-output API workload takes
96.42-98.94 seconds, or 0.65-0.66 output tok/s end to end. Math and coherent
compiler-output gates passed. This configuration is much slower in observed
serving performance than the four-GPU llama.cpp setup, but differs in
topology and context and is not a controlled runtime comparison.

See [the Xolotl results](PERFORMANCE.md#xolotl-q2k-turing) for settings,
failures, build provenance, retained source patches and raw measurements.
`benchmark-xolotl-ctx4096.env` is a separate 4,096-context baseline; the
existing llama.cpp baselines/defaults are unchanged. Launches used the
direct Xolotl engine/API shim, not the generic backend dispatcher.
