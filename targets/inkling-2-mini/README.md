# Inkling-2-Mini

Looped MoE (text and image in, text out) from Thinking Machines, served on one
RTX 8000 (GPU 3) through llama.cpp. Measurements and comparisons are in
[`PERFORMANCE.md`](PERFORMANCE.md).

## Profiles

| Profile | Purpose |
|---|---|
| `llama-cpp-nvfp4-gpu3-ub512` (default) | Official `ggml-org` NVFP4 GGUF, microbatch 512. Fastest measured prefill; independently tuned, not strictly matched to the shared baseline. |
| `llama-cpp-nvfp4-gpu3` | Same NVFP4 artifact with the shared baseline's microbatch 2048. |
| `llama-cpp-q4km-gpu3` | Unsloth UD-Q4_K_M control, no speculation. Different quantization from NVFP4. |
| `llama-cpp-q4km-dspark-gpu3` | UD-Q4_K_M with the DSpark Q8_0 draft. Measured slower on this host; kept for reproduction. |

Baselines: [`benchmark.env`](benchmark.env) (shared, ubatch 2048) and
[`benchmark-ub512.env`](benchmark-ub512.env) (ubatch 512). Context 65,536, batch
8,192, cold cache, temperature 0.

## Models

Download with the target-aware downloader:

```bash
./scripts/download-model.sh inkling-2-mini llama-cpp-nvfp4-gpu3-ub512
```

The default `MODEL_DIR` is `/home/algore/models/inkling-2-mini-gguf` (`ggml-org/Inkling-2-Mini-GGUF`).
The Q4_K_M and DSpark profiles use `/home/algore/models/inkling-2-mini-unsloth-gguf`
(`unsloth/Inkling-2-Mini-GGUF`). The full safetensors checkpoint
(`thinkingmachines/Inkling-2-Mini`, about 20 GB NVFP4 + MXFP8) is in
`/home/algore/models/inkling-2-mini` but is not used by any profile here.

## Commands

```bash
./scripts/serve-model.sh inkling-2-mini llama-cpp-nvfp4-gpu3-ub512
./scripts/status.sh inkling-2-mini llama-cpp-nvfp4-gpu3-ub512
./scripts/benchmark-native.sh inkling-2-mini llama-cpp-nvfp4-gpu3
BASELINE=targets/inkling-2-mini/benchmark-ub512.env \
  ./scripts/benchmark-series.sh inkling-2-mini llama-cpp-nvfp4-gpu3-ub512 --output-dir "$PWD/out"
```

The server listens on port 8103.

## Known limits and blockers

- **Build path.** The repository's hardware profile names
  `/home/algore/llama.cpp-dspark-current`, which does not exist on this host.
  This target uses `/home/algore/GIT/llama.cpp-rtx8000/build-sm75`
  (`f0f3fbc50`), which contains `inkling2` support.
- **Context.** 262,144 tokens fails on one 48 GiB GPU at batch 8,192 (102 GB compute buffer). 65,536 is the largest tested context.
- **vLLM.** The model card's recipe requires vLLM ≥ 0.35 nightly with CUDA 13.2 wheels. The local vLLM 0.17.1 has no `inkling2` support, and Turing is not a verified GPU.
- **Speculative decoding.** DSpark lowers decode throughput on this host at 32K context (see `PERFORMANCE.md`). Do not enable it by default.
- **Prompt fixture.** `benchmark-prompt.txt` was generated to render to 32,768 tokens with this server's chat template and tokenizer. The checksum is recorded in `benchmark.env`. Do not regenerate it, or its checksum will change.
