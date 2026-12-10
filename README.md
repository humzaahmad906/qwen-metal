# qwen-metal

A from-scratch LLM inference engine for **Qwen3.5 and later Qwen models on Apple devices, Mac and iPhone**, written in C++ and Metal, with one goal: **run Qwen faster than MLX on the same hardware, with equal or better accuracy.**

MLX has to support every model and every shape. This engine supports only Qwen's small, fixed set of layer types (Gated DeltaNet, gated full attention, SwiGLU MLP, MoE, and the Qwen vision tower), so every hot path can be a hand-fused Metal kernel specialized at load time for the exact head sizes, layer mix and weight format of the checkpoint. MLX is used only as a speed baseline and as a source of ideas; the engine does not depend on it.

The engine follows an internal architecture document (scope, principles, the known MLX weak spots each design rule addresses, memory and execution model, roadmap) that is not part of this repository; its key rules are summarized under [Design rules in one screen](#design-rules-in-one-screen).

> **Status: work in progress.** This branch (`qwen3.5-08B`) targets **Qwen3.5-0.8B, text path first**. Vision, serving and larger models come later. Nothing here is production-ready yet.

## Platforms

The engine is a C++ core with Metal kernels behind a plain C ABI, with no Python or framework dependency at runtime, so the same code is meant to run on:

| Platform | Role | State |
|---|---|---|
| **macOS** on Apple silicon (M1 and later) | Development, testing and benchmarking against MLX; local apps and an OpenAI-compatible server later | Builds and runs today |
| **iOS / iPadOS** (iPhone and iPad) | On-device Qwen inside apps: Swift calls the C ABI, kernels ship as a precompiled `.metallib` | Planned: iOS build target, Swift wrapper, memory budget sized to the device |

Small models such as Qwen3.5-0.8B are the natural fit for phones, and the 8-bit weight format (47% fewer bytes than bf16 at near-identical quality, see below) matters even more there, where memory and bandwidth are tighter. Python in this repo is for tests, reference models and benchmarks only.

## Where it stands

| Milestone | What it means | State |
|---|---|---|
| M1a: correctness | Engine logits match Hugging Face fp32 within the bf16-vs-fp32 noise floor | **Done.** KL vs HF fp32 ≈ 1e-11 on all reference prompts; chunked prefill bit-identical to one-shot prefill; deterministic |
| M1b: speed | Beat mlx-vlm on prefill and batch-1 decode, same Mac, bf16 | **Partly.** bf16 decode at or slightly above mlx-vlm; prefill ~85–90% of mlx-vlm in the fast preset (exact preset slower, by design) |
| M1c: algorithmic speedups | Exact MTP speculative decoding, 8-bit weights behind a quality gate | **MTP done** (exact, 1.22–1.28× on code/JSON/math). **8-bit working** (quality at noise floor) but decode still slower than mlx-vlm's 8-bit; being optimized |
| M2: vision | Qwen3.5 ViT, merger, M-RoPE positions | Not started |
| iOS | iOS build target, Swift wrapper over the C ABI, on-device benchmarks vs MLX Swift | Not started |

### Accuracy vs Hugging Face fp32 (teacher-forced, 7 prompts)

| | KL mean (range) | Top-1 agreement |
|---|---|---|
| HF bf16 vs HF fp32 (the noise floor) | 2.0e-4 to 7.7e-4 | 100% |
| mlx-vlm bf16 | 2.2e-4 to 7.8e-4 | 96.6% to 100% |
| This engine, exact preset | ~1e-11 (prefill ~1e-10) | 100% |

The engine keeps activations in fp32 (weights stay bf16), so it reproduces the fp32 reference essentially exactly, about seven orders of magnitude tighter than mlx-vlm.

### Two presets

| Preset | Prefill GEMM | KV cache | Accuracy vs HF fp32 | Speed |
|---|---|---|---|---|
| **exact** (default) | split-bf16 (two bf16 MMAs per fp32 activation, ~2e-5 relative error) | fp32 | KL ~1e-11 | decode ≈ mlx-vlm; prefill slower |
| **fast** | bf16 | bf16 | KL ~1e-4 (mlx-vlm level) | decode ≥ mlx-vlm; prefill ~85–90% of mlx-vlm |

### Current numbers (M3 Pro, 18 GiB, Qwen3.5-0.8B)

| | This engine | mlx-vlm |
|---|---|---|
| bf16 decode, context 128 | 78 tok/s | 77 tok/s |
| bf16 decode, context 8K (bf16 KV) | 71.6 tok/s | 69.8 tok/s |
| Decode with exact MTP, code / JSON / math prompts | 97–102 tok/s | — |
| 8-bit decode, context 128 | 103 tok/s | 130 tok/s |
| Prefill 2K / 8K tokens, fast preset | ~2.9K / ~2.5K tok/s | 3.2K / 3.0K tok/s |

A full benchmark on an idle GPU, including mlx-vlm with its own MTP enabled, will replace this table.

### MLX baseline to beat (M3 Pro, 18 GiB, bf16, idle GPU)

| Prefill tokens | 128 | 512 | 2048 | 8192 |
|---|---|---|---|---|
| mlx-vlm prefill tok/s | 1,854 | 2,737 | 3,278 | 3,030 |

| Decode context depth | 128 | 2048 | 8192 |
|---|---|---|---|
| mlx-vlm decode tok/s | 75.8 | 76.7 | 72.6 |

Batch-1 decode is memory-bandwidth bound (about 1.5 GB of weights read per token, a third of it the tied 248K-row LM head), and mlx-vlm already reaches roughly 94% of the realistic ceiling. So beating it on decode comes from reading fewer bytes per generated token, not from kernel tuning alone:

- **Exact MTP speculative decoding.** Qwen3.5 ships a built-in multi-token-prediction head. Measured draft acceptance on the model's own output is 0.63 overall and 0.77 to 0.84 on code, math and JSON. Verification kernels here are bitwise batch-invariant, so speculative output is identical to plain greedy output. mlx-vlm's MTP path changed the greedy output on 14 of 32 test prompts. See [`docs/mtp_study.md`](docs/mtp_study.md).
- **8-bit weights.** Affine int8 with group size 64 (MLX's 8-bit format) reads 47% fewer bytes with KL vs bf16 at the noise-floor level and 100% top-1 agreement; 4-bit is too lossy for a 0.8B model. See [`docs/quant_study.md`](docs/quant_study.md).

Prefill is compute bound. There the engine adopts mlx's proven designs where they are faster (steel GEMM tiling, steel attention, packed Gated DeltaNet recurrence; MIT, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)) and adds Qwen-specific fusions on top. Engine surveys and kernel studies behind these choices are in [`docs/`](docs/).

## Repository layout

```
include/qie.h              Versioned C ABI (status codes, no exceptions across the boundary)
src/api.cpp                C ABI implementation
src/bindings.cpp           nanobind Python module `_qie` (tests and scripts)
src/metal/                 Objective-C++: device, buffers, command recording, pipeline cache
src/model/                 safetensors loader (mmap, no-copy Metal buffers), config parser, Qwen3.5 forward pass
src/kernels/               Metal kernels
  linear, pointwise,         v0 reference kernels (correct, simple)
  attention, gdn
  gemvf, gemmf_*, attnf*,    fast kernels (fused, specialized), being integrated
  gdnf*, probe
tests/kernels/             per-kernel tests against NumPy references
tests/ref/                 NumPy golden model + reference tests (HF dumps are generated, not committed)
tests/model/               end-to-end parity tests against Hugging Face
scripts/                   reference dump, MTP study, quantization study
bench/                     benchmarks: this engine vs mlx-vlm, kernel microbenchmarks
docs/                      exact model math, dev guide, study reports
```

## Build and test

Requirements (development happens on a Mac today; the iOS target is not wired up yet): Apple silicon Mac, macOS 15 or later, Xcode with the Metal toolchain, CMake, and [uv](https://github.com/astral-sh/uv).

```bash
# Python environment (dev only: tests, reference model, baselines)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch transformers mlx mlx-vlm safetensors huggingface_hub nanobind numpy pytest

# Model weights
.venv/bin/hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B

# Build the library, the Metal kernels (build/qie.metallib) and the Python module
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Hugging Face reference data for the parity tests (writes tests/ref/data/, a few hundred MB)
.venv/bin/python scripts/dump_reference.py

# Tests
PYTHONPATH=build .venv/bin/pytest tests -q

# Baselines and benchmarks
.venv/bin/python bench/bench_mlx.py --model models/Qwen3.5-0.8B
PYTHONPATH=build:. .venv/bin/python bench/micro_gemv.py
```

To add a kernel, drop `src/kernels/<name>.metal` and `tests/kernels/test_<name>.py` and rebuild; no CMake or binding changes are needed. Details in [`docs/dev.md`](docs/dev.md).

## Design rules in one screen

- All memory is planned once at load time from one budget; nothing is allocated or compiled per token.
- One command buffer per decode step or prefill chunk; the GPU drives the loop.
- Kernels are specialized per model config with Metal function constants, with separate kernels for decode, prefill and speculative verification.
- Errors are values, never exceptions across the C ABI.
- Correct before fast: every fast kernel is tested against a reference kernel and NumPy, and the model against Hugging Face fp32 logits.
- Every speed claim is measured against mlx-vlm on the same Mac, with the chip, macOS version and library versions recorded.

## License

No license has been chosen yet. All rights reserved until one is added.
