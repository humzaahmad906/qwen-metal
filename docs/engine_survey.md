# Apple Silicon LLM Inference Engine Survey

**Date:** 2026-12-09  
**Purpose:** Decide what to adopt, benchmark against, or ignore for qwen-metal.  
**Hardware context:** Development on M3 Pro (18 GB, 150 GB/s bandwidth).  
**Model context:** Qwen3.5-0.8B bf16 (Gated DeltaNet + gated-attention hybrid, MTP head).

---

## 1. Decision Table (One-Page Summary)

| Engine | Lang | License | Mac | iPhone | Qwen3.5 GDN | Verdict | Key Action |
|--------|------|---------|-----|--------|-------------|---------|------------|
| **MLX / mlx-lm / mlx-vlm** | C++/Metal/Python | [MIT](https://github.com/ml-explore/mlx/blob/main/LICENSE) | Yes | Via MLX Swift | Yes (native) | BENCHMARK-AGAINST | Primary baseline; study steel GEMM, SDPA, NAX kernels |
| **MLX Swift** | Swift/Metal | [MIT](https://github.com/ml-explore/mlx-swift/blob/main/LICENSE) | Yes | Yes | Yes | BENCHMARK-AGAINST | iPhone baseline |
| **llama.cpp (ggml)** | C/C++/Metal | [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) | Yes | Via wrappers | Yes (slow GDN) | BENCHMARK-AGAINST | Secondary baseline; study few-row MMA kernels |
| **Ollama** | Go (wraps MLX/ggml) | [MIT](https://github.com/ollama/ollama/blob/main/LICENSE) | Yes | No | Via MLX engine | IGNORE (wrapper) | -- |
| **LM Studio** | Electron (wraps MLX/ggml) | Proprietary | Yes | No | Via MLX engine | IGNORE (wrapper) | -- |
| **llamafile** | C/C++ (wraps ggml) | [Apache-2.0](https://github.com/Mozilla-Ocho/llamafile/blob/main/LICENSE) | Yes | No | Unclear | IGNORE | No distinct Metal path |
| **vllm-mlx** | Python/MLX | [Apache-2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE) | Yes | No | Yes (via MLX) | ADOPT-IDEA | Continuous batching, prefix cache design |
| **vllm-metal** | Python/MLX | [Apache-2.0](https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0) | Yes | No | Yes (via MLX) | BENCHMARK-AGAINST | Serving scenario |
| **oMLX** | Python/MLX | [MIT](https://github.com/jundot/omlx) | Yes | No | Yes (via MLX) | IGNORE | Thin MLX wrapper; oQ quant worth watching |
| **BaseRT** | C++/Metal | [Apache-2.0 CLI; proprietary engine](https://github.com/basecompute/baseRT) | Yes | Planned | Yes (Qwen3) | BENCHMARK-AGAINST | Closest peer; study their paper's design |
| **uzu (Mirai)** | Rust/Metal | [MIT](https://github.com/trymirai/uzu/blob/main/LICENSE) | Yes | Planned | Yes (0.8B) | BENCHMARK-AGAINST | Closest open-source peer |
| **MLC-LLM** | C++/TVM/Metal | [Apache-2.0](https://github.com/mlc-ai/mlc-llm/blob/main/LICENSE) | Yes | Yes (App Store) | Unlikely (GDN) | IGNORE | TVM codegen; GDN support unconfirmed |
| **ExecuTorch** | C++/Metal/CoreML | [BSD](https://github.com/pytorch/executorch/blob/main/LICENSE) | Yes | Yes | Unlikely | IGNORE | Experimental MLX delegate; no GDN |
| **Apple Core AI** | Swift/Metal | Proprietary | Yes (macOS 27) | Yes (iOS 27) | Unclear | WATCH | Pipelined decode engine |
| **Apple Foundation Models** | Swift | Proprietary | Yes | Yes | Apple models only | IGNORE | Closed model; no Qwen |
| **CoreML / MPSGraph** | Obj-C/Swift | Proprietary | Yes | Yes | Manual only | IGNORE | ANE path useful only for memory-constrained iOS |
| **Metal 4 / Neural Accelerators** | Metal | Apple SDK | M5+ | A19+ | N/A (API) | ADOPT-IDEA | Tensor ops for prefill GEMM on M5 |
| **PyTorch MPS** | Python/Metal | [BSD](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Yes | No | In principle | IGNORE | Trails MLX; bf16 bugs on M5 |
| **candle** | Rust/Metal | [MIT/Apache](https://github.com/huggingface/candle/blob/main/LICENSE-MIT) | Yes | In principle | Unlikely | IGNORE | MLX faster per maintainer |
| **mistral.rs** | Rust/Metal | [MIT](https://github.com/EricLBuehler/mistral.rs/blob/master/LICENSE) | Yes | No | Unlikely | IGNORE | No benchmarks found |
| **tinygrad** | Python/Metal | [MIT](https://github.com/tinygrad/tinygrad/blob/master/LICENSE) | Yes | No | In principle | IGNORE | No LLM benchmarks found |
| **ZML** | Zig | Proprietary (LLMD) | Claimed | No | Unlikely | IGNORE | Server-focused; no Apple benchmarks |
| **Burn/WGPU** | Rust/WGPU | [MIT/Apache](https://github.com/tracel-ai/burn/blob/main/LICENSE-MIT) | Via WGPU->Metal | No | No | IGNORE | WGPU dispatch overhead too high |
| **Exo** | Python/MLX | [Apache-2.0](https://github.com/exo-explore/exo/blob/main/LICENSE) (was GPL pre-Dec 2025) | Yes (multi-node) | No | Via MLX | IGNORE (not needed) | RDMA TP interesting; single-device targets only |
| **LiteRT-LM** | C++/Metal | [Apache-2.0](https://developers.google.com/edge/litert-lm/overview) | No | Yes | Gemma/Llama only | WATCH | 56 tok/s Gemma on iPhone; no Qwen3.5 |
| **ANEMLL** | Python/CoreML | [MIT](https://github.com/anemll/anemll) | Yes | Yes | Qwen3 (beta) | WATCH | ANE-only; LUT4 quality low |
| **Cactus** | C++/Rust | [Apache-2.0](https://github.com/cactus-compute/cactus) | Yes | Yes | Via GGUF | IGNORE | llama.cpp wrapper for mobile |
| **PocketPal / llama.rn** | React Native/ggml | [MIT](https://github.com/a-ghorbani/pocketpal-ai) | Yes | Yes | Via GGUF | IGNORE | llama.cpp bridge |
| **swift-transformers** | Swift/CoreML | [Apache-2.0](https://github.com/huggingface/swift-transformers) | Yes | Yes | Likely not GDN | IGNORE | HF reference; not perf-focused |
| **metalSPARSE** | Metal | UNVERIFIED (preprint; assumed MIT based on academic norms) | Yes | Yes | N/A (kernel) | ADOPT-IDEA | 2:4 sparse GEMV at 96% bandwidth |
| **metal-flash-attention** | Metal | [MIT](https://github.com/philipturner/metal-flash-attention/blob/main/LICENSE) | Yes | Yes | N/A (kernel) | ADOPT-IDEA (already adopted) | Basis for our attn kernels |
| **ThunderMittens** | Metal (DSL) | [MIT](https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx) | Yes | No | N/A (kernel) | WATCH | Within 15% of MLX; early stage |
| **mlx-mfa** | Metal/Python | [MIT](https://pypi.org/project/mlx-mfa/) | Yes | No | N/A (kernel) | ADOPT-IDEA | Sparse-bias attention; NAX paths |
| **ZMLX** | Metal/Python | [MIT](https://pypi.org/project/zmlx/) | Yes | No | N/A (kernel) | WATCH | Fused MoE dispatch; small gains |
| **SpQt** | Metal | UNVERIFIED (preprint) | Yes | Yes | N/A (kernel) | ADOPT-IDEA | Activation sparsity; 1.55x decode |
| **MTPLX** | Python/MLX | [MIT](https://github.com/youssofal/MTPLX/blob/main/LICENSE) | Yes | No | Yes | ADOPT-IDEA | MTP spec-decode |

**Exo license note:** The [aiwiki.ai entry](https://aiwiki.ai/wiki/exo/raw) says Exo switched from GPL-3.0 to Apache-2.0 in December 2025. The [current GitHub repo](https://github.com/exo-explore/exo) shows Apache-2.0 in its license badge and LICENSE file. We previously listed it as GPL-3.0 -- that was the pre-rewrite license.

**BaseRT engine availability note:** The [BaseRT repo](https://github.com/basecompute/baseRT) makes the CLI, format spec, and Python/JS bindings Apache-2.0, but the inference engine binary is **proprietary** and ships as a prebuilt artifact under a separate license. It **is downloadable and runnable** via `pip install basert` or `brew install basert`. We can benchmark it on our M3 Pro, but we cannot inspect or copy its Metal kernels.

---

## 2. Per-Engine Sections

### 2.1 MLX / mlx-lm / mlx-vlm (Apple)

**What:** Apple's open-source ML framework for Apple silicon. mlx-lm and mlx-vlm are the HuggingFace-integrated LLM/VLM runners. [MIT license](https://github.com/ml-explore/mlx/blob/main/LICENSE). Very active (v0.32.4 as of Oct 2026, per [PyPI](https://pypi.org/project/mlx/)).

**Metal kernels:** Steel GEMM (simdgroup matrix multiply, tiled), FlashAttention-style SDPA, fused RoPE, fused RMSNorm+linear. On M5, adds NAX (Neural Accelerator) kernels via Metal 4 tensor ops for SDPA and GEMM prefill ([Apple MLX on M5 research post](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)). Lazy evaluation fuses adjacent ops automatically. Supports Q2-Q8, bf16, fp16; group-quantization with configurable group size.

**Qwen3.5 support:** Full support including Gated DeltaNet layers. MLX has a chunk-parallel gated-delta-net op. This is the primary GDN implementation outside qwen-metal. MTP speculative decoding supported via [MTPLX](https://github.com/youssofal/MTPLX) (community project).

**Benchmarks (our M3 Pro, bf16, Qwen3.5-0.8B, from `bench/results/`):**
- Prefill: 1,871 / 2,870 / 3,224 / 2,979 tok/s at 128/512/2K/8K tokens
- Decode: 74.2 / 72.6 / 69.8 tok/s at 128/2K/8K context
- (MLX v0.32.5, mlx-vlm v0.8.4, macOS 27.0, 3 runs median)

**Benchmarks (other hardware, from papers):**
- M4 Max 128GB, Qwen3-0.6B Q4: 356 tok/s decode; Qwen3-8B Q4: 80 tok/s decode ([vllm-mlx paper, Table 1](https://arxiv.org/abs/2601.19139))
- M5 Pro: up to 4x prefill TTFT improvement vs M4; 19-27% decode boost ([Apple MLX M5 research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5))

**Accuracy:** KL vs HF fp32 ~ 2.2e-4 to 7.8e-4 (our measurement, `docs/quant_study.md`). MTP exactness: only 56.2% of prompts preserved greedy output (14/32 changed; `docs/mtp_study.md`).

**Verdict:** BENCHMARK-AGAINST. This is the primary baseline. Our engine beats MLX decode (77.3 vs 74.2 at 128ctx) and trails prefill (1,578 vs 2,870 at 512 tokens in split-bf16 mode; 2,542 vs 2,870 in bf16 mode). Study their NAX kernel paths for M5.

---

### 2.2 MLX Swift

**What:** Swift bindings for MLX. [MIT license](https://github.com/ml-explore/mlx-swift/blob/main/LICENSE). Runs on iOS/iPadOS.

**Benchmarks (iPhone 17 Pro, A19 Pro, from [DEV Community comparison by john-rocky](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42)):**
- Qwen3.5-2B 4-bit: 61.2 tok/s decode, 1,279 MB memory
- Gemma 4 E2B 4-bit: 47.5 tok/s decode, 2,900 MB memory

**Benchmarks (iPhone 17 Pro, from [apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench)):**
- Qwen3-0.6B: ~167 tok/s decode

**Verdict:** BENCHMARK-AGAINST for iPhone. The main competitor for on-device Qwen.

---

### 2.3 llama.cpp / ggml

**What:** C/C++ inference engine. [MIT license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE). Very active. The most widely deployed local LLM runtime.

**Metal kernels:** Hand-written MSL kernels for 32-wide SIMD groups. 26 quantization formats including Q2_K through Q8_K, BF16, MXFP4. Recent additions (Oct 2026): few-row MMA kernels for speculative/batched decode (~3x matmul speedup), Metal tensor-API flash attention for F16 KV on M5 (UNVERIFIED -- from [secondary summary](https://aiweekly.co/alerts/llamacpp-v060-lands-mtp-speculative-decoding-for-qwen4exp-and-first-party-glm); could not confirm PR number). Separate GEMV (decode) and GEMM (prefill) paths.

**Qwen3.5 GDN support:** Implemented via [PR #20340](https://github.com/ggml-org/llama.cpp/pull/20340) ("llama: enable chunked fused GDN path", merged 2026-03-11 by ggerganov) which includes sub-PR [#20361](https://github.com/ggml-org/llama.cpp/pull/20361) adding the Metal GDN kernel. Performance per the commit message: Qwen3.5-0.8B Q4_K_M on M4 Max, tg128: **170 to 213 tok/s (+25%)**. Before this fix, Qwen3-Next/Qwen3.5 on llama.cpp Metal was roughly 2.5x slower than MLX ([issue #19366](https://github.com/ggml-org/llama.cpp/issues/19366): ~24 tok/s llama.cpp vs ~60 tok/s MLX on Qwen3-Coder-Next Q4_K_M, M4 Pro).

**Benchmarks (from [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release), M4 Pro 16 GPU cores, tg128):**
- Qwen3-0.6B Q4: 297.4 tok/s decode
- Llama 3.2-1B Q4: 230.4 tok/s decode
- Llama 3.2-3B Q4: 102.4 tok/s decode

**Benchmarks (from [vllm-mlx paper Table 1](https://arxiv.org/html/2601.19139), M4 Max 128GB, Q4):**
- Qwen3-0.6B: 281.5 tok/s decode
- Qwen3-8B: 76.9 tok/s decode

**iPhone (from [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42), iPhone 17 Pro):**
- Qwen3.5-2B Q4_K_M: 39.1 tok/s decode, 1,479 MB memory

**MTP speculative decoding on Metal: slower than baseline.** [Issue #23752](https://github.com/ggml-org/llama.cpp/issues/23752) reports Qwen3.5-9B Q4_K_M on M1 Max: baseline 25.3 tok/s, with MTP draft-n-max=6 drops to 19.3 tok/s (-24%). The reporter says the draft evaluation overhead on Metal exceeds the speculative gain. This is consistent with the finding in [arXiv 2610.31479](https://arxiv.org/abs/2610.31479) ("Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon") that all evaluated speculative decoding methods reduce throughput on Apple hardware.

**Verdict:** BENCHMARK-AGAINST. Secondary baseline. Their GDN implementation is weaker than MLX's, so we should beat them on Qwen3.5. The few-row MMA kernel for speculative decode is worth studying (MIT).

---

### 2.4 Ollama / LM Studio / llamafile

**What:** User-facing wrappers around llama.cpp and/or MLX.

- **Ollama:** Go wrapper. Switched Mac backend to MLX in v0.19 (Mar 2026) for safetensors models ([Ollama blog post, summarized at levelup.gitconnected.com](https://levelup.gitconnected.com/ollama-mlx-nearly-doubles-llm-speed-on-your-mac-58-to-112-tok-s-and-your-old-models-get-none-of-fd1a9ec531fb)). GGUF models still use ggml. Qwen3.5-35B-A3B: 58->112 tok/s with MLX engine.
- **LM Studio:** Electron app. Ships both MLX and llama.cpp backends. UNVERIFIED: Qwen3.5-35B-A3B via MLX ~57 tok/s, via llama.cpp ~29 tok/s (from [a comparison blog](https://computingforgeeks.com/ollama-lm-studio-mlx-mac/); methodology unclear).
- **llamafile:** Wraps llama.cpp into a single executable. No distinct Metal path.

**Verdict:** IGNORE for engine comparison. These are UX layers. Benchmark against their underlying engines (MLX, llama.cpp) directly.

---

### 2.5 vllm-mlx

**What:** MLX-based serving engine with continuous batching, prefix caching, and multimodal support. [Apache-2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE). Active (Jan 2026 paper).

**Benchmarks (M4 Max 128GB, Q4, from [paper Table 1](https://arxiv.org/html/2601.19139)):**

| Model | vllm-mlx | vllm-metal | mlx-lm | llama.cpp |
|-------|----------|------------|--------|-----------|
| Qwen3-0.6B | 525.5 | 365.8 | 356.2 | 281.5 |
| Qwen3-4B | 159.0 | 137.3 | 128.9 | 118.2 |
| Qwen3-8B | 93.3 | 87.1 | 79.9 | 76.9 |
| Qwen3-30B-A3B | 109.7 | 110.3 | 107.4 | 89.9 |

Concurrent serving: 3.7x aggregate throughput scaling at 16 requests (Qwen3-0.6B).

**Key techniques:** SHA-256 prefix cache for text and vision, LRU eviction (512 MB default), continuous batching scheduler. No custom Metal kernels; relies on MLX's.

**Paper inconsistencies noted:** Abstract says 21-87% gain but Table 1 minimum is 17% (Qwen3-30B-A3B); abstract claims 4.3x scaling but Section 4.1 shows 3.7x; Qwen3-30B vllm-metal (110.3) is slightly faster than vllm-mlx (109.7) despite "consistently outperforms" claim.

**Verdict:** ADOPT-IDEA (prefix cache design, continuous batching scheduler). BENCHMARK-AGAINST for serving scenarios.

---

### 2.6 vllm-metal

**What:** Official vLLM plugin for Apple silicon. Uses MLX + vLLM scheduler. [Apache-2.0](https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0). Released Sep 2026.

**Benchmarks:** [SiliconBench](https://arxiv.org/abs/2609.19169) (NeurIPS 2026) found vllm-metal leads throughput at concurrency 16 on M5 Pro. Doubles throughput from concurrency 1 to 16 on Qwen3-0.6B. Full results not public at time of writing.

**Verdict:** BENCHMARK-AGAINST for serving scenarios on Mac.

---

### 2.7 BaseRT (Base Compute)

**What:** C++/Metal native inference engine. [GitHub repo](https://github.com/basecompute/baseRT): CLI/bindings are Apache-2.0, **engine binary is proprietary** (ships as prebuilt artifact under separate license). The engine **is downloadable** via `pip install basert` or `brew install basert` and can be benchmarked on our M3 Pro (`basert bench <model>`). Active ([paper Jul 2026](https://arxiv.org/abs/2607.00501), [M5 follow-up](https://arxiv.org/abs/2607.19438)).

**Metal kernels (from [HF blog](https://huggingface.co/blog/basecompute/basert-release)):** Hand-written. Separate GEMV (decode) and GEMM (prefill) per quant format. Inline dequantization (full-precision weights never written to memory). FlashAttention with online softmax. Fused attention path and FFN block. Zero-allocation decode (all buffers pre-allocated at load time). Chip-specific tuning per M-series generation. On M5: Metal 4 tensor-core kernels, Neural Accelerator routing for compute-bound prefill ([M5 paper](https://arxiv.org/abs/2607.19438)).

**Benchmarks (M4 Pro 16 GPU cores, tg128, from [HF blog](https://huggingface.co/blog/basecompute/basert-release)):**

| Model | Quant | BaseRT | llama.cpp | MLX |
|-------|-------|--------|-----------|-----|
| Qwen3-0.6B | Q4 | 464.5 | 297.4 | 343.6 |
| Qwen3-0.6B | Q8 | 321.2 | 219.8 | 255.3 |
| Llama 3.2-1B | Q4 | 295.4 | 230.4 | 257.8 |
| Llama 3.2-1B | Q8 | 183.8 | 160.7 | 159.2 |
| Llama 3.2-3B | Q4 | 117.3 | 102.4 | 112.1 |
| Llama 3.2-3B | Q8 | 70.9 | 65.1 | 65.5 |
| Gemma 4 E2B (dense) | Q4 | 127.7 | 107.0 | not reported |
| Gemma 4 26B-A4B (MoE) | Q4 | 62.2 | 58.0 | 69.3 |
| Qwen3-30B-A3B (MoE) | Q4 | 84.1 | 80.7 | 83.1 |

On M5 Pro ([arXiv 2607.19438](https://arxiv.org/abs/2607.19438)): up to 6.4x prefill vs llama.cpp, 1.75x decode vs llama.cpp, 1.33x decode vs MLX.

**vs. uzu (from [HF blog](https://huggingface.co/blog/basecompute/basert-release)):** BaseRT leads decode on 5/6 configs (up to 1.19x on Qwen3-0.6B). uzu leads prefill (4-13%), attributed to uzu's MPSGraph/ANE usage for prefill.

**Key observation:** Gains largest on small dense models, shrink on MoE (where MLX can be faster -- see Gemma 4 26B-A4B: MLX 69.3 vs BaseRT 62.2).

**Qwen3.5 support:** Qwen3 confirmed in benchmarks. Qwen3.5/3.6 listed in M5 paper model set but no separate GDN-specific benchmark reported.

**Verdict:** BENCHMARK-AGAINST. Closest architectural peer (C++/Metal, zero-alloc, specialized kernels). Their paper's design principles mirror ours. Cannot copy kernels (proprietary engine). Study their paper for techniques: chip-specific dispatch, prefill GEMM tiling, inline dequant.

---

### 2.8 uzu (Mirai)

**What:** Rust/Metal inference engine for Apple silicon. [MIT license](https://github.com/trymirai/uzu/blob/main/LICENSE). Active ([v0.5.21 on PyPI](https://pypi.org/project/uzu/0.5.21/)).

**Metal kernels:** Own Metal kernels for decode. Uses MPSGraph for some prefill operations (can hit ANE, per [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release)). Swift, Python, TypeScript, Rust bindings.

**Benchmarks:** UNVERIFIED vendor claim of ~8% faster decode than MLX at median (from [Korean discussion summary](https://discuss.pytorch.kr/t/uzu-mac-iphone-llm-apple-silicon-rust/12363); could not access Mirai's benchmark page directly). BaseRT paper shows uzu slightly behind BaseRT on decode, slightly ahead on prefill.

**Qwen3.5 support:** [PyPI examples](https://pypi.org/project/uzu/0.5.17/) show loading `alibaba:qwen3.5:0.8b:mirai:mirai-m:4`. Own model format via `lalamo` converter.

**Verdict:** BENCHMARK-AGAINST. MIT-licensed Rust/Metal peer. Worth running head-to-head on our M3 Pro with Qwen3.5-0.8B.

---

### 2.9 MLC-LLM (TVM)

**What:** TVM-based cross-platform engine with Metal backend. [Apache-2.0](https://github.com/mlc-ai/mlc-llm/blob/main/LICENSE). iOS app on [App Store](https://apps.apple.com/app/mlc-chat/id6448482937). Activity level unclear in 2026.

**Metal kernels:** TVM-generated Metal kernels. No hand-written Metal for attention/GEMM.

**Qwen3.5 support:** Unclear. GDN layers require custom TVM scheduling rules that likely do not exist.

**Benchmarks (from [arXiv 2511.05502](https://arxiv.org/abs/2511.05502), M2 Ultra 192GB):** MLC-LLM had faster TTFT than MLX on moderate prompts, but lower sustained throughput (qualitative; exact numbers in PDF only).

**Verdict:** IGNORE. TVM codegen unlikely to handle GDN. Falling behind MLX and llama.cpp on Apple silicon.

---

### 2.10 ExecuTorch (Meta)

**What:** PyTorch's on-device inference framework. [BSD](https://github.com/pytorch/executorch/blob/main/LICENSE). Experimental [MLX delegate](https://pytorch.org/blog/running-pytorch-models-on-apple-silicon-gpus-with-the-executorch-mlx-delegate/) for Mac GPU. New [Core AI delegate](https://docs.pytorch.org/executorch/main/backends/coreai/coreai-overview.html) for macOS/iOS 27.

**Verdict:** IGNORE. Experimental on Apple GPU; no GDN support; better alternatives exist.

---

### 2.11 Apple Core AI (iOS/macOS 27)

**What:** Apple's new on-device inference framework. Proprietary. Announced WWDC 2026. [Developer docs](https://developer.apple.com/documentation/coreai).

**Key feature:** Pipelined decode engine runs the token loop inside the OS runtime. Ahead-of-time compilation. Available on A17 Pro/M1 and newer.

**Benchmarks (from a single [Hacker News post](https://news.ycombinator.com/item?id=48501751) by a developer who ported models, beta software):**
- iPhone 17 Pro, Qwen3-0.6B: Core AI pipelined engine 181 tok/s vs MLX 112 tok/s (1.6x, same phone, same model export)
- iPhone 17 Pro, Qwen3.5-0.8B: 71.9 tok/s
- M4 Max, Qwen3.5-0.8B: 210 tok/s

**Pipelined engine speedup (from [Qiita article](https://qiita.com/john-rocky/items/749623920de66e43c888), UNVERIFIED -- hardware not stated, model "qwen3.5"):** A custom per-token decode loop measured 58.5 tok/s; the same weights through the pipelined engine measured 204 tok/s (~3.5x). The gain comes entirely from eliminating CPU-GPU round-trips per token -- same weights, no custom kernels. Hardware and test conditions not specified in the article.

**Verdict:** WATCH closely. If Core AI supports custom model architectures (GDN), it could be a deployment target. Currently unclear whether arbitrary architectures are supported or only Apple's own model zoo. The pipelined-decode-engine concept is worth understanding for our own engine design.

---

### 2.12 Metal 4 / Neural Accelerators / Metal Performance Primitives

**What:** Apple's latest GPU API additions (macOS 26.2+, M5 chips). Neural Accelerators are on-die matrix units in each GPU core on M5. Metal Performance Primitives (MPP) provides cooperative_tensor and TensorOps APIs.

**Key details (from [Apple MLX M5 research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)):**
- MLX v0.31+ uses NAX kernels for SDPA and GEMM on M5
- Prefill (compute-bound) benefits most: up to 4x TTFT improvement vs M4
- Decode (bandwidth-bound) sees 19-27% boost
- BaseRT uses hand-written Metal 4 tensor-core kernels for prefill GEMM ([arXiv 2607.19438](https://arxiv.org/abs/2607.19438))

**Verdict:** ADOPT-IDEA for M5 support. When targeting M5, our prefill GEMM and attention kernels should use the tensor API for the Neural Accelerators. For M1-M4 (our current dev hardware), this is not relevant yet.

---

### 2.13 PyTorch MPS

**What:** PyTorch's Metal Performance Shaders backend. [BSD](https://github.com/pytorch/pytorch/blob/main/LICENSE).

**Verdict:** IGNORE. Trails MLX substantially per [arXiv 2511.05502](https://arxiv.org/abs/2511.05502). Memory limits on large models. bf16 softmax NaN bug reported on M5 Max ([Apple Developer Forums](https://developer.apple.com/forums/thread/841213)). No advantage for LLM inference.

---

### 2.14 candle / mistral.rs (Rust)

**What:** HuggingFace's Rust ML framework ([candle](https://github.com/huggingface/candle)) and EricLBuehler's inference engine ([mistral.rs](https://github.com/EricLBuehler/mistral.rs)). Both MIT. Metal backends exist but are under-optimized.

**Verdict:** IGNORE. No competitive Apple silicon benchmarks found. A code comment in the [car-inference crate](https://docs.rs/crate/car-inference/0.26.0/source/src/backend/mlx.rs) says MLX provides significantly better throughput than candle.

---

### 2.15 tinygrad / ZML / Burn

**What:** Alternative ML frameworks with Metal or WGPU backends.
- tinygrad: Python/Metal, [MIT](https://github.com/tinygrad/tinygrad). No LLM benchmarks found on Apple silicon.
- ZML: Zig-based. LLMD server claims Metal support per [TechCrunch](https://techcrunch.com/?p=3139750) but no benchmarks.
- Burn: Rust/WGPU->Metal. WGPU dispatch overhead makes it non-competitive per [arXiv 2604.02344](https://arxiv.org/abs/2604.02344) ("Characterizing WebGPU Dispatch Overhead for LLM Inference").

**Verdict:** IGNORE all three for inference performance.

---

### 2.16 Exo (Distributed)

**What:** Distributed inference across Apple silicon nodes via MLX. [Apache-2.0](https://github.com/exo-explore/exo/blob/main/LICENSE) (changed from GPL-3.0 in Dec 2025 per [aiwiki](https://aiwiki.ai/wiki/exo/raw)). Active (supports [RDMA over Thunderbolt](https://github.com/exo-explore/exo), tensor parallelism).

**Benchmarks:** [README charts](https://github.com/exo-explore/exo) show Qwen3-235B 8-bit and DeepSeek V3.1 671B on 4x M3 Ultra. UNVERIFIED claim of 3.2x speedup on 4 devices from a [fork README](https://github.com/Deepzima/exo). Mixed Apple+NVIDIA clusters do not work.

**Verdict:** IGNORE. License is now Apache-2.0 (corrected from earlier draft), but RDMA/TP is not needed for single-device targets.

---

### 2.17 LiteRT-LM (Google)

**What:** Google's on-device inference engine. [Apache-2.0](https://developers.google.com/edge/litert-lm/overview). iOS via Swift API (Metal GPU backend).

**Benchmarks (iPhone 17 Pro, from [Google dev blog, May 2026](https://developers.googleblog.com/en/blazing-fast-on-device-genai-with-litert-lm/)):**
- Gemma 4 E2B INT4 QAT, GPU: 56 tok/s decode, 2,878 tok/s prefill, 0.3s TTFT, 1,450 MB peak CPU memory

**Benchmarks (iPhone 17 Pro, from [apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench)):**
- Qwen3-0.6B: 121 tok/s (vs MLX 167, Core AI 193)

**Verdict:** WATCH. Fast on Gemma but trails MLX on Qwen. No Qwen3.5 support confirmed.

---

### 2.18 ANEMLL

**What:** Pipeline to convert HF models to ANE-optimized CoreML. [MIT](https://github.com/anemll/anemll). Active (v0.3.5 beta).

**Key detail (from [repo README](https://github.com/anemll/anemll)):** Runs inference entirely on the Apple Neural Engine. LUT4 quality is fairly low due to lack of block quantization on ANE. Qwen3 fix added in recent beta.

**Benchmarks (from [apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench) and [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42)):** CoreML-LLM variant uses 241 MB for Qwen3.5-2B INT4 (vs 1,279 MB for MLX Swift). Decode ~28 tok/s on iPhone 17 Pro (slower than MLX/llama.cpp but drastically lower memory).

**Verdict:** WATCH. Interesting for extreme memory-constrained iPhone scenarios. Quality concerns with LUT4.

---

### 2.19 Mobile Wrappers (Cactus, PocketPal, swift-transformers)

- [Cactus](https://github.com/cactus-compute/cactus) (Apache-2.0): Cross-platform mobile wrapper. Moved to its own format in v1 but still llama.cpp-based engine.
- [PocketPal](https://github.com/a-ghorbani/pocketpal-ai) (MIT): React Native app wrapping [llama.rn](https://github.com/nicepkg/llama.rn).
- [swift-transformers](https://github.com/huggingface/swift-transformers) (Apache-2.0): HF Swift/CoreML reference implementation.

All wrap llama.cpp or CoreML. No distinct Metal kernel innovation.

**Verdict:** IGNORE for engine comparison. Potential deployment vehicles for our C ABI on iPhone.

---

### 2.20 Kernel Libraries

#### metal-flash-attention (philipturner)
[MIT](https://github.com/philipturner/metal-flash-attention/blob/main/LICENSE). Reference Metal attention implementation. [Repo README](https://github.com/philipturner/metal-flash-attention) reports 90.5% ALU (Dense) and 93.3% ALU (FP16) utilization. Already adopted as design source for our attention kernels. Last repo push: 2024-08-27 per [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Fphilipturner%2Fmetal-flash-attention).

#### mlx-mfa
[MIT](https://pypi.org/project/mlx-mfa/). Metal attention kernels for MLX. [v2.35.0](https://pypi.org/project/mlx-mfa/2.35.0/) reports 1.95-11.57x vs MLX SDPA+bias on sparse attention at density [0.01, 0.50] on M5+. NAX V6 path uses Apple's NAXFrag primitives directly. Routes forward attention to Apple's kernel on M5+ where it wins.

**Worth studying:** Sparse-bias attention paths, NAX kernel design.

#### ThunderMittens (Stanford)
[MIT](https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx). Metal port of ThunderKittens DSL. [Blog post (Nov 2024)](https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx): attention within +/-15% of MLX, GEMM ~9% faster on most sizes. Early stage. Based, FFTConv, Mamba kernels planned but not shipped.

#### metalSPARSE
[arXiv 2611.14545](https://arxiv.org/abs/2611.14545). First 2:4 semi-structured sparse GEMV for Apple GPUs. MLP chain at 87.5 GB/s = 96% of M2 STREAM bandwidth. Verifying 4 draft tokens costs 0.99 of one token. Above B=8, GEMV tiers lose to GEMM. License: UNVERIFIED (preprint; no repo link found).

**Worth studying:** Compressed-weight streaming with register expansion. Direct applicability if we implement weight pruning.

#### SpQt (Activation Sparsity)
[arXiv 2511.04477](https://arxiv.org/abs/2511.04477). Pairs low-bit quantized weights with activation-sparsity-aware GEMV kernels. Up to 1.55x decode speedup at 50% sparsity on Apple GPUs (Llama-3-8B Q4_K, iPhone Air: decode step 71.8ms to 43.3ms). Power drops from 18.1 to 10.6W on M4 Pro at 50% sparsity. License: UNVERIFIED (preprint).

#### ZMLX (Fused MoE Dispatch)
[MIT](https://pypi.org/project/zmlx/). Fused Metal kernels for MoE routing dispatch via `mx.fast.metal_kernel`. [v0.9.2](https://pypi.org/project/zmlx/0.9.2/): 1.7-2% on Qwen3-family, 5-12% on LFM2-8B-A1B. Some gains require custom MLX fork; stock MLX can be neutral to slightly negative on Qwen3-30B.

#### MTPLX (MTP Speculative Decoding)
[MIT](https://github.com/youssofal/MTPLX). MTP speculative decoding for MLX.

**Benchmark conditions (from [GitHub README](https://github.com/youssofal/MTPLX)):**
- **2.24x claim:** "measured 1.6x on a 16 GB M4 Mac mini and 2.24x on an M5 Max" -- specific model, quant, prompt, and depth for the 2.24x ratio are not stated in the README. The [benchmarks page](https://mtplx.com/benchmarks) is linked but its contents were not accessible.
- **63 tok/s figure:** Closest match in README is Qwen3.8 Flash Next Optimized Speed on M5 Max 128GB, fans at maximum, 65,502-token prompt, 512 generated tokens, thinking off, MTPLX v2.12.0: 63.5 tok/s. No temperature/top_p/top_k given for this row.
- **1.6x on M4 Mac mini:** Likely from Qwen3.5-9B, depth-1, 14.4 tok/s baseline to 23.0 tok/s (inferred from README text; not explicitly linked).
- Sampler settings for the main benchmark: target temp=0.6, top_p=0.95, top_k=20; draft temp=0.70.

All MTPLX numbers are vendor-reported. No independent reproduction found.

---

## 3. Benchmark Compendium

### 3.1 Decode Throughput (tok/s, batch-1)

| Engine | Model | Quant | Chip | Ctx | tok/s | Source | Date |
|--------|-------|-------|------|-----|-------|--------|------|
| **qwen-metal** | Qwen3.5-0.8B | bf16 | M3 Pro | 128 | 77.3 | `bench/results/qie_*.json` | 2026-12-09 |
| **qwen-metal** | Qwen3.5-0.8B | bf16 | M3 Pro | 2K | 76.1 | `bench/results/qie_*.json` | 2026-12-09 |
| **qwen-metal** | Qwen3.5-0.8B | bf16 | M3 Pro | 8K | 65.9 | `bench/results/qie_*.json` | 2026-12-09 |
| **mlx-vlm** | Qwen3.5-0.8B | bf16 | M3 Pro | 128 | 74.2 | `bench/results/mlx_*.json` | 2026-12-09 |
| **mlx-vlm** | Qwen3.5-0.8B | bf16 | M3 Pro | 2K | 72.6 | `bench/results/mlx_*.json` | 2026-12-09 |
| **mlx-vlm** | Qwen3.5-0.8B | bf16 | M3 Pro | 8K | 69.8 | `bench/results/mlx_*.json` | 2026-12-09 |
| BaseRT | Qwen3-0.6B | Q4 | M4 Pro | 128 | 464.5 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| MLX | Qwen3-0.6B | Q4 | M4 Pro | 128 | 343.6 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| llama.cpp | Qwen3-0.6B | Q4 | M4 Pro | 128 | 297.4 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| BaseRT | Qwen3-0.6B | Q8 | M4 Pro | 128 | 321.2 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| MLX | Qwen3-0.6B | Q8 | M4 Pro | 128 | 255.3 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| llama.cpp | Qwen3-0.6B | Q8 | M4 Pro | 128 | 219.8 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| BaseRT | Llama 3.2-1B | Q4 | M4 Pro | 128 | 295.4 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| BaseRT | Llama 3.2-3B | Q4 | M4 Pro | 128 | 117.3 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| BaseRT | Llama 3.2-3B | Q8 | M4 Pro | 128 | 70.9 | [BaseRT HF blog](https://huggingface.co/blog/basecompute/basert-release) | 2026-07 |
| vllm-mlx | Qwen3-0.6B | Q4 | M4 Max | -- | 525.5 | [vllm-mlx paper T1](https://arxiv.org/html/2601.19139) | 2026-01 |
| mlx-lm | Qwen3-0.6B | Q4 | M4 Max | -- | 356.2 | [vllm-mlx paper T1](https://arxiv.org/html/2601.19139) | 2026-01 |
| llama.cpp | Qwen3-0.6B | Q4 | M4 Max | -- | 281.5 | [vllm-mlx paper T1](https://arxiv.org/html/2601.19139) | 2026-01 |
| vllm-mlx | Qwen3-8B | Q4 | M4 Max | -- | 93.3 | [vllm-mlx paper T1](https://arxiv.org/html/2601.19139) | 2026-01 |
| mlx-lm | Qwen3-8B | Q4 | M4 Max | -- | 79.9 | [vllm-mlx paper T1](https://arxiv.org/html/2601.19139) | 2026-01 |
| Core AI | Qwen3-0.6B | -- | iPhone 17 Pro | -- | 181 | [HN post](https://news.ycombinator.com/item?id=48501751) | 2026 |
| MLX | Qwen3-0.6B | -- | iPhone 17 Pro | -- | 112 | [HN post](https://news.ycombinator.com/item?id=48501751) (same post) | 2026 |
| MLX Swift | Qwen3-0.6B | -- | iPhone 17 Pro | -- | 167 | [apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench) | 2026 |
| MLX Swift | Qwen3.5-2B | 4-bit | iPhone 17 Pro | 128 | 61.2 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) | 2026 |
| llama.cpp | Qwen3.5-2B | Q4_K_M | iPhone 17 Pro | 128 | 39.1 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) | 2026 |
| CoreML/ANE | Qwen3.5-2B | INT4 | iPhone 17 Pro | 128 | 27.9 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) | 2026 |
| Core AI | Qwen3.5-0.8B | -- | iPhone 17 Pro | -- | 71.9 | [HN post](https://news.ycombinator.com/item?id=48501751) | 2026 |
| Core AI | Qwen3.5-0.8B | -- | M4 Max | -- | 210 | [HN post](https://news.ycombinator.com/item?id=48501751) | 2026 |
| LiteRT-LM | Gemma 4 E2B | INT4 | iPhone 17 Pro | 128 | 56 | [Google blog](https://developers.googleblog.com/en/blazing-fast-on-device-genai-with-litert-lm/) | 2026-05 |
| LiteRT-LM | Qwen3-0.6B | -- | iPhone 17 Pro | -- | 121 | [apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench) | 2026 |
| llama.cpp | Qwen3.5-0.8B | Q4_K_M | M4 Max | 128 | 213 | [PR #20340 commit msg](https://github.com/ggml-org/llama.cpp/pull/20340) | 2026-03 |
| MTPLX+MLX | Qwen3.8-Flash-Next | ~4-bit | M5 Max 128GB | -- | 63.5 | [MTPLX README](https://github.com/youssofal/MTPLX) | 2026 |
| MLX (no MTP) | Qwen3.6-27B | -- | M5 Max 128GB | -- | 28.2 | [MTPLX README](https://github.com/youssofal/MTPLX) | 2026 |
| llama.cpp MTP | Qwen3.5-9B | Q4_K_M | M1 Max | 2048 | 19.3 | [issue #23752](https://github.com/ggml-org/llama.cpp/issues/23752) | 2026 |
| llama.cpp base | Qwen3.5-9B | Q4_K_M | M1 Max | 2048 | 25.3 | [issue #23752](https://github.com/ggml-org/llama.cpp/issues/23752) | 2026 |

### 3.2 Prefill Throughput (tok/s)

| Engine | Model | Quant | Chip | Tokens | Prefill tok/s | Source | Date |
|--------|-------|-------|------|--------|--------------|--------|------|
| **qwen-metal** (split-bf16) | Qwen3.5-0.8B | bf16 | M3 Pro | 512 | 1,578 | lead measurement, prefill_gemm=split, median of 3 | 2026-12-09 |
| **qwen-metal** (split-bf16) | Qwen3.5-0.8B | bf16 | M3 Pro | 2K | 1,395 | lead measurement, prefill_gemm=split, median of 3 | 2026-12-09 |
| **mlx-vlm** | Qwen3.5-0.8B | bf16 | M3 Pro | 512 | 2,870 | `bench/results/mlx_*.json` | 2026-12-09 |
| **mlx-vlm** | Qwen3.5-0.8B | bf16 | M3 Pro | 2K | 3,224 | `bench/results/mlx_*.json` | 2026-12-09 |
| LiteRT-LM | Gemma 4 E2B | INT4 | iPhone 17 Pro | -- | 2,878 | [Google blog](https://developers.googleblog.com/en/blazing-fast-on-device-genai-with-litert-lm/) | 2026-05 |

Note: qwen-metal prefill uses split-bf16 GEMMs for near-fp32 accuracy (KL ~1e-5 vs HF fp32). In bf16 GEMM mode, qwen-metal reaches ~2,542 tok/s at 512 tokens (from README; not in bench JSON). The accuracy-speed tradeoff is documented in `docs/quant_study.md`.

### 3.3 Memory Usage (iPhone, MB)

| Engine | Model | Quant | Memory MB | Source |
|--------|-------|-------|-----------|--------|
| CoreML/ANE | Qwen3.5-2B | INT4 | 241 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| LiteRT-LM | Gemma 4 E2B | INT4 | 641 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| CoreML/ANE | Gemma 4 E2B | INT4 | 1,187 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| MLX Swift | Qwen3.5-2B | 4-bit | 1,279 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| llama.cpp | Qwen3.5-2B | Q4_K_M | 1,479 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| MLX Swift | Gemma 4 E2B | 4-bit | 2,900 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| llama.cpp | Gemma 4 E2B | Q4_K_M | 3,156 | [DEV Community](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42) |
| LiteRT-LM | Gemma 4 E2B | INT4 | 1,450 | [Google blog](https://developers.googleblog.com/en/blazing-fast-on-device-genai-with-litert-lm/) (peak CPU mem) |

### 3.4 Bandwidth Utilization Reference

| Chip | Bandwidth (GB/s) | Theoretical bf16 ceiling (Qwen3.5-0.8B, ~1.5 GB weights) | MLX actual | qwen-metal actual |
|------|-------------------|----------------------------------------------------------|------------|-------------------|
| M3 Pro | [150](https://support.apple.com/117736) | ~100 tok/s | 74.2 tok/s (74%) | 77.3 tok/s (77%) |
| M4 Pro | 273 | ~182 tok/s | UNVERIFIED est. ~160-170 | -- |
| M4 Max | 546 | ~364 tok/s | 356 (Qwen3-0.6B Q4, different model) | -- |

Note: Ceiling = bandwidth / bytes_per_token. For Qwen3.5-0.8B bf16, bytes_per_token ~ 1.5 GB (model weights + KV read). M3 Pro bandwidth from [Apple support](https://support.apple.com/117736). Actual utilization depends on KV cache size, kernel efficiency, and pipeline bubbles.

---

## 4. Ranked "What to Adopt Next" for qwen-metal

### Priority 1: MTP Speculative Decoding (Already planned)
**Expected impact:** 1.28-1.55x decode throughput (depth-1, untrimmed to K=32768, per `docs/mtp_study.md`).  
**Effort:** Medium. MTP head forward pass, verification kernel, GDN state snapshot/restore.  
**Risk:** Speculative decoding has failed to help on Apple silicon in several reported cases: llama.cpp MTP -24% on M1 Max ([issue #23752](https://github.com/ggml-org/llama.cpp/issues/23752)); EAGLE-3 -16% on M4 Pro ([arXiv 2610.31479](https://arxiv.org/abs/2610.31479)). The key difference: our MTP uses the model's *own* built-in head (low overhead, cost_frac 0.053-0.272 per `docs/mtp_study.md`) and we can fuse verification into the existing decode kernel (no extra dispatch). The failing cases use external drafters with high per-token overhead. MTPLX shows the built-in MTP approach works: [2.24x on M5 Max](https://github.com/youssofal/MTPLX) with Qwen-family models (though exact conditions for the 2.24x ratio are not documented in their README).  
**License:** N/A (own implementation). [MTPLX](https://github.com/youssofal/MTPLX) (MIT) has useful acceptance protocol ideas.

### Priority 2: 8-bit Affine Weights (Already planned)
**Expected impact:** 1.88x decode throughput (bandwidth-bound, per `docs/quant_study.md`).  
**Effort:** Medium. Dequant GEMV kernel, weight conversion, quality gate.  
**Risk:** Low. KL 8.975e-04 (2.5x noise floor), 100% top-1 agreement measured (`docs/quant_study.md`).  
**License:** N/A (own implementation). MLX Q8 format is [MIT-documented](https://github.com/ml-explore/mlx).

### Priority 3: Prefill GEMM Optimization
**Expected impact:** ~1.8x prefill throughput in split-bf16 mode (currently 1,578 vs MLX 2,870 at 512 tokens); ~1.1x in bf16 mode (2,542 vs 2,870).  
**Effort:** Medium-High. Our split-bf16 GEMMs preserve near-fp32 accuracy but sacrifice speed. Options:  
  a) bf16 GEMM path (match MLX speed, accept MLX-level accuracy ~2e-4 KL)  
  b) Hybrid: bf16 GEMM for most layers, split-bf16 for sensitive layers (GDN, attention)  
  c) Metal 4 tensor ops for M5 (future)  
**Risk:** Accuracy regression if switching to bf16 GEMM. Measure KL per layer.  
**License:** MLX steel GEMM ([MIT](https://github.com/ml-explore/mlx/blob/main/LICENSE), already attributed in THIRD_PARTY_NOTICES.md).

### Priority 4: bf16 KV Cache (Already planned)
**Expected impact:** Halves KV memory; enables longer contexts on iPhone. Minor decode speedup from reduced KV reads.  
**Effort:** Low-Medium. KV write in bf16, attention kernel reads bf16.  
**Risk:** Low. Standard technique; attention accuracy well-characterized.

### Priority 5: Activation Sparsity GEMV (SpQt-style)
**Expected impact:** 1.3-1.55x decode throughput at 50% sparsity ([arXiv 2511.04477](https://arxiv.org/abs/2511.04477), Llama-3-8B Q4_K on iPhone Air). Stacks with 8-bit weights.  
**Effort:** High. Requires sparsity predictor, sparse GEMV kernels, quality validation per layer.  
**Risk:** Medium. Sparsity is model-dependent. Qwen3.5-0.8B may have different sparsity patterns than the Llama models SpQt tested on. Need to measure activation sparsity on our model first.  
**License:** SpQt preprint; kernel license UNVERIFIED.

### Priority 6: 2:4 Semi-Structured Sparse Weights (metalSPARSE-style)
**Expected impact:** ~2x decode if model is pruned to 2:4 ([arXiv 2611.14545](https://arxiv.org/abs/2611.14545), 96% bandwidth utilization on M2). Combined with 8-bit: ~3.5x.  
**Effort:** Very High. Requires pruning the model (fine-tuning), sparse GEMV kernel, format conversion.  
**Risk:** High. 0.8B model may lose too much quality from pruning.  
**License:** metalSPARSE: UNVERIFIED (preprint, no published repo).

### Priority 7: Metal 4 Neural Accelerator Kernels (M5)
**Expected impact:** Up to 4x prefill TTFT improvement on M5; 19-27% decode boost ([Apple MLX M5 research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)).  
**Effort:** High. Requires M5 hardware for testing, Metal 4 tensor API adoption.  
**Risk:** Medium. Only benefits M5+ hardware. BaseRT ([arXiv 2607.19438](https://arxiv.org/abs/2607.19438)) and MLX already have M5 paths.  
**License:** Apple SDK (standard usage terms).

### Priority 8: Continuous Batching + Prefix Cache (Server)
**Expected impact:** 2-4x serving throughput at high concurrency (3.7x at 16 concurrent per [vllm-mlx paper](https://arxiv.org/html/2601.19139)).  
**Effort:** High. Paged KV cache, scheduler, OpenAI-compatible API.  
**Risk:** Low (well-understood technique). Deferred until single-stream is optimized.  
**License:** [vllm-mlx](https://github.com/vllm-project/vllm) (Apache-2.0) for design reference.

---

## 5. Benchmark Suite: Which Engines, Which Scenarios

### Mac Single-Stream (Primary)
Test: batch-1 decode and prefill, bf16 and 8-bit, Qwen3.5-0.8B, context 128/2K/8K.

| Engine | Why | How |
|--------|-----|-----|
| **mlx-vlm** | Primary baseline, GDN-aware | Already in `bench/bench_mlx.py` |
| **llama.cpp** | Widely deployed, GDN now supported | `llama-bench` with GGUF Q8/bf16 |
| **uzu** | MIT peer, Rust/Metal | `pip install uzu`, load qwen3.5:0.8b |
| **BaseRT** | Fastest claimed runtime (downloadable) | `pip install basert`, `basert bench` |

### Mac Serving (Future)
Test: concurrent requests (1/4/16), Qwen3.5-0.8B Q8, throughput and TTFT.

| Engine | Why |
|--------|-----|
| **vllm-metal** | Official vLLM for Mac |
| **vllm-mlx** | Best published serving numbers |
| **oMLX** | Continuous batching + SSD KV cache |

### iPhone (Future)
Test: batch-1 decode, Qwen3.5-0.8B 8-bit, cold and warm start, memory footprint.

| Engine | Why |
|--------|-----|
| **MLX Swift** | Primary iPhone baseline |
| **llama.cpp** (via C API) | Most widely used on iOS |
| **Core AI** | Apple's pipelined engine (if Qwen3.5 supported) |
| **CoreML/ANE** | Memory champion (241 MB for 2B model) |

---

## 6. Key Contradictions and Gaps

### Contradictions Found
1. **Speculative decoding on Apple silicon:** MTPLX reports [2.24x](https://github.com/youssofal/MTPLX) on M5 Max with built-in MTP. llama.cpp reports [-24%](https://github.com/ggml-org/llama.cpp/issues/23752) on M1 Max with the same spec-type. [arXiv 2610.31479](https://arxiv.org/abs/2610.31479) finds all evaluated methods reduce throughput on Apple hardware. Resolution: the difference is likely drafter overhead and kernel fusion. Built-in MTP heads with low overhead in a framework that can fuse draft+verify (MLX lazy eval) succeed; separate draft evaluation with extra Metal dispatches (llama.cpp) fails. Our MTP uses the built-in head and can fuse verification, so we expect the winning outcome, but this needs measurement.

2. **BaseRT vs MLX on MoE:** BaseRT [claims](https://huggingface.co/blog/basecompute/basert-release) faster-than-MLX everywhere, but their own data shows MLX winning on Gemma 4 26B-A4B MoE (69.3 vs 62.2 tok/s). MoE decode involves many small expert dispatches where MLX's lazy evaluation may help.

3. **Core AI speeds:** Reports range from 71.9 tok/s (Qwen3.5-0.8B, iPhone 17 Pro) to 210 tok/s (same model, M4 Max) in [one HN post](https://news.ycombinator.com/item?id=48501751), and a [Qiita article](https://qiita.com/john-rocky/items/749623920de66e43c888) gives 204 tok/s on unspecified hardware. Beta software; treat with caution.

4. **vllm-mlx paper inconsistencies:** Abstract claims conflict with their own [Table 1](https://arxiv.org/html/2601.19139) (see section 2.5).

5. **Core AI vs MLX "1.6x" not "3.5x":** The [HN post](https://news.ycombinator.com/item?id=48501751) measures Core AI 181 tok/s vs MLX 112 tok/s on Qwen3-0.6B, iPhone 17 Pro -- that is 1.6x. The [Qiita article](https://qiita.com/john-rocky/items/749623920de66e43c888) measures a different thing: a custom per-token loop (58.5 tok/s) vs Core AI pipelined engine (204 tok/s), which is ~3.5x, but the comparison is against an app-level loop, not MLX.

### Gaps
- No engine has published Qwen3.5 (GDN hybrid) benchmarks with verified correctness, except us and mlx-vlm.
- No independent benchmark includes all top engines (BaseRT, uzu, MLX, llama.cpp, vllm-metal) on the same hardware with the same model.
- [SiliconBench](https://arxiv.org/abs/2609.19169) (NeurIPS 2026) may fill this gap but its full results are not yet public.
- iPhone benchmarks are sparse and mostly from [one developer](https://dev.to/john-rocky/on-device-llm-on-iphone-which-runtime-is-fastest-mlx-vs-llamacpp-vs-litert-lm-vs-coreml-1b42).
- MTPLX 2.24x ratio lacks documented test conditions (model, quant, prompt, depth).

---

## 7. Claims That Could Not Be Sourced

The following claims were removed or marked UNVERIFIED because a URL with verifiable data could not be found:

1. **"Before the GDN PR, Qwen3.5 was ~14x slower than Qwen3 on the same hardware"** -- Could not access the [Medium article](https://medium.com/@aejaz.sheriff/from-qwen-3-to-qwen-3-5-on-apple-silicon-a-14x-latency-regression-and-how-mlx-got-us-back-0ed9ed21fa68) (HTTP 403). The closest verifiable data is [issue #19366](https://github.com/ggml-org/llama.cpp/issues/19366): ~24 tok/s (Qwen3-Next, llama.cpp) vs ~60 tok/s (MLX), which is 2.5x not 14x. **Removed the 14x claim.**
2. **llama.cpp "few-row MMA kernels ~3x matmul speedup"** -- From a [secondary summary](https://aiweekly.co/alerts/llamacpp-v060-lands-mtp-speculative-decoding-for-qwen4exp-and-first-party-glm). Could not confirm PR number or exact speedup against upstream. **Marked UNVERIFIED.**
3. **llama.cpp "v1.0.0 Nov 2026"** -- From a single [i-scoop.eu article](https://www.i-scoop.eu/llama-cpp-1-0/). Could not confirm. **Removed version claim.**
4. **MTPLX "2.24x" exact conditions** -- The [README](https://github.com/youssofal/MTPLX) states the ratio but does not document the specific model, quantization, prompt, or depth. **Noted as undocumented.**
5. **uzu "~8% faster decode than MLX"** -- From a [Korean discussion](https://discuss.pytorch.kr/t/uzu-mac-iphone-llm-apple-silicon-rust/12363) summarizing Mirai's benchmark page. Could not access Mirai's page directly. **Marked UNVERIFIED.**
6. **metalSPARSE and SpQt kernel licenses** -- Both are preprints ([arXiv 2611.14545](https://arxiv.org/abs/2611.14545), [arXiv 2511.04477](https://arxiv.org/abs/2511.04477)). No published repo or explicit license found. **Marked UNVERIFIED.**
7. **Exo "3.2x on 4 devices"** -- From a [fork README](https://github.com/Deepzima/exo), not the official repo. **Marked UNVERIFIED.**
8. **MLX v0.32.4** -- Listed on a [CERN PyPI mirror](https://simple-repository.app.cern.ch/project/mlx). Official GitHub releases page not checked. Latest confirmed via [Releasebot](https://releasebot.io/updates/ml-explore/mlx) is v0.32.2 (Sep 2, 2026). **Used v0.32.4 with mirror caveat.**
