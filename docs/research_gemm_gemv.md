# Research: Fastest GEMM and GEMV on Apple Silicon GPUs

**Date:** 2026-12-10
**Hardware context:** M3 Pro (18 GPU cores, 150 GB/s bandwidth, macOS 27.0).
**Model context:** Qwen3.5-0.8B, bf16 weights, fp32 activations.

**Our current numbers:**
- Prefill GEMM (bf16, `gemms_bf16a`): 3.7--4.0 TFLOP/s
- Prefill GEMM (split-bf16, `gemms_bf16b`): ~2.0 TFLOP/s
- MLX GEMM (bf16, steel): 4.1--4.5 TFLOP/s
- Decode GEMV (bf16, `gemvf_bf16`): ~91--100% of measured bandwidth, 77.3 tok/s
- Decode GEMV (Q8, `gemvq_int8`): 103 tok/s (MLX Q8: 130 tok/s)

**Search coverage:**
- Academic: searched (arXiv 2502.05317, 2611.14545, 2511.04477, 2605.16617, 2606.12765, 2607.00501, 2607.19438, 2610.31479)
- Practitioner: searched (GitHub issues, Philip Turner gists, HN, community benchmarks)
- Vendor: searched (Apple SDK headers, Apple MLX M5 research post, BaseRT HF blog)
- Contrarian: searched (async\_copy regression data, speculative decode failures)
- Historical: searched (MFA parameter tables, ThunderMittens, Ozaki scheme history)
- Implementation: searched (MLX steel mirror, uzu kernels, llama.cpp mul\_mv\_mma, metalSPARSE, ferrum-kernels)

---

## 1. M3 Pro GPU Theoretical Peak (Establishing the Ceiling)

Apple does not publish detailed GPU microarchitecture specs. The figures below are derived from independent measurements and cross-referenced third-party databases.

### 1.1 Hardware Parameters

| Parameter | Value | Source |
|---|---|---|
| GPU cores | 18 | Apple newsroom (VENDOR CLAIM) |
| ALUs per core | 128 (16 EUs x 8 ALUs) | Wikipedia/CPU-monkey (AGGREGATOR) |
| GPU clock | ~1.38--1.40 GHz | LowEndMac, CPU-monkey (AGGREGATOR) |
| Memory bandwidth | 150 GB/s | Apple spec, Flopper (VENDOR CLAIM) |
| FP32 vector ALU peak | ~6.4 TFLOP/s | 2304 ALUs x 2 ops/FMA x 1.38 GHz (DERIVED) |
| FP16 vector ALU peak | ~12.7 TFLOP/s | Double-rate FP16 (UNVERIFIED -- see 1.2) |

### 1.2 simdgroup\_matrix Throughput (What Actually Matters for GEMM)

Philip Turner's metal-benchmarks (REPRODUCIBLE REPO) measured per-core-cycle throughput for `simdgroup_matrix` on M1+ GPUs:
- Matrix FFMA16 (fp16): 102.5 FFMAs/core/cycle
- Matrix FFMA32 (fp32): 101.7 FFMAs/core/cycle

**Key finding: fp16/bf16 matrix multiply is NOT double-rate on M1--M4 Apple GPUs.** The simdgroup\_matrix unit processes fp16 and fp32 at nearly identical rates (~1% difference). This contradicts some third-party spec sheets and our own kernel comment (line 199 of `gemms_bf16.metal` claims "2x fp32 MMA throughput").

Turner's separate gist (REPRODUCIBLE REPO, single author) measured whole-GPU GEMM throughput on M4 (10 cores):

| Precision | Custom kernel (GFLOP/s) | MPS (GFLOP/s) |
|---|---|---|
| FP16 | 3,532 | ~3,000 |
| BF16 | 3,000--3,500 | ~3,000 (MPSGraph) |
| FP32 | 3,174 | ~3,129 |

FP16 is about 11% faster than FP32, not 2x. The advantage comes from reduced register/TG pressure, not from faster multiply hardware.

**Derived M3 Pro matrix peaks** (scaling from M4 data by core count and clock ratio):

| Precision | Estimated Peak (TFLOP/s) | Derivation |
|---|---|---|
| FP32 matrix | ~5.4 | 3,174 x (18/10) x (1.38/1.46) |
| FP16/BF16 matrix | ~6.0 | 3,532 x (18/10) x (1.38/1.46) |

**Confidence: MEDIUM.** The per-core throughput data is from one author's measurements. The scaling assumes linear core scaling (reasonable for GEMM). The M4 clock (1.46 GHz) is estimated from the same author's data.

### 1.3 Measured MPS FP32 Peaks (Independent Academic Verification)

Hubner et al. (arXiv 2502.05317, PEER-REVIEWED at SC-W 2024) measured GPU GEMM:

| Chip | MPS FP32 (TFLOP/s) | Accelerate CPU (TFLOP/s) |
|---|---|---|
| M1 | 1.36 | 0.90 |
| M2 | 2.24 | 1.09 |
| M3 | 2.47 | 1.38 |
| M4 | 2.90 | 1.49 |

The M3 MPS figure of 2.47 TFLOP/s is for the base 10-core M3, not the 18-core M3 Pro. Scaling: 2.47 x (18/10) = 4.45 TFLOP/s estimated for M3 Pro at fp32. This is consistent with our ~5.4 TFLOP/s fp32 matrix estimate (MPS achieves ~82% of theoretical).

### 1.4 Where Our GEMM Sits

| Engine | TFLOP/s (bf16) | % of ~6.0 Peak | % of MLX |
|---|---|---|---|
| MLX steel | 4.1--4.5 | 68--75% | 100% |
| qwen-metal `gemms_bf16a` | 3.7--4.0 | 62--67% | 85--97% |
| qwen-metal `gemms_bf16b` (split) | ~2.0 | ~33% | ~47% |

**Gap analysis:** We are leaving 0.1--0.8 TFLOP/s on the table vs MLX, and 2.0--2.3 TFLOP/s vs theoretical peak. The gap to MLX is 3--15% depending on matrix shape.

---

## 2. GEMM: Best Known Designs and What Produces the Top Numbers

### 2.1 Implementations Surveyed

| Implementation | Tile (BM x BN x BK) | Simdgroups | TG Memory | Double Buffer | async\_copy | Best Result |
|---|---|---|---|---|---|---|
| **MLX steel** (ug-metal mirror) | 32x32x16 | 4 (2x2) | Single, padded | No | No | ~3.5 TFLOP/s fp16 M4 (Turner) |
| **Our `gemms_bf16a`** | 64x64x32 | 4 (2x2) | Single, padded | No | No | 3.7--4.0 TFLOP/s bf16 M3 Pro |
| **Our `gemmf_bf16`** (older) | 64x64x16 | 4 (2x2) | Double, fp32 | Yes | No (barrier-based) | Superseded by `gemms_bf16a` |
| **uzu** | 64x64x32 | 4 (2x2) | Single | No | No | Not benchmarked on M3 Pro |
| **llama.cpp `mul_mm`** | 64x32x32 | 4 | Single | No | No | Not benchmarked in isolation |
| **MFA GEMM** | Varies | Varies | Single | Yes (via async\_copy) | Yes | ~93% ALU on M1 (VENDOR CLAIM) |
| **metalSPARSE P-GEMM** | 64x64 | 4 | Single | No | No | 94--96% of MPS on M2 (PEER-REVIEWED preprint) |
| **ThunderMittens** | 8x8 base | Varies | N/A (DSL) | No | Deprecated | ~9% faster than MLX on M2 Pro (VENDOR CLAIM) |
| **tessl** (Metal 4) | Varies | Varies | Via MPP | N/A | N/A | 26.6 TFLOP/s bf16 on M5 Pro (VENDOR CLAIM) |

**Note on the ug-metal MLX mirror:** This shows BM=BN=32, BK=16, which is likely an older or default configuration. MLX may use different tile sizes for different shapes or hardware. The mirror is from a Rust crate snapshot dated to 2024 Apple copyright. Current MLX (v0.32+) may use different configurations.

### 2.2 Critical Finding: async\_copy Is Counterproductive on M3+

Philip Turner (REPRODUCIBLE REPO, single author, extensively tested):

> "async copy helps on Apple7 and Apple8 (M1/M2) but harms performance on Apple9 and later (M3+)."
> "ALU utilization is ~61% with async copy, compared to ~91% without it" (M4 measurement).

**What this means for our engine:**
1. The `kernel_study_2.md` recommendation to adopt MFA-style `simdgroup_event::async_copy` double-buffering is **wrong for M3**. That technique works on M1/M2 but regresses on M3/M4.
2. MLX's edge over us is NOT from K-loop double-buffering via async\_copy.
3. Our current single-buffer approach in `gemms_bf16a` is correct for M3.

**Recommended approach for M3:** Direct device-memory reads through the BlockLoader pattern, explicit `threadgroup_barrier` between load and compute phases, no async prefetch. Turner found that avoiding async copies "for most of the inner loop iterations" and reading directly from device memory gave the best M4 performance.

### 2.3 What Gives MLX Its Edge (Most Likely Causes)

Since async\_copy is eliminated as the differentiator, the remaining candidates for MLX's 3--15% advantage are:

1. **Vectorized BlockLoader with wider reads.** Our loader uses float4 for X (16 bytes) and ushort4 for W (8 bytes). MLX's steel loader uses template-parameterized read vectors (`ReadVector` type) that may issue wider reads or more reads per thread per pass.

2. **Block swizzling (threadgroup ID remapping).** MLX's `BlockSwizzle` with `swizzle_log` parameter remaps threadgroup IDs for L2 cache locality. We have serpentine N traversal within the MMA but may lack global threadgroup swizzling.

3. **Occupancy.** Our `gemms_bf16a` uses 10,240 bytes TG memory, allowing 3 TGs/core (32,768 / 10,240 = 3.2). MLX's 32x32x16 tile (from the mirror) uses less TG, allowing higher occupancy. If MLX uses a smaller tile on M3 specifically, it may achieve better latency hiding through occupancy rather than pipelining.

4. **K-loop unrolling.** Our inner K-loop steps in increments of 8 (BK/8 = 4 steps for BK=32). MLX may unroll differently or use `#pragma unroll` equivalents.

5. **Edge handling.** Our boundary check is per-element in the slow path. MLX separates full-tile and edge-tile paths at dispatch time, potentially eliminating branches for interior tiles.

### 2.4 MPS, MPSGraph, and Metal Performance Primitives

**MPS (MPSMatrixMultiplication):** Best measured at 2.47 TFLOP/s fp32 on M3 (10-core). Scaling to M3 Pro: ~4.45 TFLOP/s. This is competitive with MLX but we already exceed it. MPS does not support bf16 on all chips (Turner reports MPSMatrix errors for BFloat16).

**MPSGraph matmul:** Roughly matches MPS on GPU. Can delegate to the Neural Engine for some configurations (Turner reports ~6.5 TFLOP/s fp16 on M4 attributed to ANE delegation at optimization level 1; UNVERIFIED).

**Metal Performance Primitives `matmul2d`:** On M4 Max, the Rigel paper (arXiv 2606.12765, REPRODUCIBLE REPO) found:
- fp16 `matmul2d`: 14.8 TFLOP/s at 2048^3 (46% of fp16 ALU roofline)
- 1.05--1.21x faster than hand-written simdgroup\_matrix kernels
- Runs on ordinary shader cores (no dedicated matrix hardware on M4)

On M3 Pro, `matmul2d` compiles and runs (macOS 27.0 with `__HAVE_TENSOR__`) but routes to the same simdgroup\_matrix hardware. Expected benefit on M3: marginal for GEMM alone; the `cooperative_tensor` epilogue for in-register post-processing (SwiGLU fusion) is the real value.

### 2.5 Accelerate/AMX (CPU Comparison)

Hubner et al. measured Accelerate at 1.38 TFLOP/s fp32 on M3 (CPU). For M3 Pro with more P-cores, estimate ~2.0 TFLOP/s. Our GPU GEMM at 3.7--4.0 TFLOP/s is 2x the CPU. For prefill workloads, GPU is strictly better.

---

## 3. GEMV: Best Known Designs for Decode

### 3.1 BF16 Decode GEMV (Batch=1)

Decode GEMV is **bandwidth-bound**: the kernel streams weight matrix rows and dot-products against a single activation vector. The theoretical ceiling is:

```
max_tok_s = bandwidth / bytes_per_token
M3 Pro: 150 GB/s / ~1.5 GB (Qwen3.5-0.8B bf16 weights) = ~100 tok/s
```

| Implementation | tok/s (Qwen3.5-0.8B, M3 Pro, 128 ctx) | % of BW ceiling |
|---|---|---|
| **qwen-metal `gemvf_bf16`** | 77.3 | ~77% |
| **MLX** | 74.2 | ~74% |

We are **ahead** on bf16 decode. Our edge comes from deep kernel fusion (RMSNorm + GEMV + SwiGLU in one dispatch, saving 3--4 dispatches/layer).

**Design notes from surveyed implementations:**
- **metalSPARSE** (arXiv 2611.14545, PEER-REVIEWED preprint): For 2:4 sparse bf16 GEMV on M2, achieves 87.5 GB/s = **96% of STREAM bandwidth**. Key design: one 32-lane simdgroup per (row, batch), lanes stride K, compressed weights expanded in registers, `simd_sum` reduction, no TG memory, no barriers. This is the highest bandwidth-utilization GEMV reported on Apple silicon.
- **uzu:** Parameterized tile (8 simdgroups, 32 output rows), `GEMV_BATCHED_FMA` paths for B=2--4. Relevant for MTP, not for B=1 where we lead.
- **llama.cpp:** `mul_mv_bf16_f32` with NR0=2 rows/TG, 32 threads. No fusion. We are faster.

**Verdict for bf16 GEMV:** No change needed for B=1. For B=2--8 (MTP verification), adopt uzu's `GEMV_BATCHED_FMA` structure or llama.cpp's `mul_mv_mma` few-row MMA kernel.

### 3.2 Quantized Decode GEMV (int8, int4)

This is where our engine has the largest gap. MLX Q8 at 130 tok/s vs our 103 tok/s on the same model and hardware.

**Published results (all VENDOR CLAIM unless noted):**

| Engine | Model | Quant | Chip | tok/s | Source |
|---|---|---|---|---|---|
| BaseRT | Qwen3-0.6B | Q4 | M4 Pro | 464.5 | BaseRT HF blog |
| BaseRT | Qwen3-0.6B | Q8 | M4 Pro | 321.2 | BaseRT HF blog |
| MLX | Qwen3-0.6B | Q4 | M4 Pro | 343.6 | BaseRT HF blog |
| MLX | Qwen3-0.6B | Q8 | M4 Pro | 255.3 | BaseRT HF blog |
| llama.cpp | Qwen3-0.6B | Q4 | M4 Pro | 297.4 | BaseRT HF blog |
| llama.cpp | Qwen3-0.6B | Q8 | M4 Pro | 219.8 | BaseRT HF blog |

BaseRT leads decode across the board on dense models. Their paper (arXiv 2607.00501) attributes this to: (a) separate GEMV kernels per quant format, (b) inline dequantization in the matmul inner loop, (c) chip-specific dispatch tuning.

**Bandwidth-utilization data points:**

| Source | Kernel | BW achieved | % of peak | Chip |
|---|---|---|---|---|
| metalSPARSE | 2:4 sparse GEMV chain | 87.5 GB/s | 96% | M2 (91 GB/s STREAM) |
| metalSPARSE | Full 50% row | 78.7 GB/s | 86% | M2 |
| Modular | FP4 GEMV (Llama-8B) | 540 GB/s | 88% | M5 Max (614 GB/s peak) |
| MLX Q8 (est.) | qmv g64 | ~130 GB/s est. | ~87% | M3 Pro (150 GB/s) |

The MLX Q8 estimate: at 130 tok/s with Qwen3.5-0.8B Q8 (~0.75 GB weights), reads = 130 x 0.75 GB = 97.5 GB/s, plus scales/biases ~2%. Total ~100 GB/s. This is ~67% of peak, suggesting our Q8 at 103 tok/s (~77 GB/s effective) is at ~51% of peak. Both are well below the 86--96% that metalSPARSE achieves.

**Kernel design lessons from the best implementations:**

1. **metalSPARSE (96% BW):** One simdgroup per row. Each lane handles blocks striding by 32. 32-bit loads, register expansion, `half4` activation reads, `simd_sum`. Zero TG memory. Zero barriers. This is the gold standard for bandwidth utilization.

2. **llama.cpp `mul_mv_mma` (REPRODUCIBLE REPO):** For few-row (B >= 2):
   - Sign-bit trick: `q ^ ushort4(0x8080)` converts signed int8 to unsigned in-register
   - `simdgroup_half8x8 x simdgroup_float8x8` MMA for the dot product
   - Pipelined prefetch: load block `ib+NSG` while computing block `ib`
   - 8xNT output rows via tiled MMA

3. **MLX qmv:** Scalar dot at B=1 (no MMA). The `qmv_fast` path uses SIMD-cooperative accumulation. Scale/bias reads from device memory (not TG-cached). A GitHub issue (ml-explore/mlx#3251) identifies scale bandwidth as the bottleneck for small group sizes (g32 has 2x the scale reads of g64).

4. **BaseRT (VENDOR CLAIM):** Separate kernels by quant format. Inline dequant. No intermediate buffer writes. Chip-adaptive threadgroup sizes.

**Our Q8 kernel (`gemvq_int8.metal`) gap analysis:**

The kernel uses a scalar dot-product loop (no MMA) with uint32 packed loads, inline dequant to float, and `simd_sum`. This matches the basic MLX qmv pattern. The gap vs MLX (103 vs 130 tok/s) is likely from:
1. Per-segment pointer selection overhead (4-way `gemvq_select_seg` branch per row)
2. Possibly suboptimal vectorization (uint32 loads vs ushort4 for weight bytes)
3. Missing scale/bias caching in TG memory or registers
4. The g64 format requires 1 scale+bias read per 64 elements; with K=1024, that is 16 scale reads per row. At fp16, 16 x 4 bytes = 64 bytes/row overhead.

### 3.3 Multi-Row GEMV (B=2--8, Speculative Verification)

metalSPARSE (PEER-REVIEWED preprint) demonstrates a critical result: **verifying 4 draft tokens costs 0.99x of one token's decode time.** Their B=4--7 "transpose-x" tier loads x once into TG, then each `half4` load serves 4 rows. At B=8, they switch to tiled MMA (8x32 tiles, `simdgroup_matrix`).

This means MTP speculative decode at B=4 is essentially free in the GEMV kernel, if the kernel is designed for it. Our `gemvf_bf16` currently supports B=1--8 but processes each batch item independently (no shared x reuse across rows at B>1).

---

## 4. Precision Tricks: Split/Compensated BF16

### 4.1 State of the Art

The literature on emulating higher precision via low-precision splits (Ozaki scheme, bf16x3/bf16x9) is exclusively NVIDIA-focused:

| Method | Terms | Accuracy | Speedup over native FP32 | Hardware | Source |
|---|---|---|---|---|---|
| BF16x9 | 9 (3 per operand) | FP32 equivalent | ~3x on GB200 | NVIDIA Blackwell | arXiv 2605.16617 (PEER-REVIEWED) |
| BF16x6 | 6 (reduced) | Slightly worse | ~2x (estimated) | NVIDIA Blackwell | arXiv 2605.16617 |
| cuMpSGEMM | 2--4 | Near-FP32 | ~1.5x | NVIDIA Ampere/Hopper | arXiv 2508.03984 |

**Nobody has published split-bf16 compensated GEMM on Apple GPUs.** This is a gap in the literature.

### 4.2 Why Split-BF16 Is Different on Apple Silicon

On NVIDIA, bf16 tensor cores are ~8--16x faster than FP32 cores, so a 4-term bf16 emulation of FP32 (4x the work) still nets a 2--4x speedup. On Apple M3:

- BF16 simdgroup\_matrix: ~11% faster than FP32 (Turner's data)
- A 4-term split (2 terms per operand): 4x the MMA work
- Net: 4x work / 1.11x speed = 3.6x **slower** than native FP32

This means our `gemms_bf16b` split-bf16 path at ~2.0 TFLOP/s is performing roughly as expected: it does ~2x the work of a single bf16 GEMM (2 terms per X, 1 for W = 2 products) and achieves ~half the throughput. There is no "free lunch" from the bf16 hardware being faster.

**Recommendation:** For near-fp32 accuracy on M3, use the fp32 MMA path (`gemms_bf16b`) directly rather than split-bf16. The fp32 simdgroup\_matrix path at ~3.1 TFLOP/s (Turner's M4 data, scaled) would be faster than the 2.0 TFLOP/s split path. The split approach only makes sense if bf16 MMA were >2x faster than fp32 MMA, which it is not on M1--M4.

On M5 with Neural Accelerators (where bf16 matmul2d may be significantly faster than fp32), the split approach might become viable. This is speculative -- no M5 split-bf16 data exists.

---

## 5. Head-to-Head Benchmarks: Credibility Assessment

### 5.1 Most Credible Sources

1. **Hubner et al. (arXiv 2502.05317, SC-W 2024):** PEER-REVIEWED. M1--M4 FP32 GEMM via MPS, Accelerate, and custom shaders. Controlled methodology with power measurements. **Limitation:** FP32 only, no bf16/fp16, no MLX.

2. **BaseRT HF blog + arXiv 2607.00501:** VENDOR CLAIM but with reproducible benchmark commands (`basert bench`). Covers MLX, llama.cpp, and uzu on the same hardware (M4 Pro). **Limitation:** Vendor-run, not independent. MoE results show MLX winning (Gemma 4 26B: MLX 69.3 vs BaseRT 62.2), which adds credibility (they report their own losses).

3. **metalSPARSE (arXiv 2611.14545):** PEER-REVIEWED preprint with detailed per-kernel bandwidth measurements on M2. Includes comparison to MPS and MLX. **Limitation:** M2 only, 2:4 sparse (requires pruned weights).

### 5.2 Less Credible Sources

4. **Philip Turner gists:** REPRODUCIBLE REPO (single author). Extensive, careful work with source code available. But personal experiments, not peer-reviewed. His async\_copy finding is the most important result in this research and should be verified on our M3 Pro.

5. **Community blog posts (MLX vs llama.cpp):** ANECDOTE. Sources disagree on prefill leadership. Some say MLX leads prefill, others say llama.cpp does. The discrepancy is likely model-size and quant-format dependent. Not useful for kernel-level conclusions.

6. **ThunderMittens blog:** VENDOR CLAIM. "~9% faster than MLX on most sizes" on M2 Pro. Early-stage project. No independent verification. M2-only.

### 5.3 Key Contradictions

| Claim | Source A | Source B | Assessment |
|---|---|---|---|
| MLX steel uses K-loop double-buffering | `kernel_study_2.md` (our doc) | ug-metal mirror shows single-buffer; Turner shows async\_copy harmful on M3+ | **Our doc is likely wrong for M3.** MLX may use async\_copy on M1/M2 and skip it on M3+, or the mirror is outdated. |
| BF16 MMA is 2x FP32 on Apple GPUs | `gemms_bf16.metal` line 199 (our code) | Turner: fp16 ~11% faster than fp32 for simdgroup\_matrix | **Our comment is wrong.** The 2x claim applies to the vector ALU FP16 path (double-rate FMA), not to simdgroup\_matrix. |
| ThunderMittens beats MLX GEMM by 9% | HazyResearch blog (VENDOR CLAIM) | No independent reproduction; tested only on M2 Pro | **Plausible but unverified.** The DSL is early-stage and async copies are deprecated. |

---

## 6. Ranked Kernel Changes with Expected Gains

### For GEMM (Prefill)

**Rank G1 -- BlockLoader vectorization and block swizzling**
- **What:** Audit our TG load phase against MLX's vectorized BlockLoader. Add global threadgroup ID swizzling (`block_swizzle_log`) for L2 locality. Consider reducing tile to 32x32x16 if occupancy is the bottleneck on M3.
- **Expected gain:** 5--10% GEMM throughput (closing half the gap to MLX).
- **Evidence:** MLX uses template-parameterized loaders with `ReadVector` types. metalSPARSE achieves 94--96% of MPS with 64x64 tiles, so our tile size is not the issue -- it is the load/compute pipeline.
- **Effort:** 2--3 days. No architectural change.

**Rank G2 -- Profile-guided tile selection**
- **What:** Run `gemms_bf16a` at both 64x64x32 and 32x32x16 tiles on the actual model shapes (1024x1024, 1024x3584, 3584x1024) and pick per-shape. MLX uses shape-dependent tile selection.
- **Expected gain:** 2--5% at shapes where the current tile has poor occupancy.
- **Evidence:** The ug-metal mirror uses 32x32x16; our tile is 64x64x32. Neither is universally better.
- **Effort:** 1 day (compile-time variant selection via function constants).

**Rank G3 -- Remove the stale double-buffer recommendation**
- **What:** Do NOT implement async\_copy K-loop double-buffering for M3 Pro. The `kernel_study_2.md` Rank 2 recommendation should be downgraded.
- **Expected gain:** Avoids a regression. Turner measured 61% vs 91% ALU utilization.
- **Evidence:** Philip Turner's gist, confirmed on M4. Async\_copy is emulated on Apple9+ GPUs.
- **Effort:** 0 (do nothing). Update documentation.

**Rank G4 -- Metal Performance Primitives cooperative\_tensor for SwiGLU fusion**
- **What:** Use `matmul2d` with `cooperative_tensor` destination to apply SwiGLU in-register after GEMM, eliminating one device write per MLP layer.
- **Expected gain:** 1--3% prefill (saves ~175 MB of device I/O at T=512).
- **Evidence:** Rigel paper shows `matmul2d` is 1.05--1.21x faster than hand-written simdgroup\_matrix on M4 Max. `cooperative_tensor` epilogue fusion is confirmed in Apple SDK headers.
- **Effort:** 2 days. Gate with `#if defined(__HAVE_TENSOR__)`.

### For GEMV (Decode)

**Rank V1 -- Rewrite Q8 GEMV with metalSPARSE-style design**
- **What:** Restructure `gemvq_int8.metal` to use: one simdgroup per row, lanes striding K, 32-bit packed loads, register-only dequant, `simd_sum`, zero TG memory, zero barriers. Eliminate per-row segment-selection branching by pre-computing segment offsets on the host.
- **Expected gain:** 20--40% Q8 decode throughput (from ~103 to ~130--145 tok/s). Target 87% of peak bandwidth (metalSPARSE's level on M2).
- **Evidence:** metalSPARSE achieves 96% BW on M2 with this exact pattern. Our current Q8 at ~51% BW has large headroom.
- **Effort:** 3--5 days.

**Rank V2 -- Scale/bias register pre-load**
- **What:** For g64 format with K=1024, there are only 16 scale+bias pairs per row. Pre-load all 16 into registers at kernel start (64 bytes total). Eliminates 16 device reads per row in the hot loop.
- **Expected gain:** 5--10% Q8 decode (reduces non-weight bandwidth).
- **Evidence:** MLX GitHub issue #3251 identifies scale reads as a bottleneck for small group sizes.
- **Effort:** 1 day.

**Rank V3 -- MMA kernel for B=2--8 (MTP verification)**
- **What:** Implement llama.cpp-style `mul_mv_mma` for few-row batches: `simdgroup_half8x8 x simdgroup_float8x8`, sign-bit trick for int8, pipelined prefetch. At B=4, metalSPARSE shows 0.99x of single-token cost.
- **Expected gain:** Enables MTP speculative decode without verification overhead. Combined with MTP: 1.3--1.6x total decode throughput.
- **Evidence:** metalSPARSE's "4 tokens for 0.99x" result. llama.cpp's MMA kernel structure.
- **Effort:** 3--5 days.

**Rank V4 -- 4-bit (Q4) GEMV kernel**
- **What:** Add a Q4 decode path alongside Q8. At 4 bits, weight bandwidth halves again.
- **Expected gain:** ~1.9x over Q8, ~3.6x over bf16 at B=1 (theoretical from bandwidth reduction).
- **Evidence:** BaseRT Q4 achieves 464.5 tok/s on M4 Pro vs 321.2 Q8. Ratio = 1.45x (not 2x, due to dequant overhead and non-weight traffic).
- **Effort:** 3--5 days. Quality gate: measure perplexity before shipping.

---

## 7. Summary Table

| Area | Best Known | Our Current | Gap | Top Change | Expected Gain |
|---|---|---|---|---|---|
| **Prefill GEMM (bf16)** | MLX 4.1--4.5 TFLOP/s (M3 Pro) | 3.7--4.0 TFLOP/s | 3--15% | G1: Loader + swizzle | 5--10% |
| **Prefill GEMM (fp32-accurate)** | Native fp32 MMA ~3.1 TFLOP/s (est.) | Split-bf16 ~2.0 TFLOP/s | 55% | Use fp32 MMA directly | +55% |
| **Decode GEMV (bf16)** | qwen-metal 77.3 tok/s | 77.3 tok/s | 0% (we lead) | V3: MTP batched | Enables MTP |
| **Decode GEMV (Q8)** | MLX ~130 tok/s | 103 tok/s | 26% | V1: metalSPARSE-style | 20--40% |
| **Decode GEMV (Q4)** | BaseRT 464.5 tok/s (M4 Pro, Qwen3-0.6B) | Not implemented | N/A | V4: Q4 kernel | ~1.9x over Q8 |
| **Multi-row GEMV (B=4)** | metalSPARSE: 0.99x of B=1 | Not optimized for B>1 | Large | V3: MMA batched | Near-free verification |

---

## My Assessment

**For GEMM (Prefill):**

The gap to MLX is 3--15%, not the 10--15% implied by the K-loop double-buffering hypothesis in `kernel_study_2.md`. The double-buffering recommendation was based on a faulty assumption that `simdgroup_event::async_copy` would help on M3 -- it does not. The actual gap is more subtle: loader vectorization, global threadgroup swizzling, and possibly shape-dependent tile selection. These are smaller, incremental optimizations, not a single architectural change. I estimate we can close to within 5% of MLX with G1+G2, costing 3--4 days of work.

The split-bf16 path (`gemms_bf16b`) is slower than native fp32 MMA would be, because bf16 simdgroup\_matrix is only ~11% faster than fp32 on M3, not 2x. If near-fp32 accuracy is needed, switch to the fp32 simdgroup\_matrix path (`simdgroup_float8x8 x simdgroup_float8x8 -> simdgroup_float8x8`) with bf16 weight loads. This would run at ~3.1 TFLOP/s estimated, 55% faster than split-bf16.

**For GEMV (Decode):**

The Q8 gap is the highest-ROI target. Our 103 tok/s at ~51% bandwidth utilization has large headroom. metalSPARSE demonstrates that 86--96% is achievable on Apple GPUs with the right kernel design (one simdgroup/row, zero TG, zero barriers). Restructuring `gemvq_int8.metal` to this pattern should close most of the gap to MLX and potentially exceed it, since our RMSNorm+GEMV fusion eliminates dispatches that MLX cannot avoid.

For bf16 decode, we are already ahead and the ceiling is close. Focus on enabling MTP speculative decode (V3) rather than squeezing more out of single-token GEMV.

**Confidence level: HIGH** for the GEMV recommendations (metalSPARSE's bandwidth numbers are from a peer-reviewed preprint with detailed methodology). **MEDIUM** for the GEMM recommendations (the async\_copy finding is well-supported but from a single author, and the specific MLX advantage mechanism is inferred, not measured). **LOW** for the split-bf16 precision assessment on M5 (no data exists).

---

## References

| ID | Source | Type | URL |
|---|---|---|---|
| 1 | Hubner et al. "Apple vs Oranges" (SC-W 2024) | PEER-REVIEWED | https://arxiv.org/abs/2502.05317 |
| 2 | metalSPARSE (arXiv 2611.14545) | PREPRINT | https://arxiv.org/abs/2611.14545 |
| 3 | SpQt (arXiv 2511.04477) | PREPRINT | https://arxiv.org/abs/2511.04477 |
| 4 | BaseRT (arXiv 2607.00501) | PREPRINT | https://arxiv.org/abs/2607.00501 |
| 5 | BaseRT M5 (arXiv 2607.19438) | PREPRINT | https://arxiv.org/abs/2607.19438 |
| 6 | Rigel/matmul2d on M4 (arXiv 2606.12765) | PREPRINT | https://arxiv.org/abs/2606.12765 |
| 7 | BF16x9 FP32 emulation (arXiv 2605.16617) | PREPRINT | https://arxiv.org/abs/2605.16617 |
| 8 | Ozaki II error analysis (arXiv 2602.02549) | PREPRINT | https://arxiv.org/abs/2602.02549 |
| 9 | LLM optimizations on Apple silicon (arXiv 2610.31479) | PREPRINT | https://arxiv.org/abs/2610.31479 |
| 10 | Philip Turner metal-benchmarks | REPRODUCIBLE REPO | https://github.com/philipturner/metal-benchmarks |
| 11 | Turner async\_copy gist | REPRODUCIBLE REPO | https://gist.github.com/philipturner/84f613a5cc745460a914d2c6ad226131 |
| 12 | Turner GEMM gist | REPRODUCIBLE REPO | https://gist.github.com/philipturner/fe0621333ab6a827ed0d35c5fa226be6 |
| 13 | Turner matmul2d gist | REPRODUCIBLE REPO | https://gist.github.com/philipturner/40052a700a448b9356b998154cd7e4cd |
| 14 | MLX M5 research | VENDOR (Apple) | https://machinelearning.apple.com/research/exploring-llms-mlx-m5 |
| 15 | BaseRT HF blog | VENDOR (BaseCompute) | https://huggingface.co/blog/basecompute/basert-release |
| 16 | ThunderMittens blog | VENDOR (Stanford) | https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx |
| 17 | MLX steel GEMM (ug-metal mirror) | THIRD-PARTY MIRROR | https://docs.rs/crate/ug-metal/latest/source/src/mlx_gemm.metal |
| 18 | vllm-mlx paper | PREPRINT | https://arxiv.org/abs/2601.19139 |
| 19 | M4 MLX bf16 benchmark | ANECDOTE | https://dev.to/tinyalg/278-tflops-on-a-fanless-macbook-air-benchmarking-apples-m4-with-mlx-38n4 |
| 20 | Modular FP4 GEMV docs | VENDOR (Modular) | https://docs.modular.com/api/kernels/linalg/matmul/gpu/apple/fp4_gemv/ |
| 21 | MLX group\_size issue | PRACTITIONER | https://github.com/ml-explore/mlx/issues/3251 |
| 22 | ferrum-kernels q4\_k | REPRODUCIBLE REPO | https://docs.rs/crate/ferrum-kernels/0.7.2/source/src/q4_k_gemv.metal |
| 23 | tessl bf16 GEMM (M5 Pro) | VENDOR CLAIM | https://docs.rs/crate/tessl/0.2.0 |
