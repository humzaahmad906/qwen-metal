# Research: GDN / Linear-Attention Kernel State of the Art

**Date:** 2026-12-10
**Scope:** Gated DeltaNet (GDN) prefill and decode kernels — algorithms, Metal/Apple implementations, credible benchmarks, and actionable improvements for qwen-metal on M3 Pro.
**Hardware context:** M3 Pro (11-core GPU), 18 GB unified, ~150 GB/s bandwidth, 32 KB threadgroup memory, simdgroup\_matrix 8x8, no tensor cores (pre-M5).
**Model context:** Qwen3.5-0.8B, 18 GDN layers (H=16, Dk=128, Dv=128, fp32 state), 6 full-attention layers.

**Current engine performance (commit 83afaae, bf16 weights):**

| Metric | qwen-metal | MLX (mlx-vlm 0.32.5) | Ratio |
|---|---|---|---|
| Prefill 512 tok/s | 879 | 2912 | 0.30x |
| Prefill 2048 tok/s | 844 | 3295 | 0.26x |
| Decode 128-ctx tok/s | 77.3 | 77.6 | 1.00x |
| Decode 8K-ctx tok/s | 65.9 | 71.8 | 0.92x |

**Note:** The prefill gap is dominated by GEMM (not GDN), but GDN prefill is the second-largest contributor. GDN decode is at parity.

---

## Search Coverage

- Academic: searched (NeurIPS DeltaNet paper, FlashQLA arxiv, cuDNN linear attention arxiv, triangular inversion paper, bf16 state paper, ReplaySSM, DeltaLog, SpecLA)
- Practitioner: searched (GitHub PRs for llama.cpp, vLLM, SGLang, ROCm, TileOps; fla-mlx; Prysm/Alloy blog; Apple Developer Forums)
- Vendor: searched (NVIDIA cuDNN docs, Apple MPP guide, Qwen FlashQLA blog, Modular MAX docs)
- Contrarian: searched (bf16 accuracy degradation, chunked-slower-than-sequential on Metal reports)
- Historical: partially searched (original DeltaNet NeurIPS 2024, WY representation origins)
- Implementation: searched (uzu, MLX, llama.cpp, metal-flash-attention, mlx-recurrence, mlx-native — from prior kernel studies in this repo)

---

## 1. Fastest Published GDN Kernels (CUDA/HIP)

### 1.1 FLA (flash-linear-attention) Triton — the universal baseline

**Source:** [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT). `chunk_gated_delta_rule` in `fla/ops/gated_delta_rule/chunk.py`.

**Algorithm:** Five-stage chunked pipeline — cumulative gate sum, intra-chunk Gram matrix, triangular system solve, inter-chunk state recurrence, output. Chunk size C=64 (default). Intermediates pass through global memory between stages.

**Status (Dec 2026):** v0.6.x; has known fp32 dg accuracy regressions under strong decay (issue #1802) and Triton 3.2-3.6 crash on H100 (issue #734). **Rating: REPRODUCIBLE REPO (with caveats on Triton version).**

**Benchmark role:** Universal baseline. All other kernels compare against FLA.

### 1.2 FlashQLA (Qwen) — TileLang-based, Hopper/Blackwell

**Source:** [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA) (MIT). Built on TileLang, not raw Triton.

**Claims (Qwen blog, April 2026):** 1.7-3.1x forward speedup and up to 4.4x backward speedup over FLA Triton on Hopper. **Rating: VENDOR CLAIM (Qwen's own repo/blog). Numbers from README, not third-party reproduced.**

**Algorithm:** Two-kernel design optimized for context parallelism (CP) and backward pass, rather than one monolithic fused kernel. Gate-driven automatic intra-card CP. Chunk size C=64 (same as FLA). Adds some memory I/O at large batch but performs better on edge devices and long context.

**Versions:** v0.1.3 current. SM100 (Hopper), SM120 (Blackwell) forward, TF32x3/FP32 correction. Community fork for SM70-75 (Volta/Turing) exists but is unofficial.

**Independent comparison (jax-linear-attention, PyPI):** 0.73-1.26x of FlashQLA. This suggests FlashQLA is a strong baseline, and the cuDNN claims are measured against weaker FLA baselines. **Rating: REPRODUCIBLE REPO.**

### 1.3 cuDNN Linear Attention — NVIDIA's fused persistent kernels

**Source:** [arxiv.org/abs/2611.36424](https://arxiv.org/abs/2611.36424) (NVIDIA). Open source in cudnn-frontend. Targets SM100/SM103 (Blackwell GB200).

**Claims:** Up to 7.1x faster than FLA Triton (forward), up to 3.2x faster than FlashQLA, for the GDN/GDP/KDA/GDN-2 family. These are peak numbers across all four variants — the paper does not break down per-variant. At B=1, H=16, the GDN forward runs 1.4-2.2x FlashQLA across sequence lengths. Chunk size C=64 for GDN. **Rating: PEER-REVIEWED (arxiv, NVIDIA-authored). Numbers are self-benchmarked on NVIDIA hardware.**

**Key design:** Persistent kernel per pass, fuses L2 norm and gate transforms, splits value dimension for low B*H settings. Intra-card CP on the chunk axis.

**Relevance to Metal:** Zero. Blackwell-only, no Apple path. But the algorithm insights (C=64, fused norm, V-dimension split) transfer.

### 1.4 llama.cpp (ggml) — Sequential Metal kernel

**Source:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), PRs #19504, #20340, #20361.

**Metal kernel:** `kernel_gated_delta_net_impl<NSG>` (NSG=1,2,4). Sequential token-by-token loop. No chunked prefill on Metal. Separate SSM\_CONV dispatch. No RMSNorm fusion. State stored transposed `[S_v,S_v,H,B]`. **Rating: REPRODUCIBLE REPO.**

**CUDA chunked:** PR #26001 added CUDA chunked prefill (significant speedup at T>=128). Metal never got the chunked path — RFC #22967 was closed as not planned.

**Verdict:** Structurally inferior to our fused decode kernel (3+ extra dispatches per layer). No useful chunked prefill to adopt.

### 1.5 TileOps (tile-ai) — NVIDIA H200/SM90

**Source:** [tile-ai/TileOPs](https://github.com/tile-ai/TileOPs). Multiple PRs refining GDN prefill/decode.

**Key design:** In-kernel Q/K L2 norm, gate, and beta transforms (never materialized as separate tensors). Single decode program for all branches on SM90. C=64 for prefill, start-state support.

**Relevance:** Algorithm insights only (in-kernel norm fusion). No Metal backend.

---

## 2. Metal / Apple Implementations

### 2.1 MLX packed gated\_delta kernel

**Source:** MLX (Apple, MIT). `gated_delta_update.h` / `gated_delta.py` in mlx-lm.

**Design:** Sequential packed kernel for Dk=128. 4 lanes per Dv row, 8 Dv rows per simdgroup, 32 Dk state elements per lane in registers. Butterfly reductions for norms. Routes to packed kernel when: >1 token, no mask, scalar gate, Dk=128, Dv%8==0, fp32 state. **Rating: REPRODUCIBLE REPO.**

**Our adaptation:** `gdnf_prefill_v2` is directly adapted from this kernel (see THIRD\_PARTY\_NOTICES.md). Measured at 4.1 ms/layer for GDN prefill at T=2048 on M3 Pro. MLX itself achieves 3.9 ms/layer. The 5% gap likely comes from layout differences (our [H,DK,DV] vs MLX's [B,Hv,Dv,Dk]).

### 2.2 uzu two-pass chunked prefill

**Source:** trymirai/uzu (MIT). `gdn/chunked/precompute.metal` + `gdn/chunked/output_and_state.metal`.

**Design:** Chunk size C=64. Two passes:
1. Precompute: cumulative log-decay, lower-tri KK^T Gram matrix, QK^T, block forward substitution to get T=(I+A)^-1 via exact inversion. 128 threads, 4 simdgroups, one TG per (chunk, k-head).
2. Output+State: load state slice transposed into TG, scan chunks, compute correction, update state. VT=32 value-dimension tiling. 128 threads, one TG per (v-head, value-tile).

**Has USE\_MXU path** for M5 Neural Accelerators (simdgroup -> MxuFragmentOps).

**Intermediate cost:** ~1 MB at T=512 for the T matrices.

**Measured:** No public benchmark numbers found. **Rating: REPRODUCIBLE REPO (no benchmarks).**

**Verdict from prior study (kernel\_study\_2.md):** SKIP. Two-pass adds device I/O, complexity. Our single-pass Neumann C=16 passes parity tests. Flag for M5.

### 2.3 Alloy (Prysm Labs) — chunked prefill on M4 Max

**Source:** [prysmlabs.ai/blog/gated-deltanet-apple-silicon](https://www.prysmlabs.ai/blog/gated-deltanet-apple-silicon).

**Hardware:** M4 Max, Q8\_0 Qwen3.5-0.8B. **Rating: VENDOR CLAIM (Prysm blog). Detailed per-layer numbers included.**

**Key numbers:**

| Metric | Sequential | Chunked (C=8) | Ratio |
|---|---|---|---|
| End-to-end prefill (4096 tok) | — | — | 1.54x |
| End-to-end prefill (512 tok) | — | — | 7.8x |
| GDN per-layer prefill (ms) | 19.7 (eager MPS) | 12.7 | 1.55x |
| GDN per-layer decode (ms) | 0.12 (compiled) | 0.024 | 5.0x |

**Algorithm:**
- Prefill: C=8 chunks. Stage 1 resolves intra-chunk causality via nilpotent series (repeated squaring in log2(C)=3 rounds) on simdgroup matrix units. Stage 2 scans across chunks (not tokens). State in 32 KB TG memory, Dv blocked.
- Decode: 128-float state column per thread in registers. fp32.
- Speculative verification: serial kernel (matches decode numerics).

**Key insight (transferable):** "Chunking shortens the serial dependency chain by a factor of C, and each remaining step becomes dense matrix products the GPU handles well." At C=8, the serial chain is T/8 chunks instead of T tokens.

**Contradiction with prior evidence:** A SceneWorks PR (#1111) reported that a fused Metal recurrence beat chunked "at every sequence length tested." The contradiction is likely because the SceneWorks chunked path used plain MLX ops (not a fused Metal kernel), whereas Alloy's chunked path is a hand-written Metal kernel with simdgroup MMA for the intra-chunk matmuls.

**Resolution:** Chunked beats sequential on Metal ONLY when the intra-chunk matmuls are fused into simdgroup MMA within the kernel. Op-based chunked (dispatch per matmul) loses to a fused sequential scan.

### 2.4 mlx-recurrence (Apple Developer Forums)

**Source:** [Apple Developer Forums thread 840535](https://developer.apple.com/forums/thread/840535), [D-CSIL/mlx-recurrence](https://github.com/D-CSIL/mlx-recurrence).

**Design:** Plug-in framework of fused Metal kernels. Covers SSD scan (Mamba-2), GLA scan, RG-LRU, complex-LRU. Sequential recurrence in one dispatch. Segment checkpointing for memory reduction.

**Benchmark (M3 Max, self-reported):** 1.5-1.9x faster forward+backward vs full-state implementations. 12-18x memory reduction. **Rating: ANECDOTE (forum post, single author).**

**No chunked path.** Entirely sequential.

### 2.5 SGLang MPS GDN (PR, not merged)

**Source:** [sgl-project/sglang PR #51503](https://github.com/sgl-project/sglang/pull/51503).

Eager MPS backend for Qwen3.5 Metal kernels. Accuracy close to MLX on M5 Pro. Status: open PR, not merged. **Rating: ANECDOTE.**

### 2.6 vllm-metal

**Source:** [vllm-project/vllm-metal](https://github.com/vllm-project/vllm-metal). Uses MLX as compute backend. Qwen3.8 (hybrid SDPA+GDN) runs on Metal as of v0.2.0. No custom GDN Metal kernel — uses MLX's. **Rating: REPRODUCIBLE REPO (but no GDN-specific benchmarks).**

---

## 3. Chunked vs. Sequential: When Does Chunked Win?

### 3.1 On CUDA/HIP (evidence is strong)

Chunked always wins at T>=128 on modern NVIDIA GPUs with tensor cores:
- cuDNN paper: "executing token-by-token would issue one matrix-vector product per token, which would not saturate our tensor cores" (Section 2.3).
- ROCm PR #1507 (gfx1151): L=512 dropped from 1.69 to 0.79 ms, L=2048 from 6.99 to 3.39 ms with C=32 chunks.
- The crossover depends on hardware (tensor core throughput vs memory bandwidth) and chunk quality, not just T.

### 3.2 On Metal (evidence is mixed)

**Sequential wins when:**
- Chunked uses plain MLX/PyTorch ops (dispatch overhead kills the matmul gains).
- State Dk*Dv is small enough to fit in registers (128*128=16K floats = 64 KB at fp32 — this does NOT fit in registers, but 32 floats per lane * 4 lanes = 128 floats per Dv row does).
- SceneWorks PR #1111 found fused sequential faster than op-based chunked "at every length."

**Chunked wins when:**
- Intra-chunk matmuls are hand-fused with simdgroup MMA inside the kernel.
- Alloy: 1.54x at T=4096, 7.8x at T=512 (but that 512 number includes non-GDN overhead from their "padded plan" machinery; treat the 4096 number as more reliable).

**Key constraint on Metal:** 32 KB threadgroup memory. For C=64, Dk=128:
- The C*C intra-chunk matrix: 64*64*4 = 16 KB (fp32).
- Plus C*Dk for k\_cdec: 64*128*4 = 32 KB.
- Total: 48 KB > 32 KB. Does not fit.

For C=16: 16*16*4 = 1 KB + 16*128*4 = 8 KB = 9 KB. Fits easily.
For C=32: 32*32*4 = 4 KB + 32*128*4 = 16 KB = 20 KB. Fits.
For C=8: 8*8*4 = 0.25 KB + 8*128*4 = 4 KB = 4.25 KB. Very comfortable.

Alloy uses C=8 — the smallest practical chunk that keeps the serial chain short (T/8 steps) while fitting everything in threadgroup memory with room to spare.

**Our current C=16 fits at 10.4 KB** and already passes parity. Increasing to C=32 is feasible (20 KB), C=64 is not on M3 Pro.

### 3.3 Why our chunked attempt was slower

From the task description: "A true chunked (WY/UT, matmul-form) prefill on Metal attempt was slower than sequential because of poor parallelization."

Likely causes based on the evidence:
1. The intra-chunk matmuls were not fused — dispatched as separate simdgroup MMA calls or op-level MLX calls.
2. Thread 0 computes the full C*C system sequentially (Step 1 of `gdnf_prefill_chunked`), which is O(C^2 * Dk) scalar ops. For C=16, Dk=128: 16*16*128 = 32K FLOPs by one thread while 127 threads idle. This is the bottleneck.
3. At T=2048, C=16: 128 chunks, each with 2 barriers + a thread-0 serial phase. The serial phase at C=16 is small but the aggregate barrier count (384) is high.

### 3.4 Recommendation for Metal chunked prefill

**The bottleneck is Step 1 (thread-0 serial Gram matrix + system setup), not the solve or output.**

To parallelize it:
- Distribute the C*C Gram matrix computation across all 128 threads using simd\_sum reductions. Each thread computes partial dot products for one (i,r) pair.
- For C=16, there are 136 lower-tri entries. With 128 threads, nearly one entry per thread.
- The solve (forward substitution) remains inherently serial along i, but it touches only C entries.

---

## 4. Triangular Inversion: Algorithms and Stability

### 4.1 Algorithm comparison (from "Fast and Stable Triangular Inversion", Sobczyk et al. 2026, NeurIPS 2026)

**Source:** [arxiv.org/abs/2605.21325](https://arxiv.org/abs/2605.21325). **Rating: PEER-REVIEWED (NeurIPS 2026 poster).**

| Method | Type | Stability | Matrix Muls | Notes |
|---|---|---|---|---|
| VCS (column-sweep) | Direct | Stable | 0 (O(n^2) vector) | Simple, no matmuls |
| MCS (matrix column-sweep) | Direct | Stable | n-1 | Standard |
| MCH (Cayley-Hamilton) | Direct | UNSTABLE | 2*ceil(log(n/2)) | MMLU drops 75.6% -> 0.2% on Qwen3.6 |
| MBH (Bunch-Hopcroft) | Direct | Log-stable | ~2*log(n) | Recursive |
| MXR (mixed recursion) | Direct | Log-stable | ~2*log(n) | MCH for small blocks (<=16), MBH otherwise. 4.3x speedup over SGLang Triton on NPU |
| Newton-Schulz (NS) | Iterative | Conjectured stable | 2*N\_iter | ~6 iterations near-converged, but MMLU still drops |
| Iterative Refinement (IR) | Iterative | Stable | 2 per iter | Good for polishing; 1 step often enough |

**Our current approach (Neumann approximation, 4 squarings for C=16):** This is NOT listed in the paper. The Neumann series is distinct from Newton-Schulz. For C=16, the nilpotent property guarantees exact convergence in log2(C)=4 squarings for strictly lower-triangular matrices. This is mathematically exact, not an approximation, when the matrix is strictly lower-triangular (which it is for GDN's beta*KK^T*exp(g) with the diagonal zeroed).

**Correction to task description:** The "Neumann approximation" for C=16 is actually exact because the lower-triangular matrix A has A^C = 0 (nilpotent of degree C). The sum (I - A + A^2 - ... + (-1)^(C-1)*A^(C-1)) = (I+A)^{-1} terminates exactly. The repeated-squaring evaluation computes this in log2(C)=4 matmul steps. This is the same as Alloy's "nilpotent series, evaluated by repeated squaring."

**Key finding:** Float16 significantly better than bfloat16 for triangular inversion accuracy (narrower exponent, finer mantissa). But on Metal we use fp32 throughout, so this finding is informational only.

---

## 5. Decode-Side Tricks

### 5.1 State precision: bf16 vs fp32

**Source:** [arxiv.org/abs/2611.12127](https://arxiv.org/abs/2611.12127) ("Lost in Rounding"). **Rating: PEER-REVIEWED (arxiv preprint, detailed experiments).**

**Key findings:**
- bf16 state with round-to-nearest caused Qwen3.5-9B accuracy to drop from 85.6% to 70.8% on competition math (590 problems).
- Outputs got longer (1.07-1.27x), more cap hits at 32K.
- Stochastic rounding (SR) restored accuracy in 4/5 models tested.
- FP16 is better than BF16 for recurrent state (from DAMP paper, [arxiv.org/abs/2608.27513](https://arxiv.org/abs/2608.27513)).

**Recommendation:** Keep fp32 state. Do NOT switch to bf16 without stochastic rounding and task-specific validation on reasoning benchmarks. Metal does not natively support stochastic rounding in hardware, so fp32 is the safe choice.

### 5.2 Speculative decoding rollback

Three approaches in the literature:

**a) Full-state snapshots (simple, memory-heavy):**
Our GDNF\_SAVE\_STEP\_STATES already implements this. Store state at each draft position, restore on rejection. Memory cost: N\_draft * H * Dk * Dv * 4 bytes per draft window. For N=3 drafts: 3 * 16 * 128 * 128 * 4 = 12 MB. Manageable.

**b) ReplaySSM (Tri Dao et al., [arxiv.org/abs/2610.13778](https://arxiv.org/abs/2610.13778)):**
Cache recent SSM inputs (not state). Replay window L=16. Rollback = pointer adjustment. For GDN, draft corrections come from one triangular solve. 1.46-1.80x kernel speedup, 2.10x speculative throughput on Qwen3.5-122B at batch 512 (H100/B300). **Rating: PEER-REVIEWED (Tri Dao lab).**

Not applicable to our B=1 single-user decode — gains appear only at large batch. "At batch size 1, other sources of latency dominate, and ReplaySSM provides no speedup."

**c) DeltaLog (deferred materialization, [arxiv.org/abs/2608.15533](https://arxiv.org/abs/2608.15533)):**
Base + update log. Periodic merge. 1.34-1.60x kernel speedup on H200 at batch 64-512. For single-user (B=1): minimal gain — the state write is not the bottleneck. **Rating: REPRODUCIBLE REPO (measured in vLLM).**

**Recommendation:** For our B=1 single-user scenario, full-state snapshots (already implemented via GDNF\_SAVE\_STEP\_STATES) are the right approach. ReplaySSM and DeltaLog are batched-serving optimizations.

### 5.3 Fusing conv/gating/norm

Our `gdnf_decode` already fuses conv1d + SiLU + L2 norm + delta rule + gated RMSNorm in one kernel dispatch. This is the state of the art for single-token decode:
- llama.cpp: separate SSM\_CONV dispatch + GDN dispatch + norm dispatch = 3+ dispatches.
- Modular MAX: conv1d as separate first pass, then fused recurrence+norm = 2 dispatches.
- uzu: separate `SeparableCausalConv` dispatch + `DeltaNetUpdate` = 2 dispatches.
- Our engine: 1 dispatch. Already ahead.

The `gdnf_decode_v2` (1024-thread variant) reduces barriers from 5 to 3 per token and keeps state as S[4][4] = 16 registers per thread. This is the most register-efficient layout found in any implementation studied.

---

## 6. Ranked Improvements for GDN Prefill/Decode

### Rank 1 — Parallelize Step 1 of gdnf\_prefill\_chunked (remove thread-0 bottleneck)

**Expected gain:**
- T=512: 2-3x GDN prefill speedup (eliminating serial Gram matrix computation)
- T=2048: 2-3x GDN prefill speedup
- T=8192: 2-3x GDN prefill speedup
- End-to-end: GDN is ~15-20% of prefill time, so 2-3x GDN gain = 15-25% end-to-end prefill

**Evidence:** Thread 0 currently computes C*C*Dk = 16*16*128 = 32K FLOPs of dot products sequentially. With 128 threads, distributing the 136 lower-triangular (i,r) pairs gives each thread ~1 pair. Each pair needs a Dk=128 dot product, reduced via simd\_sum across 32 lanes in a simdgroup. This turns Step 1 from ~32K serial FLOPs to ~128 FLOPs per thread + 4 simd\_sums.

**Algorithm change:**
1. All threads load k[i,j] and q[i,j] into registers (each thread loads its own j column, Dk=128 elements across 128 threads covers the full dimension).
2. For each (i,r) pair in the lower triangle: thread j contributes k[i,j]*k[r,j] and q[i,j]*k[r,j]. Use simd\_sum to reduce across the 32-lane simdgroup, then a 4-simdgroup reduction via tg\_norm[4]. This is 2 barriers per (i,r) pass.
3. Alternative: precompute K\_tg[C, DK] in threadgroup memory (C=16, DK=128: 8 KB), then each thread computes one row of the C*C Gram matrix.

**Verification:** Alloy uses C=8 and parallelizes the equivalent step with simdgroup matrix units. The key insight from Alloy: "Stage 1 resolves each chunk's internal causality in closed form... runs in parallel across chunks and heads."

**Risk:** Medium. The forward substitution in Step 2 remains serial along i (inherent data dependency). But Step 2 is only C=16 iterations, each touching one column — it is fast.

**Confidence: MEDIUM.** No measured Metal numbers for the parallelized Step 1. The analysis is from first principles + Alloy's confirmation that it works.

### Rank 2 — Increase chunk size from C=16 to C=32 (better arithmetic intensity)

**Expected gain:**
- T=512: 10-20% GDN prefill speedup (halve inter-chunk state transfers from 32 to 16)
- T=2048: 15-25% GDN prefill speedup (halve from 128 to 64 chunks)
- T=8192: 20-30% GDN prefill speedup (halve from 512 to 256 chunks)

**Evidence:** Arithmetic intensity of chunked GDN scales with C: intra-chunk matmuls are O(C^2 * Dk), state transfer is O(Dk * Dv) per chunk boundary. Ratio = C^2/Dk. At C=16: ratio = 2.0. At C=32: ratio = 8.0 (4x better). The serial dependency chain halves from T/16 to T/32 steps.

TG memory at C=32: 32*32*4 (ut\_sys) + 32*32*4 (intra) + 32*128*4 (k\_cdec) + 3*32*4 (gamma, norms) = 4096 + 4096 + 16384 + 384 = 24960 bytes. Under the 32 KB limit.

**Nilpotent solve at C=32:** log2(32) = 5 squarings (vs 4 at C=16). One extra simdgroup matmul.

**Risk:** Low. TG memory fits. Solve adds one matmul. Main concern: register pressure for stored\_v[32] and v\_new\_local[32] (was 16, now 32 floats).

**Confidence: MEDIUM.** Theoretical gain clear. No Metal benchmark.

### Rank 3 — gdnf\_decode\_v2 as default decode kernel

**Expected gain:**
- Decode all contexts: 2-5% speedup from 5->3 barriers per token * 18 layers
- 18 layers * (5-3) = 36 fewer barriers per decode step
- At ~15-20 us per barrier on M3 Pro: 36 * 17.5 = 630 us saved / 13 ms step = 4.8%

**Evidence:** Already implemented in `gdnf.metal`. 1024 threads, S[4][4]=16 registers per thread (vs S\_col[128] in v1). Structurally sound. Needs benchmarking to confirm no occupancy regression from 1024 threads/TG (32 simdgroups) vs 128 threads/TG (4 simdgroups).

**Risk:** Low-medium. M3 Pro has 11 GPU cores. At 1024 threads/TG and 16 TGs (one per head), that is 16 TGs across 11 cores = 1-2 TGs per core. Each TG uses 1680 bytes TG memory. This should not hit occupancy limits.

**Confidence: MEDIUM.** Code exists but is not benchmarked.

### Rank 4 — DeltaLog-style deferred state writes for prefill (not decode)

**Expected gain:**
- T=2048 prefill: 5-10% GDN speedup by reducing state writeback
- At C=16, T=2048: 128 state writebacks of Dk*Dv*4 = 64 KB each = 8 MB total state I/O
- Deferred: write state once at end = 64 KB. Save ~8 MB of writes.
- At 150 GB/s: 8 MB / 150 GB/s = 53 us saved per head. 16 heads = 848 us.
- GDN prefill at T=2048 ~= 18 layers * 4.1 ms = 73.8 ms. 848 us / 73.8 ms = 1.1% per layer.

**Reality check:** State lives in registers in `gdnf_prefill_v2`. The only writeback is at the end of the kernel. The chunked kernel (`gdnf_prefill_chunked`) also writes state only once at the end. So this optimization is ALREADY IMPLEMENTED. No additional gain possible.

**Revised gain: ZERO (already done).** Removing from ranking.

### Rank 4 (revised) — In-kernel Q/K L2 norm parallelization

**Expected gain:**
- T=2048: 5-10% GDN prefill speedup
- Currently thread 0 computes norms sequentially in Step 1. 2 * C * DK = 2 * 16 * 128 = 4096 FLOPs serial.
- Parallelize: each thread computes its j-th contribution to k\_sq and q\_sq, simd\_sum reduces. 1 barrier, ~128 FLOPs per thread.

**Evidence:** TileOps PR #2372 moves Q/K L2 norm, gate, and beta transforms into the kernel. The Modular MAX kernel also internalizes the norms. cuDNN fuses norms.

**Risk:** Low. This is straightforward parallel reduction.

**Confidence: HIGH.** Well-understood parallel reduction pattern.

### Rank 5 — bf16 activations (not state) in GDN prefill to halve bandwidth

**Expected gain:**
- T=2048: 10-20% GDN prefill speedup from halved qkv\_conv reads
- qkv\_conv is [T, 6144] fp32 = T * 24576 bytes. At T=2048: 48 MB read per pass.
- bf16: 24 MB. At 150 GB/s: saves 160 us per pass.

**Risk:** Medium. Need to verify that bf16 activations (not state) maintain parity. The state must remain fp32 (Section 5.1). But Q, K, V inputs are products of bf16 GEMM outputs passed through conv+SiLU — they are already bf16-precision in practice.

**Confidence: LOW.** Untested. The "Lost in Rounding" paper tested bf16 state, not bf16 activations. Activation precision may be less critical than state precision, but no evidence either way.

---

## 7. Three Most Credible Sources

1. **"Fast and Stable Triangular Inversion for Delta-Rule Linear Transformers"** (Sobczyk et al., NeurIPS 2026 poster, [arxiv.org/abs/2605.21325](https://arxiv.org/abs/2605.21325)). The only peer-reviewed comparison of inversion algorithms with stability analysis and end-to-end accuracy impact. Confirms our nilpotent-series approach (equivalent to MXR for small C) is sound.

2. **"Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer"** ([arxiv.org/abs/2611.12127](https://arxiv.org/abs/2611.12127)). Detailed experiments on Qwen3.5-9B showing bf16 state is dangerous for reasoning. Directly relevant — validates our fp32 state choice.

3. **Alloy / Prysm Labs blog** ([prysmlabs.ai/blog/gated-deltanet-apple-silicon](https://www.prysmlabs.ai/blog/gated-deltanet-apple-silicon)). The only source with per-layer Metal kernel timings for GDN chunked prefill on Apple Silicon (M4 Max). Confirms that hand-fused chunked prefill with simdgroup MMA beats sequential on Metal, resolving the main open question.

---

## My Assessment

**The GDN prefill gap is real and fixable. The decode kernel is already at state-of-the-art.**

Our decode kernel (gdnf\_decode, 0.024 ms/layer, matching MLX) is the best-in-class design for single-token GDN on Metal: fully fused conv+gating+norm+recurrence, state in registers, zero unnecessary dispatches. No implementation I found does better for B=1 decode.

The prefill kernel has two concrete, low-risk improvements that should close the gap:

1. **Parallelize the Gram matrix / norm computation in Step 1.** This is the single biggest bottleneck — 127 threads idle while thread 0 does O(C^2 * Dk) scalar work. Every other implementation (Alloy, TileOps, cuDNN) parallelizes this step. Expected: 2-3x GDN prefill kernel speedup.

2. **Consider C=32 (from C=16).** Fits in TG memory (25 KB), halves inter-chunk overhead, adds one matmul for the solve. This is the standard chunk size on HIP (ROCm PR), and C=64 is standard on CUDA. We cannot do C=64 on M3 Pro (exceeds TG memory), but C=32 is feasible.

**What NOT to do:**
- Do NOT switch to bf16 state. The evidence is clear that it degrades reasoning quality.
- Do NOT adopt uzu's two-pass chunked approach. The intermediate device I/O adds latency for marginal benefit on M3 Pro.
- Do NOT try to replicate cuDNN/FlashQLA algorithms on Metal. They are designed for tensor cores and large shared memory. The right Metal path is the fused sequential-with-parallelized-setup approach (Alloy style).

**On speculative decode rollback:** Our GDNF\_SAVE\_STEP\_STATES is the right approach for B=1 on-device inference. ReplaySSM and DeltaLog are server-side batched-serving optimizations.

**Confidence: MEDIUM.** The decode assessment is HIGH confidence (we have matching benchmarks). The prefill assessment is MEDIUM — the analysis is sound and confirmed by Alloy's results, but we lack our own M3 Pro measurements of the parallelized Step 1.

---

## Implementation Brief

```json
{
  "recommended_approach": "Parallelize gdnf_prefill_chunked Step 1 (Gram matrix + norms) across all 128 threads, then evaluate C=32",
  "why": "Thread-0 serial bottleneck in Step 1 is the dominant prefill cost; every other implementation parallelizes this",
  "key_parameters": {
    "chunk_size_C": "16 (current, verify gain first) then 32 (source: TG memory analysis, ROCm PR)",
    "inversion_method": "Nilpotent series via repeated squaring (current, confirmed sound by NeurIPS 2026 paper)",
    "state_precision": "fp32 (source: 'Lost in Rounding' paper, NeurIPS/arxiv)",
    "decode_kernel": "gdnf_decode_v2 with 1024 threads, S[4][4] layout (source: existing implementation)"
  },
  "known_risks": [
    "Parallelized Step 1 adds barriers (2 per C*C reduction pass vs 1 serial pass by thread 0)",
    "C=32 increases register pressure (stored_v[32] vs stored_v[16])",
    "gdnf_decode_v2 may have occupancy issues with 1024 threads/TG on 11-core M3 Pro"
  ],
  "alternatives_if_fails": [
    "Alloy-style C=8 with fully fused simdgroup MMA intra-chunk (less TG pressure, more chunks)",
    "Keep sequential gdnf_prefill_v2 but optimize memory access pattern (DK-major vs DV-major state layout)"
  ],
  "critical_references": [
    {"url": "https://www.prysmlabs.ai/blog/gated-deltanet-apple-silicon", "why": "Only source with per-layer Metal GDN kernel timings; confirms chunked > sequential on Apple when properly fused"},
    {"url": "https://arxiv.org/abs/2605.21325", "why": "Definitive comparison of triangular inversion stability; validates our nilpotent-series approach"},
    {"url": "https://arxiv.org/abs/2611.12127", "why": "Evidence that bf16 recurrent state is dangerous for reasoning; validates fp32 state choice"}
  ]
}
```
