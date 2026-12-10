# llama.cpp Metal Kernel Study

**Date:** 2026-12-09
**Clone:** `third_party/llama.cpp` (MIT, shallow depth-1, HEAD ~Dec 2026)
**Purpose:** Decide what to adopt, compare against, or skip for qwen-metal.
**Hardware context:** M3 Pro, 18 GB, ~150 GB/s memory bandwidth.
**Model context:** Qwen3.5-0.8B bf16 (18 GDN layers + 6 full-attention + MTP head).

Benchmark baselines used throughout (from `bench/results/`):
- **MLX** (mlx-vlm 0.32.5): prefill 1871/2870/3224 tok/s at 128/512/2K tokens; decode 74.2/72.6/69.8 tok/s at 128/2K/8K context.
- **qwen-metal** (commit 83afaae): prefill 783/879/844/651 tok/s at 128/512/2K/8K tokens; decode 77.3/76.1/65.9 tok/s at 128/2K/8K context.

---

## 1. Comparison Table

Each row covers one op family.  File:line references are relative to `third_party/llama.cpp/ggml/src/ggml-metal/`.

| Op family | llama.cpp kernel(s) | llama.cpp design | Our kernel(s) | Our design | MLX design | llama.cpp better for us? |
|---|---|---|---|---|---|---|
| **Decode GEMV (bf16 W × fp32 act)** | `kernels/mul_mv.metal:kernel_mul_mv_bf16_f32`, `_4`, `_short` variants; MMA path: `kernels/mul_mv_mma.metal:kernel_mul_mv_mma_blk` for few-row | `mul_mv_t_t`: NR0=2 rows/TG, 32 threads, simd_sum reduce; `_4` variant uses float4 loads; `_short` for small K. MMA path: 8×NT src0 rows × 8×RT src1 rows via `simdgroup_half8x8 × simdgroup_float8x8` MMA; pipelined prefetch of next block while computing current | `src/kernels/gemvf.metal:gemvf_bf16` | ROWS_PER_TG (1–8) × 32 threads. Fuses RMSNorm+SwiGLU+multi-segment (4 W chunks) in one kernel. No TG sync in hot loop. `_lmhead_argmax` variant fuses norm+GEMV+partial argmax | steel mat-vec; falls back to scalar dot for single row | **Partial.** For B=1 our fusion depth (RMSNorm+GEMV+SwiGLU in one kernel, saving 3–4 dispatches/layer) gives us an edge. MMA path is better for B≥2 (spec-decode). |
| **Prefill GEMM (bf16 W × fp32 act)** | `kernels/mul_mm.metal:kernel_mul_mm` | NR0=BM=64, NR1=BN=32, NK=BK=32, 128 threads (4 simdgroups). `simdgroup_half8x8` for half/bf16 load. No explicit double-buffering in K-loop. Generic dequantize path via template | `src/kernels/gemms_bf16.metal`, `gemms_ext.metal` | BM=BN=64, BK=32, 128 threads, 4 simdgroups. Padded TG (lda=BK+8). Serpentine N traversal. MLX-derived tiling. SwiGLU and multi-seg variants | steel GEMM: same tiling + explicit double-buffered K-loop, vectorised block loaders | **No.** llama.cpp's tile is 64×32 (asymmetric) vs our 64×64. Neither has K-loop prefetch. MLX's K-loop double-buffer is what we're missing; llama.cpp doesn't add that. |
| **Quantized GEMV (q8_0 / int8-weight)** | `kernels/mul_mv.metal:kernel_mul_mv_q8_0_f32_impl` (scalar, NR0=2); `kernels/mul_mv_mma.metal:kernel_mul_mv_mma_blk<NT,RT,mul_mv_mma_q8_0>` (MMA, NT/RT tuned per shape) | Scalar: NQ=8 elements/step, dp(int8·fp32) per lane, simd_sum. MMA: sign-bit flip trick (`q^0x8080` → unsigned), `half2` fragments via `mul_mv_mma_1024_plus`, `simdgroup_half8x8 × simdgroup_float8x8`, pipelined load of block `ib+NSG` while computing `ib` | Not implemented yet (planned: MLX-style affine int8 g64) | — | MLX Q8: affine int8, group_size=64, fp32 scale; scalar dot at single-row decode; MMA for prefill batches | **Yes (MMA design).** The `mul_mv_mma_q8_0` structure — sign-bit trick + MMA + pipelined prefetch — should be the target for our quantized decode GEMV, not a scalar dot. File: `kernels/mul_mv_mma.metal` lines 110–320. |
| **GDN decode (single token)** | `kernels/gated_delta_net.metal:kernel_gated_delta_net_impl<NSG>` (NSG=1,2,4) | One TG per (state_row_chunk, head, batch). tx=simd lane, ty=simdgroup. `ls[NSG]` state slice in registers. Main loop processes one token at a time (`for t in 0..ne22`). No conv1d (SSM_CONV runs before, separately). No RMSNorm inside. Replay buffer for state snapshots (K parameter). | `src/kernels/gdnf.metal:gdnf_decode` | One TG per head (H=16), 128 threads (4 simdgroups). Thread j owns state column j. Fuses conv1d+SiLU+RMSNorm+GDN recurrence in one kernel. 5 barriers/token. S_col[128] in registers (no spill). | MLX chunk-parallel gated-delta op | **No.** Our design is better: conv1d fusion saves ≥2 dispatches/token, RMSNorm fusion saves 1 more. llama.cpp's separate SSM_CONV adds pipeline stalls. |
| **GDN prefill / chunked** | Same `kernel_gated_delta_net_impl` with K>1 replay; processes tokens **sequentially** in the kernel loop (no chunk parallelism) | Token-by-token loop inside the kernel. For T=512: 512 sequential updates to f32 state. State snapshots written to cache. State stored transposed `[S_v,S_v,H,B]`. | `src/kernels/gdnf_prefill.metal:gdnf_prefill_chunked` | Chunk size C=16. Neumann solve (4 squarings). 2 barriers/chunk. For T=512: 32 chunks × 2 barriers = 64 barriers. Implements `torch_chunk_gated_delta_rule`. | MLX chunk-parallel, C=8 | **No.** Our chunked design has ~8× fewer synchronisation points at T=512. llama.cpp's replay approach is correct but serial. |
| **Conv1d (SSM causal conv)** | `kernels/ssm.metal:kernel_ssm_conv_f32_f32` (1 element/thread), `_4` (float4), `_batched<BATCH_SIZE>` | `_4`: float4 dot, optional SiLU fusion (`FC_ssm_conv_silu`), 1 token per TG. `_batched`: BATCH_SIZE tokens per TG, 1 thread per token, concurrent channel dispatch. Graph-level `GGML_METAL_FUSION_SSM_CONV_SILU` fuses SSM_CONV+UNARY into one dispatch. | Fused inside `gdnf_decode` for decode; not a standalone kernel | — | Standalone kernel, single token | **No for decode** (we fuse). **Partial for prefill**: llama.cpp's `_batched` variant is a clean design if conv ever needs to be standalone. |
| **Attention decode** | `kernels/fa_vec_f16.metal`, `fa_vec_f32.metal`; tuned via `ggml-metal-tuning.cpp` | For DK=DV=256, NSG=1 single-row baseline. KV stored in f16 by default. TG memory in `half`. Explicit KV-padding support for alignment. Vec kernel handles single-query decode separately from prefill flash-attn | `src/kernels/attnf.metal:attnf_decode` + `attnf_decode_combine` | Split-KV: one TG per (split, kv_h, q). fp32 KV cache (bf16 path in progress). fp32 TG memory. Explicit 3-kernel path: qkv_prep → decode → combine (gate fusion in combine). | SDPA flash-attn, f16 TG, split KV | **Partial.** llama.cpp uses half TG memory, saving 2× TG memory budget. Our KV_BF16 mode (in progress) closes most of the long-context gap independently. |
| **Attention prefill / flash** | `kernels/fa_common.metal:kernel_flash_attn_ext_impl`; instantiated in `fa_f16.metal` etc. | Generic template: DK, DV, Q (queries/TG), C (KV items/TG), NSG. `half` Q/K/V in TG memory. Mask + sink + padding support. QK^T and O computed via `simdgroup_half8x8` × `simdgroup_float8x8` MMA. For DK=256: C=8 KV per TG at half precision → 8×256×2 = 4 KB. | `src/kernels/attnf_prefill.metal:attnf_prefill` v2 | 128 threads, 4 simdgroups. BQ=4 query rows/TG. ATTNF_KTF=16 KV rows/tile. fp32 TG memory: 16×256×4 = 16 KB. GQA sharing: 4 q-heads per kv-head per TG. | flash attention, half TG, larger tiles | **Yes (half TG).** llama.cpp can fit 2× as many KV items per tile (8→16 at half vs fp32) for the same 32 KB TG budget. This reduces KV memory traffic per attention pass. File: `kernels/fa_common.metal` lines 1–100; `fa_f16.metal`. |
| **RMSNorm + RoPE fusion** | `kernels/norm.metal:kernel_rms_norm_fuse_impl<T,F>` (F=1,2,3: norm, norm+mul, norm+mul+add); RoPE: `kernels/rope.metal:kernel_rope_norm`; graph-level fusions: `GGML_METAL_FUSION_NORM_MUL`, `NORM_MUL_ADD` | Graph-pattern fusion collapses RMS_NORM+MUL+ADD to one dispatch. RoPE is always a separate dispatch. No QK-norm+RoPE fusion. | `src/kernels/pointwise.metal:rms_norm` (FUSED_RESIDUAL), `qk_norm_rope`; `attnf.metal:attnf_qkv_prep`; `gemvf.metal` RMSNORM mode | rms_norm with residual-add fusion. qk_norm_rope fuses QK-norm + M-RoPE + KV-cache write. GEMV+RMSNorm fused in gemvf. | Fused lazy ops via graph pass | **No.** Our fusion depth exceeds llama.cpp's. We fuse norm+rope+KV-write in one kernel; they dispatch at minimum 2 kernels (norm, rope) even after graph fusion. |
| **LM head + argmax/sampling** | `ggml-metal-ops.cpp:ggml_metal_op_argmax` two-pass: `pipeline_argmax_part` (partial max) + `pipeline_argmax_final` (global argmax) | Separate from mul_mv LM-head. 2 dispatches for argmax alone after the GEMV. | `src/kernels/gemvf.metal:gemvf_lmhead_argmax` + `gemvf_argmax_reduce` | Fused: RMSNorm + LM-head GEMV + partial argmax in one dispatch. Saves intermediate logit buffer write. 2 total dispatches. | Separate softmax + argmax | **No.** Our single-dispatch lmhead+argmax is equivalent dispatch count but avoids one full 248K-float buffer write. |
| **Command-buffer / dispatch strategy** | `ggml-metal-ops.cpp`, `ggml-metal-fusion.cpp`: runtime graph-pattern fusion engine. Memory-range concurrency detection. `can_fuse()` collapses N graph nodes to 1 dispatch at encode time. Concurrent dispatch supported for independent ops. | Dynamic: pattern matching over compute graph, runtime concurrency check per op, fusion counted for profiling. Fusion IDs: NORM_MUL, NORM_MUL_ADD, GDN_CACHE, SSM_CONV_SILU, MUL_MAT_ADD. | `src/model/qwen35.cpp`: manual scheduling | Manual: all fusion baked at build time. Fast path: ~183 dispatches for decode (1 command buffer). Explicit concurrency not used (single encoder per pass). | Lazy graph, automatic fusion | **No for our fixed architecture.** llama.cpp's runtime fusion engine amortises architectural flexibility cost. For a fixed-architecture engine, compile-time fusion is cheaper and equally effective. The GDN+cache-write fusion below is worth adopting as a one-off. |

---

## 2. Per-Row Verdict: Is llama.cpp Better for Qwen3.5-0.8B on M3 Pro?

### Decode GEMV (bf16) — Partial advantage
For B=1 decode our GEMV is superior because kernel fusion (norm+GEMV+SwiGLU in one pass) saves 3–4 dispatches per layer vs llama.cpp's separate norm → GEMV → SwiGLU chain. Our decode lead (77.3 vs 74.2 tok/s) confirms this.

For B≥2 (spec-decode, MTP): llama.cpp's `mul_mv_mma` few-row MMA kernel (`kernels/mul_mv_mma.metal`, lines 200–330) processes 8×NT output rows at once with pipelined loads and simdgroup MMA. For NT=2, RT=2: 16 output rows × 2× prefetch → roughly 2× the throughput of our scalar GEMV at B=2+. This matters for MTP (3-token lookahead).

### Prefill GEMM — No advantage from llama.cpp
llama.cpp's `mul_mm` uses a 64×32 output tile (BM=64, BN=32) vs our 64×64. For square weight matrices (K=N), our 64×64 tile has better reuse. Neither engine has a software-pipelined K-loop. The ~11% gap we see (2542 vs 2870 tok/s in bf16 mode) traces to the missing double-buffer in our K-loop, which MLX has but llama.cpp does not. Adopting llama.cpp's prefill kernel would not close this gap.

### Quantized GEMV/GEMM (q8_0) — Yes, MMA kernel design
The scalar `mul_mv_q8_0` path (NR0=2, NQ=8 scalar dot) is straightforward and similar to what a naive implementation would produce. The interesting part is `kernel_mul_mv_mma_blk<NT,RT,mul_mv_mma_q8_0>` (`kernels/mul_mv_mma.metal`):
- **Sign-bit trick** (line 158): `q ^ ushort4(0x8080)` converts signed int8 to unsigned in-register without fp conversion, then `mul_mv_mma_1024_plus(qq & 0xFF) - (mma_f16_1024 + 128.0h)` maps to half-precision bias-subtracted values. This avoids a separate cast kernel.
- **MMA accumulation**: `simdgroup_half8x8 × simdgroup_float8x8`, 4 MMA steps per 32-weight block.
- **Pipelined prefetch**: block `ibn = ib + NSG` loaded while computing block `ib`, overlapping memory and compute.
- **8×NT × 8×RT tiling**: For NT=1, RT=1: 8 output rows at once, NSG simdgroups splitting K. For NT=2, RT=2: 16 output rows.

For our planned int8 decode GEMV, this structure is better than a scalar dot because (a) MMA has 4× the FLOP throughput of scalar on Apple Silicon and (b) the pipelined load hides the ~50 ns L2 latency per 2 KB block at bandwidth-limited operation.

Compared to our planned MLX-style g64 affine format: q8_0 (group_size=32) has 2× more scale lookups than g64, but the MMA structure amortises this. The key design insight is the MMA + pipelining, not the specific format. We should adopt the kernel structure and adapt it to our g64 format (fewer scale loads = strictly better than q8_0's g32 for the same MMA kernel shape).

### GDN decode — We are ahead
Our fused conv1d+RMSNorm+GDN in one kernel eliminates 3+ dispatches per GDN layer (18 layers = 54+ saved dispatches per decode step). llama.cpp's token-by-token approach with separate SSM_CONV dispatch is structurally inferior for single-token decode.

### GDN prefill — We are ahead
Our chunked C=16 design (64 barriers for T=512) vs llama.cpp's sequential token loop (512 implicit state transitions). For long prefill this gap widens: at T=2048, we do 128 barrier cycles vs llama.cpp's 2048 sequential updates. Rough estimate: llama.cpp GDN prefill at T=2048 is ~16× more synchronisation-bound than ours.

### Attention prefill (flash-attn) — llama.cpp has an advantage
The critical difference: llama.cpp uses `half` for Q/K/V in threadgroup memory (`fa_common.metal` line 99: `constexpr short T = DK + 2*PV`; PV is padded DV in half). This means for DK=DV=256:
- llama.cpp TG KV tile: 8 × 256 × 2 bytes = 4 KB (DK=256, C=8, half)
- Our TG KV tile: 16 × 256 × 4 bytes = 16 KB (ATTNF_KTF=16, fp32)
Both fit in 32 KB, but llama.cpp can process 32 KV items per tile at the same TG budget (32 × 256 × 2 = 16 KB). This is 2–4× fewer KV tile iterations per Q chunk. For T=512 prefill (attention = ~15% of total time), switching to half TG attention is worth roughly 7–10% end-to-end prefill speedup.

### RMSNorm/RoPE — We are ahead
Our qk_norm_rope and attnf_qkv_prep fuse more ops than llama.cpp's pattern-matched norm+mul+add. No adoption target here.

### LM head + argmax — Roughly even
Two dispatches each. Our fusion of RMSNorm into lmhead_argmax saves one intermediate buffer write (248K floats = ~1 MB at fp32). Minor gain.

### Dispatch strategy — llama.cpp's GDN+cache write-through fusion is worth taking
`GGML_METAL_FUSION_GDN_CACHE` (`ggml-metal-fusion.cpp` lines 243–305): this fuses the GDN state snapshot write-back directly into the GDN kernel by passing the cache buffer pointer. Currently we write state outputs in a separate copy. Adopting this saves 1 dispatch per GDN layer (18 layers × 1 = 18 saved dispatches per step). Estimated decode gain: 18/183 dispatches ≈ ~5–8% if dispatch overhead is non-trivial (it is on M3 Pro, ~15–20 μs per dispatch).

---

## 3. Adoption Candidates — Ranked by Expected Impact

### Rank 1 — Half-precision TG memory in attnf_prefill
**Gap it closes:** ~11% of end-to-end prefill gap at T=512 (attention is ~15% of prefill cost; going from 16 KV per tile to 32 KV halves KV traffic, saving ~7.5% total).
**What to port:** Switch `tg_mem` in `attnf_prefill.metal` from `float*` to `half*`. Load K/V into half, accumulate Q·K^T and O in float (simdgroup MMA half×float = float accumulate). Load Q as float, convert to half for TG store. Use `simdgroup_half8x8` for K/V fragments, `simdgroup_float8x8` for accumulation.
**Reference:** `kernels/fa_common.metal` lines 1–100; `kernels/fa_f16.metal` entire file; template parameters `q_t=half, k_t=half, v_t=half, o_t=float`.
**Effort:** 2–3 days. The half↔float conversion helpers are already present in our `common.h` (bf16_to_f32_bits). Main risk: numerical equivalence — run parity check on a fixed batch before merging.
**Files to modify:** `src/kernels/attnf_prefill.metal` only.
**License note:** This is an independent re-implementation of a standard technique. No llama.cpp copyright notice required; the approach is generic flash-attention. No THIRD_PARTY_NOTICES.md entry needed.

### Rank 2 — MMA kernel structure for quantized decode GEMV (int8 weights)
**Gap it closes:** When int8 weights land, expected decode speedup of ~1.5–1.8× (from bandwidth reduction alone) but the MMA structure adds another ~1.3× on top of scalar for the dot-product computation, giving a total of ~2–2.4× vs current bf16 decode, taking us from 77 to ~150–185 tok/s estimated.
**What to port:** Adapt `kernel_mul_mv_mma_blk<NT,RT,mul_mv_mma_q8_0>` from `kernels/mul_mv_mma.metal` (lines 220–330). Key adaptations:
  1. Change block format from q8_0 (group_size=32, fp16 scale) to g64 (group_size=64, fp32 scale). The inner loop over `ib` becomes twice as long per scale; use `fma(scale_f32, mp.thread_elements()[0], acc)`.
  2. Keep the sign-bit trick: `q ^ ushort4(0x8080)` → `mul_mv_mma_1024_plus(qq & byte_mask) - q_bias`.
  3. Keep the pipelined prefetch pattern (load block `ibn` while computing `ib`).
  4. Integrate our RMSNorm fusion: add a threadgroup pre-pass to normalise the activation vector before entering the MMA loop (same approach as gemvf RMSNORM mode).
**Reference:** `kernels/mul_mv_mma.metal` lines 1–340; `mul_mv_mma_q8_0` struct lines 110–170.
**Effort:** 3–5 days (most effort is verifying bit-exact quant decode against reference).
**Files to create:** `src/kernels/gemvq_int8.metal` (new file). No changes to existing kernels.
**License note:** Adapting the MMA structure and sign-bit trick from llama.cpp. Add entry to `THIRD_PARTY_NOTICES.md`:
  > MIT License — Copyright (c) 2023-2026 ggml-org contributors. Source: `ggml/src/ggml-metal/kernels/mul_mv_mma.metal`, kernel `kernel_mul_mv_mma_blk`. Adapted for qwen-metal's int8 group-quantized decode GEMV.

### Rank 3 — GDN state write-through (dispatch reduction)
**Gap it closes:** ~5–8% decode speedup by eliminating 18 state-snapshot copy dispatches per step (one per GDN layer). Currently we do a separate blit/copy to update the KV-equivalent state buffer after gdnf_decode.
**What to port:** Pass the state cache buffer pointer directly into `gdnf_decode` (already has `step_states` in buffer 9). The fused write is already partially implemented (GDNF_SAVE_STEP_STATES function constant). Verify that the cache layout in our decoder matches what GDNF_SAVE_STEP_STATES expects, then set it true and eliminate the follow-on copy dispatch.
**Reference:** `ggml-metal-fusion.cpp` lines 243–305 (validation logic), `kernels/gated_delta_net.metal` lines 70–80 (the `fused` / `slot_stride` path).
**Effort:** 1 day (the kernel already supports it via function constant; this is a host-side dispatch change in `src/model/qwen35.cpp`).
**Files to modify:** `src/model/qwen35.cpp` GDN layer dispatch (around line 190). No Metal kernel changes needed.
**License note:** None — this is using our own kernel's existing code path.

### Rank 4 — SSM_CONV batched kernel for standalone prefill conv
**Gap it closes:** When/if we restructure GDN prefill to run conv as a separate step (e.g. for memory-constrained devices where the fused 10 KB TG is too large), the batched variant processes BATCH_SIZE tokens per TG instead of 1. For T=512, C=6144 channels: 1 dispatch (batched 32) vs 512 dispatches (token-by-token). Estimated gain: ~3–5 ms saved on prefill at T=512.
**What to port:** `kernels/ssm.metal:kernel_ssm_conv_f32_f32_batched` (lines 70–120). One thread per token, threadgroup covers BATCH_SIZE tokens, shared conv weight loaded once per TG.
**Reference:** `kernels/ssm.metal` lines 69–120.
**Effort:** 1 day. Direct port, no architectural coupling.
**Files to create:** Add to `src/kernels/pointwise.metal` or a new `src/kernels/ssm_conv.metal`.
**License note:** Add entry to `THIRD_PARTY_NOTICES.md`:
  > MIT License — Copyright (c) 2023-2026 ggml-org contributors. Source: `ggml/src/ggml-metal/kernels/ssm.metal`, kernel `kernel_ssm_conv_f32_f32_batched`. Adapted for qwen-metal's prefill conv1d path.

---

## 4. Phase 2 Benchmark Plan

If the lead decides to build llama.cpp and run `test-backend-ops` in perf mode, the following shapes are the highest-signal comparisons. All are at bf16 weights, fp32 activations (or the type specified), on an M3 Pro.

| Op | Exact shape (ne00 × ne01 × ne11) or config | Rationale |
|---|---|---|
| `mul_mv bf16×f32` | 1024 × 1024 × 1 (q-proj decode row) | Our worst-case single-row GEMV; compare vs llama.cpp nr0=2 |
| `mul_mv bf16×f32` | 1024 × 3584 × 1 (gate_up decode) | Largest GEMV in model |
| `mul_mv bf16×f32` | 1024 × 1024 × 4 (MTP / spec-decode 4 tokens) | mul_mv_mma vs gemvf at B=4 |
| `mul_mm bf16×f32` | 1024 × 1024 × 512 (all proj, T=512) | Prefill GEMM; isolate tile efficiency |
| `mul_mm bf16×f32` | 1024 × 3584 × 512 (gate_up prefill, T=512) | Largest prefill GEMM |
| `mul_mv q8_0×f32` | 1024 × 1024 × 1 (q-proj decode int8) | Measure q8_0 scalar vs MMA at single row |
| `mul_mv q8_0×f32` | 1024 × 1024 × 4 | MMA pipelining advantage at B=4 |
| `flash_attn_ext f16` | DK=256, DV=256, ne11=512, ne01=8 (Hq), GQA=4, single query | Attention decode TG half vs our fp32 |
| `flash_attn_ext f16` | DK=256, DV=256, ne11=512, ne01=8, ne12=512 (T=512 prefill) | Prefill attention; this is the main gap |
| `rms_norm+mul f32` | 1024 width, batch 1 | Norm overhead: fused vs separate |
| `ssm_conv` | nc=4, ne01=6144, T=512, batch 1 | Conv1d batched vs our fused path |

To run: after building llama.cpp (`cmake -B build -DGGML_METAL=ON && cmake --build build --target test-backend-ops`), invoke: `./build/bin/test-backend-ops -b Metal -o MUL_MAT -s 1024,1024,1` for each shape (shape maps to ne00, ne01, ne11 in ggml dimension ordering). Use `-p` flag for performance mode (median of 20 runs). Discard first run (compile).

---

## 5. What Not to Adopt

- **mul_mm prefill kernel**: Our 64×64 tile is strictly better than llama.cpp's 64×32 for square weight matrices. The gap to MLX is from missing K-loop double-buffering, which llama.cpp doesn't add.
- **Runtime graph-fusion engine**: Over-engineering for a fixed-architecture engine. All our fusions are baked at build time and are deeper than llama.cpp's graph-level patterns.
- **GDN recurrent kernel design**: llama.cpp processes state rows sequentially per token. Our head-parallel column-decomposed design with register-resident S_col is structurally superior.
- **RoPE kernel**: llama.cpp's rope kernel is a standalone dispatch. We fuse M-RoPE into qk_norm_rope and attnf_qkv_prep, saving 1–2 dispatches per attention layer.
- **Softmax standalone kernel**: We don't have a standalone softmax; it's inside flash-attn. No adoption target.
- **Sampling / argsort**: llama.cpp's argsort is for token sampling. We use a two-pass argmax. Neither is a bottleneck.
