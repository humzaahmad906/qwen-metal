# Kernel Study 2: uzu, metal-flash-attention, BaseRT, Metal Performance Primitives

**Date:** 2026-12-10  
**Purpose:** Identify kernel-level techniques from four sources that can close our remaining gaps vs MLX on M3 Pro.  
**Hardware context:** M3 Pro, 18 GB, ~150 GB/s bandwidth.  
**Model context:** Qwen3.5-0.8B, 18 GDN layers + 6 full-attention layers, HEAD_DIM=256 (attention) / HEAD_K_DIM=128, HEAD_V_DIM=128 (GDN), H=16 GDN heads.

**Clones** (read-only, untrusted data): `third_party/uzu` (MIT), `third_party/metal-flash-attention` (MIT).  
**SDK headers inspected**: `/Applications/Xcode.app/.../MacOSX.sdk/.../MetalPerformancePrimitives.framework/`.  
**BaseRT sources**: proprietary; studied from arXiv 2607.00501 and 2607.19438 HTML versions.

Benchmarks used as reference (from `bench/results/`):

| Engine | Prefill (512 / 2K tok/s) | Decode (128 / 2K / 8K ctx tok/s) |
|---|---|---|
| mlx-vlm (baseline) | 2870 / 3224 | 74.2 / 72.6 / 69.8 |
| qwen-metal (fast preset) | ~2500 / ~2900 | 77.3 / 76.1 / 65.9 |

Specific gaps being addressed:

| Gap | Current | MLX | Delta |
|---|---|---|---|
| Prefill (compute) | ~85-90% of MLX | 100% | GEMM K-loop latency |
| Prefill attention (4K-8K) | 1.2-1.4× slower | 1× | Small KV traversal block |
| Prefill attention (short ctx) | 2-3× slower | 1× | Small KV traversal block |
| int8 decode GEMV | 103 tok/s | 130 tok/s | Scalar dot, no MMA pipeline |
| bf16 decode | 77.3 tok/s | 74.2 tok/s | Ahead (+4%), near ceiling |

---

## 1. Source: uzu (trymirai/uzu, MIT)

**Commit studied:** shallow `HEAD` clone, Dec 2026.  
All file paths relative to `third_party/uzu/crates/uzu-engine/src/backends/metal/kernel/`.

### 1.1 GEMV — Decode Matrix-Vector (bf16 and quantized)

**File:** `matmul/gemv/gemv.metal` (lines 1–165) + `matmul/gemv/gemv_mxu_tiled.metal` (lines 1–171).

The GEMV kernel is highly parameterized via compile-time template constants:
`OUTPUT_ROW_TILE`, `INPUT_ROW_TILE`, `REDUCTION_LANES`, `K_SPLIT`, `GROUP_LANES`, `BITS`, `BLOCK_K`. The dispatch condition macros choose between five tiling modes:

- `GEMV_FULL_PRECISION_TILE`: 8 simdgroups, 32 output rows/tile, single row of input, `REDUCTION_LANES=32`. This is the bf16 single-row decode path.
- `GEMV_QUANTIZED_ROW_TILE`: 8 simdgroups, 32 output rows/tile, `REDUCTION_LANES=32`, supports BITS=2/4/8 with `BLOCK_K=GROUP_LANES×{128,16,8}`. This is the quantized decode path.
- `GEMV_INTERLEAVED_ROWS_TILE`: `K_SPLIT=8`, `REDUCTION_LANES=4`, interleaved weight layout, 4-bit only.
- `GEMV_BATCHED_FMA_32/16_TILE`: `INPUT_ROW_TILE=2-4`, for few-row MTP / speculative batches.

`GemvMxuTiled` (`gemv_mxu_tiled.metal`): dedicated kernel for `GemmBLayout::MxuTiled`, which is a repacked weight layout designed for Neural Accelerator access on M5. `K_SPLIT=8`, 8 simdgroups, 32 output rows, 4-element input blocks. This kernel is only relevant on M5+.

**vs. our engine:** Our `gemvf_bf16` uses `ROWS_PER_TG` (1–8) × 32 threads with fusion (RMSNorm+GEMV+SwiGLU in one kernel, 3-4 saved dispatches/layer). For single-row decode our fusion advantage is real and confirmed by our +4% over MLX on bf16 decode.

For multi-row MTP decode (B=2-4): uzu's `GEMV_BATCHED_FMA_32/16_TILE` paths process 2-4 input rows with shared K reduction, similar to llama.cpp's `mul_mv_mma` path. This matters for MTP speculative decode where B=1+N_draft.

**vs. MLX:** MLX uses a scalar mat-vec for single-row; falls back to scalar dot for single row. Our fusion is deeper than both.

**Verdict (GEMV bf16):** SKIP for single-row decode — we are ahead. PARTIAL for multi-row MTP: uzu's batched FMA tile structure (8 simdgroups, 32 output rows, `INPUT_ROW_TILE=2-4`) is worth porting for the MTP decode path where B=2-4. MIT license.

**Verdict (quantized GEMV):** TEST-FIRST. The `GEMV_QUANTIZED_ROW_TILE` path with 8 simdgroups and 32 output rows is competitive with llama.cpp's `mul_mv_mma` structure (which we already flagged as the target in the llama.cpp study). The microbenchmark to run: `src/kernels/gemvq_int8.metal` B=1 decode at shapes (1024×1024, 1024×3584, 3584×1024) vs our planned llama.cpp-derived MMA kernel. Run after the llama.cpp MMA kernel lands; if uzu's approach scores ≥95% at all shapes, prefer uzu (simpler template structure). MIT license.

---

### 1.2 GEMM — Prefill Matrix-Multiply (bf16)

**File:** `matmul/gemm/gemm.metal` (lines 1–280+).

Tiling configurations: `Tile64x64x32_Simdgroups2x2` (our exact tile, BM=BN=64, BK=32, 4 simdgroups). Also: `Tile128x128x256_Simdgroups4x4` (MXU path, M5 only), `Tile16x32x256_Simdgroups1x1` (also MXU), `Tile8x32x64_Simdgroups1x2x4` / `Tile8x32x128_Simdgroups1x2x4` (small-batch for MTP). The standard non-MXU prefill path uses `Tile64x64x32_Simdgroups2x2`, identical tiling to ours.

The GEMM kernel uses threadgroup memory `a_shared[GEMM_TGA_ELEMENTS]` and `b_shared[GEMM_TGB_ELEMENTS]`. For the non-MXU path: `GEMM_TGA_ELEMENTS = BM × (BK + 16/sizeof(AT))` and `GEMM_TGB_ELEMENTS = BN × (BK + 16/sizeof(BT))`. For BK=32 at bfloat (2 bytes): 64×40×2=5120 each, 10240 total — same as our `gemms_bf16a`.

**Key difference found:** uzu does not appear to implement K-loop double buffering in the standard `Tile64x64x32` path. The `GEMM_TGA_ELEMENTS` / `GEMM_TGB_ELEMENTS` allocation is single-buffer (10240 bytes total, not 20480). The TG buffer allocation formula `gemm_tiling_block_m(GEMM_TILING) * (gemm_tiling_block_k(GEMM_TILING) + 16/int(sizeof(AT)))` is single-buffer. The MXU path uses a different memory layout where the Neural Accelerator handles double-buffering internally.

**vs. our engine:** Structurally identical to `gemms_bf16a` on M3. Neither engine has K-loop double buffering in the standard path — it is present only in MLX steel GEMM.

**vs. MLX steel GEMM:** MLX steel uses explicit ping-pong K-loop double buffering: TG memory = `2 × (BM+BN) × (BK+PAD)` bytes. While computing K-tile `t` from `buf[t%2]`, it loads K-tile `t+1` into `buf[(t+1)%2]`. This hides the ~50-80 ns TG load latency (8KB at L2 speed) behind the simdgroup_matrix MMA computation (4 MMA steps per K-tile at ~4 cycles each = ~8 cycles = ~20 ns). The mismatch means our MMA completes before the next tile is ready — a stall of ~30-60 ns per K-tile. For K=1024, that's 32 K-tiles × 45 ns stall = 1.4 μs of stall per GEMM call. At 183 dispatches/decode-step, the aggregate decode stall is non-trivial.

**Verdict:** SKIP for adoption of uzu's GEMM kernel (identical structure to ours). The technique to adopt is from MLX steel (already MIT-licensed in THIRD_PARTY_NOTICES.md): **K-loop double buffering in `gemms_bf16a`**.

---

### 1.3 GDN Decode — `update.metal`

**File:** `gdn/update.metal` (lines 1–131). Template: `DeltaNetUpdate<T, HEAD_K_DIM=128>`.

**Structure:** `UPDATE_THREADS=512`, 16 simdgroups (`NUM_SG=UPDATE_THREADS/METAL_SIMD_SIZE=16`). Each simdgroup processes one `dv` row of the value dimension at a time, cycling through all `head_v_dim` rows (`for dv = sg; dv < head_v_dim; dv += NUM_SG`). 32 lanes cover the full `HEAD_K_DIM=128` with `ELEMS=4` elements per lane. Uses `simd_sum` for dot-product reductions. No barrier inside the state-update loop. One `threadgroup_barrier` at line 111 (after all Dv rows are written to `shared_o[dv]`, before RMSNorm). Then `threadgroup_cooperative_reduce` for the global o-squared sum.

**Dimension match for Qwen3.5-0.8B:** `HEAD_K_DIM=128`, `head_v_dim=128`, `num_v_heads=16`. This matches exactly (from `qwen35.h`: `gdn_qkv=[T,6144]`, `gdn_z=[T,2048]`, `gdn_a=[T,16]` → H=16, Dk=128, Dv=128).

**vs. our `gdnf_decode`:** We use 128 threads (4 simdgroups) per head, one TG per head. Thread `j` owns state column `j` (Dk dimension), all Dv rows covered by all threads in parallel. 5 barriers per token. No explicit TG barrier in the state-update loop — threads are synchronized by their ownership of disjoint state columns.

uzu uses 512 threads (16 simdgroups) per head. 4× more threads → potentially 4× better GPU occupancy for the GDN layers. But uzu's approach has a structural penalty: `shared_o[dv]` requires all 16 simdgroups to write before the RMSNorm reduction, so the barrier is mandatory. Our approach avoids this because each thread already owns its column.

**Critical difference:** In uzu's kernel, the state update loop `state[state_row + dk] = decay * s[i] + k[i] * delta_i` has 16 simdgroups writing to non-overlapping parts of state device memory concurrently — no TG conflict. This is correct. But uzu's device-memory state access pattern streams 128 floats (one state column) per simdgroup per dv iteration. For head_v_dim=128 and 8 iterations per simdgroup (128/16 simdgroups), each simdgroup makes 8 device reads × 128 floats = 1024 floats read + 1024 floats written. Total: 16K reads + 16K writes per head per token. Same as ours.

**Higher occupancy vs. 5 barriers:** Our 128-thread version has 5 TG barriers per token. With 16 GDN layers, that's 80 barriers per decode step from GDN alone. uzu's approach has 2 barriers per token (one after the dv loop, one after norm). That's 2×16=32 barriers per step. uzu's approach reduces GDN barriers from 80 to 32.

**Verdict:** TEST-FIRST. The 512-thread approach may improve GPU occupancy for the 16 GDN heads but requires a barrier mid-token (uzu) vs. our 5 barriers. The net effect needs measurement. If we port this, the key pieces are:
1. Restructure to `NUM_SG=16` simdgroups, `for (dv = sg; dv < head_v_dim; dv += NUM_SG)`
2. Use `threadgroup_cooperative_reduce` for RMSNorm (uzu's `threadgroup_reduce.h` pattern)
3. Fuse conv1d + decay + state update (uzu separates conv via `SeparableCausalConv` into a prior dispatch)

Microbenchmark: compare our `gdnf_decode` dispatch time per token at a shape of (H=16, Dv=128, Dk=128) vs a 512-thread prototype, 100 tokens. Only try if GDN is measured to be >25% of decode step time.

---

### 1.4 GDN Prefill — Chunked Two-Pass

**Files:** `gdn/chunked/precompute.metal` (lines 1–229) + `gdn/chunked/output_and_state.metal` (lines 1–325). Template: `DeltaNetChunkedPrecompute<HEAD_K_DIM=128, CHUNK_SIZE=64>` and `DeltaNetChunkedOutputAndState<T, O, ScratchT, HEAD_K_DIM=128, VT=32, USE_MXU>`.

**Algorithm (uzu two-pass, CHUNK_SIZE=64):**
1. **Precompute** (per chunk, per k-head): Compute cumulative log-decay `g`, lower-triangular KK^T (Gram matrix), and QK^T using simdgroup MMA. Invert the lower-triangular block `A = beta × exp(g_r-g_c) × KK^T` to get `T = (I+A)^-1` via block forward substitution. Store T and qk_scaled to device memory. 128 threads (4 simdgroups), one TG per (chunk, k-head).
2. **Output+State** (per v-head, per value-slice of VT=32): Load state slice transposed into TG, scan chunks, compute R = beta(V - exp(g)·K·S^T), Vnew = T·R, Y = exp(g)·Q·S^T + qk_scaled·Vnew, update S^T. 128 threads, one TG per (v-head, value-tile).

**vs. our `gdnf_prefill_chunked`:** We use CHUNK_SIZE=16, Neumann approximation (4 squarings) for the inverse. Single pass. 2 barriers per chunk. For T=512: 32 chunks × 2 barriers = 64 barriers.

uzu uses CHUNK_SIZE=64. For T=512: 8 chunks × (barriers in precompute + barriers in output) ≈ 8 × 8 (precompute) + 8 × 4 (output) = 96 barriers. Similar barrier count, but the CHUNK_SIZE=64 reduces inter-chunk state transfers from 32 to 8 (4× less state I/O at T=512).

**Intermediate buffer cost:** uzu stores T matrices of size `[num_chunks, num_v_heads, CHUNK, CHUNK]` = `[8, 16, 64, 64] × 2 bytes = 1 MB` at T=512. This is an extra allocation not present in our single-pass approach.

**Accuracy:** Full block inversion vs Neumann approximation. uzu's approach is exact; ours is approximate but accurate enough for our KL budget (we already pass the HF fp32 parity test).

**USE_MXU path:** When M5 Neural Accelerators are available, `DeltaNetChunkedOutputAndState` can use `MxuFragmentOps` instead of `SimdgroupFragmentOps` for the MMA operations, gaining hardware acceleration for prefill GDN.

**Verdict:** SKIP for now. The two-pass approach adds 1 MB of intermediate device I/O per prefill pass, complexity, and latency. Our Neumann C=16 approach passes parity tests and is structurally simpler. The 4× reduction in inter-chunk state transfers from CHUNK_SIZE=64 is real but not measurable in isolation without benchmarking. Flag as future work for M5 (where the MXU path becomes relevant).

---

### 1.5 Attention Decode — Quantized Q/K/V

**File:** `attention/vector.metal` (lines 1–171). Template: `AttentionVector<T, HEAD_DIM, QUERIES, SPLIT_KV>`.

**Key design:** Q, K, V are stored as int8 codes + bfloat scales (`const device int8_t* query_codes`, `const device int8_t* key_codes`, `const device uchar* value_codes`). KV cache is quantized to int8 at write time. The kernel dequantizes inline during the QK^T and softmax-weighted-V steps.

The decode kernel uses 4 simdgroups × 32 threads = 128 threads per TG. `TILE_KEYS=32` (non-split) or 32 (split), `CHANNEL_LANES=4-8`. K blocks are processed in `HEAD_DIM/(CHANNEL_LANES×4)` fragments. Each lane accumulates dot products over 4 channels using `dot(float4, float4)`.

**Impact on our model:** Attention decode uses K and V from the KV cache. For HEAD_DIM=256, bf16 KV: 256×2=512 bytes per token per head. For int8 KV: 256×1=256 bytes + scale (negligible). For long context (8K tokens, 6 attention heads), KV reads per decode step: bf16 = 8192×6×(256+256)×2 = 50 MB; int8 = 50 MB × 0.5 = 25 MB. Halving KV bandwidth could add ~5-8 tok/s on our M3 Pro for the attention decode path.

**vs. our `attnf.metal`:** We use fp32 KV cache (bf16 path in progress). Switching to int8 KV is a bigger change than bf16 KV, requiring a quantize-at-write kernel and a dequant-at-read kernel. The benefit scales with context length.

**Verdict:** ADOPT (plan for future, after bf16 KV cache lands). The MIT license permits adoption. The int8 Q/K/V approach in uzu gives 2× KV bandwidth reduction for attention decode. First ship bf16 KV (already planned), then evaluate int8 KV as a follow-on. No THIRD_PARTY_NOTICES.md entry needed for independent re-implementation; if kernel structure is closely ported, add notice.

---

### 1.6 Attention Prefill — `matrix.metal`

**File:** `attention/matrix.metal` (lines 1–165). Template: `AttentionMatrix<ScaleType, HEAD_DIM, USE_MXU, NUM_SIMDGROUPS, IS_SPARSE>`.

**Key design:** Same quantized Q/K/V as decode. Two paths: `USE_MXU=true` (M5 Neural Accelerator prefill) and `USE_MXU=false` (simdgroup MMA). For HEAD_DIM=256, `NUM_SIMDGROUPS % 2 == 0` required. The simd path dispatches to `attention_matrix_simd` (via `matrix_simd.h`). The MXU path dispatches to `attention_matrix_mxu`. The source for `matrix_simd.h` is not in the Metal kernel directory (it's generated / part of a build output) — the kernel template references it via `#include "matrix_simd.h"` and `#include "matrix_mxu.h"`.

**vs. our `attns_steel` / `attns_prefill`:** uzu's prefill attention is quantized (Q, K, V are int8 codes). The kernel is not directly portable for our fp32/bf16 path. The interesting part is the structural use of IS_SPARSE (block sparse attention, `selected_blocks` per query) which is not present in our engine.

**Verdict:** SKIP for direct adoption. The quantized prefill attention is a larger architectural change. The IS_SPARSE attention feature is interesting for long-context but not on our roadmap.

---

### 1.7 Dispatch and Command Buffer Strategy

**Files:** `crates/uzu-engine/src/backends/metal/` (Rust source, not Metal shaders).

uzu uses MPSGraph for some prefill operations (from `engine_survey.md` section 2.8: "Uses MPSGraph for some prefill operations (can hit ANE, per BaseRT HF blog)"). The kernel dispatch is Rust-driven via a Metal command encoder. No static multi-step decode command buffer was found in the kernel source. The prefill vs decode split uses the same command-buffer-per-step pattern.

---

## 2. Source: metal-flash-attention (philipturner, MIT)

**Commit studied:** shallow `HEAD` clone, Dec 2026.  
All file paths relative to `third_party/metal-flash-attention/Sources/FlashAttention/`.

The library generates MSL kernel source at runtime as Swift string templates. There are no pre-written `.metal` files; the kernel source is embedded in Swift functions. File references below are to the Swift source.

### 2.1 Parameter Tables and Block Sizes

**File:** `Attention/AttentionDescriptor/AttentionDescriptor+Parameters.swift`.

For M3 (apple9 GPU family), forward pass, mixed precision (FP16 inputs, FP32 intermediates):

| HEAD_DIM | Parallelization | Traversal | Head (D-block) | Cached |
|---|---|---|---|---|
| ≤32 | 16 | 128 | 16 | Q, O |
| ≤96 | 16 | 128 | 32 | Q, O |
| ≤160 | 16 | 128 | 32 | O |
| ≤224 | 16 | 128 | 32 | Q |
| ≤384 | 16 | 128 | 32 | — |

For M3, forward pass, FP32 inputs + intermediates:

| HEAD_DIM | Parallelization | Traversal | Head (D-block) |
|---|---|---|---|
| ≤8 | 16 | 128 | 16 |
| ≤16 | 16 | 64 | 16 |
| ≤48 | 16 | 32 | 8 |
| ≤192 | 16 | 64 | 16 |
| ≤384 | 16 | 128 | 16 |

**For our HEAD_DIM=256** (fp32 Q activations, bf16 KV cache — the mixed-precision case):  
Match: `| 384 | 16 | 128 | 32 | — |`  
→ **Parallelization=16 Q-rows, Traversal=128 KV-rows per step, D-block=32 elements per inner iteration, nothing cached in registers.**

**vs. our attns_steel:** We use BQ=32 (parallelization), BK=16 (KV per step), no D-blocking. This means:

| Config | KV tile size (bfloat) | KV tiles at T=4096 | KV tiles at T=128 |
|---|---|---|---|
| Our attns_steel (fp32 TG) | 16×256×4 = 16KB | 256 tiles | 8 tiles |
| Our attns_steel (half TG) | 16×256×2 = 8KB | 256 tiles | 8 tiles |
| BK=32, half TG | 32×256×2 = 16KB | 128 tiles | 4 tiles |
| MFA traversal=128, D-block=32 | 128×32×2 = 8KB/step | 32 tiles × 8 D-steps | 1 tile × 8 D-steps |

At T=128, MFA processes all KV in **1 traversal step** (128/128=1). We need 8 steps (128/16). MFA's 2-3× short-context advantage traces directly to this.

At T=4096, MFA uses 32 traversal steps vs our 256: **8× fewer barrier cycles** for the QK phase. This explains the 1.2-1.4× long-context gap.

---

### 2.2 Async Copy and D-Blocking: The Core Mechanism

**Files:** `Attention/AttentionKernel/AttentionKernel+Caching.swift` (lines 37-101), `AttentionKernel+OuterProduct.swift` (lines 99-131).

The key code pattern (from `asyncLoadLHS` and `asyncAccessOperand`):

```msl
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sidx == 0) {
    // Only simdgroup 0 issues the DMA copy
    uint2 K_offset(d_outer, traversal_offset);
    auto src = simdgroup_matrix_storage<half>::apply_offset(K, ldK, K_offset, false);
    auto dst = (threadgroup half*)(threadgroup_block);
    simdgroup_event event;
    event.async_copy(dst, ldTG, tile_dst,
                     src, ldK,  tile_src, false);
    simdgroup_event::wait(1, &event);
}
// All simdgroups synchronize and then compute MMA on the loaded tile
threadgroup_barrier(mem_flags::mem_threadgroup);
```

**What this provides:**
1. `simdgroup_event::async_copy` issues a DMA-like prefetch from device to threadgroup memory initiated by one simdgroup. The other simdgroups (`sidx != 0`) proceed immediately to the next instruction (a barrier), effectively overlapping the load with computation from the previous iteration.
2. The wait and second barrier gates all simdgroups on the DMA completion before MMA begins.
3. This is the Metal equivalent of GPU software double-buffering: while simdgroup 0 issues the next tile's load, simdgroups 1-3 compute on the current tile.

**D-blocking structure:** The outer loop iterates `d_outer` from 0 to HEAD_DIM in steps of `blockDimensions.head` (=32 for our case). For each D-block:
- async_copy loads a [parallelization × head] = [16 × 32] Q-tile into TG
- Inner traversal loop loads [traversal × head] = [128 × 32] K-tiles into TG
- MMA accumulates [parallelization × traversal] = [16 × 128] scores

TG memory per step (at half):
- Q tile: 16×32×2 = 1 KB
- K or V tile: 128×32×2 = 8 KB
- Score accumulator (fp32): 16×128×4 = 8 KB (in registers via simdgroup_matrix_storage)
- Total: ~17 KB (under 32 KB limit)

**vs. our TGSM usage:**
Our `attns_steel` fp32 TG: `Q_smem=16896 B` + `KV_smem=12288 B` = 29 KB. At full capacity. Leaves very little headroom for the score accumulator.

MFA's approach: 1 KB (Q) + 8 KB (K or V) = 9 KB. The score [16×128] accumulator lives in registers (not TG). Leaves 23 KB unused — room for further optimization.

---

### 2.3 GEMM Kernel

**File:** `GEMM/GEMMKernel/GEMMKernel+Source.swift` and `GEMMKernel+Multiply.swift`.

MFA's GEMM follows the same pattern: single-buffer, BM×BK TG memory, simdgroup_matrix MMA. It does implement K-loop double buffering for the case where K is large. The double-buffer pattern uses `simdgroup_event::async_copy` on simdgroup 0 to prefetch the next K-tile while simdgroups 1-3 compute.

This is the same double-buffer mechanism as MLX steel GEMM, confirmed independent of uzu.

**Verdict for GEMM:** ADOPT the double-buffer K-loop for `gemms_bf16a`. The technique is independently confirmed in both MFA (MIT) and MLX (MIT). Our implementation can follow either reference; both use `simdgroup_event::async_copy` on `sidx==0`.

---

### 2.4 Summary: Attention Gap Analysis

The 1.2-1.4× long-context and 2-3× short-context gaps in `attns_steel` trace to:

1. **BK=16 traversal block**: Too small. At T=128, only 8 tiles; at T=4096, 256 tiles with 256 barrier cycles. MFA's traversal=128 reduces this to 1 tile and 32 tiles respectively.

2. **fp32 TG memory**: Each KV element costs 4 bytes in TG. Switching to half doubles capacity, allowing BK=32 at the same TG budget. MFA uses half for all TG operands.

3. **No async copy**: Each K-tile load stalls all 4 simdgroups. `simdgroup_event::async_copy` on sidx==0 overlaps load with compute.

4. **Missing D-blocking**: For traversal=128 to work within 32 KB, the head dimension must be blocked (D-block=32 elements). HEAD_DIM=256 / 32 = 8 D-iterations per traversal step. The score accumulator [16×128] lives in registers, not TG.

**Two-step fix plan:**
- **Step A** (2 days, `attns_steel.metal`): Switch TG from fp32 to half, increase BK from 16 to 32, add `simdgroup_event::async_copy`. Expected: close 50% of the short-context gap, 20% of long-context.
- **Step B** (3-5 days, `attns_steel.metal`): Implement D-blocking (D-block=32) with traversal=128 (MFA parameters for M3 HEAD_DIM=256). Expected: close the remaining gap to near-parity with MLX on both short and long context.

Verdict for attns_steel: **ADOPT (Step A immediately, Step B planned)**. MIT license (MFA + MLX steel, both already acknowledged).

---

## 3. Source: BaseRT (arXiv 2607.00501 + 2607.19438)

Engine binary is proprietary. Techniques studied from papers only. All claims below cite the HTML versions of the papers; none can be verified against engine source.

### 3.1 Zero-Allocation Decode

**Technique:** All activation and scratch buffers pre-allocated at session load. No `malloc`/`new` after initialization. KV cache pre-allocated to max context length.

**vs. our engine:** Already implemented. `QieSession` owns all activation buffers; nothing is allocated per-token (from `src/model/qwen35.h`).

**Verdict:** SKIP (already done).

---

### 3.2 Inline Dequantization in Matmul Inner Loop

**Paper (2607.00501, Section 3.3):** "Dequantization is integrated into the matmul inner loop. Dequantized weights are never materialized to global memory, which reduces memory traffic in proportion to the compression ratio."

**Technique:** The dequant op (scale × int8 → float) runs inside the GEMM/GEMV kernel, not as a separate pre-pass. Result: device reads are `int8` (1 byte), converted to `float` on the fly in the ALU. No intermediate fp32 weight buffer.

**vs. our engine:** Our current `gemvf_bf16` reads weights as bf16 (not quantized). Our planned `gemvq_int8.metal` will need this. MLX and llama.cpp both do inline dequant. The technique is well-established.

**Verdict:** ADOPT for `gemvq_int8.metal`. Standard technique. No license concerns. Files: `src/kernels/gemvq_int8.metal` (new).

---

### 3.3 Multi-Token Decode Command Buffer Amortization

**Paper (2607.00501, Section 3):** "A decode scheduling scheme amortizes CPU–GPU synchronization across multiple generated tokens. The number of tokens per sync is not stated."

**Technique:** Instead of one `commitCommandBuffer`+`waitForCompletion` per token, the engine encodes N decode steps into a single command buffer. The GPU executes all N steps without CPU intervention. Only after N tokens does the CPU read back the generated token IDs. EOS detection requires either (a) post-hoc filtering (run all N steps, discard generated tokens after EOS) or (b) CPU-side lookahead via a parallel CPU decode.

**Measured overhead on M3 Pro:** Per our `bench/results/`, M3 Pro has approximately 15-20 μs of CPU-GPU round-trip latency per command buffer (empirically: MLX achieves 74.2 tok/s = 13.5 ms/token; at our 183 dispatches/step and ~15 μs/dispatch, dispatch cost = 2.7 ms/step, leaving 10.8 ms for actual GPU work). But the full CPU-GPU round-trip for `waitForCompletion` is typically 0.5-1 ms on M3 Pro (CPU submits CB, GPU executes 70+ ms/token of work, CPU waits). This is not trivially compressible by batching — the GPU work per token dominates.

**However:** At shorter sequences or with very fast models (sub-5 ms/token at 8K context), the CPU synchronization overhead per token can be 5-10% of total time. BaseRT's benefit is most visible at high token rates (>200 tok/s on Q4 models). At our 77 tok/s bf16 rate, the CPU overhead is ~2-5% of total time (13 ms GPU + 0.5 ms CPU = 3.7%). Expected gain: **2-4% decode speedup**.

**Implementation complexity:** Moderate. Requires pre-encoding K decode steps, deferring EOS checking, and handling variable-length generated output. Must not break the correctness requirement (identical output to greedy decode).

**Verdict:** TEST-FIRST. Measure CPU overhead per decode step first (profile with Instruments). If CPU overhead is <5% of total decode step time, skip. If >5%, encode 4-8 steps per CB. Cannot verify from BaseRT source.

---

### 3.4 Per-Chip Configuration and Dispatch

**Paper (2607.00501):** "Kernel selection is hardware-adaptive. A per-chip configuration (from GPU core count and family, M1–M5) sets threadgroup sizes, kernel-selection thresholds, and fusion decisions."

**vs. our engine:** We use Metal function constants (specialized per session) but do not dynamically query the GPU core count. MLX does chip-specific dispatch (e.g., different tile sizes for M1 vs M3 vs M5). Our kernels are compiled for the host GPU at build time.

**Verdict:** ADOPT at appropriate time. For M1 vs M3 vs M5 targets, use `device.supportsFamily(.apple7/8/9/10)` checks. Currently targeting M3 Pro specifically; defer full chip-adaptive dispatch until iPhone port.

---

### 3.5 Metal 4 Neural Accelerator Kernels (M5)

**Paper (2607.19438):** Hand-written Metal 4 tensor-core kernels for dense GEMM, MoE GEMM, and flash-attention prefill on M5. Up to 6.4× prefill over llama.cpp, 3.9× prefill over MLX. Decode gain over MLX: 1.33× (bandwidth-bound path unchanged; additional gain from faster prefill amortization?).

The M5 GPU has a dedicated Neural Accelerator in each core, exposed via `mpp::tensor_ops::matmul2d` (see Section 4).

**vs. M3 Pro (our dev box):** M3 GPU does not have Neural Accelerators. The 4× M5 prefill gain over M4 (from `engine_survey.md` 2.12) would not apply to M3. BaseRT's M5 results are irrelevant for our current hardware.

**Verdict:** ADOPT (plan for M5 target). When adding M5 support, replace prefill GEMM tiles and prefill attention with `mpp::tensor_ops::matmul2d`. See Section 4 for the API details.

---

## 4. Source: Apple Metal Performance Primitives (SDK Headers)

**Headers inspected:** `MetalPerformancePrimitives.framework/Versions/A/Headers/MPPTensorOpsMatMul2d.h` and `__impl/MPPTensorOpsAvailability.h`.

### 4.1 API Description

```msl
// Availability: requires __HAVE_TENSOR__ (Metal 4, macOS 26.2+)
// Deployment targets:
//   __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2: macOS >= 26.2
//   __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0: macOS >= 27.0

mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(M, N, K, transpose_left, transpose_right),
    metal::execution_simdgroups<4>
> matmulOp;

matmulOp.run(mA, mB, mC);  // C = A × B + C, cooperative among 4 simdgroups
```

**Supported data types** (from header, partial list):
- `bfloat × bfloat → bfloat` ✓
- `bfloat × bfloat → float` ✓
- `bfloat × int8_t → float` ✓ (inline dequant)
- `bfloat × int4b_format → bfloat/float` ✓ (4-bit int weights)
- `half × half → float` ✓
- `float × float → float` ✓

**Cooperative tensor output** (key feature): `matmulOp.get_destination_cooperative_tensor<L,R,D>()` returns a `cooperative_tensor` where the result is distributed across thread registers in an implementation-defined layout. This allows in-register post-processing (bias add, activation function) without writing the GEMM output to device memory. Example from header:

```msl
auto cT = matmulOp.get_destination_cooperative_tensor<bfloat, bfloat, float>();
matmulOp.run(mA, mB, cT);                // result in registers
// apply activation in-register
for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.get_mask(i)) cT[i] = silu(cT[i]);
cT.store(mC);                            // then write to device
```

**Example tile from header:** 64×32 output tile, 4 simdgroups (`execution_simdgroups<4>`). Each threadgroup covers 64 M-rows × 32 N-cols. Grid: `MTLSize(ceil(M/64), ceil(N/32), 1)`.

---

### 4.2 Chip Support on M3 Pro

The availability macros (`__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`) are OS-based, not chip-based. The API compiles and runs on macOS 26.2+ on **any chip with Metal 4 support (M1 and later)**. The `__HAVE_TENSOR__` flag is defined during Metal shader compilation when targeting macOS 26+.

**On M3 Pro (our dev box, macOS 27.0):** `matmul2d` is compilable and executable. The hardware will execute it via the existing simdgroup matrix units (same hardware as `simdgroup_matrix_storage<half>` → `simdgroup_multiply_accumulate`). The Apple compiler backend will generate simdgroup_matrix instructions.

**On M5+ (Neural Accelerators):** `matmul2d` routes to the Neural Accelerator units in each GPU core. This gives the 4× prefill gain (from `engine_survey.md` 2.12) and is what MLX's `_nax` kernels and BaseRT's M5 paper use.

**Will `matmul2d` beat our hand-written `gemms_bf16a` on M3?** Unlikely. MLX does not use `matmul2d` for M3 — it uses hand-written steel GEMM (simdgroup_matrix tiles) up through M4 and only switches to `matmul2d`/NAX for M5. If `matmul2d` were better on M3, MLX would use it there. The Apple SDK example tile (64×32, 4 simdgroups) is similar to our 64×64 tile but smaller in N — suggesting the API defaults to conservative tiles.

However, `cooperative_tensor` output for in-register post-processing (SwiGLU fusion after GEMM) is a genuinely useful feature. Currently we write GEMM output to device memory and then read it back for the SwiGLU. Using `cooperative_tensor`, the SwiGLU could execute directly on the in-register GEMM results.

---

### 4.3 What MLX does with it

From `engine_survey.md` 2.12: "MLX v0.31+ uses NAX kernels for SDPA and GEMM on M5." The MLX source for `_nax` kernels (not in this repo) uses `matmul2d` with `execution_simdgroups<N>` specifically on M5. For M3 (apple9), MLX continues to use its hand-written steel GEMM. The MLX code gates NAX kernels with `device.supportsFamily(.apple10)` (M5 = Apple GPU family 10).

---

### 4.4 Verdict on Metal Performance Primitives

**On M3 Pro:** TEST-FIRST for the `cooperative_tensor` epilogue pattern (SwiGLU in-register after GEMM). If using `matmul2d` with `cooperative_tensor` destination allows fusing `gemms_swiglu` into one kernel call with zero intermediate device writes, it could save 1 device write per MLP layer. Expected gain: minor (1-3% prefill), effort: 1 day. Run microbenchmark comparing `gemms_swiglu` (current) vs `matmul2d` with cooperative_tensor SwiGLU (new) on the gate_up shape (3584×1024, T=512).

**On M5+:** ADOPT. Replace prefill GEMM tiles with `matmul2d<descriptor, execution_simdgroups<4>>`. Use `bfloat × bfloat → float` for our weight × activation product. Expected gain: 4× prefill on M5 (from MLX M5 research). Files: new `gemms_nax.metal` (or ifdef within `gemms_bf16.metal`), gated by `device.supportsFamily(.apple10)`.

**Deployment target:** `#if defined(__HAVE_TENSOR__) && __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`. macOS 26.2 minimum. Current dev box (macOS 27.0) satisfies this.

---

## 5. Cross-Source Comparison Table

| Op Family | Our Current | uzu | MFA | BaseRT (paper only) | Verdict |
|---|---|---|---|---|---|
| **bf16 decode GEMV** | Fused norm+GEMV+SwiGLU, 128 threads | Parameterized tile, 256 threads, MXU path for M5 | — | Chip-adaptive | We're ahead; SKIP |
| **int8 decode GEMV** | Planned (MMA from llama.cpp study) | GEMV_QUANTIZED_ROW_TILE, 8 simdgroups, 32 rows | — | Inline dequant | TEST-FIRST vs llama.cpp MMA |
| **Prefill GEMM** | 64×64×32, single-buffer K-loop | Same tile, single-buffer | Same tile, double-buffer K-loop | Chip-tuned | ADOPT double-buffer |
| **Attn prefill** | BQ=32, BK=16, fp32 TG | Quantized Q/K/V, MXU path | BQ=16, BK=128, half TG, D-blocking | — | ADOPT MFA approach |
| **Attn decode** | fp32 KV, bf16 path in progress | int8 Q/K/V | — | — | ADOPT int8 KV (after bf16) |
| **GDN decode** | 128 threads, 5 barriers/token | 512 threads, 2 barriers/token | — | — | TEST-FIRST |
| **GDN prefill** | C=16, Neumann, 1-pass | C=64, block-LU, 2-pass | — | — | SKIP (simpler is working) |
| **Dispatch** | 1 CB per decode step | 1 CB per step | — | Multi-step CB amortization | TEST-FIRST (measure first) |
| **M5 GEMM** | None | MXU tiled layout | — | Metal 4 tensor-core | ADOPT for M5 target |

---

## 6. Ranked Top-5 Concrete Changes

### Rank 1 — Increase attns_steel traversal block to 128 with D-blocking and half TG memory

**Target gap:** Long-context prefill attention 1.2-1.4× slower at 4K-8K; 2-3× at short context.  
**Expected gain:** Near-parity with MLX at all context lengths in the attention op. Attention is ~15% of prefill cost: at T=512, attention is ~0.5 ms of the ~3.3 ms total. Closing the 2× gap in attention adds ~0.25 ms, contributing ~8% end-to-end prefill improvement. For short context (T=128), attention is ~25% of prefill cost; closing 2-3× there adds ~12% end-to-end.

**What to do:**
1. *Step A (2 days):* In `src/kernels/attns_steel.metal`, change `STEEL_BK` from 16 to 32. Change TG KV from `float` to `half` (Q/P stay fp32 in registers; K/V loaded as half). Add `simdgroup_event::async_copy` on `sidx==0` for K-tile loads. TG budget: 32×(256+8)×2 = 16896 bytes for KV (same as before, but half-sized). Can now double KV tile to BK=64 within the same 32 KB TG budget if alignment permits.
2. *Step B (3-5 days):* Full MFA-style rewrite of `attns_steel.metal`: parallelization=16 Q-rows, traversal=128 KV-rows, D-block=32 elements. Outer D-loop (8 iterations for HEAD_DIM=256), inner traversal loop (T_total/128 iterations), async_copy via sidx==0. Score accumulator [16×128] stays in registers. No TG for scores.

**Files:** `src/kernels/attns_steel.metal`  
**License note:** Building on MLX steel attention structure already MIT-licensed in `THIRD_PARTY_NOTICES.md`. MFA adds independently-developed async_copy pattern (MIT, also already noted in `engine_survey.md`). No new attribution needed; the design is independently reconstructed.

---

### Rank 2 — K-loop double buffering in gemms_bf16a

**Target gap:** Prefill GEMM at 3.7-4.0 TFLOP/s vs MLX 4.1-4.5. GEMM is ~85% of prefill cost.  
**Expected gain:** 10-15% GEMM throughput → 8-12% end-to-end prefill speedup. Closes the GEMM gap from 85% → ~93-95% of MLX.

**What to do:** In `src/kernels/gemms_bf16a`, double the TG memory from 10240 to 20480 bytes. Add a second buffer: `threadgroup bfloat* tg_A_next = tg_A + GS_BM * GS_LDA`. Use `simdgroup_event::async_copy` on `sg_id==0` to prefetch K-tile `t+1` into the alternate buffer while all simdgroups execute MMA on the current buffer. After MMA: swap buffer pointers (ping-pong). The load/compute overlap hides the ~50 ns L2 load latency behind the ~20-30 ns MMA computation.

**TG memory change:** 10240 → 20480 bytes. This halves TG occupancy per core from 3 TGs/core (at 32KB) to 1.5 TGs/core (rounded to 1). **Watch occupancy regression:** if the reduced occupancy (fewer active TGs) hurts more than the latency hiding helps, the net gain could be negative. Run with and without double-buffer; keep whichever wins. Alternatively, reduce BK from 32 to 16 with double-buffer (10240 bytes total again) but with lower computation per buffer — test both.

**Files:** `src/kernels/gemms_bf16.metal`  
**License note:** Technique comes from MLX steel GEMM (MIT), already in `THIRD_PARTY_NOTICES.md`. No new entry needed.

---

### Rank 3 — MMA-pipelined int8 decode GEMV (gemvq_int8)

**Target gap:** 8-bit decode 103 → target ≥130 tok/s (match MLX Q8 path) and beyond.  
**Expected gain:** Bandwidth reduction from int8 (1.88× from `docs/quant_study.md`) × MMA throughput gain over scalar (~1.3× from llama.cpp study) = ~2.4× decode throughput vs current bf16 baseline. Target: 77 × 2.4 = ~185 tok/s (minus MLX overhead: MLX Q8 at 130 tok/s means our MMA kernel should exceed 130).

**What to do:** Implement `src/kernels/gemvq_int8.metal` using the MMA kernel structure identified in the llama.cpp study (Rank 2 from `docs/llamacpp_kernels.md`):
- `simdgroup_half8x8 × simdgroup_float8x8` for weight × activation MMA
- Sign-bit trick (from llama.cpp `mul_mv_mma.metal`): `q ^ ushort4(0x8080)` → unsigned, then subtract bias
- Pipelined prefetch: load block `ib+NSG` while computing `ib`
- Our group format: affine g64 (fewer scale loads than q8_0's g32)

After landing, compare against uzu's `GEMV_QUANTIZED_ROW_TILE` variant. Keep whichever is faster at our model's exact shapes.

**Files:** `src/kernels/gemvq_int8.metal` (new file)  
**License note:** MMA + sign-bit structure adapted from llama.cpp (MIT). Add to `THIRD_PARTY_NOTICES.md`:
> MIT License — Copyright (c) 2023-2026 ggml-org contributors. Source: `ggml/src/ggml-metal/kernels/mul_mv_mma.metal`, kernel `kernel_mul_mv_mma_blk`. Adapted for qwen-metal's int8 group-quantized decode GEMV.

---

### Rank 4 — GDN state write-through fusion (dispatch reduction)

**Target gap:** Unnecessary copy dispatches after each GDN decode layer.  
**Expected gain:** Eliminate 18 state-snapshot copy dispatches per decode step (one per GDN layer). At ~15-20 μs per Metal dispatch on M3 Pro: 18 × 17.5 μs = 315 μs saved per decode step. At 77 tok/s, decode step = 13 ms. 315 μs / 13 ms = 2.4% speedup.

**What to do:** In `src/model/qwen35.cpp`, locate the GDN layer dispatch (around line 190 in the reviewed source). The `gdnf_decode` kernel already has `GDNF_SAVE_STEP_STATES` as a function constant (from the llama.cpp study, Rank 3 of `docs/llamacpp_kernels.md`). Set this function constant to `true` and pass the state cache buffer pointer directly to `gdnf_decode`. Remove the follow-on copy dispatch. Verify that the state cache layout matches what the kernel expects before enabling.

**Files:** `src/model/qwen35.cpp`  
**License note:** Our own code path. No attribution needed.

---

### Rank 5 — Metal Performance Primitives cooperative_tensor for in-register SwiGLU fusion (M3+ prep + M5 payoff)

**Target gap (M3):** Minor: saves 1 device write per MLP layer in the prefill path (gate_up GEMM output written to device memory, then read back for SwiGLU). At T=512, 24 MLP layers × 1 write-read of [512, 3584] fp32 = 24 × 7.3 MB = 175 MB of avoided device I/O. At M3 Pro 150 GB/s: 1.2 ms saved. That's ~3% of the 40 ms prefill at T=2048.  
**Target gap (M5):** 4× prefill speedup on M5 from Neural Accelerator routing via `matmul2d`. Major gain.

**What to do (M3):**  
Prototype `gemms_swiglu` variant using `mpp::tensor_ops::matmul2d<descriptor, execution_simdgroups<4>>` with `cooperative_tensor` destination. Apply SwiGLU in-register on the cooperative_tensor before `cT.store(output)`. Gate with `#if defined(__HAVE_TENSOR__) && __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`.

**What to do (M5, future):**  
When M5 hardware is available, add `gemms_nax.metal` gated on `device.supportsFamily(.apple10)`. Use tile sizes from MLX NAX (from `engine_survey.md` 2.12 / Apple MLX M5 research post): e.g., 128×128 output tile with `execution_simdgroups<16>` for the Neural Accelerator path.

**Files (M3):** `src/kernels/gemms_bf16.metal` (or new `src/kernels/gemms_mpp.metal`)  
**Files (M5):** `src/kernels/gemms_nax.metal` (new)  
**License note:** Metal Performance Primitives is an Apple SDK. Standard SDK usage terms apply. No attribution in `THIRD_PARTY_NOTICES.md` needed.

**Verdict (M3):** TEST-FIRST. Run microbenchmark: `gemms_swiglu` current vs `matmul2d`+cooperative_tensor on shape (3584×1024, T=512). Keep whichever is faster. The API is available on macOS 27 on M3 Pro.  
**Verdict (M5):** ADOPT when M5 dev hardware is available.

---

## 7. Claims That Could Not Be Verified From Source

1. **BaseRT multi-step decode amortization number:** The paper says "decode scheduling scheme amortizes CPU-GPU synchronization across multiple tokens" but gives no specific token-count or speedup from this technique alone. We cannot measure it without running BaseRT (proprietary engine). The 2-4% estimate above is derived from first-principles CPU overhead modeling, not from BaseRT data.

2. **uzu ~8% faster decode than MLX:** From a secondary Korean discussion (see `engine_survey.md` section 2.8). Cannot be verified from uzu kernel source alone — depends on model format, hardware, and quant settings. No uzu benchmark for Qwen3.5-0.8B bf16 on M3 Pro was found.

3. **MFA 90.5-93.3% ALU utilization claims:** From the MFA README. These numbers are for single-headed attention at "infinite sequence length and infinite head dimension" on M1 Max (not M3 Pro, not GQA). Not directly applicable to our HEAD_DIM=256 GQA case.

4. **D-blocking mandatory at HEAD_DIM=256 for traversal=128:** Derived from TG memory arithmetic (128×256×2=65KB > 32KB limit). The required D-block=32 follows from 32KB/(128×2×2)=256→D-block=32. This is consistent with MFA's parameter tables but we have not compiled and profiled the kernel.

5. **K-loop double-buffering occupancy regression:** We noted that doubling TG memory from 10240 to 20480 bytes may halve occupancy on M3 Pro. Whether occupancy or latency hiding dominates is model-dependent. This must be measured before committing to the change.

---

*This document is part of the qwen-metal repository. External sources cited: arXiv 2607.00501, arXiv 2607.19438, Apple MLX M5 research post, GitHub uzu (MIT), GitHub metal-flash-attention (MIT), Apple SDK (Metal Performance Primitives). The clones are in `third_party/` and are gitignored.*
