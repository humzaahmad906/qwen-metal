/*
 * gemms_bf16.metal — Steel-style prefill GEMM kernels for Qwen3.5 (MSL 3.1).
 *
 * Tiling strategy derived from MLX steel/gemm (MIT, Copyright © 2024 Apple Inc.):
 * block dimensions, simdgroup layout, padded threadgroup memory (lda = BK + PAD),
 * vectorised BlockLoader, serpentine MMA traversal.  No MLX headers included.
 * See THIRD_PARTY_NOTICES.md for the full license text.
 *
 * ABI (all kernels):
 *   buffer(0): device const bfloat* W  [N, K]  bf16 weights (row-major)
 *   buffer(1): device const float*  X  [M, K]  fp32 activations
 *   buffer(2): device       float*  Y  [M, N]  fp32 output
 *   buffer(3): constant     uint&   M
 *   buffer(4): constant     uint&   N
 *   buffer(5): constant     uint&   K
 *   function_constant(0): bool GS_ACCUMULATE  — Y += X·W^T
 *
 * gemms_bf16a — mode a: X→bfloat in TG; bfloat fragments; fp32 accum.
 *   threadgroup_memory[0]: (BM+BN)*(BK+PAD)*2 = 128*40*2 = 10240 bytes
 *   Dispatch (dispatch_threadgroups=true):
 *     grid = (ceil(N/BN), ceil(M/BM), 1),  threadgroup = (128, 1, 1)
 *
 * gemms_bf16b — mode b: X fp32 in TG; float fragments; fp32 accum.
 *   threadgroup_memory[0]: (BM+BN)*(BK+PAD_B)*4 = 128*20*4 = 10240 bytes
 *   Same grid/threadgroup as gemms_bf16a.
 *
 * gemms_swiglu — fused gate+up → silu(gate)*up epilogue.
 *   buffer(6): device const bfloat* W_up  [N, K]
 *   threadgroup_memory[0]: 2*(BM+2*BN)*(BK+PAD)*2 = 2*192*40*2 = 30720 bytes
 *   Same grid as gemms_bf16a but grid.x over N (not 2*N).
 *
 * gemms_mseg — up to 4 weight segments concatenated in N.
 *   buffer(6-11): W1,N1,W2,N2,W3,N3  (same as gemmf_mseg)
 *   function_constant(3): int GS_NUM_SEGS  (1–4)
 *   threadgroup_memory[0]: 10240 bytes
 *   grid = (ceil(N_total/BN), ceil(M/BM), 1)
 *
 * Restriction: K % 8 == 0.
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ── Tile parameters ──────────────────────────────────────────────────────────
constant constexpr uint GS_BM    = 64u;
constant constexpr uint GS_BN    = 64u;
constant constexpr uint GS_BK    = 32u;   // K-slice depth (mode a)
constant constexpr uint GS_BK_B  = 16u;   // K-slice depth (mode b, float TG)
constant constexpr uint GS_PAD   = 8u;    // TG column padding (bfloat)
constant constexpr uint GS_PAD_B = 4u;    // TG column padding (float)
constant constexpr uint GS_LDA   = GS_BK  + GS_PAD;    // 40 bfloat/row
constant constexpr uint GS_LDA_B = GS_BK_B + GS_PAD_B; // 20 float/row
constant constexpr uint GS_WM    = 2u;
constant constexpr uint GS_WN    = 2u;
constant constexpr uint GS_TG    = GS_WM * GS_WN * 32u; // 128
constant constexpr uint GS_SG_M  = GS_BM / GS_WM;       // 32
constant constexpr uint GS_SG_N  = GS_BN / GS_WN;       // 32
constant constexpr uint GS_MM    = GS_SG_M / 8u;         // 4 MMA blocks in M
constant constexpr uint GS_MN    = GS_SG_N / 8u;         // 4 MMA blocks in N

constant bool GS_ACCUMULATE [[function_constant(0)]];

// ── Lane → (row, col) in an 8×8 simdgroup_matrix fragment ───────────────────
static inline uint2 gs_coord(uint lane) {
    uint qid = lane / 4u;
    return uint2((qid & 4u) + ((lane / 2u) % 4u),
                 (qid & 2u) * 2u + (lane % 2u) * 2u);
}

// ── Writeback: 4×4 fp32 accumulator tiles → device Y ────────────────────────
static inline void gs_writeback(
    device float*               Y,
    simdgroup_float8x8          acc[GS_MM][GS_MN],
    uint sg_tile_m, uint sg_tile_n,
    uint M, uint N, uint N_stride,
    uint lane, bool full_m, bool full_n)
{
    if (full_m && full_n && !GS_ACCUMULATE) {
        for (uint i = 0u; i < GS_MM; i++)
            for (uint j = 0u; j < GS_MN; j++) {
                uint row = sg_tile_m + i * 8u;
                uint col = sg_tile_n + j * 8u;
                simdgroup_store(acc[i][j], Y + row * N_stride + col, N_stride);
            }
    } else {
        uint2 coord = gs_coord(lane);
        for (uint i = 0u; i < GS_MM; i++)
            for (uint j = 0u; j < GS_MN; j++) {
                uint gr  = sg_tile_m + i * 8u + coord.x;
                uint gc0 = sg_tile_n + j * 8u + coord.y;
                float v0 = acc[i][j].thread_elements()[0];
                float v1 = acc[i][j].thread_elements()[1];
                if (gr < M && gc0 < N) {
                    if (GS_ACCUMULATE) Y[gr*N_stride + gc0] += v0;
                    else               Y[gr*N_stride + gc0]  = v0;
                }
                if (gr < M && gc0 + 1u < N) {
                    if (GS_ACCUMULATE) Y[gr*N_stride + gc0+1u] += v1;
                    else               Y[gr*N_stride + gc0+1u]  = v1;
                }
            }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_bf16a — mode a: bfloat TG, BK=32, PAD=8, fp32 accumulate
//
// Key improvement over gemmf variants: lda = BK+PAD = 40 eliminates bank
// conflicts in simdgroup_load; device reads use float4 for X (vectorised).
// TG memory: (BM+BN)*LDA*sizeof(bfloat) = 128*40*2 = 10240 bytes.
// 32768/10240 = 3 TGs/core (12 sg/core on M3 Pro).
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_bf16a(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM;
    uint tile_n = tg_id.x * GS_BN;
    uint sg_m   = sg_id / GS_WN;
    uint sg_n   = sg_id % GS_WN;
    uint tid    = sg_id * 32u + lane;

    // Single-buffer: tg_A[BM][LDA] | tg_B[BN][LDA]  (bfloat, padded)
    threadgroup bfloat* tg_A = tg_mem;
    threadgroup bfloat* tg_B = tg_mem + GS_BM * GS_LDA;

    // fp32 accumulators
    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK - 1u) / GS_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GS_BK;

        // ── Load X tile (fp32 → bfloat) using vectorised float4 reads ────────
        // VEC=4, TCOLS=BK/4=8, TROWS=128/8=16, n_rows=BM/TROWS=4
        {
            uint bi  = tid / 8u;           // row in TROWS=16 group (0..15)
            uint bj  = (tid % 8u) * 4u;   // col start (0,4,...,28)
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GS_LDA + bj    ] = bfloat(xv.x);
                    tg_A[r*GS_LDA + bj + 1] = bfloat(xv.y);
                    tg_A[r*GS_LDA + bj + 2] = bfloat(xv.z);
                    tg_A[r*GS_LDA + bj + 3] = bfloat(xv.w);
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_A[r*GS_LDA + bj + cc] =
                            (gr < M && gcc < K) ? bfloat(X[gr*K + gcc]) : bfloat(0.f);
                    }
                }
            }
        }

        // ── Load W tile (bfloat) via aligned ushort4 reads (8 bytes each) ────
        // VEC=4, TCOLS=BK/4=8, TROWS=128/8=16, n_rows=BN/TROWS=4
        {
            uint bi  = tid / 8u;
            uint bj  = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_n + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < N) {
                    ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                    *reinterpret_cast<threadgroup ushort4*>(&tg_B[r*GS_LDA + bj]) = wv;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_B[r*GS_LDA + bj + cc] =
                            (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── MMA: BK/8 inner steps — native mixed-precision bf16×bf16→f32 ──────
        // simdgroup_multiply_accumulate(float8x8, bfloat8x8, bfloat8x8, float8x8)
        // is supported on Apple8 (A14+) and M-series GPUs and runs at 2× fp32
        // MMA throughput since the hardware does bf16 natively.
        for (uint kk = 0u; kk < GS_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GS_MM], sg_wb[GS_MN];

            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++) {
                uint row = sg_m * GS_SG_M + i * 8u;
                simdgroup_load(sg_xb[i], tg_A + row * GS_LDA + kk, GS_LDA);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GS_MN; j++) {
                uint row = sg_n * GS_SG_N + j * 8u;
                simdgroup_load(sg_wb[j], tg_B + row * GS_LDA + kk, GS_LDA,
                               ulong2(0,0), true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            // Serpentine N traversal; native mixed-precision MMA (no conversion)
            for (uint i = 0u; i < GS_MM; i++) {
                for (uint jj = 0u; jj < GS_MN; jj++) {
                    uint j = (i % 2u) ? (GS_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xb[i], sg_wb[j], acc[i][j]);
                }
            }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GS_SG_M;
    uint sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_bf16b — mode b: float TG, BK=16, PAD=4, fp32 MMA + fp32 accum.
//
// X fp32 loaded directly (no narrowing). W bfloat→float on TG store.
// lda = BK+PAD = 20. TG: (BM+BN)*LDA_B*4 = 128*20*4 = 10240 bytes.
// Same occupancy as mode a.  Accuracy: fp32 precision for X (no rounding).
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_bf16b(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   float*  tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM;
    uint tile_n = tg_id.x * GS_BN;
    uint sg_m   = sg_id / GS_WN;
    uint sg_n   = sg_id % GS_WN;
    uint tid    = sg_id * 32u + lane;

    // Single-buffer: tg_A[BM][LDA_B] | tg_B[BN][LDA_B]  (float, padded)
    threadgroup float* tg_A = tg_mem;
    threadgroup float* tg_B = tg_mem + GS_BM * GS_LDA_B;

    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK_B - 1u) / GS_BK_B;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GS_BK_B;

        // Load X tile: float4 vectorised, VEC=4, TCOLS=BK_B/4=4, TROWS=32, n_rows=2
        {
            uint bi  = tid / 4u;
            uint bj  = (tid % 4u) * 4u;
            for (uint pass = 0u; pass < 2u; pass++) {
                uint r  = bi + pass * 32u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GS_LDA_B + bj    ] = xv.x;
                    tg_A[r*GS_LDA_B + bj + 1] = xv.y;
                    tg_A[r*GS_LDA_B + bj + 2] = xv.z;
                    tg_A[r*GS_LDA_B + bj + 3] = xv.w;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_A[r*GS_LDA_B + bj + cc] =
                            (gr < M && gcc < K) ? X[gr*K + gcc] : 0.0f;
                    }
                }
            }
        }

        // Load W tile: bfloat→float, scalar (conversion required)
        for (uint idx = tid; idx < GS_BN * GS_BK_B; idx += GS_TG) {
            uint r = idx / GS_BK_B, c = idx % GS_BK_B;
            uint gr = tile_n + r, gc = k0 + c;
            tg_B[r * GS_LDA_B + c] =
                (gr < N && gc < K) ? float(W[gr*K + gc]) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < GS_BK_B; kk += 8u) {
            simdgroup_float8x8 sg_x[GS_MM], sg_w[GS_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++) {
                uint row = sg_m * GS_SG_M + i * 8u;
                simdgroup_load(sg_x[i], tg_A + row * GS_LDA_B + kk, GS_LDA_B);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GS_MN; j++) {
                uint row = sg_n * GS_SG_N + j * 8u;
                simdgroup_load(sg_w[j], tg_B + row * GS_LDA_B + kk, GS_LDA_B,
                               ulong2(0,0), true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                for (uint jj = 0u; jj < GS_MN; jj++) {
                    uint j = (i % 2u) ? (GS_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_x[i], sg_w[j], acc[i][j]);
                }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GS_SG_M;
    uint sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_bf16a_n32 — narrow-N variant: BM=64, BN=32, BK=32, WM=4, WN=1.
//
// Use for N ≤ 1024.  TG = (64+32)*40*2 = 7680 bytes → 4 TGs/core (16 sg/core)
// vs 3 TGs/core for gemms_bf16a. The extra occupancy and 2× more output tiles
// in N close the gap on memory-bandwidth-bound narrow-N shapes.
//
// ABI: identical to gemms_bf16a. Dispatch:
//   grid = (ceil(N/32), ceil(M/64), 1),  threadgroup = (128, 1, 1)
// ═══════════════════════════════════════════════════════════════════════════

constant constexpr uint GN_BM   = 64u;
constant constexpr uint GN_BN   = 32u;
constant constexpr uint GN_BK   = 32u;
constant constexpr uint GN_PAD  = 8u;
constant constexpr uint GN_LDA  = GN_BK + GN_PAD;   // 40
constant constexpr uint GN_WM   = 4u;   // 4 simdgroups stacked in M
constant constexpr uint GN_WN   = 1u;   // 1 simdgroup in N
constant constexpr uint GN_SG_M = GN_BM / GN_WM;         // 16
constant constexpr uint GN_SG_N = GN_BN / GN_WN;         // 32
constant constexpr uint GN_MM   = GN_SG_M / 8u;           // 2 MMA tiles in M per sg
constant constexpr uint GN_MN   = GN_SG_N / 8u;           // 4 MMA tiles in N per sg

// gn_writeback: writeback for narrow-N accumulator (GN_MM=2, GN_MN=4)
static inline void gn_writeback(
    device float*               Y,
    simdgroup_float8x8          acc[GN_MM][GN_MN],
    uint sg_tile_m, uint sg_tile_n,
    uint M, uint N, uint N_stride,
    uint lane, bool full_m, bool full_n)
{
    if (full_m && full_n && !GS_ACCUMULATE) {
        for (uint i = 0u; i < GN_MM; i++)
            for (uint j = 0u; j < GN_MN; j++) {
                uint row = sg_tile_m + i * 8u;
                uint col = sg_tile_n + j * 8u;
                simdgroup_store(acc[i][j], Y + row * N_stride + col, N_stride);
            }
    } else {
        uint2 coord = gs_coord(lane);
        for (uint i = 0u; i < GN_MM; i++)
            for (uint j = 0u; j < GN_MN; j++) {
                uint gr  = sg_tile_m + i * 8u + coord.x;
                uint gc0 = sg_tile_n + j * 8u + coord.y;
                float v0 = acc[i][j].thread_elements()[0];
                float v1 = acc[i][j].thread_elements()[1];
                if (gr < M && gc0 < N) {
                    if (GS_ACCUMULATE) Y[gr*N_stride + gc0] += v0;
                    else               Y[gr*N_stride + gc0]  = v0;
                }
                if (gr < M && gc0 + 1u < N) {
                    if (GS_ACCUMULATE) Y[gr*N_stride + gc0+1u] += v1;
                    else               Y[gr*N_stride + gc0+1u]  = v1;
                }
            }
    }
}

kernel void gemms_bf16a_n32(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GN_BM;
    uint tile_n = tg_id.x * GN_BN;
    uint sg_m   = sg_id;          // 0–3, all stacked in M (WN=1)
    uint tid    = sg_id * 32u + lane;

    threadgroup bfloat* tg_A = tg_mem;
    threadgroup bfloat* tg_B = tg_mem + GN_BM * GN_LDA;

    simdgroup_float8x8 accn[GN_MM][GN_MN];
    for (uint i = 0u; i < GN_MM; i++)
        for (uint j = 0u; j < GN_MN; j++)
            accn[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GN_BK - 1u) / GN_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GN_BK;

        // Load X tile [BM=64, BK=32] fp32→bfloat. 4 passes of 16 rows.
        {
            uint bi = tid / 8u;
            uint bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GN_LDA + bj    ] = bfloat(xv.x);
                    tg_A[r*GN_LDA + bj + 1] = bfloat(xv.y);
                    tg_A[r*GN_LDA + bj + 2] = bfloat(xv.z);
                    tg_A[r*GN_LDA + bj + 3] = bfloat(xv.w);
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_A[r*GN_LDA + bj + cc] =
                            (gr < M && gcc < K) ? bfloat(X[gr*K + gcc]) : bfloat(0.f);
                    }
                }
            }
        }

        // Load W tile [BN=32, BK=32] bfloat. 2 passes of 16 rows.
        {
            uint bi = tid / 8u;
            uint bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 2u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_n + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < N) {
                    ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                    *reinterpret_cast<threadgroup ushort4*>(&tg_B[r*GN_LDA + bj]) = wv;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_B[r*GN_LDA + bj + cc] =
                            (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // MMA: 4 steps of 8 K-columns each. Per sg: 2×4 tiles.
        for (uint kk = 0u; kk < GN_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xbn[GN_MM], sg_wbn[GN_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++) {
                uint row = sg_m * GN_SG_M + i * 8u;
                simdgroup_load(sg_xbn[i], tg_A + row * GN_LDA + kk, GN_LDA);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GN_MN; j++) {
                // WN=1: all sg load same tg_B rows
                simdgroup_load(sg_wbn[j], tg_B + j * 8u * GN_LDA + kk, GN_LDA,
                               ulong2(0,0), true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                for (uint jj = 0u; jj < GN_MN; jj++) {
                    uint j = (i % 2u) ? (GN_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(accn[i][j], sg_xbn[i], sg_wbn[j], accn[i][j]);
                }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GN_SG_M;
    uint sg_tile_n = tile_n;  // WN=1: all simdgroups write to the same N range
    gn_writeback(Y, accn, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GN_SG_M <= M, sg_tile_n + GN_BN <= N);
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_bf16x2 — split-bf16 GEMM: X fp32 → (hi, lo) bfloat16, two MMAs.
//
// For each X element:  hi = bfloat(X),  lo = bfloat(X − hi).
// Output ≈ hi·W^T + lo·W^T, both native bf16 MMA into the same fp32 accum.
// Effective X precision: ~15 mantissa bits → relative error ≈ 2e-5.
//
// W is already bf16-exact; no additional W rounding beyond the checkpoint.
//
// TG layout (single-buffer, hi and lo share tg_A):
//   tg_A[BM][LDA] bfloat  — hi pass, then overwritten by lo pass
//   tg_B[BN][LDA] bfloat  — W (loaded once, used by both passes)
//   TG memory: (BM+BN)*LDA*2 = 128*40*2 = 10240 bytes  → 3 TGs/SM.
//
// Speed: ~50% of gemms_bf16a (2× MMA count + 3 barriers/tile vs 1).
// ABI: identical to gemms_bf16a. Dispatch: grid=(ceil(N/64), ceil(M/64), 1).
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_bf16x2(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM;
    uint tile_n = tg_id.x * GS_BN;
    uint sg_m   = sg_id / GS_WN;
    uint sg_n   = sg_id % GS_WN;
    uint tid    = sg_id * 32u + lane;

    threadgroup bfloat* tg_A = tg_mem;
    threadgroup bfloat* tg_B = tg_mem + GS_BM * GS_LDA;

    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK - 1u) / GS_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GS_BK;

        // Load W tile (used by both hi and lo MMA passes)
        {
            uint bi = tid / 8u, bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r = bi + pass * 16u, gr = tile_n + r, gc = k0 + bj;
                if (gc + 3u < K && gr < N) {
                    ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                    *reinterpret_cast<threadgroup ushort4*>(&tg_B[r*GS_LDA + bj]) = wv;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_B[r*GS_LDA + bj + cc] =
                            (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                    }
                }
            }
        }

        // Load X hi = bfloat(X)
        {
            uint bi = tid / 8u, bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r = bi + pass * 16u, gr = tile_m + r, gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GS_LDA + bj    ] = bfloat(xv.x);
                    tg_A[r*GS_LDA + bj + 1] = bfloat(xv.y);
                    tg_A[r*GS_LDA + bj + 2] = bfloat(xv.z);
                    tg_A[r*GS_LDA + bj + 3] = bfloat(xv.w);
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_A[r*GS_LDA + bj + cc] =
                            (gr < M && gcc < K) ? bfloat(X[gr*K + gcc]) : bfloat(0.f);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // MMA hi pass: acc += bfloat(X) · W^T
        for (uint kk = 0u; kk < GS_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GS_MM], sg_wb[GS_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                simdgroup_load(sg_xb[i], tg_A + (sg_m*GS_SG_M + i*8u)*GS_LDA + kk, GS_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GS_MN; j++)
                simdgroup_load(sg_wb[j], tg_B + (sg_n*GS_SG_N + j*8u)*GS_LDA + kk, GS_LDA,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                for (uint jj = 0u; jj < GS_MN; jj++) {
                    uint j = (i % 2u) ? (GS_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xb[i], sg_wb[j], acc[i][j]);
                }
        }

        // Barrier: tg_A hi reads done; now overwrite with lo
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load X lo = bfloat(X − bfloat(X))
        {
            uint bi = tid / 8u, bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r = bi + pass * 16u, gr = tile_m + r, gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GS_LDA + bj    ] = bfloat(xv.x - float(bfloat(xv.x)));
                    tg_A[r*GS_LDA + bj + 1] = bfloat(xv.y - float(bfloat(xv.y)));
                    tg_A[r*GS_LDA + bj + 2] = bfloat(xv.z - float(bfloat(xv.z)));
                    tg_A[r*GS_LDA + bj + 3] = bfloat(xv.w - float(bfloat(xv.w)));
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        float xval = (gr < M && gcc < K) ? X[gr*K + gcc] : 0.f;
                        tg_A[r*GS_LDA + bj + cc] = bfloat(xval - float(bfloat(xval)));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // MMA lo pass: accum += bfloat(X - bfloat(X)) · W^T
        for (uint kk = 0u; kk < GS_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GS_MM], sg_wb[GS_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                simdgroup_load(sg_xb[i], tg_A + (sg_m*GS_SG_M + i*8u)*GS_LDA + kk, GS_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GS_MN; j++)
                simdgroup_load(sg_wb[j], tg_B + (sg_n*GS_SG_N + j*8u)*GS_LDA + kk, GS_LDA,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                for (uint jj = 0u; jj < GS_MN; jj++) {
                    uint j = (i % 2u) ? (GS_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xb[i], sg_wb[j], acc[i][j]);
                }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GS_SG_M;
    uint sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_bf16x2_n32 — split-bf16, narrow-N (BM=64, BN=32, WM=4, WN=1).
//
// Same algorithm as gemms_bf16x2 but 32-wide N tile for N <= 1024.
// TG: (64+32)*40*2 = 7680 bytes → 4 TGs/SM. Reuses gn_writeback.
// ABI: identical to gemms_bf16a. Dispatch: grid=(ceil(N/32), ceil(M/64), 1).
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_bf16x2_n32(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GN_BM;
    uint tile_n = tg_id.x * GN_BN;
    uint sg_m   = sg_id;
    uint tid    = sg_id * 32u + lane;

    threadgroup bfloat* tg_A = tg_mem;
    threadgroup bfloat* tg_B = tg_mem + GN_BM * GN_LDA;

    simdgroup_float8x8 accx2n[GN_MM][GN_MN];
    for (uint i = 0u; i < GN_MM; i++)
        for (uint j = 0u; j < GN_MN; j++)
            accx2n[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GN_BK - 1u) / GN_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GN_BK;

        // Load W tile [BN=32, BK=32], 2 passes
        {
            uint bi = tid / 8u, bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 2u; pass++) {
                uint r = bi + pass * 16u, gr = tile_n + r, gc = k0 + bj;
                if (gc + 3u < K && gr < N) {
                    ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                    *reinterpret_cast<threadgroup ushort4*>(&tg_B[r*GN_LDA + bj]) = wv;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_B[r*GN_LDA + bj + cc] =
                            (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                    }
                }
            }
        }

        // Load X hi = bfloat(X), 4 passes
        {
            uint bi = tid / 8u, bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r = bi + pass * 16u, gr = tile_m + r, gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GN_LDA + bj    ] = bfloat(xv.x);
                    tg_A[r*GN_LDA + bj + 1] = bfloat(xv.y);
                    tg_A[r*GN_LDA + bj + 2] = bfloat(xv.z);
                    tg_A[r*GN_LDA + bj + 3] = bfloat(xv.w);
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_A[r*GN_LDA + bj + cc] =
                            (gr < M && gcc < K) ? bfloat(X[gr*K + gcc]) : bfloat(0.f);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // MMA hi pass
        for (uint kk = 0u; kk < GN_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GN_MM], sg_wb[GN_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                simdgroup_load(sg_xb[i], tg_A + (sg_m*GN_SG_M + i*8u)*GN_LDA + kk, GN_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GN_MN; j++)
                simdgroup_load(sg_wb[j], tg_B + j*8u*GN_LDA + kk, GN_LDA,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                for (uint jj = 0u; jj < GN_MN; jj++) {
                    uint j = (i % 2u) ? (GN_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(accx2n[i][j], sg_xb[i], sg_wb[j], accx2n[i][j]);
                }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load X lo = bfloat(X - bfloat(X)), 4 passes
        {
            uint bi = tid / 8u, bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r = bi + pass * 16u, gr = tile_m + r, gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GN_LDA + bj    ] = bfloat(xv.x - float(bfloat(xv.x)));
                    tg_A[r*GN_LDA + bj + 1] = bfloat(xv.y - float(bfloat(xv.y)));
                    tg_A[r*GN_LDA + bj + 2] = bfloat(xv.z - float(bfloat(xv.z)));
                    tg_A[r*GN_LDA + bj + 3] = bfloat(xv.w - float(bfloat(xv.w)));
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        float xval = (gr < M && gcc < K) ? X[gr*K + gcc] : 0.f;
                        tg_A[r*GN_LDA + bj + cc] = bfloat(xval - float(bfloat(xval)));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // MMA lo pass
        for (uint kk = 0u; kk < GN_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GN_MM], sg_wb[GN_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                simdgroup_load(sg_xb[i], tg_A + (sg_m*GN_SG_M + i*8u)*GN_LDA + kk, GN_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GN_MN; j++)
                simdgroup_load(sg_wb[j], tg_B + j*8u*GN_LDA + kk, GN_LDA,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                for (uint jj = 0u; jj < GN_MN; jj++) {
                    uint j = (i % 2u) ? (GN_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(accx2n[i][j], sg_xb[i], sg_wb[j], accx2n[i][j]);
                }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GN_SG_M;
    uint sg_tile_n = tile_n;
    gn_writeback(Y, accx2n, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GN_SG_M <= M, sg_tile_n + GN_BN <= N);
}

// ══════════════════════════════════════════════════════════════════════════════
// Double-buffered K-loop variants
//
// Strategy: before computing MMA on tile t, issue the cooperative load of tile
// t+1 into the alternate (nxt) buffer.  The GPU OOO scheduler pipelines the
// pending device→L2→TG writes alongside the simdgroup MMA unit, hiding the
// ~27-54 ns load latency behind the ~128 ns MMA window.  One threadgroup_barrier
// per K-tile (same count as the single-buffer kernels).
//
// Two BK options per shape:
//   BK=32 (20480 B, 1 TG/core on M3 Pro) — more MMA per tile, lower overhead
//   BK=16 (10240 B, 3 TGs/core)          — same occupancy as single-buffer BK=32
//
// New kernel ABIs (drop-in replacements for dispatch; identical buffer layout):
//   gemms_bf16a_db      BK=32 TG=20480  grid=(ceil(N/64), ceil(M/64), 1)
//   gemms_bf16a_db16    BK=16 TG=10240  grid=(ceil(N/64), ceil(M/64), 1)
//   gemms_bf16a_n32_db  BK=32 TG=15360  grid=(ceil(N/32), ceil(M/64), 1)
//   gemms_bf16x2_db     BK=32 TG=20480  grid=(ceil(N/64), ceil(M/64), 1)
//   gemms_bf16x2_db16   BK=16 TG=10240  grid=(ceil(N/64), ceil(M/64), 1)
//   gemms_bf16x2_n32_db BK=32 TG=15360  grid=(ceil(N/32), ceil(M/64), 1)
// ══════════════════════════════════════════════════════════════════════════════

// BK=16 constants (double-buffer, same 10240 B as BK=32 single-buffer)
constant constexpr uint GS_BK16     = 16u;
constant constexpr uint GS_PAD16    = 4u;
constant constexpr uint GS_LDA16    = GS_BK16 + GS_PAD16;         // 20
constant constexpr uint GS_DB16_OFF = (GS_BM + GS_BN) * GS_LDA16; // 2560 bfloat

// BK=32 double-buffer offset (bfloat elements per buffer slot)
constant constexpr uint GS_DB32_OFF = (GS_BM + GS_BN) * GS_LDA;   // 5120 bfloat

// BN=32 double-buffer offset
constant constexpr uint GN_DB32_OFF = (GN_BM + GN_BN) * GN_LDA;   // 3840 bfloat

// ─────────────────────────────────────────────────────────────────────────────
// gemms_bf16a_db — mode a double-buffer, BK=32, TG=20480 B, BM=BN=64
// ─────────────────────────────────────────────────────────────────────────────
kernel void gemms_bf16a_db(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM, tile_n = tg_id.x * GS_BN;
    uint sg_m = sg_id / GS_WN, sg_n = sg_id % GS_WN;
    uint tid  = sg_id * 32u + lane;

    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK - 1u) / GS_BK;

    // Helper lambda-like macro: load one A+B tile into buffer slot b at k-offset k0.
    // Written as inline blocks inside each site (Metal has no lambdas).
#define DB_LOAD_AB32(tg_A_ptr, tg_B_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 8u, _bj = (tid % 8u) * 4u; \
        for (uint _pass = 0u; _pass < 4u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GS_LDA+_bj  ] = bfloat(_xv.x); \
                (tg_A_ptr)[_r*GS_LDA+_bj+1] = bfloat(_xv.y); \
                (tg_A_ptr)[_r*GS_LDA+_bj+2] = bfloat(_xv.z); \
                (tg_A_ptr)[_r*GS_LDA+_bj+3] = bfloat(_xv.w); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_A_ptr)[_r*GS_LDA+_bj+_cc] = (_gra<M && _gca+_cc<K) ? bfloat(X[_gra*K+_gca+_cc]) : bfloat(0.f); \
            } \
            uint _grb = tile_n + _r, _gcb = _k0 + _bj; \
            if (_gcb + 3u < K && _grb < N) { \
                ushort4 _wv = *reinterpret_cast<device const ushort4*>(&W[_grb*K + _gcb]); \
                *reinterpret_cast<threadgroup ushort4*>(&(tg_B_ptr)[_r*GS_LDA+_bj]) = _wv; \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_B_ptr)[_r*GS_LDA+_bj+_cc] = (_grb<N && _gcb+_cc<K) ? W[_grb*K+_gcb+_cc] : bfloat(0.f); \
            } \
        } \
    }

    // Pre-load tile 0 into buf[0]
    DB_LOAD_AB32(tg_mem, tg_mem + GS_BM * GS_LDA, 0u)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t & 1u, nxt = 1u - cur;
        threadgroup bfloat* tg_A_c = tg_mem + cur * GS_DB32_OFF;
        threadgroup bfloat* tg_B_c = tg_A_c + GS_BM * GS_LDA;
        threadgroup bfloat* tg_A_n = tg_mem + nxt * GS_DB32_OFF;
        threadgroup bfloat* tg_B_n = tg_A_n + GS_BM * GS_LDA;

        // Issue load of tile t+1 (overlaps MMA below via GPU OOO)
        if (t + 1u < K_tiles) { DB_LOAD_AB32(tg_A_n, tg_B_n, (t+1u)*GS_BK) }

        // MMA on tile t
        for (uint kk = 0u; kk < GS_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GS_MM], sg_wb[GS_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                simdgroup_load(sg_xb[i], tg_A_c + (sg_m*GS_SG_M+i*8u)*GS_LDA + kk, GS_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GS_MN; j++)
                simdgroup_load(sg_wb[j], tg_B_c + (sg_n*GS_SG_N+j*8u)*GS_LDA + kk, GS_LDA,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                for (uint jj = 0u; jj < GS_MN; jj++) {
                    uint j = (i%2u) ? (GS_MN-1u-jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xb[i], sg_wb[j], acc[i][j]);
                }
        }
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef DB_LOAD_AB32

    uint sg_tile_m = tile_m + sg_m * GS_SG_M, sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemms_bf16a_db16 — mode a double-buffer, BK=16, TG=10240 B, BM=BN=64
// Same occupancy as single-buffer BK=32 (3 TGs/core on M3 Pro).
// ─────────────────────────────────────────────────────────────────────────────
kernel void gemms_bf16a_db16(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM, tile_n = tg_id.x * GS_BN;
    uint sg_m = sg_id / GS_WN, sg_n = sg_id % GS_WN;
    uint tid  = sg_id * 32u + lane;

    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK16 - 1u) / GS_BK16;

    // BK=16: VEC=4, TCOLS=4, TROWS=32, 2 passes for 64 rows
#define DB16_LOAD_AB(tg_A_ptr, tg_B_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 4u, _bj = (tid % 4u) * 4u; \
        for (uint _pass = 0u; _pass < 2u; _pass++) { \
            uint _r = _bi + _pass * 32u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GS_LDA16+_bj  ] = bfloat(_xv.x); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+1] = bfloat(_xv.y); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+2] = bfloat(_xv.z); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+3] = bfloat(_xv.w); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_A_ptr)[_r*GS_LDA16+_bj+_cc] = (_gra<M && _gca+_cc<K) ? bfloat(X[_gra*K+_gca+_cc]) : bfloat(0.f); \
            } \
            uint _grb = tile_n + _r, _gcb = _k0 + _bj; \
            if (_gcb + 3u < K && _grb < N) { \
                ushort4 _wv = *reinterpret_cast<device const ushort4*>(&W[_grb*K + _gcb]); \
                *reinterpret_cast<threadgroup ushort4*>(&(tg_B_ptr)[_r*GS_LDA16+_bj]) = _wv; \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_B_ptr)[_r*GS_LDA16+_bj+_cc] = (_grb<N && _gcb+_cc<K) ? W[_grb*K+_gcb+_cc] : bfloat(0.f); \
            } \
        } \
    }

    DB16_LOAD_AB(tg_mem, tg_mem + GS_BM * GS_LDA16, 0u)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t & 1u, nxt = 1u - cur;
        threadgroup bfloat* tg_A_c = tg_mem + cur * GS_DB16_OFF;
        threadgroup bfloat* tg_B_c = tg_A_c + GS_BM * GS_LDA16;
        threadgroup bfloat* tg_A_n = tg_mem + nxt * GS_DB16_OFF;
        threadgroup bfloat* tg_B_n = tg_A_n + GS_BM * GS_LDA16;

        if (t + 1u < K_tiles) { DB16_LOAD_AB(tg_A_n, tg_B_n, (t+1u)*GS_BK16) }

        // MMA: BK16/8 = 2 steps
        for (uint kk = 0u; kk < GS_BK16; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GS_MM], sg_wb[GS_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                simdgroup_load(sg_xb[i], tg_A_c + (sg_m*GS_SG_M+i*8u)*GS_LDA16 + kk, GS_LDA16);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GS_MN; j++)
                simdgroup_load(sg_wb[j], tg_B_c + (sg_n*GS_SG_N+j*8u)*GS_LDA16 + kk, GS_LDA16,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GS_MM; i++)
                for (uint jj = 0u; jj < GS_MN; jj++) {
                    uint j = (i%2u) ? (GS_MN-1u-jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xb[i], sg_wb[j], acc[i][j]);
                }
        }
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef DB16_LOAD_AB

    uint sg_tile_m = tile_m + sg_m * GS_SG_M, sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemms_bf16a_n32_db — mode a double-buffer, BK=32, BN=32, TG=15360 B
// ─────────────────────────────────────────────────────────────────────────────
kernel void gemms_bf16a_n32_db(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GN_BM, tile_n = tg_id.x * GN_BN;
    uint sg_m = sg_id;   // WN=1, all stacked in M
    uint tid  = sg_id * 32u + lane;

    simdgroup_float8x8 accn[GN_MM][GN_MN];
    for (uint i = 0u; i < GN_MM; i++)
        for (uint j = 0u; j < GN_MN; j++)
            accn[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GN_BK - 1u) / GN_BK;

    // A: 4 passes (BM=64), B: 2 passes (BN=32)
#define DBN32_LOAD_AB(tg_A_ptr, tg_B_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 8u, _bj = (tid % 8u) * 4u; \
        for (uint _pass = 0u; _pass < 4u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GN_LDA+_bj  ] = bfloat(_xv.x); \
                (tg_A_ptr)[_r*GN_LDA+_bj+1] = bfloat(_xv.y); \
                (tg_A_ptr)[_r*GN_LDA+_bj+2] = bfloat(_xv.z); \
                (tg_A_ptr)[_r*GN_LDA+_bj+3] = bfloat(_xv.w); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_A_ptr)[_r*GN_LDA+_bj+_cc] = (_gra<M && _gca+_cc<K) ? bfloat(X[_gra*K+_gca+_cc]) : bfloat(0.f); \
            } \
        } \
        for (uint _pass = 0u; _pass < 2u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _grb = tile_n + _r, _gcb = _k0 + _bj; \
            if (_gcb + 3u < K && _grb < N) { \
                ushort4 _wv = *reinterpret_cast<device const ushort4*>(&W[_grb*K + _gcb]); \
                *reinterpret_cast<threadgroup ushort4*>(&(tg_B_ptr)[_r*GN_LDA+_bj]) = _wv; \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_B_ptr)[_r*GN_LDA+_bj+_cc] = (_grb<N && _gcb+_cc<K) ? W[_grb*K+_gcb+_cc] : bfloat(0.f); \
            } \
        } \
    }

    DBN32_LOAD_AB(tg_mem, tg_mem + GN_BM * GN_LDA, 0u)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t & 1u, nxt = 1u - cur;
        threadgroup bfloat* tg_A_c = tg_mem + cur * GN_DB32_OFF;
        threadgroup bfloat* tg_B_c = tg_A_c + GN_BM * GN_LDA;
        threadgroup bfloat* tg_A_n = tg_mem + nxt * GN_DB32_OFF;
        threadgroup bfloat* tg_B_n = tg_A_n + GN_BM * GN_LDA;

        if (t + 1u < K_tiles) { DBN32_LOAD_AB(tg_A_n, tg_B_n, (t+1u)*GN_BK) }

        for (uint kk = 0u; kk < GN_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xbn[GN_MM], sg_wbn[GN_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                simdgroup_load(sg_xbn[i], tg_A_c + (sg_m*GN_SG_M+i*8u)*GN_LDA + kk, GN_LDA);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GN_MN; j++)
                simdgroup_load(sg_wbn[j], tg_B_c + j*8u*GN_LDA + kk, GN_LDA,
                               ulong2(0,0), true);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GN_MM; i++)
                for (uint jj = 0u; jj < GN_MN; jj++) {
                    uint j = (i%2u) ? (GN_MN-1u-jj) : jj;
                    simdgroup_multiply_accumulate(accn[i][j], sg_xbn[i], sg_wbn[j], accn[i][j]);
                }
        }
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef DBN32_LOAD_AB

    uint sg_tile_m = tile_m + sg_m * GN_SG_M, sg_tile_n = tile_n;
    gn_writeback(Y, accn, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GN_SG_M <= M, sg_tile_n + GN_BN <= N);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemms_bf16x2_db — split-bf16 double-buffer, BK=32, TG=20480 B, BM=BN=64
//
// Pre-fetches W[t+1] + X_hi[t+1] into the alternate buffer while computing
// hi MMA on tile t.  X_lo[t] load (into cur buffer) is sequential since it
// depends on the same fp32 X tile but cannot be hidden without a third buffer.
// ─────────────────────────────────────────────────────────────────────────────
kernel void gemms_bf16x2_db(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM, tile_n = tg_id.x * GS_BN;
    uint sg_m = sg_id / GS_WN, sg_n = sg_id % GS_WN;
    uint tid  = sg_id * 32u + lane;

    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK - 1u) / GS_BK;

    // Helper: load W into tg_B, X_hi into tg_A
#define X2DB_LOAD_W_HI(tg_A_ptr, tg_B_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 8u, _bj = (tid % 8u) * 4u; \
        for (uint _pass = 0u; _pass < 4u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _grb = tile_n + _r, _gcb = _k0 + _bj; \
            if (_gcb + 3u < K && _grb < N) { \
                ushort4 _wv = *reinterpret_cast<device const ushort4*>(&W[_grb*K + _gcb]); \
                *reinterpret_cast<threadgroup ushort4*>(&(tg_B_ptr)[_r*GS_LDA+_bj]) = _wv; \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_B_ptr)[_r*GS_LDA+_bj+_cc] = (_grb<N && _gcb+_cc<K) ? W[_grb*K+_gcb+_cc] : bfloat(0.f); \
            } \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GS_LDA+_bj  ] = bfloat(_xv.x); \
                (tg_A_ptr)[_r*GS_LDA+_bj+1] = bfloat(_xv.y); \
                (tg_A_ptr)[_r*GS_LDA+_bj+2] = bfloat(_xv.z); \
                (tg_A_ptr)[_r*GS_LDA+_bj+3] = bfloat(_xv.w); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_A_ptr)[_r*GS_LDA+_bj+_cc] = (_gra<M && _gca+_cc<K) ? bfloat(X[_gra*K+_gca+_cc]) : bfloat(0.f); \
            } \
        } \
    }

    // Helper: load X_lo into tg_A (overwrite hi — cur buffer)
#define X2DB_LOAD_LO(tg_A_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 8u, _bj = (tid % 8u) * 4u; \
        for (uint _pass = 0u; _pass < 4u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GS_LDA+_bj  ] = bfloat(_xv.x - float(bfloat(_xv.x))); \
                (tg_A_ptr)[_r*GS_LDA+_bj+1] = bfloat(_xv.y - float(bfloat(_xv.y))); \
                (tg_A_ptr)[_r*GS_LDA+_bj+2] = bfloat(_xv.z - float(bfloat(_xv.z))); \
                (tg_A_ptr)[_r*GS_LDA+_bj+3] = bfloat(_xv.w - float(bfloat(_xv.w))); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) { \
                    float _xval = (_gra<M && _gca+_cc<K) ? X[_gra*K+_gca+_cc] : 0.f; \
                    (tg_A_ptr)[_r*GS_LDA+_bj+_cc] = bfloat(_xval - float(bfloat(_xval))); \
                } \
            } \
        } \
    }

#define X2DB_MMA(tg_A_ptr, tg_B_ptr) \
    for (uint kk = 0u; kk < GS_BK; kk += 8u) { \
        simdgroup_bfloat8x8 _xb[GS_MM], _wb[GS_MN]; \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint i = 0u; i < GS_MM; i++) \
            simdgroup_load(_xb[i], (tg_A_ptr)+(sg_m*GS_SG_M+i*8u)*GS_LDA+kk, GS_LDA); \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint j = 0u; j < GS_MN; j++) \
            simdgroup_load(_wb[j], (tg_B_ptr)+(sg_n*GS_SG_N+j*8u)*GS_LDA+kk, GS_LDA, \
                           ulong2(0,0), true); \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint i = 0u; i < GS_MM; i++) \
            for (uint jj = 0u; jj < GS_MN; jj++) { \
                uint j = (i%2u) ? (GS_MN-1u-jj) : jj; \
                simdgroup_multiply_accumulate(acc[i][j], _xb[i], _wb[j], acc[i][j]); \
            } \
    }

    // Pre-load tile 0 (W + X_hi) into buf[0]
    X2DB_LOAD_W_HI(tg_mem, tg_mem + GS_BM * GS_LDA, 0u)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t & 1u, nxt = 1u - cur;
        threadgroup bfloat* tg_A_c = tg_mem + cur * GS_DB32_OFF;
        threadgroup bfloat* tg_B_c = tg_A_c + GS_BM * GS_LDA;
        threadgroup bfloat* tg_A_n = tg_mem + nxt * GS_DB32_OFF;
        threadgroup bfloat* tg_B_n = tg_A_n + GS_BM * GS_LDA;

        // Prefetch W[t+1] + X_hi[t+1] into nxt (concurrent with hi MMA)
        if (t + 1u < K_tiles) { X2DB_LOAD_W_HI(tg_A_n, tg_B_n, (t+1u)*GS_BK) }

        // hi MMA on cur tile
        X2DB_MMA(tg_A_c, tg_B_c)

        // Barrier: nxt loads done, hi MMA done — safe to overwrite tg_A_c with lo
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load X_lo into cur A (B still holds W for cur tile)
        X2DB_LOAD_LO(tg_A_c, t * GS_BK)
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // lo MMA
        X2DB_MMA(tg_A_c, tg_B_c)

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef X2DB_LOAD_W_HI
#undef X2DB_LOAD_LO
#undef X2DB_MMA

    uint sg_tile_m = tile_m + sg_m * GS_SG_M, sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemms_bf16x2_db16 — split-bf16 double-buffer, BK=16, TG=10240 B, BM=BN=64
// ─────────────────────────────────────────────────────────────────────────────
kernel void gemms_bf16x2_db16(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GS_BM, tile_n = tg_id.x * GS_BN;
    uint sg_m = sg_id / GS_WN, sg_n = sg_id % GS_WN;
    uint tid  = sg_id * 32u + lane;

    simdgroup_float8x8 acc[GS_MM][GS_MN];
    for (uint i = 0u; i < GS_MM; i++)
        for (uint j = 0u; j < GS_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GS_BK16 - 1u) / GS_BK16;

    // BK=16: 2 passes
#define X2DB16_LOAD_W_HI(tg_A_ptr, tg_B_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 4u, _bj = (tid % 4u) * 4u; \
        for (uint _pass = 0u; _pass < 2u; _pass++) { \
            uint _r = _bi + _pass * 32u; \
            uint _grb = tile_n + _r, _gcb = _k0 + _bj; \
            if (_gcb + 3u < K && _grb < N) { \
                ushort4 _wv = *reinterpret_cast<device const ushort4*>(&W[_grb*K + _gcb]); \
                *reinterpret_cast<threadgroup ushort4*>(&(tg_B_ptr)[_r*GS_LDA16+_bj]) = _wv; \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_B_ptr)[_r*GS_LDA16+_bj+_cc] = (_grb<N && _gcb+_cc<K) ? W[_grb*K+_gcb+_cc] : bfloat(0.f); \
            } \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GS_LDA16+_bj  ] = bfloat(_xv.x); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+1] = bfloat(_xv.y); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+2] = bfloat(_xv.z); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+3] = bfloat(_xv.w); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_A_ptr)[_r*GS_LDA16+_bj+_cc] = (_gra<M && _gca+_cc<K) ? bfloat(X[_gra*K+_gca+_cc]) : bfloat(0.f); \
            } \
        } \
    }

#define X2DB16_LOAD_LO(tg_A_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 4u, _bj = (tid % 4u) * 4u; \
        for (uint _pass = 0u; _pass < 2u; _pass++) { \
            uint _r = _bi + _pass * 32u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GS_LDA16+_bj  ] = bfloat(_xv.x - float(bfloat(_xv.x))); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+1] = bfloat(_xv.y - float(bfloat(_xv.y))); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+2] = bfloat(_xv.z - float(bfloat(_xv.z))); \
                (tg_A_ptr)[_r*GS_LDA16+_bj+3] = bfloat(_xv.w - float(bfloat(_xv.w))); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) { \
                    float _xval = (_gra<M && _gca+_cc<K) ? X[_gra*K+_gca+_cc] : 0.f; \
                    (tg_A_ptr)[_r*GS_LDA16+_bj+_cc] = bfloat(_xval - float(bfloat(_xval))); \
                } \
            } \
        } \
    }

#define X2DB16_MMA(tg_A_ptr, tg_B_ptr) \
    for (uint kk = 0u; kk < GS_BK16; kk += 8u) { \
        simdgroup_bfloat8x8 _xb[GS_MM], _wb[GS_MN]; \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint i = 0u; i < GS_MM; i++) \
            simdgroup_load(_xb[i], (tg_A_ptr)+(sg_m*GS_SG_M+i*8u)*GS_LDA16+kk, GS_LDA16); \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint j = 0u; j < GS_MN; j++) \
            simdgroup_load(_wb[j], (tg_B_ptr)+(sg_n*GS_SG_N+j*8u)*GS_LDA16+kk, GS_LDA16, \
                           ulong2(0,0), true); \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint i = 0u; i < GS_MM; i++) \
            for (uint jj = 0u; jj < GS_MN; jj++) { \
                uint j = (i%2u) ? (GS_MN-1u-jj) : jj; \
                simdgroup_multiply_accumulate(acc[i][j], _xb[i], _wb[j], acc[i][j]); \
            } \
    }

    X2DB16_LOAD_W_HI(tg_mem, tg_mem + GS_BM * GS_LDA16, 0u)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t & 1u, nxt = 1u - cur;
        threadgroup bfloat* tg_A_c = tg_mem + cur * GS_DB16_OFF;
        threadgroup bfloat* tg_B_c = tg_A_c + GS_BM * GS_LDA16;
        threadgroup bfloat* tg_A_n = tg_mem + nxt * GS_DB16_OFF;
        threadgroup bfloat* tg_B_n = tg_A_n + GS_BM * GS_LDA16;

        if (t + 1u < K_tiles) { X2DB16_LOAD_W_HI(tg_A_n, tg_B_n, (t+1u)*GS_BK16) }
        X2DB16_MMA(tg_A_c, tg_B_c)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        X2DB16_LOAD_LO(tg_A_c, t * GS_BK16)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        X2DB16_MMA(tg_A_c, tg_B_c)
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef X2DB16_LOAD_W_HI
#undef X2DB16_LOAD_LO
#undef X2DB16_MMA

    uint sg_tile_m = tile_m + sg_m * GS_SG_M, sg_tile_n = tile_n + sg_n * GS_SG_N;
    gs_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GS_SG_M <= M, sg_tile_n + GS_SG_N <= N);
}

// ─────────────────────────────────────────────────────────────────────────────
// gemms_bf16x2_n32_db — split-bf16 double-buffer, BK=32, BN=32, TG=15360 B
// ─────────────────────────────────────────────────────────────────────────────
kernel void gemms_bf16x2_n32_db(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GN_BM, tile_n = tg_id.x * GN_BN;
    uint sg_m = sg_id;
    uint tid  = sg_id * 32u + lane;

    simdgroup_float8x8 accx2n[GN_MM][GN_MN];
    for (uint i = 0u; i < GN_MM; i++)
        for (uint j = 0u; j < GN_MN; j++)
            accx2n[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GN_BK - 1u) / GN_BK;

    // A: 4 passes (BM=64), B: 2 passes (BN=32)
#define X2N32_LOAD_W_HI(tg_A_ptr, tg_B_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 8u, _bj = (tid % 8u) * 4u; \
        for (uint _pass = 0u; _pass < 2u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _grb = tile_n + _r, _gcb = _k0 + _bj; \
            if (_gcb + 3u < K && _grb < N) { \
                ushort4 _wv = *reinterpret_cast<device const ushort4*>(&W[_grb*K + _gcb]); \
                *reinterpret_cast<threadgroup ushort4*>(&(tg_B_ptr)[_r*GN_LDA+_bj]) = _wv; \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_B_ptr)[_r*GN_LDA+_bj+_cc] = (_grb<N && _gcb+_cc<K) ? W[_grb*K+_gcb+_cc] : bfloat(0.f); \
            } \
        } \
        for (uint _pass = 0u; _pass < 4u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GN_LDA+_bj  ] = bfloat(_xv.x); \
                (tg_A_ptr)[_r*GN_LDA+_bj+1] = bfloat(_xv.y); \
                (tg_A_ptr)[_r*GN_LDA+_bj+2] = bfloat(_xv.z); \
                (tg_A_ptr)[_r*GN_LDA+_bj+3] = bfloat(_xv.w); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) \
                    (tg_A_ptr)[_r*GN_LDA+_bj+_cc] = (_gra<M && _gca+_cc<K) ? bfloat(X[_gra*K+_gca+_cc]) : bfloat(0.f); \
            } \
        } \
    }

#define X2N32_LOAD_LO(tg_A_ptr, k0_val) \
    { \
        uint _k0 = (k0_val); \
        uint _bi = tid / 8u, _bj = (tid % 8u) * 4u; \
        for (uint _pass = 0u; _pass < 4u; _pass++) { \
            uint _r = _bi + _pass * 16u; \
            uint _gra = tile_m + _r, _gca = _k0 + _bj; \
            if (_gca + 3u < K && _gra < M) { \
                float4 _xv = *reinterpret_cast<device const float4*>(&X[_gra*K + _gca]); \
                (tg_A_ptr)[_r*GN_LDA+_bj  ] = bfloat(_xv.x - float(bfloat(_xv.x))); \
                (tg_A_ptr)[_r*GN_LDA+_bj+1] = bfloat(_xv.y - float(bfloat(_xv.y))); \
                (tg_A_ptr)[_r*GN_LDA+_bj+2] = bfloat(_xv.z - float(bfloat(_xv.z))); \
                (tg_A_ptr)[_r*GN_LDA+_bj+3] = bfloat(_xv.w - float(bfloat(_xv.w))); \
            } else { \
                for (uint _cc = 0u; _cc < 4u; _cc++) { \
                    float _xval = (_gra<M && _gca+_cc<K) ? X[_gra*K+_gca+_cc] : 0.f; \
                    (tg_A_ptr)[_r*GN_LDA+_bj+_cc] = bfloat(_xval - float(bfloat(_xval))); \
                } \
            } \
        } \
    }

#define X2N32_MMA(tg_A_ptr, tg_B_ptr) \
    for (uint kk = 0u; kk < GN_BK; kk += 8u) { \
        simdgroup_bfloat8x8 _xb[GN_MM], _wb[GN_MN]; \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint i = 0u; i < GN_MM; i++) \
            simdgroup_load(_xb[i], (tg_A_ptr)+(sg_m*GN_SG_M+i*8u)*GN_LDA+kk, GN_LDA); \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint j = 0u; j < GN_MN; j++) \
            simdgroup_load(_wb[j], (tg_B_ptr)+j*8u*GN_LDA+kk, GN_LDA, ulong2(0,0), true); \
        simdgroup_barrier(mem_flags::mem_none); \
        for (uint i = 0u; i < GN_MM; i++) \
            for (uint jj = 0u; jj < GN_MN; jj++) { \
                uint j = (i%2u) ? (GN_MN-1u-jj) : jj; \
                simdgroup_multiply_accumulate(accx2n[i][j], _xb[i], _wb[j], accx2n[i][j]); \
            } \
    }

    X2N32_LOAD_W_HI(tg_mem, tg_mem + GN_BM * GN_LDA, 0u)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t & 1u, nxt = 1u - cur;
        threadgroup bfloat* tg_A_c = tg_mem + cur * GN_DB32_OFF;
        threadgroup bfloat* tg_B_c = tg_A_c + GN_BM * GN_LDA;
        threadgroup bfloat* tg_A_n = tg_mem + nxt * GN_DB32_OFF;
        threadgroup bfloat* tg_B_n = tg_A_n + GN_BM * GN_LDA;

        if (t + 1u < K_tiles) { X2N32_LOAD_W_HI(tg_A_n, tg_B_n, (t+1u)*GN_BK) }
        X2N32_MMA(tg_A_c, tg_B_c)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        X2N32_LOAD_LO(tg_A_c, t * GN_BK)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        X2N32_MMA(tg_A_c, tg_B_c)
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef X2N32_LOAD_W_HI
#undef X2N32_LOAD_LO
#undef X2N32_MMA

    uint sg_tile_m = tile_m + sg_m * GN_SG_M, sg_tile_n = tile_n;
    gn_writeback(Y, accx2n, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GN_SG_M <= M, sg_tile_n + GN_BN <= N);
}
