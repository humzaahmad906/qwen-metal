/*
 * gemms_f32.metal — Exact fp32-activation prefill GEMM kernels (MSL 3.1).
 *
 * Tiling strategy derived from MLX steel/gemm (MIT, Copyright © 2024 Apple Inc.):
 * block dimensions, simdgroup layout, padded threadgroup memory, vectorised
 * BlockLoader, serpentine MMA traversal.  No MLX headers included.
 * See THIRD_PARTY_NOTICES.md for the full license text.
 *
 * ABI (all kernels):
 *   buffer(0): device const bfloat* W  [N, K]  bf16 weights (row-major)
 *   buffer(1): device const float*  X  [M, K]  fp32 activations
 *   buffer(2): device       float*  Y  [M, N]  fp32 output
 *   buffer(3): constant     uint&   M
 *   buffer(4): constant     uint&   N
 *   buffer(5): constant     uint&   K
 *   function_constant(0): bool GF_ACCUMULATE  — Y += X·W^T
 *
 * Key design: W bf16 loaded into TG (exact — checkpoint precision); X fp32
 * loaded into TG (no narrowing); W fragments converted bf16 → fp32 via
 * thread_elements(); then fp32 simdgroup_multiply_accumulate.
 * On M3 Pro the fp32 MMA throughput equals bf16 MMA throughput (~4.8 TFLOP/s).
 *
 * gemms_f32w16 — BM=BN=64, BK=16, WM=WN=2.
 *   tg_W bf16: BN * (BK+4) * 2 = 64*20*2 = 2560 bytes
 *   tg_X fp32: BM * (BK+4) * 4 = 64*20*4 = 5120 bytes
 *   threadgroup_memory[0]: 7680 bytes → 4 TGs/core on M3 Pro (vs 3 for gemms_bf16a)
 *   Dispatch: grid=(ceil(N/64), ceil(M/64), 1), threadgroup=(128, 1, 1)
 *
 * gemms_f32w16_n32 — BM=64, BN=32, BK=16, WM=4, WN=1 (narrow-N, N ≤ 1024).
 *   tg_W bf16: BN * (BK+4) * 2 = 32*20*2 = 1280 bytes
 *   tg_X fp32: BM * (BK+4) * 4 = 64*20*4 = 5120 bytes
 *   threadgroup_memory[0]: 6400 bytes → 5 TGs/core on M3 Pro
 *   Dispatch: grid=(ceil(N/32), ceil(M/64), 1), threadgroup=(128, 1, 1)
 *
 * gemms_f32w16_bk32 — BM=BN=64, BK=32, WM=WN=2 (benchmark variant).
 *   tg_W bf16: BN * (BK+8) * 2 = 64*40*2 = 5120 bytes
 *   tg_X fp32: BM * (BK+4) * 4 = 64*36*4 = 9216 bytes
 *   threadgroup_memory[0]: 14336 bytes → 2 TGs/core on M3 Pro
 *   Dispatch: grid=(ceil(N/64), ceil(M/64), 1), threadgroup=(128, 1, 1)
 *
 * Restriction: K % 8 == 0.
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ── Function constant (same index 0 as other gemms_* kernels) ───────────────
constant bool GF_ACCUMULATE [[function_constant(0)]];

// ═══════════════════════════════════════════════════════════════════════════════
// gemms_f32w16 — BM=BN=64, BK=16, WM=WN=2, W bf16 in TG, X fp32 in TG.
// ═══════════════════════════════════════════════════════════════════════════════

constant constexpr uint GF_BM    = 64u;
constant constexpr uint GF_BN    = 64u;
constant constexpr uint GF_BK    = 16u;
constant constexpr uint GF_PAD_W = 4u;    // bfloat padding cols
constant constexpr uint GF_PAD_X = 4u;    // float padding cols
constant constexpr uint GF_LDA_W = GF_BK + GF_PAD_W;  // 20 bfloat/row
constant constexpr uint GF_LDA_X = GF_BK + GF_PAD_X;  // 20 float/row
constant constexpr uint GF_WM    = 2u;
constant constexpr uint GF_WN    = 2u;
constant constexpr uint GF_SG_M  = GF_BM / GF_WM;        // 32
constant constexpr uint GF_SG_N  = GF_BN / GF_WN;        // 32
constant constexpr uint GF_MM    = GF_SG_M / 8u;          // 4 MMA tiles in M per sg
constant constexpr uint GF_MN    = GF_SG_N / 8u;          // 4 MMA tiles in N per sg

// Lane → (row, col) in an 8×8 simdgroup fragment
static inline uint2 gf_coord(uint lane) {
    uint qid = lane / 4u;
    return uint2((qid & 4u) + ((lane / 2u) % 4u),
                 (qid & 2u) * 2u + (lane % 2u) * 2u);
}

// Writeback 4×4 fp32 accumulator tiles → device Y
static inline void gf_writeback(
    device float*               Y,
    simdgroup_float8x8          acc[GF_MM][GF_MN],
    uint sg_tile_m, uint sg_tile_n,
    uint M, uint N, uint N_stride,
    uint lane, bool full_m, bool full_n)
{
    if (full_m && full_n && !GF_ACCUMULATE) {
        for (uint i = 0u; i < GF_MM; i++)
            for (uint j = 0u; j < GF_MN; j++) {
                uint row = sg_tile_m + i * 8u;
                uint col = sg_tile_n + j * 8u;
                simdgroup_store(acc[i][j], Y + row * N_stride + col, N_stride);
            }
    } else {
        uint2 coord = gf_coord(lane);
        for (uint i = 0u; i < GF_MM; i++)
            for (uint j = 0u; j < GF_MN; j++) {
                uint gr  = sg_tile_m + i * 8u + coord.x;
                uint gc0 = sg_tile_n + j * 8u + coord.y;
                float v0 = acc[i][j].thread_elements()[0];
                float v1 = acc[i][j].thread_elements()[1];
                if (gr < M && gc0 < N) {
                    if (GF_ACCUMULATE) Y[gr*N_stride + gc0] += v0;
                    else               Y[gr*N_stride + gc0]  = v0;
                }
                if (gr < M && gc0 + 1u < N) {
                    if (GF_ACCUMULATE) Y[gr*N_stride + gc0+1u] += v1;
                    else               Y[gr*N_stride + gc0+1u]  = v1;
                }
            }
    }
}

kernel void gemms_f32w16(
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
    uint tile_m = tg_id.y * GF_BM;
    uint tile_n = tg_id.x * GF_BN;
    uint sg_m   = sg_id / GF_WN;
    uint sg_n   = sg_id % GF_WN;
    uint tid    = sg_id * 32u + lane;

    // TG layout: tg_W[BN][LDA_W] bf16, then tg_X[BM][LDA_X] fp32.
    // tg_W occupies GF_BN*GF_LDA_W bfloat elements = 1280 elements = 2560 bytes.
    // tg_X starts at byte offset 2560 (divisible by 4 — float aligned).
    threadgroup bfloat* tg_W = tg_mem;
    threadgroup float*  tg_X =
        reinterpret_cast<threadgroup float*>(tg_mem + GF_BN * GF_LDA_W);

    simdgroup_float8x8 acc[GF_MM][GF_MN];
    for (uint i = 0u; i < GF_MM; i++)
        for (uint j = 0u; j < GF_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GF_BK - 1u) / GF_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GF_BK;

        // ── Load W tile [BN=64, BK=16] bf16 — 2 passes of 32 rows ───────────
        // VEC=4, TCOLS=BK/VEC=4, TROWS=TG/TCOLS=32, n_rows=BN/TROWS=2
        {
            uint bi = tid / 4u;
            uint bj = (tid % 4u) * 4u;
            for (uint pass = 0u; pass < 2u; pass++) {
                uint r  = bi + pass * 32u;
                uint gr = tile_n + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < N) {
                    ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                    *reinterpret_cast<threadgroup ushort4*>(&tg_W[r*GF_LDA_W + bj]) = wv;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_W[r*GF_LDA_W + bj + cc] =
                            (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                    }
                }
            }
        }

        // ── Load X tile [BM=64, BK=16] fp32 — 2 passes of 32 rows ───────────
        // VEC=4, TCOLS=BK/VEC=4, TROWS=TG/TCOLS=32, n_rows=BM/TROWS=2
        {
            uint bi = tid / 4u;
            uint bj = (tid % 4u) * 4u;
            for (uint pass = 0u; pass < 2u; pass++) {
                uint r  = bi + pass * 32u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_X[r*GF_LDA_X + bj    ] = xv.x;
                    tg_X[r*GF_LDA_X + bj + 1] = xv.y;
                    tg_X[r*GF_LDA_X + bj + 2] = xv.z;
                    tg_X[r*GF_LDA_X + bj + 3] = xv.w;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_X[r*GF_LDA_X + bj + cc] =
                            (gr < M && gcc < K) ? X[gr*K + gcc] : 0.0f;
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── MMA: BK/8=2 inner steps; W bf16→fp32 conversion per step ─────────
        for (uint kk = 0u; kk < GF_BK; kk += 8u) {
            simdgroup_float8x8  sg_xf[GF_MM];
            simdgroup_bfloat8x8 sg_wb[GF_MN];
            simdgroup_float8x8  sg_wf[GF_MN];

            simdgroup_barrier(mem_flags::mem_none);

            // Load X fp32 from TG
            for (uint i = 0u; i < GF_MM; i++) {
                uint row = sg_m * GF_SG_M + i * 8u;
                simdgroup_load(sg_xf[i], tg_X + row * GF_LDA_X + kk, GF_LDA_X);
            }

            simdgroup_barrier(mem_flags::mem_none);

            // Load W bf16 from TG, then convert to fp32 in registers
            for (uint j = 0u; j < GF_MN; j++) {
                uint row = sg_n * GF_SG_N + j * 8u;
                simdgroup_load(sg_wb[j], tg_W + row * GF_LDA_W + kk, GF_LDA_W,
                               ulong2(0,0), true);
                // bf16 → fp32: exact (fp32 represents all bf16 values exactly)
                sg_wf[j].thread_elements()[0] = float(sg_wb[j].thread_elements()[0]);
                sg_wf[j].thread_elements()[1] = float(sg_wb[j].thread_elements()[1]);
            }

            simdgroup_barrier(mem_flags::mem_none);

            // fp32 × fp32 → fp32 MMA (serpentine N traversal)
            for (uint i = 0u; i < GF_MM; i++) {
                for (uint jj = 0u; jj < GF_MN; jj++) {
                    uint j = (i % 2u) ? (GF_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xf[i], sg_wf[j], acc[i][j]);
                }
            }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GF_SG_M;
    uint sg_tile_n = tile_n + sg_n * GF_SG_N;
    gf_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GF_SG_M <= M, sg_tile_n + GF_SG_N <= N);
}

// ═══════════════════════════════════════════════════════════════════════════════
// gemms_f32w16_n32 — BM=64, BN=32, BK=16, WM=4, WN=1 (narrow-N, N ≤ 1024).
// ═══════════════════════════════════════════════════════════════════════════════

constant constexpr uint GFN_BM    = 64u;
constant constexpr uint GFN_BN    = 32u;
constant constexpr uint GFN_BK    = 16u;
constant constexpr uint GFN_PAD_W = 4u;
constant constexpr uint GFN_PAD_X = 4u;
constant constexpr uint GFN_LDA_W = GFN_BK + GFN_PAD_W;  // 20 bfloat/row
constant constexpr uint GFN_LDA_X = GFN_BK + GFN_PAD_X;  // 20 float/row
constant constexpr uint GFN_WM    = 4u;   // 4 simdgroups stacked in M
constant constexpr uint GFN_WN    = 1u;   // 1 simdgroup in N
constant constexpr uint GFN_SG_M  = GFN_BM / GFN_WM;         // 16
constant constexpr uint GFN_SG_N  = GFN_BN / GFN_WN;         // 32
constant constexpr uint GFN_MM    = GFN_SG_M / 8u;            // 2 MMA tiles in M per sg
constant constexpr uint GFN_MN    = GFN_SG_N / 8u;            // 4 MMA tiles in N per sg

// Writeback for narrow-N (GFN_MM=2, GFN_MN=4)
static inline void gfn_writeback(
    device float*               Y,
    simdgroup_float8x8          acc[GFN_MM][GFN_MN],
    uint sg_tile_m, uint sg_tile_n,
    uint M, uint N, uint N_stride,
    uint lane, bool full_m, bool full_n)
{
    if (full_m && full_n && !GF_ACCUMULATE) {
        for (uint i = 0u; i < GFN_MM; i++)
            for (uint j = 0u; j < GFN_MN; j++) {
                uint row = sg_tile_m + i * 8u;
                uint col = sg_tile_n + j * 8u;
                simdgroup_store(acc[i][j], Y + row * N_stride + col, N_stride);
            }
    } else {
        uint2 coord = gf_coord(lane);
        for (uint i = 0u; i < GFN_MM; i++)
            for (uint j = 0u; j < GFN_MN; j++) {
                uint gr  = sg_tile_m + i * 8u + coord.x;
                uint gc0 = sg_tile_n + j * 8u + coord.y;
                float v0 = acc[i][j].thread_elements()[0];
                float v1 = acc[i][j].thread_elements()[1];
                if (gr < M && gc0 < N) {
                    if (GF_ACCUMULATE) Y[gr*N_stride + gc0] += v0;
                    else               Y[gr*N_stride + gc0]  = v0;
                }
                if (gr < M && gc0 + 1u < N) {
                    if (GF_ACCUMULATE) Y[gr*N_stride + gc0+1u] += v1;
                    else               Y[gr*N_stride + gc0+1u]  = v1;
                }
            }
    }
}

kernel void gemms_f32w16_n32(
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
    uint tile_m = tg_id.y * GFN_BM;
    uint tile_n = tg_id.x * GFN_BN;
    uint sg_m   = sg_id;   // WN=1: all 4 simdgroups stack in M
    uint tid    = sg_id * 32u + lane;

    // TG layout: tg_W[BN=32][LDA_W=20] bf16, then tg_X[BM=64][LDA_X=20] fp32.
    // tg_W: GFN_BN*GFN_LDA_W = 32*20 = 640 bfloat elements = 1280 bytes.
    // tg_X: starts at byte offset 1280 (divisible by 4).
    threadgroup bfloat* tg_W = tg_mem;
    threadgroup float*  tg_X =
        reinterpret_cast<threadgroup float*>(tg_mem + GFN_BN * GFN_LDA_W);

    simdgroup_float8x8 acc[GFN_MM][GFN_MN];
    for (uint i = 0u; i < GFN_MM; i++)
        for (uint j = 0u; j < GFN_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GFN_BK - 1u) / GFN_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GFN_BK;

        // ── Load W tile [BN=32, BK=16] bf16 — 1 pass (128 threads × 4 = 512 elements) ──
        // VEC=4, TCOLS=4, TROWS=32, n_rows=BN/TROWS=1
        {
            uint bi = tid / 4u;
            uint bj = (tid % 4u) * 4u;
            uint r  = bi;   // 1 pass only: r = bi + 0*32
            uint gr = tile_n + r;
            uint gc = k0 + bj;
            if (gc + 3u < K && gr < N) {
                ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                *reinterpret_cast<threadgroup ushort4*>(&tg_W[r*GFN_LDA_W + bj]) = wv;
            } else {
                for (uint cc = 0u; cc < 4u; cc++) {
                    uint gcc = gc + cc;
                    tg_W[r*GFN_LDA_W + bj + cc] =
                        (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                }
            }
        }

        // ── Load X tile [BM=64, BK=16] fp32 — 2 passes of 32 rows ───────────
        {
            uint bi = tid / 4u;
            uint bj = (tid % 4u) * 4u;
            for (uint pass = 0u; pass < 2u; pass++) {
                uint r  = bi + pass * 32u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_X[r*GFN_LDA_X + bj    ] = xv.x;
                    tg_X[r*GFN_LDA_X + bj + 1] = xv.y;
                    tg_X[r*GFN_LDA_X + bj + 2] = xv.z;
                    tg_X[r*GFN_LDA_X + bj + 3] = xv.w;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_X[r*GFN_LDA_X + bj + cc] =
                            (gr < M && gcc < K) ? X[gr*K + gcc] : 0.0f;
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── MMA: BK/8=2 steps; W bf16→fp32 per step ─────────────────────────
        for (uint kk = 0u; kk < GFN_BK; kk += 8u) {
            simdgroup_float8x8  sg_xf[GFN_MM];
            simdgroup_bfloat8x8 sg_wb[GFN_MN];
            simdgroup_float8x8  sg_wf[GFN_MN];

            simdgroup_barrier(mem_flags::mem_none);

            // Load X fp32 from TG (each sg loads its own rows)
            for (uint i = 0u; i < GFN_MM; i++) {
                uint row = sg_m * GFN_SG_M + i * 8u;
                simdgroup_load(sg_xf[i], tg_X + row * GFN_LDA_X + kk, GFN_LDA_X);
            }

            simdgroup_barrier(mem_flags::mem_none);

            // Load W bf16 (WN=1: all sg load same W rows), convert to fp32
            for (uint j = 0u; j < GFN_MN; j++) {
                simdgroup_load(sg_wb[j], tg_W + j * 8u * GFN_LDA_W + kk, GFN_LDA_W,
                               ulong2(0,0), true);
                sg_wf[j].thread_elements()[0] = float(sg_wb[j].thread_elements()[0]);
                sg_wf[j].thread_elements()[1] = float(sg_wb[j].thread_elements()[1]);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (uint i = 0u; i < GFN_MM; i++) {
                for (uint jj = 0u; jj < GFN_MN; jj++) {
                    uint j = (i % 2u) ? (GFN_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xf[i], sg_wf[j], acc[i][j]);
                }
            }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GFN_SG_M;
    uint sg_tile_n = tile_n;  // WN=1: all sg write to full BN=32 N range
    gfn_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                  sg_tile_m + GFN_SG_M <= M, sg_tile_n + GFN_BN <= N);
}

// ═══════════════════════════════════════════════════════════════════════════════
// gemms_f32w16_bk32 — BM=BN=64, BK=32, WM=WN=2 (benchmark variant).
// Higher MMA utilisation per K-tile (4 steps vs 2) at lower occupancy (2 TGs/core).
// ═══════════════════════════════════════════════════════════════════════════════

constant constexpr uint GB32_BK    = 32u;
constant constexpr uint GB32_PAD_W = 8u;
constant constexpr uint GB32_PAD_X = 4u;
constant constexpr uint GB32_LDA_W = GB32_BK + GB32_PAD_W;  // 40 bfloat/row
constant constexpr uint GB32_LDA_X = GB32_BK + GB32_PAD_X;  // 36 float/row
// BM, BN, WM, WN, SG_M, SG_N, MM, MN same as GF_* but with BK=32 strides.

kernel void gemms_f32w16_bk32(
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
    uint tile_m = tg_id.y * GF_BM;
    uint tile_n = tg_id.x * GF_BN;
    uint sg_m   = sg_id / GF_WN;
    uint sg_n   = sg_id % GF_WN;
    uint tid    = sg_id * 32u + lane;

    // TG layout: tg_W[BN=64][LDA_W=40] bf16 | tg_X[BM=64][LDA_X=36] fp32
    // tg_W: 64*40 = 2560 bfloat elements = 5120 bytes.
    // tg_X: starts at byte offset 5120 (divisible by 4).
    threadgroup bfloat* tg_W = tg_mem;
    threadgroup float*  tg_X =
        reinterpret_cast<threadgroup float*>(tg_mem + GF_BN * GB32_LDA_W);

    simdgroup_float8x8 acc[GF_MM][GF_MN];
    for (uint i = 0u; i < GF_MM; i++)
        for (uint j = 0u; j < GF_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + GB32_BK - 1u) / GB32_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GB32_BK;

        // ── Load W [BN=64, BK=32] bf16 — 4 passes of 16 rows ────────────────
        // VEC=4, TCOLS=BK/VEC=8, TROWS=TG/TCOLS=16, n_rows=BN/TROWS=4
        {
            uint bi = tid / 8u;
            uint bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_n + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < N) {
                    ushort4 wv = *reinterpret_cast<device const ushort4*>(&W[gr*K + gc]);
                    *reinterpret_cast<threadgroup ushort4*>(&tg_W[r*GB32_LDA_W + bj]) = wv;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_W[r*GB32_LDA_W + bj + cc] =
                            (gr < N && gcc < K) ? W[gr*K + gcc] : bfloat(0.f);
                    }
                }
            }
        }

        // ── Load X [BM=64, BK=32] fp32 — 4 passes of 16 rows ───────────────
        {
            uint bi = tid / 8u;
            uint bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_X[r*GB32_LDA_X + bj    ] = xv.x;
                    tg_X[r*GB32_LDA_X + bj + 1] = xv.y;
                    tg_X[r*GB32_LDA_X + bj + 2] = xv.z;
                    tg_X[r*GB32_LDA_X + bj + 3] = xv.w;
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_X[r*GB32_LDA_X + bj + cc] =
                            (gr < M && gcc < K) ? X[gr*K + gcc] : 0.0f;
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── MMA: BK/8=4 inner steps ──────────────────────────────────────────
        for (uint kk = 0u; kk < GB32_BK; kk += 8u) {
            simdgroup_float8x8  sg_xf[GF_MM];
            simdgroup_bfloat8x8 sg_wb[GF_MN];
            simdgroup_float8x8  sg_wf[GF_MN];

            simdgroup_barrier(mem_flags::mem_none);

            for (uint i = 0u; i < GF_MM; i++) {
                uint row = sg_m * GF_SG_M + i * 8u;
                simdgroup_load(sg_xf[i], tg_X + row * GB32_LDA_X + kk, GB32_LDA_X);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (uint j = 0u; j < GF_MN; j++) {
                uint row = sg_n * GF_SG_N + j * 8u;
                simdgroup_load(sg_wb[j], tg_W + row * GB32_LDA_W + kk, GB32_LDA_W,
                               ulong2(0,0), true);
                sg_wf[j].thread_elements()[0] = float(sg_wb[j].thread_elements()[0]);
                sg_wf[j].thread_elements()[1] = float(sg_wb[j].thread_elements()[1]);
            }

            simdgroup_barrier(mem_flags::mem_none);

            for (uint i = 0u; i < GF_MM; i++) {
                for (uint jj = 0u; jj < GF_MN; jj++) {
                    uint j = (i % 2u) ? (GF_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xf[i], sg_wf[j], acc[i][j]);
                }
            }
        }

        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * GF_SG_M;
    uint sg_tile_n = tile_n + sg_n * GF_SG_N;
    gf_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane,
                 sg_tile_m + GF_SG_M <= M, sg_tile_n + GF_SG_N <= N);
}
