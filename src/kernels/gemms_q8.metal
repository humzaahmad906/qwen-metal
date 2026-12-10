/*
 * gemms_q8.metal — MLX affine int8 g64 prefill GEMM kernels for Qwen3.5-0.8B.
 *
 * Same tiling as gemms_bf16a (BM=BN=64, BK=32, PAD=8, 4 simdgroups × MMA).
 * W is loaded as packed uint8 (4 per uint32) + per-row scales/biases (fp16).
 * BK=32 < group_size=64, so every BK-slice belongs to exactly one group
 * per row: scale/bias is constant across the K dimension of one tile column.
 *
 * ABI:
 *   buffer(0): device const uint*  W_q      [N, K//4]   packed uint8→uint32
 *   buffer(1): device const float* X        [M, K]      fp32 activations
 *   buffer(2): device       float* Y        [M, N]      fp32 output
 *   buffer(3): constant     uint&  M
 *   buffer(4): constant     uint&  N
 *   buffer(5): constant     uint&  K
 *   buffer(6): device const half*  W_scales [N, K//64]  fp16
 *   buffer(7): device const half*  W_biases [N, K//64]  fp16
 *   function_constant(0): bool GS_ACCUMULATE
 *
 * TG memory layout (all bfloat):
 *   tg_A     [BM][LDA]  — X tile (bfloat)
 *   tg_B     [BN][LDA]  — W tile (dequantized to bfloat)
 *   (scales and biases are loaded from device at the start of each K-tile
 *    and held in register variables — no extra TG memory needed since each
 *    thread's row is fixed for the entire K loop)
 *   Total TG: (BM+BN)*LDA*2 = 128*40*2 = 10240 bytes  (same as gemms_bf16a)
 *
 * Dispatch (dispatch_threadgroups=true):
 *   grid = (ceil(N/BN), ceil(M/BM), 1),  threadgroup = (128, 1, 1)
 *
 * Constraint: K % 32 == 0.  For Qwen3.5-0.8B all linear K dims are ≥ 1024
 * and divisible by 128, so this always holds.
 */
#include <metal_stdlib>
#include "common.h"
using namespace metal;

constant constexpr uint GQ_BM  = 64u;
constant constexpr uint GQ_BN  = 64u;
constant constexpr uint GQ_BK  = 32u;
constant constexpr uint GQ_PAD = 8u;
constant constexpr uint GQ_LDA = GQ_BK + GQ_PAD;    // 40
constant constexpr uint GQ_WM  = 2u;
constant constexpr uint GQ_WN  = 2u;
// GQ_TG = GQ_WM * GQ_WN * 32u = 128 (documentation only)
constant constexpr uint GQ_SGM = GQ_BM / GQ_WM;         // 32
constant constexpr uint GQ_SGN = GQ_BN / GQ_WN;         // 32
constant constexpr uint GQ_MM  = GQ_SGM / 8u;           // 4
constant constexpr uint GQ_MN  = GQ_SGN / 8u;           // 4

constant bool GQ_ACCUMULATE [[function_constant(0)]];

static inline uint2 gq_coord(uint lane) {
    uint qid = lane / 4u;
    return uint2((qid & 4u) + ((lane / 2u) % 4u),
                 (qid & 2u) * 2u + (lane % 2u) * 2u);
}

static inline void gq_writeback(
    device float*               Y,
    simdgroup_float8x8          acc[GQ_MM][GQ_MN],
    uint sg_tile_m, uint sg_tile_n,
    uint M, uint N, uint N_stride,
    uint lane, bool full_m, bool full_n)
{
    if (full_m && full_n && !GQ_ACCUMULATE) {
        for (uint i = 0u; i < GQ_MM; i++)
            for (uint j = 0u; j < GQ_MN; j++) {
                uint row = sg_tile_m + i * 8u;
                uint col = sg_tile_n + j * 8u;
                simdgroup_store(acc[i][j], Y + row * N_stride + col, N_stride);
            }
    } else {
        uint2 coord = gq_coord(lane);
        for (uint i = 0u; i < GQ_MM; i++)
            for (uint j = 0u; j < GQ_MN; j++) {
                uint gr  = sg_tile_m + i * 8u + coord.x;
                uint gc0 = sg_tile_n + j * 8u + coord.y;
                float v0 = acc[i][j].thread_elements()[0];
                float v1 = acc[i][j].thread_elements()[1];
                if (gr < M && gc0 < N) {
                    if (GQ_ACCUMULATE) Y[gr*N_stride + gc0] += v0;
                    else               Y[gr*N_stride + gc0]  = v0;
                }
                if (gr < M && gc0+1u < N) {
                    if (GQ_ACCUMULATE) Y[gr*N_stride + gc0+1u] += v1;
                    else               Y[gr*N_stride + gc0+1u]  = v1;
                }
            }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// gemms_q8a — q8 prefill GEMM: same tiling as gemms_bf16a, dequant W in TG.
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemms_q8a(
    device  const uint*  W_q      [[buffer(0)]],
    device  const float* X        [[buffer(1)]],
    device        float* Y        [[buffer(2)]],
    constant      uint&  M        [[buffer(3)]],
    constant      uint&  N        [[buffer(4)]],
    constant      uint&  K        [[buffer(5)]],
    device  const half*  W_scales [[buffer(6)]],
    device  const half*  W_biases [[buffer(7)]],
    threadgroup   bfloat* tg_mem  [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * GQ_BM;
    uint tile_n = tg_id.x * GQ_BN;
    uint sg_m   = sg_id / GQ_WN;
    uint sg_n   = sg_id % GQ_WN;
    uint tid    = sg_id * 32u + lane;

    threadgroup bfloat* tg_A = tg_mem;
    threadgroup bfloat* tg_B = tg_mem + GQ_BM * GQ_LDA;

    simdgroup_float8x8 acc[GQ_MM][GQ_MN];
    for (uint i = 0u; i < GQ_MM; i++)
        for (uint j = 0u; j < GQ_MN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint G       = K >> 6u;      // K / 64 groups per row
    uint Kd4     = K >> 2u;      // K / 4  uint32s per row
    uint K_tiles = (K + GQ_BK - 1u) / GQ_BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * GQ_BK;
        uint g  = k0 >> 6u;   // group index for this K-slice (BK=32 < 64 → one group)

        // ── Load X tile (fp32 → bfloat) ───────────────────────────────────
        {
            uint bi = tid / 8u;
            uint bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_m + r;
                uint gc = k0 + bj;
                if (gc + 3u < K && gr < M) {
                    float4 xv = *reinterpret_cast<device const float4*>(&X[gr*K + gc]);
                    tg_A[r*GQ_LDA + bj    ] = bfloat(xv.x);
                    tg_A[r*GQ_LDA + bj + 1] = bfloat(xv.y);
                    tg_A[r*GQ_LDA + bj + 2] = bfloat(xv.z);
                    tg_A[r*GQ_LDA + bj + 3] = bfloat(xv.w);
                } else {
                    for (uint cc = 0u; cc < 4u; cc++) {
                        uint gcc = gc + cc;
                        tg_A[r*GQ_LDA + bj + cc] =
                            (gr < M && gcc < K) ? bfloat(X[gr*K + gcc]) : bfloat(0.f);
                    }
                }
            }
        }

        // ── Load W tile: packed uint8 → dequantize → bfloat TG ──────────
        // 128 threads cover BN×BK = 64×32 = 2048 elements = 512 uint32s.
        // Each thread: 4 passes × 4 elements/pass = 16 elements (4 uint32s).
        // For each row r in [0,BN): scale = W_scales[tile_n+r, g]
        //                          bias  = W_biases[tile_n+r, g]
        {
            uint bi = tid / 8u;
            uint bj = (tid % 8u) * 4u;
            for (uint pass = 0u; pass < 4u; pass++) {
                uint r  = bi + pass * 16u;
                uint gr = tile_n + r;
                uint gc = k0 + bj;
                float sc = 0.0f, bi_v = 0.0f;
                if (gr < N) {
                    sc   = float(W_scales[gr * G + g]);
                    bi_v = float(W_biases[gr * G + g]);
                }
                for (uint cc = 0u; cc < 4u; cc++) {
                    uint gcc = gc + cc;
                    bfloat w_bf = bfloat(0.f);
                    if (gr < N && gcc < K) {
                        uint packed_idx = gr * Kd4 + (gcc >> 2u);
                        uint packed_val = W_q[packed_idx];
                        uint byte_shift = (gcc & 3u) << 3u;
                        float w_f = float((packed_val >> byte_shift) & 0xFFu) * sc + bi_v;
                        w_bf = bfloat(w_f);
                    }
                    tg_B[r*GQ_LDA + bj + cc] = w_bf;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── MMA: BK/8 inner steps ──────────────────────────────────────
        for (uint kk = 0u; kk < GQ_BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[GQ_MM], sg_wb[GQ_MN];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GQ_MM; i++) {
                uint row = sg_m * GQ_SGM + i * 8u;
                simdgroup_load(sg_xb[i], tg_A + row*GQ_LDA + kk, GQ_LDA);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint j = 0u; j < GQ_MN; j++) {
                uint row = sg_n * GQ_SGN + j * 8u;
                simdgroup_load(sg_wb[j], tg_B + row*GQ_LDA + kk, GQ_LDA,
                               ulong2(0,0), true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint i = 0u; i < GQ_MM; i++) {
                for (uint jj = 0u; jj < GQ_MN; jj++) {
                    uint j = (i % 2u) ? (GQ_MN - 1u - jj) : jj;
                    simdgroup_multiply_accumulate(acc[i][j], sg_xb[i], sg_wb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── Write back ────────────────────────────────────────────────────────
    uint sg_tile_m = tile_m + sg_m * GQ_SGM;
    uint sg_tile_n = tile_n + sg_n * GQ_SGN;
    bool full_m    = (sg_tile_m + GQ_SGM <= M);
    bool full_n    = (sg_tile_n + GQ_SGN <= N);
    gq_writeback(Y, acc, sg_tile_m, sg_tile_n, M, N, N, lane, full_m, full_n);
}
