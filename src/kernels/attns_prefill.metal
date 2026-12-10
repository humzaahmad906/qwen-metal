/*
 * attns_prefill.metal — Flash-attention prefill, head_dim=256, GQA-sharing tiling.
 *
 * Copyright © 2024 Apple Inc. (steel attention tiling structure — MIT License)
 * See THIRD_PARTY_NOTICES.md for the full Apple Inc. MIT notice.
 * QIE-specific additions: GQA sharing, [HK,cap,HD] KV-cache layout,
 *   chunked prefill via pos0, fused sigmoid output gate, split-bf16 mode.
 *
 * Tile params:
 *   BQ  =  8  Q rows per TG (all 4 SGs process the SAME 8 rows, each for its head)
 *   BK  = 32  K rows per tile
 *   HD  = 256 head dim
 *   HDP =  8  row padding in TGSM to break bank conflicts
 *             (stride 264 bfloats → bank stride 4; no 8-way conflicts)
 *   WM  =  4  simdgroups = one per GQA q-head within the KV group
 *   TQ  =  1  Q-row MMA frags per SG  (1 × 8 rows per SG)
 *   TK  =  4  K-row MMA frags (BK/8)
 *   TDh = 32  HD frags (HD/8)
 *
 * GQA-sharing layout: all 4 SGs process the SAME Q rows [q_tile*8, q_tile*8+8),
 *   each for a different q-head h = kv_h * GQA + sg_id.  K/V loaded ONCE per TG
 *   and reused by all 4 SGs → 4x fewer K/V device reads vs. per-head dispatch.
 *
 * Split-bf16 mode (FC28=True):
 *   Q  = Q_hi + Q_lo  (two MMAs for QK^T)
 *   P  = P_hi + P_lo  (two MMAs for PV)
 *   If KV_BF16=False: also K = K_hi + K_lo, V = V_hi + V_lo.
 *     TGSM doubles to 2 × BK×(HD+HDP)×2 = 33792 bytes; host must pass that size.
 *     3 MMA terms per inner step (Q_hi*K_hi + Q_lo*K_hi + Q_hi*K_lo).
 *   If KV_BF16=True:  K and V are exact bf16; only Q/P splitting needed.
 *     TGSM stays at 16896 bytes; 2 MMA terms per inner step.
 *   Precision:
 *     plain+fp32KV: max|err|~7e-3   split+fp32KV: max|err|~5e-5
 *     plain+bf16KV: max|err|~1.5e-2 split+bf16KV: max|err|~1e-3
 *
 * Register budget (split fp32 KV, worst case):
 *   Q_fp32[32] float2  = 64 regs
 *   O_frags[32] float2 = 64 regs
 *   S_frag [ 4] float2 =  8 regs
 *   Kt_hi/lo[4] each   =  8 regs  (live during TD loop only)
 *   misc               ~ 20 regs
 *   Total              ~164 regs  (well under 256)
 *
 * TGSM:
 *   Non-split or split+bf16KV: BK × (HD+HDP) × 2 = 16896 bytes
 *     kv_hi = kv_tile (K then V staging)
 *   Split+fp32KV:              2 × BK × (HD+HDP) × 2 = 33792 bytes
 *     kv_hi = kv_tile            (first  BK×HDS elements)
 *     kv_lo = kv_tile + BK*HDS  (second BK×HDS elements)
 *
 * ABI (identical index space as attnf_prefill)
 * ---
 *   buffer  0: device const float*     q_in     [T, HQ, HD]      fp32
 *   buffer  1: device const uchar*     k_cache  [HK, cap, HD]    fp32|bf16
 *   buffer  2: device const uchar*     v_cache  same
 *   buffer  3: device const float*     gate_in  [T, HQ*HD]       fp32
 *   buffer  4: device float*           o_out    [T, HQ*HD]        fp32
 *   buffer  5: constant uint&          T_new
 *   buffer  6: constant uint&          pos0
 *   buffer  7: constant uint&          capacity
 *   threadgroup[0]: see TGSM note above
 *
 * Dispatch: dispatch_threadgroups=True
 *   grid        = (ceil(T_new / BQ), HK, 1)
 *   threadgroup = (128, 1, 1)
 */
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "common.h"
using namespace metal;

constant bool  KV_BF16          [[function_constant(20)]];
constant int   ATTNS_HQ_FC      [[function_constant(21)]];
constant int   ATTNS_HK_FC      [[function_constant(22)]];
constant int   ATTNS_GQA_FC     [[function_constant(23)]];
constant int   ATTNS_HD_FC      [[function_constant(24)]];
constant bool  ATTNS_FUSE_GATE  [[function_constant(27)]];
constant bool  ATTNS_SPLIT_BF16 [[function_constant(28)]];

#define ATTNS_BQ     8u
#define ATTNS_BK    32u
#define ATTNS_HD   256u
#define ATTNS_HDP    8u    // bfloat row padding to break TGSM bank conflicts
#define ATTNS_HDS  264u    // HD + HDP, strided row width in TGSM
#define ATTNS_NSG    4u
#define ATTNS_PTH  128u
#define ATTNS_TQ     1u
#define ATTNS_TK     4u
#define ATTNS_TDh   32u

// Load one KV element (fp32 or bf16) as bfloat.
// For fp32 KV in split mode the caller loads the raw float directly —
// this helper is used only for non-split loads.
inline bfloat kv_attns(device const uchar* buf, uint idx) {
    if (KV_BF16) {
        uint16_t bits = reinterpret_cast<device const uint16_t*>(buf)[idx];
        return as_type<bfloat>(bits);
    }
    return bfloat(reinterpret_cast<device const float*>(buf)[idx]);
}

// Load a KV fp32 element directly (used by split fp32 staging).
inline float kv_fp32(device const uchar* buf, uint idx) {
    return reinterpret_cast<device const float*>(buf)[idx];
}

// ===========================================================================
kernel void attns_prefill(
    device const float*  q_in    [[buffer(0)]],
    device const uchar*  k_cache [[buffer(1)]],
    device const uchar*  v_cache [[buffer(2)]],
    device const float*  gate_in [[buffer(3)]],
    device float*        o_out   [[buffer(4)]],
    constant uint&       T_new   [[buffer(5)]],
    constant uint&       pos0    [[buffer(6)]],
    constant uint&       capacity[[buffer(7)]],
    threadgroup bfloat*  kv_tile [[threadgroup(0)]],
    uint3  tgid [[threadgroup_position_in_grid]],
    uint3  tid  [[thread_position_in_threadgroup]],
    uint   simd_lane_id  [[thread_index_in_simdgroup]],
    uint   simd_group_id [[simdgroup_index_in_threadgroup]])
{
    uint q_tile = tgid.x;
    uint kv_h   = tgid.y;
    uint sg_id  = simd_group_id;   // 0..3, one q-head per simdgroup
    uint lane   = simd_lane_id;    // 0..31
    uint sid    = tid.x;           // 0..127

    uint hq     = uint(ATTNS_HQ_FC);
    uint gqa    = uint(ATTNS_GQA_FC);
    uint h      = kv_h * gqa + sg_id;   // query head index

    // All 4 SGs process the SAME BQ Q rows; each for its own q-head.
    // GQA sharing: K/V loaded once per TG, reused by all 4 SGs.
    uint q_t0_local   = q_tile * ATTNS_BQ;
    uint sg_t0_local  = q_t0_local;
    uint sg_t0_abs    = pos0 + sg_t0_local;

    float scale = rsqrt(float(ATTNS_HD));

    // MMA fragment coordinate (from Apple Metal / MLX mma.h BaseMMAFrag::get_coord())
    uint qid = lane / 4u;
    uint fm   = (qid & 4u) + ((lane / 2u) % 4u);
    uint fn   = (qid & 2u) * 2u + (lane % 2u) * 2u;

    // ----------------------------------------------------------------
    // TGSM pointers.
    // Split fp32 KV: kv_lo points to second BK*HDS tile in the shared buffer.
    // All other modes: kv_lo is unused (kv_hi covers the full allocation).
    // ----------------------------------------------------------------
    threadgroup bfloat* kv_hi = kv_tile;
    threadgroup bfloat* kv_lo = kv_tile + ATTNS_BK * ATTNS_HDS;  // valid only split+fp32

    // ----------------------------------------------------------------
    // Load Q into fp32 registers: Q_fp32[TDh] simdgroup_matrix<float,8,8>
    // TQ=1: single MMA tile, rows [sg_t0_local+0..7]
    // fp32 storage enables split-bf16: Q_hi/Q_lo computed inline in QK^T loop.
    // ----------------------------------------------------------------
    uint lq      = sg_t0_local + fm;
    bool q_valid = (lq < T_new);

    simdgroup_matrix<float, 8, 8> Q_fp32[ATTNS_TDh];
    for (uint td = 0; td < ATTNS_TDh; ++td) {
        if (q_valid) {
            uint base = lq * hq * ATTNS_HD + h * ATTNS_HD + td * 8u + fn;
            Q_fp32[td].thread_elements()[0] = q_in[base]      * scale;
            Q_fp32[td].thread_elements()[1] = q_in[base + 1u] * scale;
        } else {
            Q_fp32[td].thread_elements()[0] = 0.0f;
            Q_fp32[td].thread_elements()[1] = 0.0f;
        }
    }

    // Online softmax state
    float m_val = -INFINITY;
    float l_val = 0.0f;

    // Output accumulator
    simdgroup_matrix<float, 8, 8> O_frags[ATTNS_TDh];
    for (uint td = 0; td < ATTNS_TDh; ++td) {
        O_frags[td].thread_elements()[0] = 0.0f;
        O_frags[td].thread_elements()[1] = 0.0f;
    }

    // Causal upper bound
    uint L_max = pos0 + min(q_t0_local + ATTNS_BQ, T_new);

    // ----------------------------------------------------------------
    // K-tile loop
    // ----------------------------------------------------------------
    for (uint kb = 0; kb * ATTNS_BK < L_max; ++kb) {
        uint k_base = kb * ATTNS_BK;
        uint k_end  = min(k_base + ATTNS_BK, L_max);
        uint kv_base = kv_h * capacity * ATTNS_HD;

        // --- Stage K into kv_hi (and kv_lo for split fp32 KV) ---
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = sid; i < ATTNS_BK * ATTNS_HD; i += ATTNS_PTH) {
            uint kj = i / ATTNS_HD, dj = i % ATTNS_HD;
            uint ak = k_base + kj;
            uint gi = kv_base + ak * ATTNS_HD + dj;

            if (ATTNS_SPLIT_BF16 && !KV_BF16) {
                float val = (ak < k_end) ? kv_fp32(k_cache, gi) : 0.0f;
                bfloat khi = bfloat(val);
                kv_hi[kj * ATTNS_HDS + dj] = khi;
                kv_lo[kj * ATTNS_HDS + dj] = bfloat(val - float(khi));
            } else {
                kv_hi[kj * ATTNS_HDS + dj] = (ak < k_end)
                    ? kv_attns(k_cache, gi) : bfloat(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- S[TK] = Q x K^T  (bf16 MMA, fp32 accum) ---
        simdgroup_matrix<float, 8, 8> S_frag[ATTNS_TK];
        for (uint tk = 0; tk < ATTNS_TK; ++tk) {
            S_frag[tk].thread_elements()[0] = 0.0f;
            S_frag[tk].thread_elements()[1] = 0.0f;
        }

        for (uint td = 0; td < ATTNS_TDh; ++td) {
            // Load K_hi tiles
            simdgroup_matrix<bfloat, 8, 8> Kt_hi[ATTNS_TK];
            for (uint tk = 0; tk < ATTNS_TK; ++tk)
                simdgroup_load(Kt_hi[tk],
                               kv_hi + tk * 8u * ATTNS_HDS + td * 8u,
                               ATTNS_HDS, ulong2(0, 0), /*transpose=*/true);

            // Q_hi = bfloat(Q_fp32)
            simdgroup_matrix<bfloat, 8, 8> Q_hi;
            Q_hi.thread_elements()[0] = bfloat(Q_fp32[td].thread_elements()[0]);
            Q_hi.thread_elements()[1] = bfloat(Q_fp32[td].thread_elements()[1]);

            // S += Q_hi * K_hi
            for (uint tk = 0; tk < ATTNS_TK; ++tk)
                simdgroup_multiply_accumulate(S_frag[tk], Q_hi, Kt_hi[tk], S_frag[tk]);

            if (ATTNS_SPLIT_BF16) {
                // S += Q_lo * K_hi
                simdgroup_matrix<bfloat, 8, 8> Q_lo;
                Q_lo.thread_elements()[0] = bfloat(
                    Q_fp32[td].thread_elements()[0] - float(Q_hi.thread_elements()[0]));
                Q_lo.thread_elements()[1] = bfloat(
                    Q_fp32[td].thread_elements()[1] - float(Q_hi.thread_elements()[1]));
                for (uint tk = 0; tk < ATTNS_TK; ++tk)
                    simdgroup_multiply_accumulate(S_frag[tk], Q_lo, Kt_hi[tk], S_frag[tk]);

                // S += Q_hi * K_lo  (only when K is fp32 — adds K's truncation error)
                if (!KV_BF16) {
                    simdgroup_matrix<bfloat, 8, 8> Kt_lo[ATTNS_TK];
                    for (uint tk = 0; tk < ATTNS_TK; ++tk)
                        simdgroup_load(Kt_lo[tk],
                                       kv_lo + tk * 8u * ATTNS_HDS + td * 8u,
                                       ATTNS_HDS, ulong2(0, 0), /*transpose=*/true);
                    for (uint tk = 0; tk < ATTNS_TK; ++tk)
                        simdgroup_multiply_accumulate(S_frag[tk], Q_hi, Kt_lo[tk], S_frag[tk]);
                    // Q_lo * K_lo is O(eps^2) — skip to save registers/bandwidth
                }
            }
        }

        // --- Causal + length masking ---
        uint abs_q = sg_t0_abs + fm;
        for (uint tk = 0; tk < ATTNS_TK; ++tk) {
            uint ak0 = k_base + tk * 8u + fn;
            uint ak1 = ak0 + 1u;
            if (ak0 > abs_q || ak0 >= k_end)
                S_frag[tk].thread_elements()[0] = -INFINITY;
            if (ak1 > abs_q || ak1 >= k_end)
                S_frag[tk].thread_elements()[1] = -INFINITY;
        }

        // --- Online softmax (XOR reduction from MLX mma.h row_reduce()) ---
        float row_max = -INFINITY;
        for (uint tk = 0; tk < ATTNS_TK; ++tk) {
            row_max = max(row_max,
                          max(S_frag[tk].thread_elements()[0],
                              S_frag[tk].thread_elements()[1]));
        }
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));

        float m_new = max(m_val, row_max);
        float alpha = (m_new > -INFINITY) ? exp(m_val - m_new) : 1.0f;
        m_val = m_new;
        l_val *= alpha;
        for (uint td = 0; td < ATTNS_TDh; ++td) {
            O_frags[td].thread_elements()[0] *= alpha;
            O_frags[td].thread_elements()[1] *= alpha;
        }

        float row_sum = 0.0f;
        for (uint tk = 0; tk < ATTNS_TK; ++tk) {
            float s0 = S_frag[tk].thread_elements()[0];
            float s1 = S_frag[tk].thread_elements()[1];
            float p0 = (s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            float p1 = (s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
            S_frag[tk].thread_elements()[0] = p0;
            S_frag[tk].thread_elements()[1] = p1;
            row_sum += p0 + p1;
        }
        row_sum += simd_shuffle_xor(row_sum, ushort(1));
        row_sum += simd_shuffle_xor(row_sum, ushort(8));
        l_val += row_sum;

        // --- Stage V into kv_hi (and kv_lo for split fp32 KV) ---
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = sid; i < ATTNS_BK * ATTNS_HD; i += ATTNS_PTH) {
            uint kj = i / ATTNS_HD, dj = i % ATTNS_HD;
            uint ak = k_base + kj;
            uint gi = kv_base + ak * ATTNS_HD + dj;

            if (ATTNS_SPLIT_BF16 && !KV_BF16) {
                float val = (ak < k_end) ? kv_fp32(v_cache, gi) : 0.0f;
                bfloat vhi = bfloat(val);
                kv_hi[kj * ATTNS_HDS + dj] = vhi;
                kv_lo[kj * ATTNS_HDS + dj] = bfloat(val - float(vhi));
            } else {
                kv_hi[kj * ATTNS_HDS + dj] = (ak < k_end)
                    ? kv_attns(v_cache, gi) : bfloat(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- O[TDh] += P x V  (bf16 MMA, fp32 accum) ---
        for (uint tk = 0; tk < ATTNS_TK; ++tk) {
            float s0 = S_frag[tk].thread_elements()[0];
            float s1 = S_frag[tk].thread_elements()[1];

            simdgroup_matrix<bfloat, 8, 8> P_hi;
            P_hi.thread_elements()[0] = bfloat(s0);
            P_hi.thread_elements()[1] = bfloat(s1);

            for (uint td = 0; td < ATTNS_TDh; ++td) {
                simdgroup_matrix<bfloat, 8, 8> V_hi;
                simdgroup_load(V_hi,
                               kv_hi + tk * 8u * ATTNS_HDS + td * 8u,
                               ATTNS_HDS, ulong2(0, 0), /*transpose=*/false);
                simdgroup_multiply_accumulate(O_frags[td], P_hi, V_hi, O_frags[td]);

                if (ATTNS_SPLIT_BF16 && !KV_BF16) {
                    // O += P_hi * V_lo
                    simdgroup_matrix<bfloat, 8, 8> V_lo;
                    simdgroup_load(V_lo,
                                   kv_lo + tk * 8u * ATTNS_HDS + td * 8u,
                                   ATTNS_HDS, ulong2(0, 0), /*transpose=*/false);
                    simdgroup_multiply_accumulate(O_frags[td], P_hi, V_lo, O_frags[td]);
                }
            }

            if (ATTNS_SPLIT_BF16) {
                // O += P_lo * V_hi  (and P_lo * V_lo is 2nd order — skip)
                simdgroup_matrix<bfloat, 8, 8> P_lo;
                P_lo.thread_elements()[0] = bfloat(s0 - float(P_hi.thread_elements()[0]));
                P_lo.thread_elements()[1] = bfloat(s1 - float(P_hi.thread_elements()[1]));

                for (uint td = 0; td < ATTNS_TDh; ++td) {
                    simdgroup_matrix<bfloat, 8, 8> V_hi;
                    simdgroup_load(V_hi,
                                   kv_hi + tk * 8u * ATTNS_HDS + td * 8u,
                                   ATTNS_HDS, ulong2(0, 0), /*transpose=*/false);
                    simdgroup_multiply_accumulate(O_frags[td], P_lo, V_hi, O_frags[td]);
                }
            }
        }
    } // end K-tile loop

    // ----------------------------------------------------------------
    // Epilogue: normalize + optional sigmoid gate + write o_out
    // ----------------------------------------------------------------
    if (!q_valid) return;

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    uint out_stride = hq * ATTNS_HD;
    uint o_base_row = lq * out_stride + h * ATTNS_HD;

    for (uint td = 0; td < ATTNS_TDh; ++td) {
        float v0 = O_frags[td].thread_elements()[0] * inv_l;
        float v1 = O_frags[td].thread_elements()[1] * inv_l;
        uint o_base = o_base_row + td * 8u + fn;
        if (ATTNS_FUSE_GATE) {
            v0 *= 1.0f / (1.0f + exp(-gate_in[o_base]));
            v1 *= 1.0f / (1.0f + exp(-gate_in[o_base + 1u]));
        }
        o_out[o_base]      = v0;
        o_out[o_base + 1u] = v1;
    }
}
