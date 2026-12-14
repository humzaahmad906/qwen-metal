/*
 * attns_mfa.metal — MFA-style prefill attention, head_dim=256, M3 Pro.
 *
 * Design derived from metal-flash-attention (Philip Turner, MIT).
 * See THIRD_PARTY_NOTICES.md for the full credit notice.
 *
 * Key parameters (M3, HD=256):
 *   BQ   = 16   parallelization (Q rows per TG)
 *   BK   = 128  traversal (KV tokens per step)
 *   DBLK = 32   D-block (outer head-dim step)
 *   WM   = 2    simdgroups per TG → 64 threads
 *
 * MMA precision: fp32 (MMA throughput identical for bf16/fp32 on M3).
 *   Q  : loaded from device (bf16 plain, fp32 split), fp32 register fragments.
 *   K/V: staged as bf16 in TGSM (half bandwidth vs fp32), promoted to fp32
 *        register fragments before MMA.
 *   S, O: fp32 throughout.
 *
 * Register budget per thread (no Q cache; Q device-direct per d-step):
 *   S_sram[16] fp32  = 32 fp32 = 128 bytes
 *   O_sram[32] fp32  = 64 fp32 = 256 bytes
 *   Temporaries      = ~16 fp32 =  64 bytes
 *   Total            ≈ 448 bytes  (< 512 bytes register file)
 *
 * TGSM (single [[threadgroup(0)]] allocation, 10240 bytes):
 *   KV_smem [128×40] bfloat @ offset 0  — K and V slices share this region.
 *
 * Grid  : (ceil(T_new/16), HQ, 1)
 * TGroup: (64, 1, 1)
 *
 * Function constants (identical slots to attns_steel_prefill):
 *   FC 27 = MFA_FUSE_GATE
 *   FC 28 = MFA_SPLIT_BF16  (false: Q buf = bfloat*; true: Q buf = float*)
 *   FC200 = align_Q  (T_new % 16 == 0)
 *   FC201 = align_K  ((pos0+T_new) % 128 == 0)
 *
 * Buffer ABI (same slots as attns_steel_prefill):
 *   0: Q buf (bfloat* plain | float* split), head-first [HQ, T_new, HD]
 *   1: K_cache bfloat [HK, capacity, HD]
 *   2: V_cache bfloat [HK, capacity, HD]
 *   3: gate_in float  [HQ, T_new, HD]
 *   4: O_out   float  [HQ, T_new, HD]
 *   5: T_new   uint
 *   6: pos0    uint
 *   7: capacity uint
 *   8: gqa_factor uint
 */

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "common.h"
using namespace metal;

constant bool MFA_FUSE_GATE   [[function_constant(27)]];
constant bool MFA_SPLIT_BF16  [[function_constant(28)]];
constant bool align_Q_mfa     [[function_constant(200)]];
constant bool align_K_mfa     [[function_constant(201)]];

#define MFA_BQ    16u
#define MFA_BK   128u
#define MFA_HD   256u
#define MFA_DBLK  32u
#define MFA_WM     2u

// TGSM stride (D-block + 8 padding for bank-conflict avoidance)
static constant constexpr uint M_LDKV = MFA_DBLK + 8u;   // 40 bfloats

// Derived counts
static constant constexpr uint MFA_TK = MFA_BK / 8u;    // 16 K fragments per simdgroup
static constant constexpr uint MFA_TD = MFA_HD / 8u;    // 32 D fragments total


// ===========================================================================
[[kernel, max_total_threads_per_threadgroup(MFA_WM * 32)]]
void attns_mfa_prefill(
    const device uchar*  Q_buf      [[buffer(0)]],
    const device bfloat* K_cache    [[buffer(1)]],
    const device bfloat* V_cache    [[buffer(2)]],
    const device float*  gate_in    [[buffer(3)]],
    device float*        O_out      [[buffer(4)]],
    constant uint&       T_new      [[buffer(5)]],
    constant uint&       pos0       [[buffer(6)]],
    constant uint&       capacity   [[buffer(7)]],
    constant uint&       gqa_factor [[buffer(8)]],
    threadgroup bfloat*  tg_buf     [[threadgroup(0)]],   // 10240 bytes = KV_smem only
    uint simd_lane_id  [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid          [[threadgroup_position_in_grid]])
{
    uint q_block = tid.x;
    uint h_q     = tid.y;
    uint h_k     = h_q / gqa_factor;

    if (q_block * MFA_BQ >= T_new) return;

    // ---- TGSM: KV slice only ----
    threadgroup bfloat* KV_smem = tg_buf;   // 128×40 bfloat elements

    // ---- simdgroup thread coordinate ----
    // fm: row within 8×8 MMA tile (0..7), fn: col pair (0, 2, 4, 6)
    uint qid = simd_lane_id / 4u;
    uint fm  = (qid & 4u) + ((simd_lane_id / 2u) % 4u);
    uint fn  = (qid & 2u) * 2u + (simd_lane_id % 2u) * 2u;

    // This simdgroup covers Q rows [tm..tm+7]
    uint tm          = simd_group_id * 8u;
    uint q_row_local = tm + fm;
    uint q_row_abs   = q_block * MFA_BQ + q_row_local;
    bool q_valid     = (q_row_abs < T_new);

    // All-thread index (0..63)
    uint thread_id = simd_group_id * 32u + simd_lane_id;

    // ---- K/V cache pointers ----
    const device bfloat* K_base = K_cache + h_k * capacity * MFA_HD;
    const device bfloat* V_base = V_cache + h_k * capacity * MFA_HD;

    // ---- Q device pointer ----
    const device bfloat* Q_bf16_dev = reinterpret_cast<const device bfloat*>(Q_buf)
        + h_q * T_new * MFA_HD;
    const device float*  Q_fp32_dev = reinterpret_cast<const device float*>(Q_buf)
        + h_q * T_new * MFA_HD;

    const float scale = 1.0f / sqrt(float(MFA_HD));

    // ---- online softmax state ----
    float m_val = -INFINITY;
    float l_val = 0.0f;

    // ---- O accumulator (fp32 fragments, persists across KB tiles) ----
    simdgroup_matrix<float, 8, 8> O_sram[MFA_TD];
    for (uint td = 0; td < MFA_TD; ++td) {
        O_sram[td].thread_elements()[0] = 0.0f;
        O_sram[td].thread_elements()[1] = 0.0f;
    }

    // ---- causal tile limit ----
    uint kL       = pos0 + T_new;
    uint q_max    = q_block * MFA_BQ + MFA_BQ + pos0;
    uint kb_total = (kL    + MFA_BK - 1u) / MFA_BK;
    uint kb_caus  = (q_max + MFA_BK - 1u) / MFA_BK;
    uint kb_lim   = min(kb_caus, kb_total);

    // ---- main traversal loop ----
    for (uint kb = 0; kb < kb_lim; ++kb) {
        uint k_base_abs = kb * MFA_BK;
        uint k_end      = min(k_base_abs + MFA_BK, kL);
        uint k_rows     = k_end - k_base_abs;

        // ---- score accumulator (fp32) ----
        simdgroup_matrix<float, 8, 8> S_sram[MFA_TK];
        for (uint tk = 0; tk < MFA_TK; ++tk) {
            S_sram[tk].thread_elements()[0] = 0.0f;
            S_sram[tk].thread_elements()[1] = 0.0f;
        }

        // ============================================================
        // D-blocked QK^T  (fp32 MMA: Q fp32 × K promoted-fp32)
        // For each D-block: load K slice into KV_smem (bf16),
        // promote to fp32 register fragments, MMA into S_sram.
        // ============================================================
        for (uint d_outer = 0; d_outer < MFA_HD; d_outer += MFA_DBLK) {

            // ---- load K slice [BK × DBLK] into KV_smem ----
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = thread_id; i < MFA_BK * MFA_DBLK; i += 64u) {
                uint krow = i / MFA_DBLK;
                uint dcol = i % MFA_DBLK;
                uint kabs = k_base_abs + krow;
                KV_smem[krow * M_LDKV + dcol] =
                    (krow < k_rows) ? K_base[kabs * MFA_HD + d_outer + dcol] : bfloat(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ---- MMA: S += Q × K^T (fp32) ----
            for (uint d = 0; d < MFA_DBLK; d += 8u) {

                // Q fragment (fp32): load from device, apply scale
                float q0, q1;
                if (MFA_SPLIT_BF16) {
                    q0 = q_valid ? Q_fp32_dev[q_row_abs * MFA_HD + d_outer + d + fn]      * scale : 0.0f;
                    q1 = q_valid ? Q_fp32_dev[q_row_abs * MFA_HD + d_outer + d + fn + 1u] * scale : 0.0f;
                } else {
                    q0 = q_valid ? float(Q_bf16_dev[q_row_abs * MFA_HD + d_outer + d + fn])      * scale : 0.0f;
                    q1 = q_valid ? float(Q_bf16_dev[q_row_abs * MFA_HD + d_outer + d + fn + 1u]) * scale : 0.0f;
                }
                simdgroup_matrix<float, 8, 8> Q_hi;
                Q_hi.thread_elements()[0] = q0;
                Q_hi.thread_elements()[1] = q1;

                // K fragment: load bf16 from TGSM, promote to fp32
                for (uint tk = 0; tk < MFA_TK; ++tk) {
                    simdgroup_matrix<bfloat, 8, 8> K_bf;
                    simdgroup_load(K_bf,
                                   KV_smem + tk * 8u * M_LDKV + d,
                                   M_LDKV, ulong2(0, 0), /*transpose=*/true);
                    simdgroup_matrix<float, 8, 8> K_f;
                    K_f.thread_elements()[0] = float(K_bf.thread_elements()[0]);
                    K_f.thread_elements()[1] = float(K_bf.thread_elements()[1]);
                    simdgroup_multiply_accumulate(S_sram[tk], Q_hi, K_f, S_sram[tk]);
                }
            }
        } // end D-block QK^T loop

        // ---- causal + length masking ----
        uint abs_q = q_block * MFA_BQ + q_row_local + pos0;
        for (uint tk = 0; tk < MFA_TK; ++tk) {
            uint ak0 = k_base_abs + tk * 8u + fn;
            uint ak1 = ak0 + 1u;
            if (ak0 > abs_q || ak0 >= k_end)
                S_sram[tk].thread_elements()[0] = -INFINITY;
            if (ak1 > abs_q || ak1 >= k_end)
                S_sram[tk].thread_elements()[1] = -INFINITY;
        }

        // ---- online softmax row reduction ----
        float row_max = -INFINITY;
        for (uint tk = 0; tk < MFA_TK; ++tk)
            row_max = max(row_max, max(S_sram[tk].thread_elements()[0],
                                       S_sram[tk].thread_elements()[1]));
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));

        float m_new = max(m_val, row_max);
        float alpha = (m_new > -INFINITY) ? exp(m_val - m_new) : 1.0f;
        m_val = m_new;
        l_val *= alpha;

        // Rescale O accumulator
        for (uint td = 0; td < MFA_TD; ++td) {
            O_sram[td].thread_elements()[0] *= alpha;
            O_sram[td].thread_elements()[1] *= alpha;
        }

        // Convert S → P (softmax weights), accumulate row sum
        float row_sum = 0.0f;
        for (uint tk = 0; tk < MFA_TK; ++tk) {
            float s0 = S_sram[tk].thread_elements()[0];
            float s1 = S_sram[tk].thread_elements()[1];
            float p0 = (s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            float p1 = (s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
            S_sram[tk].thread_elements()[0] = p0;
            S_sram[tk].thread_elements()[1] = p1;
            row_sum += p0 + p1;
        }
        row_sum += simd_shuffle_xor(row_sum, ushort(1));
        row_sum += simd_shuffle_xor(row_sum, ushort(8));
        l_val += row_sum;

        // ============================================================
        // D-blocked P·V  (fp32 MMA: P fp32 × V promoted-fp32)
        // ============================================================
        for (uint d_outer = 0; d_outer < MFA_HD; d_outer += MFA_DBLK) {

            // Load V slice [BK × DBLK] into KV_smem (bf16)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = thread_id; i < MFA_BK * MFA_DBLK; i += 64u) {
                uint krow = i / MFA_DBLK;
                uint dcol = i % MFA_DBLK;
                uint kabs = k_base_abs + krow;
                KV_smem[krow * M_LDKV + dcol] =
                    (krow < k_rows) ? V_base[kabs * MFA_HD + d_outer + dcol] : bfloat(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // O[d_outer..d_outer+DBLK] += P × V[d_outer..d_outer+DBLK]
            for (uint tk = 0; tk < MFA_TK; ++tk) {
                // P fragment directly from S_sram (already fp32)
                simdgroup_matrix<float, 8, 8> P_hi;
                P_hi.thread_elements()[0] = S_sram[tk].thread_elements()[0];
                P_hi.thread_elements()[1] = S_sram[tk].thread_elements()[1];

                for (uint d = 0; d < MFA_DBLK; d += 8u) {
                    uint td_g = (d_outer + d) / 8u;
                    // V fragment: load bf16 from TGSM, promote to fp32
                    simdgroup_matrix<bfloat, 8, 8> V_bf;
                    simdgroup_load(V_bf,
                                   KV_smem + tk * 8u * M_LDKV + d,
                                   M_LDKV, ulong2(0, 0), /*transpose=*/false);
                    simdgroup_matrix<float, 8, 8> V_f;
                    V_f.thread_elements()[0] = float(V_bf.thread_elements()[0]);
                    V_f.thread_elements()[1] = float(V_bf.thread_elements()[1]);
                    simdgroup_multiply_accumulate(O_sram[td_g], P_hi, V_f, O_sram[td_g]);
                }
            }
        } // end D-block PV loop

    } // end traversal loop

    // ---- epilogue: normalize + optional gate + write ----
    if (!q_valid) return;

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device float*       O_row = O_out   + h_q * T_new * MFA_HD + q_row_abs * MFA_HD;
    const device float* G_row = gate_in + h_q * T_new * MFA_HD + q_row_abs * MFA_HD;

    for (uint td = 0; td < MFA_TD; ++td) {
        float v0 = O_sram[td].thread_elements()[0] * inv_l;
        float v1 = O_sram[td].thread_elements()[1] * inv_l;
        uint d0 = td * 8u + fn;
        uint d1 = d0 + 1u;
        if (MFA_FUSE_GATE) {
            v0 *= 1.0f / (1.0f + exp(-G_row[d0]));
            v1 *= 1.0f / (1.0f + exp(-G_row[d1]));
        }
        O_row[d0] = v0;
        O_row[d1] = v1;
    }
}
