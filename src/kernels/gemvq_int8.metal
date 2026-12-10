/*
 * gemvq_int8.metal — MLX-affine int8 group-64 GEMV kernels for Qwen3.5-0.8B.
 *
 * Weight format: MLX affine int8, group_size=64.
 *   W_q  : [N, K//4]  uint32  (4 uint8 packed little-endian per uint32)
 *   scales: [N, K//64] half   (per-group scale  = (w_max - w_min) / 255)
 *   biases: [N, K//64] half   (per-group bias   = w_min)
 *   dequant: w_f = float(w_uint8) * scale + bias   (w_uint8 ∈ [0, 255])
 *
 * Function-constant index range: 40–47 (non-overlapping with gemvf.metal 20–27)
 *
 * Third-party notice: dot-product loop structure inspired by
 *   llama.cpp kernel_mul_mv_q8_0_f32_impl (ggml/src/ggml-metal/kernels/mul_mv.metal)
 *   MIT License — Copyright (c) 2023-2026 ggml-org contributors.
 *   Adapted for MLX affine g64 format; original sign-bit trick not used (uint8 path).
 * See THIRD_PARTY_NOTICES.md.
 *
 * ABI (Buffers):
 *   buffer(0)  : device const uint*   W0_q      [N0, K//4]
 *   buffer(1)  : device const float*  x         [B, K]      fp32 input
 *   buffer(2)  : device const uint16* norm_w    [K]         bf16 norm weight
 *   buffer(3)  : device       float*  y         [B, N_total]
 *   buffer(4..10): N0, N1, N2, N3, N_total, K, B  (same as gemvf_bf16)
 *   buffer(11) : device const half*   W0_scales  [N0, K//64]
 *   buffer(12) : device const half*   W0_biases  [N0, K//64]
 *   buffer(13) : device const uint*   W1_q       [N1, K//4]
 *   buffer(14) : device const half*   W1_scales  [N1, K//64]
 *   buffer(15) : device const half*   W1_biases  [N1, K//64]
 *   buffer(16) : device const uint*   W2_q       [N2, K//4]
 *   buffer(17) : device const half*   W2_scales  [N2, K//64]
 *   buffer(18) : device const half*   W2_biases  [N2, K//64]
 *   buffer(19) : device const uint*   W3_q       [N3, K//4]
 *   buffer(20) : device const half*   W3_scales  [N3, K//64]
 *   buffer(21) : device const half*   W3_biases  [N3, K//64]
 *
 * Function constants:
 *   40 (int)  GEMVQ_INPUT_MODE      0=PLAIN, 1=RMSNORM
 *   41 (bool) GEMVQ_ACCUMULATE
 *   42 (int)  GEMVQ_N_SEGS          1..4
 *   43 (int)  GEMVQ_ROWS_PER_TG
 *   44 (bool) GEMVQ_FUSE_SWIGLU_OUT (uses W0=gate, W1=up)
 *   45 (bool) GEMVQ_BATCH_IN_TG     (optional, default=false)
 *
 * Dispatch (dispatch_threadgroups=True):
 *   grid = (ceil(N_total / GEMVQ_ROWS_PER_TG) [* B if !BATCH_IN_TG], 1, 1)
 *   threadgroup = (GEMVQ_ROWS_PER_TG * 32, 1, 1)
 *
 * Constraint: K must be a multiple of 128 (all Qwen3.5-0.8B linear layers satisfy this).
 */
#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ── Function constants ─────────────────────────────────────────────────────
constant int  GEMVQ_INPUT_MODE      [[function_constant(40)]]; // 0=PLAIN 1=RMSNORM
constant bool GEMVQ_ACCUMULATE      [[function_constant(41)]];
constant int  GEMVQ_N_SEGS          [[function_constant(42)]]; // 1..4
constant int  GEMVQ_ROWS_PER_TG     [[function_constant(43)]];
constant bool GEMVQ_FUSE_SWIGLU_OUT [[function_constant(44)]];
constant bool _gemvq_bit_fc         [[function_constant(45)]];
constant bool GEMVQ_BATCH_IN_TG =
    is_function_constant_defined(_gemvq_bit_fc) && _gemvq_bit_fc;

constant constexpr int  GEMVQ_MODE_PLAIN   = 0;
constant constexpr int  GEMVQ_MODE_RMSNORM = 1;
constant constexpr float GEMVQ_RN_EPS      = 1e-6f;

// ── Segment selector: pick (W_q, scales, biases) base pointers for row n ──
struct Q8Row {
    device const uint* wq;
    device const half* sc;
    device const half* bi;
    uint local_row;
};

inline Q8Row gemvq_select_seg(
    uint n, uint N0, uint N1, uint N2,
    device const uint* W0_q, device const half* W0_sc, device const half* W0_bi,
    device const uint* W1_q, device const half* W1_sc, device const half* W1_bi,
    device const uint* W2_q, device const half* W2_sc, device const half* W2_bi,
    device const uint* W3_q, device const half* W3_sc, device const half* W3_bi,
    int n_segs)
{
    Q8Row r;
    uint N01 = N0 + N1, N012 = N0 + N1 + N2;
    if (n < N0) {
        r.wq = W0_q; r.sc = W0_sc; r.bi = W0_bi; r.local_row = n;
    } else if (n_segs >= 2 && n < N01) {
        r.wq = W1_q; r.sc = W1_sc; r.bi = W1_bi; r.local_row = n - N0;
    } else if (n_segs >= 3 && n < N012) {
        r.wq = W2_q; r.sc = W2_sc; r.bi = W2_bi; r.local_row = n - N01;
    } else {
        r.wq = W3_q; r.sc = W3_sc; r.bi = W3_bi; r.local_row = n - N012;
    }
    return r;
}

// ── Core q8 dot: x from TG memory (RMSNORM path) ──────────────────────────
// K must be a multiple of 128 (2 groups per 128-element step).
inline float gemvq_dot_tg(
    device const uint*       W_q,
    device const half*       W_scales,
    device const half*       W_biases,
    uint n_row, uint K,
    threadgroup const float* tg_x,
    uint simd_lane)
{
    float acc = 0.0f;
    uint Kd4 = K >> 2u;   // K//4
    uint G   = K >> 6u;   // K//64
    uint row_wq = n_row * Kd4;
    uint row_g  = n_row * G;
    for (uint s = 0u; s < (K >> 7u); s++) {           // K/128 steps
        uint packed = W_q[row_wq + s * 32u + simd_lane];
        uint g_idx  = row_g + s * 2u + (simd_lane >> 4u);
        float sc = float(W_scales[g_idx]);
        float bi = float(W_biases[g_idx]);
        float w0 = float( packed        & 0xFFu) * sc + bi;
        float w1 = float((packed >>  8u) & 0xFFu) * sc + bi;
        float w2 = float((packed >> 16u) & 0xFFu) * sc + bi;
        float w3 = float((packed >> 24u) & 0xFFu) * sc + bi;
        uint xb  = s * 128u + simd_lane * 4u;
        acc = fma(w0, tg_x[xb],   acc);
        acc = fma(w1, tg_x[xb+1u], acc);
        acc = fma(w2, tg_x[xb+2u], acc);
        acc = fma(w3, tg_x[xb+3u], acc);
    }
    return simd_sum(acc);
}

// ── Core q8 dot: x from device memory (PLAIN path) ────────────────────────
inline float gemvq_dot_plain(
    device const uint*  W_q,
    device const half*  W_scales,
    device const half*  W_biases,
    uint n_row, uint K,
    device const float* x_row,
    uint simd_lane)
{
    float acc = 0.0f;
    uint Kd4 = K >> 2u;
    uint G   = K >> 6u;
    uint row_wq = n_row * Kd4;
    uint row_g  = n_row * G;
    for (uint s = 0u; s < (K >> 7u); s++) {
        uint packed = W_q[row_wq + s * 32u + simd_lane];
        uint g_idx  = row_g + s * 2u + (simd_lane >> 4u);
        float sc = float(W_scales[g_idx]);
        float bi = float(W_biases[g_idx]);
        float w0 = float( packed        & 0xFFu) * sc + bi;
        float w1 = float((packed >>  8u) & 0xFFu) * sc + bi;
        float w2 = float((packed >> 16u) & 0xFFu) * sc + bi;
        float w3 = float((packed >> 24u) & 0xFFu) * sc + bi;
        uint xb  = s * 128u + simd_lane * 4u;
        acc = fma(w0, x_row[xb],   acc);
        acc = fma(w1, x_row[xb+1u], acc);
        acc = fma(w2, x_row[xb+2u], acc);
        acc = fma(w3, x_row[xb+3u], acc);
    }
    return simd_sum(acc);
}

// ── Paired q8 dot: gate + up together (FUSE_SWIGLU_OUT, TG path) ──────────
inline void gemvq_dot_paired(
    device const uint* W_gate_q,  device const half* W_gate_sc, device const half* W_gate_bi,
    device const uint* W_up_q,    device const half* W_up_sc,   device const half* W_up_bi,
    uint n_row, uint K,
    threadgroup const float* tg_x,
    uint simd_lane,
    thread float& gate_out, thread float& up_out)
{
    float g_acc = 0.0f, u_acc = 0.0f;
    uint Kd4 = K >> 2u, G = K >> 6u;
    uint row_wq = n_row * Kd4, row_g = n_row * G;
    for (uint s = 0u; s < (K >> 7u); s++) {
        uint pg = W_gate_q[row_wq + s * 32u + simd_lane];
        uint pu = W_up_q  [row_wq + s * 32u + simd_lane];
        uint gi = row_g + s * 2u + (simd_lane >> 4u);
        float gs = float(W_gate_sc[gi]), gb = float(W_gate_bi[gi]);
        float us = float(W_up_sc[gi]),   ub = float(W_up_bi[gi]);
        uint xb = s * 128u + simd_lane * 4u;
        for (uint d = 0u; d < 4u; d++) {
            float xv = tg_x[xb + d];
            uint sh = d * 8u;
            g_acc = fma(float((pg >> sh) & 0xFFu) * gs + gb, xv, g_acc);
            u_acc = fma(float((pu >> sh) & 0xFFu) * us + ub, xv, u_acc);
        }
    }
    gate_out = simd_sum(g_acc);
    up_out   = simd_sum(u_acc);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1  —  gemvq_int8  (all decode modes)
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemvq_int8(
    device const uint*      W0_q      [[buffer(0)]],
    device const float*     x         [[buffer(1)]],
    device const uint16_t*  norm_w    [[buffer(2)]],
    device       float*     y         [[buffer(3)]],
    constant     uint&      N0        [[buffer(4)]],
    constant     uint&      N1        [[buffer(5)]],
    constant     uint&      N2        [[buffer(6)]],
    constant     uint&      N3        [[buffer(7)]],
    constant     uint&      N_total   [[buffer(8)]],
    constant     uint&      K         [[buffer(9)]],
    constant     uint&      B         [[buffer(10)]],
    device const half*      W0_scales [[buffer(11)]],
    device const half*      W0_biases [[buffer(12)]],
    device const uint*      W1_q      [[buffer(13)]],
    device const half*      W1_scales [[buffer(14)]],
    device const half*      W1_biases [[buffer(15)]],
    device const uint*      W2_q      [[buffer(16)]],
    device const half*      W2_scales [[buffer(17)]],
    device const half*      W2_biases [[buffer(18)]],
    device const uint*      W3_q      [[buffer(19)]],
    device const half*      W3_scales [[buffer(20)]],
    device const half*      W3_biases [[buffer(21)]],
    threadgroup  float*     tg_buf    [[threadgroup(0)]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    uint rows_per_tg = (uint)GEMVQ_ROWS_PER_TG;
    uint n_tgs_per_batch = (N_total + rows_per_tg - 1u) / rows_per_tg;

    uint b, n_start, b_hi;
    if (GEMVQ_BATCH_IN_TG) {
        b = 0u; n_start = tg_id * rows_per_tg; b_hi = B;
        if (GEMVQ_INPUT_MODE == GEMVQ_MODE_PLAIN && n_start >= N_total) return;
    } else {
        b = tg_id / n_tgs_per_batch;
        n_start = (tg_id % n_tgs_per_batch) * rows_per_tg;
        b_hi = b + 1u;
        if (b >= B) return;
    }

    // ── Phase 1: RMSNORM — normalize x into TG memory ─────────────────────
    if (GEMVQ_INPUT_MODE == GEMVQ_MODE_RMSNORM) {
        uint rpt = rows_per_tg;
        for (uint bb = b; bb < b_hi; bb++) {
            threadgroup float* tg_xn   = tg_buf;              // [K]
            threadgroup float* sg_sums = tg_buf + K;          // [rpt]
            threadgroup float* inv_rms = tg_buf + K + rpt;    // [1]
            device const float* x_row = x + bb * K;

            if (n_start >= N_total) {
                // Out-of-range TG still participates in barriers
                sg_sums[simd_id] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) { inv_rms[0] = 1.0f; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = tid; k < K; k += rows_per_tg * 32u)
                    tg_xn[k] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            // Sum of squares
            float ss = 0.0f;
            for (uint k = tid; k < K; k += rows_per_tg * 32u)
                ss = fma(x_row[k], x_row[k], ss);
            ss = simd_sum(ss);
            if (simd_lane == 0) sg_sums[simd_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float total = 0.0f;
                for (uint sg = 0u; sg < rpt; sg++) total += sg_sums[sg];
                inv_rms[0] = rsqrt(total / float(K) + GEMVQ_RN_EPS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float irms = inv_rms[0];
            for (uint k = tid; k < K; k += rows_per_tg * 32u)
                tg_xn[k] = x_row[k] * irms * (1.0f + bf16_to_f32_bits(norm_w[k]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ── Phase 2: GEMV ───────────────────────────────────────────
            for (uint row_off = 0u; row_off < rows_per_tg; row_off++) {
                uint n = n_start + row_off;
                if (n >= N_total) continue;
                if (simd_id != row_off) continue;

                Q8Row seg = gemvq_select_seg(
                    n, N0, N1, N2,
                    W0_q, W0_scales, W0_biases,
                    W1_q, W1_scales, W1_biases,
                    W2_q, W2_scales, W2_biases,
                    W3_q, W3_scales, W3_biases,
                    GEMVQ_N_SEGS);

                float result;
                if (GEMVQ_FUSE_SWIGLU_OUT) {
                    float g_out, u_out;
                    gemvq_dot_paired(
                        W0_q, W0_scales, W0_biases,
                        W1_q, W1_scales, W1_biases,
                        seg.local_row, K, tg_buf, simd_lane, g_out, u_out);
                    float gate = g_out;
                    result = (gate / (1.0f + exp(-gate))) * u_out;  // SiLU(gate) * up
                } else {
                    result = gemvq_dot_tg(
                        seg.wq, seg.sc, seg.bi,
                        seg.local_row, K, tg_buf, simd_lane);
                }
                if (simd_lane == 0) {
                    uint out_idx = bb * N_total + n;
                    if (GEMVQ_ACCUMULATE)
                        y[out_idx] += result;
                    else
                        y[out_idx] = result;
                }
            }
            if (bb + 1u < b_hi)
                threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // ── PLAIN mode (no TG caching) ─────────────────────────────────────────
    for (uint bb = b; bb < b_hi; bb++) {
        device const float* x_row = x + bb * K;
        for (uint row_off = 0u; row_off < rows_per_tg; row_off++) {
            uint n = n_start + row_off;
            if (n >= N_total) continue;
            if (simd_id != row_off) continue;

            Q8Row seg = gemvq_select_seg(
                n, N0, N1, N2,
                W0_q, W0_scales, W0_biases,
                W1_q, W1_scales, W1_biases,
                W2_q, W2_scales, W2_biases,
                W3_q, W3_scales, W3_biases,
                GEMVQ_N_SEGS);

            float result;
            if (GEMVQ_FUSE_SWIGLU_OUT) {
                float g_out, u_out;
                // Paired plain path
                float g_acc = 0.0f, u_acc = 0.0f;
                uint lr = seg.local_row, Kd4 = K>>2u, G = K>>6u;
                uint row_wq = lr*Kd4, row_g = lr*G;
                for (uint s = 0u; s < (K>>7u); s++) {
                    uint pg = W0_q[row_wq + s*32u + simd_lane];
                    uint pu = W1_q[row_wq + s*32u + simd_lane];
                    uint gi = row_g + s*2u + (simd_lane>>4u);
                    float gs = float(W0_scales[gi]), gb = float(W0_biases[gi]);
                    float us = float(W1_scales[gi]), ub = float(W1_biases[gi]);
                    uint xb = s*128u + simd_lane*4u;
                    for (uint d = 0u; d < 4u; d++) {
                        float xv = x_row[xb+d];
                        uint sh = d*8u;
                        g_acc = fma(float((pg>>sh)&0xFFu)*gs+gb, xv, g_acc);
                        u_acc = fma(float((pu>>sh)&0xFFu)*us+ub, xv, u_acc);
                    }
                }
                g_out = simd_sum(g_acc); u_out = simd_sum(u_acc);
                float gate = g_out;
                result = (gate / (1.0f + exp(-gate))) * u_out;
            } else {
                result = gemvq_dot_plain(
                    seg.wq, seg.sc, seg.bi,
                    seg.local_row, K, x_row, simd_lane);
            }
            if (simd_lane == 0) {
                uint out_idx = bb * N_total + n;
                if (GEMVQ_ACCUMULATE)
                    y[out_idx] += result;
                else
                    y[out_idx] = result;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 2  —  gemvq_lmhead_argmax
// Fuses final RMSNorm + q8 LM-head GEMV + per-TG argmax.
// Same ABI as gemvf_lmhead_argmax but W is int8-packed.
// Uses GEMVQ_ROWS_PER_TG (FC 43) for rpt; FC 46 for EMIT_LOGITS.
// ═══════════════════════════════════════════════════════════════════════════
constant bool GEMVQ_EMIT_LOGITS [[function_constant(46)]];  // lmhead only

kernel void gemvq_lmhead_argmax(
    device const uint*     W_q        [[buffer(0)]],  // [N_vocab, K//4]
    device const float*    x          [[buffer(1)]],  // [K]
    device const uint16_t* norm_w     [[buffer(2)]],  // [K] bf16
    device       float*    part_vals  [[buffer(3)]],  // [N_TG]
    device       uint*     part_idxs  [[buffer(4)]],  // [N_TG]
    device       float*    logits     [[buffer(5)]],  // [N_vocab] (optional)
    constant     uint&     N_vocab    [[buffer(6)]],
    constant     uint&     K          [[buffer(7)]],
    constant     uint&     N_TG       [[buffer(8)]],
    device const half*     W_scales   [[buffer(9)]],  // [N_vocab, K//64]
    device const half*     W_biases   [[buffer(10)]], // [N_vocab, K//64]
    threadgroup  float*    tg_buf     [[threadgroup(0)]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    uint rpt = (uint)GEMVQ_ROWS_PER_TG;  // FC 43, same as main kernel
    // TG memory layout: [K] x_norm, [rpt] sg_sums, [1] inv_rms,
    //                   [rpt] dot_vals, [rpt] dot_idxs
    threadgroup float* tg_xn    = tg_buf;
    threadgroup float* sg_sums  = tg_buf + K;
    threadgroup float* inv_rms  = tg_buf + K + rpt;
    threadgroup float* dot_vals = tg_buf + K + rpt + 1u;
    threadgroup uint*  dot_idxs = reinterpret_cast<threadgroup uint*>(dot_vals + rpt);

    // RMSNorm
    float ss = 0.0f;
    for (uint k = tid; k < K; k += rpt * 32u)
        ss = fma(x[k], x[k], ss);
    ss = simd_sum(ss);
    if (simd_lane == 0) sg_sums[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint sg = 0u; sg < rpt; sg++) total += sg_sums[sg];
        inv_rms[0] = rsqrt(total / float(K) + GEMVQ_RN_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float irms = inv_rms[0];
    for (uint k = tid; k < K; k += rpt * 32u)
        tg_xn[k] = x[k] * irms * (1.0f + bf16_to_f32_bits(norm_w[k]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // GEMV + per-simdgroup argmax
    uint n_start = tg_id * rpt;
    float best_val = -INFINITY;
    uint  best_idx = 0u;
    for (uint row_off = 0u; row_off < rpt; row_off++) {
        uint n = n_start + row_off;
        if (n >= N_vocab) continue;
        if (simd_id != row_off) continue;
        float dot = gemvq_dot_tg(W_q, W_scales, W_biases, n, K, tg_xn, simd_lane);
        if (simd_lane == 0) {
            if (GEMVQ_EMIT_LOGITS) logits[n] = dot;
            if (dot > best_val || n == n_start) { best_val = dot; best_idx = n; }
        }
    }
    if (simd_lane == 0) {
        dot_vals[simd_id] = best_val;
        dot_idxs[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce across simdgroups in this TG
    if (tid == 0) {
        float tv = dot_vals[0]; uint ti = dot_idxs[0];
        for (uint sg = 1u; sg < rpt; sg++) {
            if (dot_vals[sg] > tv) { tv = dot_vals[sg]; ti = dot_idxs[sg]; }
        }
        part_vals[tg_id] = tv;
        part_idxs[tg_id] = ti;
    }
}
