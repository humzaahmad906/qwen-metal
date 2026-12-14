/*
 * gemvq2_int8.metal — Optimised int8 GEMV:
 *   • scale/bias-factoring  (MLX qmv_fast_impl, MIT License, Apple Inc. 2023-2024)
 *   • 2 uint32 packs per lane per step (256-element blocks)
 *   • TG-cached x for RMSNORM mode (barrier already needed for normalisation)
 *   • PLAIN mode: x read directly from device (GPU L1 cache amortises re-reads
 *     across the 8 simdgroups in a TG for free — adding a barrier here hurts)
 *
 * See THIRD_PARTY_NOTICES.md for the MLX attribution.
 *
 * === ABI: forward-pass owner must change exactly one thing ===
 *   Kernel name:        "gemvq2_int8"      (was "gemvq_int8")
 *   threadgroup size:   (rpt*32, 1, 1)     UNCHANGED
 *   grid:               (ceil(N/rpt)*B, 1) UNCHANGED
 *   threadgroup(0) mem:
 *     PLAIN mode:       4 bytes            UNCHANGED
 *     RMSNORM mode:     (K+rpt+1)*4 bytes  UNCHANGED
 * Buffer layout (0–21) and function constants (40–46) IDENTICAL to gemvq_int8.
 *
 * gemvq2_lmhead_argmax: replaces gemvq_lmhead_argmax.
 *   threadgroup=(64,1,1), grid=(ceil(N_vocab/8),1,1),
 *   threadgroup(0)=(K+7)*4 bytes.
 *   Buffer layout identical (buffers 0-10).
 * ================================================================
 */
#include <metal_stdlib>
#include "common.h"
using namespace metal;

constant int  GEMVQ_INPUT_MODE      [[function_constant(40)]];
constant bool GEMVQ_ACCUMULATE      [[function_constant(41)]];
constant int  GEMVQ_N_SEGS          [[function_constant(42)]];
constant int  GEMVQ_ROWS_PER_TG     [[function_constant(43)]];
constant bool GEMVQ_FUSE_SWIGLU_OUT [[function_constant(44)]];
constant bool _gemvq2_bit_fc        [[function_constant(45)]];
constant bool GEMVQ2_BATCH_IN_TG =
    is_function_constant_defined(_gemvq2_bit_fc) && _gemvq2_bit_fc;

constant constexpr int   GEMVQ_MODE_RMSNORM = 1;
constant constexpr float GEMVQ2_RN_EPS      = 1e-6f;

// ── Segment selector ─────────────────────────────────────────────────────────
struct Q8Row2 {
    device const uint* wq;
    device const half* sc;
    device const half* bi;
    uint local_row;
};
inline Q8Row2 gemvq2_seg(
    uint n, uint N0, uint N1, uint N2,
    device const uint* W0q, device const half* W0s, device const half* W0b,
    device const uint* W1q, device const half* W1s, device const half* W1b,
    device const uint* W2q, device const half* W2s, device const half* W2b,
    device const uint* W3q, device const half* W3s, device const half* W3b,
    int ns)
{
    Q8Row2 r; uint N01=N0+N1, N012=N01+N2;
    if (n<N0)              {r.wq=W0q;r.sc=W0s;r.bi=W0b;r.local_row=n;}
    else if(ns>=2&&n<N01)  {r.wq=W1q;r.sc=W1s;r.bi=W1b;r.local_row=n-N0;}
    else if(ns>=3&&n<N012) {r.wq=W2q;r.sc=W2s;r.bi=W2b;r.local_row=n-N01;}
    else                   {r.wq=W3q;r.sc=W3s;r.bi=W3b;r.local_row=n-N012;}
    return r;
}

// ── scale/bias-factored 8-element dot ────────────────────────────────────────
// dot(x, q*scale+bias) = scale*dot(x,q) + bias*sum(x)
// p0,p1 = two packed uint32 (8 uint8 weights), xs = sum(x0..x7)
inline float gemvq2_dot8(
    uint p0, uint p1,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float xs, float sc, float bi)
{
    float a = float( p0        & 0xFFu)*x0 + float((p0>> 8u)&0xFFu)*x1
            + float((p0>>16u)  & 0xFFu)*x2 + float((p0>>24u)&0xFFu)*x3
            + float( p1        & 0xFFu)*x4 + float((p1>> 8u)&0xFFu)*x5
            + float((p1>>16u)  & 0xFFu)*x6 + float((p1>>24u)&0xFFu)*x7;
    return fma(sc, a, bi * xs);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1 — gemvq2_int8
// ABI identical to gemvq_int8 except kernel name.
// RMSNORM: TG-cached normalised x (barrier already needed for norm stats).
// PLAIN: direct device reads — GPU L1 cache handles re-use; no barrier added.
// Both modes: scale/bias factoring + 256-element blocks (2 packs/lane/step).
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemvq2_int8(
    device const uint*     W0_q      [[buffer(0)]],
    device const float*    x         [[buffer(1)]],
    device const uint16_t* norm_w    [[buffer(2)]],
    device       float*    y         [[buffer(3)]],
    constant     uint&     N0        [[buffer(4)]],
    constant     uint&     N1        [[buffer(5)]],
    constant     uint&     N2        [[buffer(6)]],
    constant     uint&     N3        [[buffer(7)]],
    constant     uint&     N_total   [[buffer(8)]],
    constant     uint&     K         [[buffer(9)]],
    constant     uint&     B         [[buffer(10)]],
    device const half*     W0_scales [[buffer(11)]],
    device const half*     W0_biases [[buffer(12)]],
    device const uint*     W1_q      [[buffer(13)]],
    device const half*     W1_scales [[buffer(14)]],
    device const half*     W1_biases [[buffer(15)]],
    device const uint*     W2_q      [[buffer(16)]],
    device const half*     W2_scales [[buffer(17)]],
    device const half*     W2_biases [[buffer(18)]],
    device const uint*     W3_q      [[buffer(19)]],
    device const half*     W3_scales [[buffer(20)]],
    device const half*     W3_biases [[buffer(21)]],
    threadgroup  float*    tg_buf    [[threadgroup(0)]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    uint rpt = (uint)GEMVQ_ROWS_PER_TG;
    uint n_tgs_per_batch = (N_total + rpt - 1u) / rpt;
    uint b, n_start;
    if (GEMVQ2_BATCH_IN_TG) {
        b = 0u; n_start = tg_id * rpt;
    } else {
        b = tg_id / n_tgs_per_batch;
        n_start = (tg_id % n_tgs_per_batch) * rpt;
        if (b >= B) return;
    }

    uint Kd4 = K >> 2u, G = K >> 6u;
    uint b_hi = GEMVQ2_BATCH_IN_TG ? B : b + 1u;

    if (GEMVQ_INPUT_MODE == GEMVQ_MODE_RMSNORM) {
        // ── RMSNORM path: TG-cached normalised x ───────────────────────────
        // TG memory: [0..K-1] tg_xn, [K..K+rpt-1] sg_sums, [K+rpt] inv_rms
        threadgroup float* tg_xn   = tg_buf;
        threadgroup float* sg_sums = tg_buf + K;
        threadgroup float* inv_rms = tg_buf + K + rpt;

        for (uint bb = b; bb < b_hi; bb++) {
            device const float* x_row = x + bb * K;
            bool in_range = (n_start < N_total);

            float ss = 0.0f;
            if (in_range)
                for (uint k = tid; k < K; k += rpt*32u) ss = fma(x_row[k], x_row[k], ss);
            ss = simd_sum(ss);
            if (simd_lane == 0) sg_sums[simd_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                float total = 0.0f;
                for (uint sg = 0u; sg < rpt; sg++) total += sg_sums[sg];
                inv_rms[0] = rsqrt(total / float(K) + GEMVQ2_RN_EPS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float irms = inv_rms[0];
            if (in_range)
                for (uint k = tid; k < K; k += rpt*32u)
                    tg_xn[k] = x_row[k] * irms * (1.0f + bf16_to_f32_bits(norm_w[k]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint n = n_start + simd_id;
            if (n < N_total) {
                Q8Row2 seg = gemvq2_seg(n, N0, N1, N2,
                    W0_q,W0_scales,W0_biases, W1_q,W1_scales,W1_biases,
                    W2_q,W2_scales,W2_biases, W3_q,W3_scales,W3_biases, GEMVQ_N_SEGS);
                uint lr = seg.local_row;

                if (GEMVQ_FUSE_SWIGLU_OUT) {
                    float gres = 0.0f, ures = 0.0f;
                    for (uint k = 0u; k < K; k += 256u) {
                        uint xb = k + simd_lane * 8u;
                        float x0=tg_xn[xb],x1=tg_xn[xb+1u],x2=tg_xn[xb+2u],x3=tg_xn[xb+3u];
                        float x4=tg_xn[xb+4u],x5=tg_xn[xb+5u],x6=tg_xn[xb+6u],x7=tg_xn[xb+7u];
                        float xs = x0+x1+x2+x3+x4+x5+x6+x7;
                        uint gi = lr*G + (k>>6u) + (simd_lane>>3u);
                        uint wb = lr*Kd4 + (k>>2u) + simd_lane*2u;
                        gres += gemvq2_dot8(W0_q[wb],W0_q[wb+1u],
                            x0,x1,x2,x3,x4,x5,x6,x7,xs,
                            float(W0_scales[gi]),float(W0_biases[gi]));
                        ures += gemvq2_dot8(W1_q[wb],W1_q[wb+1u],
                            x0,x1,x2,x3,x4,x5,x6,x7,xs,
                            float(W1_scales[gi]),float(W1_biases[gi]));
                    }
                    float g = simd_sum(gres), u = simd_sum(ures);
                    if (simd_lane == 0) {
                        uint oi = bb*N_total + n;
                        float h = (g / (1.0f + exp(-g))) * u;
                        if (GEMVQ_ACCUMULATE) y[oi] += h; else y[oi] = h;
                    }
                } else {
                    float res = 0.0f;
                    for (uint k = 0u; k < K; k += 256u) {
                        uint xb = k + simd_lane * 8u;
                        float x0=tg_xn[xb],x1=tg_xn[xb+1u],x2=tg_xn[xb+2u],x3=tg_xn[xb+3u];
                        float x4=tg_xn[xb+4u],x5=tg_xn[xb+5u],x6=tg_xn[xb+6u],x7=tg_xn[xb+7u];
                        float xs = x0+x1+x2+x3+x4+x5+x6+x7;
                        uint gi = lr*G + (k>>6u) + (simd_lane>>3u);
                        uint wb = lr*Kd4 + (k>>2u) + simd_lane*2u;
                        res += gemvq2_dot8(seg.wq[wb], seg.wq[wb+1u],
                            x0,x1,x2,x3,x4,x5,x6,x7, xs,
                            float(seg.sc[gi]), float(seg.bi[gi]));
                    }
                    float dot = simd_sum(res);
                    if (simd_lane == 0) {
                        uint oi = bb*N_total + n;
                        if (GEMVQ_ACCUMULATE) y[oi] += dot; else y[oi] = dot;
                    }
                }
            }
            if (bb + 1u < b_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

    } else {
        // ── PLAIN path: direct device reads, no barrier ─────────────────────
        // GPU L1 cache (~32KB on M3) fits K=1024-3584 floats (4-14KB) and
        // amortises the x re-reads across all simdgroups in the TG for free.
        // Adding a TG barrier here stalls the pipeline and hurts throughput.
        // tg_buf not used; caller passes 4 bytes (same as gemvq_int8 PLAIN).
        for (uint bb = b; bb < b_hi; bb++) {
            device const float* x_row = x + bb * K;
            uint n = n_start + simd_id;
            if (n >= N_total) continue;

            Q8Row2 seg = gemvq2_seg(n, N0, N1, N2,
                W0_q,W0_scales,W0_biases, W1_q,W1_scales,W1_biases,
                W2_q,W2_scales,W2_biases, W3_q,W3_scales,W3_biases, GEMVQ_N_SEGS);
            uint lr = seg.local_row;

            if (GEMVQ_FUSE_SWIGLU_OUT) {
                float gres = 0.0f, ures = 0.0f;
                for (uint k = 0u; k < K; k += 256u) {
                    uint xb = k + simd_lane * 8u;
                    float x0=x_row[xb],x1=x_row[xb+1u],x2=x_row[xb+2u],x3=x_row[xb+3u];
                    float x4=x_row[xb+4u],x5=x_row[xb+5u],x6=x_row[xb+6u],x7=x_row[xb+7u];
                    float xs = x0+x1+x2+x3+x4+x5+x6+x7;
                    uint gi = lr*G + (k>>6u) + (simd_lane>>3u);
                    uint wb = lr*Kd4 + (k>>2u) + simd_lane*2u;
                    gres += gemvq2_dot8(W0_q[wb],W0_q[wb+1u],
                        x0,x1,x2,x3,x4,x5,x6,x7,xs,
                        float(W0_scales[gi]),float(W0_biases[gi]));
                    ures += gemvq2_dot8(W1_q[wb],W1_q[wb+1u],
                        x0,x1,x2,x3,x4,x5,x6,x7,xs,
                        float(W1_scales[gi]),float(W1_biases[gi]));
                }
                float g = simd_sum(gres), u = simd_sum(ures);
                if (simd_lane == 0) {
                    uint oi = bb*N_total + n;
                    float h = (g / (1.0f + exp(-g))) * u;
                    if (GEMVQ_ACCUMULATE) y[oi] += h; else y[oi] = h;
                }
            } else {
                float res = 0.0f;
                for (uint k = 0u; k < K; k += 256u) {
                    uint xb = k + simd_lane * 8u;
                    float x0=x_row[xb],x1=x_row[xb+1u],x2=x_row[xb+2u],x3=x_row[xb+3u];
                    float x4=x_row[xb+4u],x5=x_row[xb+5u],x6=x_row[xb+6u],x7=x_row[xb+7u];
                    float xs = x0+x1+x2+x3+x4+x5+x6+x7;
                    uint gi = lr*G + (k>>6u) + (simd_lane>>3u);
                    uint wb = lr*Kd4 + (k>>2u) + simd_lane*2u;
                    res += gemvq2_dot8(seg.wq[wb], seg.wq[wb+1u],
                        x0,x1,x2,x3,x4,x5,x6,x7, xs,
                        float(seg.sc[gi]), float(seg.bi[gi]));
                }
                float dot = simd_sum(res);
                if (simd_lane == 0) {
                    uint oi = bb*N_total + n;
                    if (GEMVQ_ACCUMULATE) y[oi] += dot; else y[oi] = dot;
                }
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 2 — gemvq2_lmhead_argmax
// Replaces gemvq_lmhead_argmax with scale/bias factoring + 256-element blocks.
// N_vocab is large (248320) → 2 simdgroups/TG still gives >62K simdgroups.
// threadgroup=(64,1,1), grid=(ceil(N_vocab/8),1,1), threadgroup(0)=(K+7)*4.
// Buffer layout identical to gemvq_lmhead_argmax (buffers 0-10).
// ═══════════════════════════════════════════════════════════════════════════
constant bool GEMVQ2_EMIT_LOGITS [[function_constant(46)]];
constant constexpr uint GEMVQ2L_RPS = 8u;   // rows per simdgroup (2 simds × 8 = 16/TG)

kernel void gemvq2_lmhead_argmax(
    device const uint*     W_q       [[buffer(0)]],
    device const float*    x         [[buffer(1)]],
    device const uint16_t* norm_w    [[buffer(2)]],
    device       float*    part_vals [[buffer(3)]],
    device       uint*     part_idxs [[buffer(4)]],
    device       float*    logits    [[buffer(5)]],
    constant     uint&     N_vocab   [[buffer(6)]],
    constant     uint&     K         [[buffer(7)]],
    constant     uint&     N_TG      [[buffer(8)]],
    device const half*     W_scales  [[buffer(9)]],
    device const half*     W_biases  [[buffer(10)]],
    threadgroup  float*    tg_buf    [[threadgroup(0)]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    // TG layout: [0..K-1] xn, [K,K+1] sg_sums, [K+2] inv_rms,
    //            [K+3,K+4] best_vals, [K+5,K+6] best_idxs (uint32 recast)
    threadgroup float* tg_xn   = tg_buf;
    threadgroup float* sg_sums = tg_buf + K;
    threadgroup float* inv_rms = tg_buf + K + 2u;
    threadgroup float* tg_bv   = tg_buf + K + 3u;
    threadgroup uint*  tg_bi   = reinterpret_cast<threadgroup uint*>(tg_bv + 2u);

    // RMSNorm: 2 simdgroups × 32 threads = 64 threads cooperate
    float ss = 0.0f;
    for (uint k = tid; k < K; k += 64u) ss = fma(x[k], x[k], ss);
    ss = simd_sum(ss);
    if (simd_lane == 0) sg_sums[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) inv_rms[0] = rsqrt((sg_sums[0]+sg_sums[1])/float(K) + GEMVQ2_RN_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float irms = inv_rms[0];
    for (uint k = tid; k < K; k += 64u)
        tg_xn[k] = x[k] * irms * (1.0f + bf16_to_f32_bits(norm_w[k]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 rows/simdgroup with scale/bias factoring + 2 packs/lane/step
    uint sg_start = tg_id * (2u * GEMVQ2L_RPS) + simd_id * GEMVQ2L_RPS;
    uint Kd4 = K >> 2u, G = K >> 6u;

    float res[GEMVQ2L_RPS] = {0,0,0,0};
    for (uint k = 0u; k < K; k += 256u) {
        uint xb = k + simd_lane * 8u;
        float x0=tg_xn[xb],x1=tg_xn[xb+1u],x2=tg_xn[xb+2u],x3=tg_xn[xb+3u];
        float x4=tg_xn[xb+4u],x5=tg_xn[xb+5u],x6=tg_xn[xb+6u],x7=tg_xn[xb+7u];
        float xs = x0+x1+x2+x3+x4+x5+x6+x7;
        for (uint r = 0u; r < GEMVQ2L_RPS; r++) {
            uint n = sg_start + r;
            if (n >= N_vocab) continue;
            uint gi = n*G + (k>>6u) + (simd_lane>>3u);
            uint wb = n*Kd4 + (k>>2u) + simd_lane*2u;
            res[r] += gemvq2_dot8(W_q[wb], W_q[wb+1u],
                x0,x1,x2,x3,x4,x5,x6,x7, xs,
                float(W_scales[gi]), float(W_biases[gi]));
        }
    }

    // Per-simdgroup argmax over GEMVQ2L_RPS rows
    float best_val = -INFINITY;
    uint  best_idx = sg_start;
    for (uint r = 0u; r < GEMVQ2L_RPS; r++) {
        uint n = sg_start + r;
        if (n >= N_vocab) continue;
        float dot = simd_sum(res[r]);
        if (simd_lane == 0) {
            if (GEMVQ2_EMIT_LOGITS) logits[n] = dot;
            if (dot > best_val) { best_val = dot; best_idx = n; }
        }
    }
    if (simd_lane == 0) { tg_bv[simd_id] = best_val; tg_bi[simd_id] = best_idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = tg_bv[0]; uint i = tg_bi[0];
        if (tg_bv[1] > v) { v = tg_bv[1]; i = tg_bi[1]; }
        part_vals[tg_id] = v;
        part_idxs[tg_id] = i;
    }
}
