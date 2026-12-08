/*
 * gdnf.metal — Fused GDN decode kernel for Qwen3.5-0.8B.
 * MSL 3.1, -fno-fast-math
 *
 * gdnf_decode: Fuses conv1d + SiLU + gating + l2norm q/k + q-scale +
 *              delta-rule recurrence + gated RMSNorm into ONE kernel per
 *              GDN layer per decode call (T = 1..4 tokens).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * PROJECTION BUFFER LAYOUT (input, produced by the GEMV agent)
 * ═══════════════════════════════════════════════════════════════════════════
 *   Row stride = 8224 floats per token.
 *   Cols  0 .. 6143  : qkv (layout: [q|k|v], each 2048 channels)
 *   Cols  6144 .. 8191: z   (gate for gated RMSNorm, 2048 channels)
 *   Cols  8192 .. 8207: b   (for beta = sigmoid(b), 16 heads)
 *   Cols  8208 .. 8223: a   (for g = -exp(A_log)*softplus(a+dt_bias), 16 heads)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * BUFFER ABI
 * ═══════════════════════════════════════════════════════════════════════════
 *   0 : device const float*  proj_buf   [T, 8224]      input rows (see above)
 *   1 : device const float*  conv_w     [6144, 4]      depthwise conv weights
 *   2 : device const float*  A_log      [H=16]         float32 always
 *   3 : device const float*  dt_bias    [H=16]         float32 always
 *   4 : device const float*  norm_w     [DV=128]       gated-RMSNorm weight (ones-init)
 *   5 : device       float*  conv_state [6144, 3]      conv KV-1 history (read+write)
 *   6 : device       float*  gdn_state  [H, DK, DV]   recurrent state fp32 (read+write)
 *   7 : device       float*  out_buf    [T, H*DV=2048] gated-norm output (write)
 *   8 : constant     uint&   T_len                     1..4
 *   9 : device       float*  step_states[T-1,H,DK,DV] recurrent snapshots (or dummy 1-elem)
 *  10 : device       float*  step_conv  [T-1,6144,3]   conv snapshots     (or dummy 1-elem)
 *
 * Function constants (same index space as gdn.metal — use fresh indices 10+):
 *   FC(0)  : int   GDN_H_V  = 16   (shared with gdn.metal)
 *   FC(1)  : int   GDN_DK   = 128
 *   FC(2)  : int   GDN_DV   = 128
 *   FC(10) : bool  GDNF_SAVE_STEP_STATES = false
 *
 * Grid / threadgroup
 *   grid        = (H=16, 1, 1)   dispatch_threadgroups = true
 *   threadgroup = (DV=128, 1, 1)
 *   threadgroup_memory[0] = (3*DK + 2) * sizeof(float) = 1544 bytes
 *     tg[0  .. DK-1]  : scratch / sq accumulation (simd partial sums, 4 slots used)
 *     tg[DK .. 2DK-1] : k_norm[DK]
 *     tg[2DK..3DK-1]  : q_norm[DK]
 *     tg[3DK]         : g_val     (broadcast from thread 0)
 *     tg[3DK+1]       : beta_val  (broadcast from thread 0)
 *
 * Performance notes
 *   • Fuses 4 v0 kernels → 1; eliminates 3 kernel-launch overheads and 3
 *     intermediate fp32 buffer read-write cycles.
 *   • Uses simd_sum for threadgroup reductions: 1 barrier per reduction
 *     vs v0's 7-barrier tree → 7 barriers/step total vs v0 ~18.
 *   • State S_col[128] in registers; on M3 Pro this may partially spill to
 *     the GPU's register-spill cache (L2), which is still much faster than
 *     writing/reading intermediate global buffers.
 *   • State bandwidth: 1 MiB read + 1 MiB write per layer call regardless
 *     of T (registers held across T steps, written back once).
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ── Function constants (declared at file scope) ──────────────────────────────
// Indices 0-2 must match gdn.metal (they are compiled as separate TUs and
// linked into the same metallib, so the same FC indices map to the same
// specialisation constants in every kernel that uses them).
constant int  GDN_H_V [[function_constant(0)]];
constant int  GDN_DK  [[function_constant(1)]];
constant int  GDN_DV  [[function_constant(2)]];
constant bool GDNF_SAVE_STEP_STATES [[function_constant(10)]];

// ─────────────────────────────────────────────────────────────────────────────
// gdnf_decode
// ─────────────────────────────────────────────────────────────────────────────
kernel void gdnf_decode(
    device  const float*  proj_buf    [[buffer(0)]],
    device  const float*  conv_w      [[buffer(1)]],
    device  const float*  A_log       [[buffer(2)]],
    device  const float*  dt_bias     [[buffer(3)]],
    device  const float*  norm_w      [[buffer(4)]],
    device        float*  conv_state  [[buffer(5)]],
    device        float*  gdn_state   [[buffer(6)]],
    device        float*  out_buf     [[buffer(7)]],
    constant      uint&   T_len       [[buffer(8)]],
    device        float*  step_states [[buffer(9)]],
    device        float*  step_conv   [[buffer(10)]],
    threadgroup   float*  tg_mem      [[threadgroup(0)]],
    uint h [[threadgroup_position_in_grid]],
    uint j [[thread_position_in_threadgroup]])
{
    const uint H  = (uint)GDN_H_V;   // 16
    const uint DK = (uint)GDN_DK;    // 128
    const uint DV = (uint)GDN_DV;    // 128

    // Threadgroup memory sub-arrays
    threadgroup float* scratch  = tg_mem;             // [DK] – 4 slots used for simd sums
    threadgroup float* tg_knorm = tg_mem + DK;         // [DK]
    threadgroup float* tg_qnorm = tg_mem + 2u * DK;   // [DK]
    threadgroup float* tg_gbeta = tg_mem + 3u * DK;   // [2]  tg_gbeta[0]=g, [1]=beta

    // ── Conv channel indices (3 channels per thread) ──────────────────────
    const uint q_ch = h * DK + j;             // 0..2047
    const uint k_ch = H * DK + h * DK + j;    // 2048..4095
    const uint v_ch = 2u * H * DK + h * DV + j; // 4096..6143

    // ── Load conv weights ─────────────────────────────────────────────────
    const float cq_w0 = conv_w[q_ch * 4u + 0u];
    const float cq_w1 = conv_w[q_ch * 4u + 1u];
    const float cq_w2 = conv_w[q_ch * 4u + 2u];
    const float cq_w3 = conv_w[q_ch * 4u + 3u];
    const float ck_w0 = conv_w[k_ch * 4u + 0u];
    const float ck_w1 = conv_w[k_ch * 4u + 1u];
    const float ck_w2 = conv_w[k_ch * 4u + 2u];
    const float ck_w3 = conv_w[k_ch * 4u + 3u];
    const float cv_w0 = conv_w[v_ch * 4u + 0u];
    const float cv_w1 = conv_w[v_ch * 4u + 1u];
    const float cv_w2 = conv_w[v_ch * 4u + 2u];
    const float cv_w3 = conv_w[v_ch * 4u + 3u];

    // ── Load conv state (window of last K-1=3 inputs) ─────────────────────
    float cq_wa = conv_state[q_ch * 3u + 0u];
    float cq_wb = conv_state[q_ch * 3u + 1u];
    float cq_wc = conv_state[q_ch * 3u + 2u];
    float ck_wa = conv_state[k_ch * 3u + 0u];
    float ck_wb = conv_state[k_ch * 3u + 1u];
    float ck_wc = conv_state[k_ch * 3u + 2u];
    float cv_wa = conv_state[v_ch * 3u + 0u];
    float cv_wb = conv_state[v_ch * 3u + 1u];
    float cv_wc = conv_state[v_ch * 3u + 2u];

    // ── Load recurrent state column S[h, :, j] ───────────────────────────
    const uint state_base = h * DK * DV;
    float S_col[128];   // S[h, dk, j] for dk=0..DK-1; may partially spill
    for (uint dk = 0u; dk < DK; dk++) {
        S_col[dk] = gdn_state[state_base + dk * DV + j];
    }

    // ── Per-head scalars ──────────────────────────────────────────────────
    const float A_log_h   = A_log[h];
    const float dt_bias_h = dt_bias[h];
    const float nw_j      = norm_w[j];

    const uint ROW = 8224u;  // 6144 + 2048 + 16 + 16
    const uint T   = T_len;

    // ── Simdgroup info for 1-barrier reductions ───────────────────────────
    const uint sg_id = j / 32u;
    const uint lane  = j % 32u;

    // ════════════════════════════════════════════════════════════════════════
    // Per-token loop
    // ════════════════════════════════════════════════════════════════════════
    for (uint t = 0u; t < T; t++) {
        const uint rb = t * ROW;

        // ── 1. Causal conv1d + SiLU ───────────────────────────────────────
        const float xq = proj_buf[rb + q_ch];
        const float xk = proj_buf[rb + k_ch];
        const float xv = proj_buf[rb + v_ch];

        float yq = cq_w0*cq_wa + cq_w1*cq_wb + cq_w2*cq_wc + cq_w3*xq;
        yq = yq * (1.0f / (1.0f + exp(-yq)));
        cq_wa = cq_wb; cq_wb = cq_wc; cq_wc = xq;

        float yk = ck_w0*ck_wa + ck_w1*ck_wb + ck_w2*ck_wc + ck_w3*xk;
        yk = yk * (1.0f / (1.0f + exp(-yk)));
        ck_wa = ck_wb; ck_wb = ck_wc; ck_wc = xk;

        float yv = cv_w0*cv_wa + cv_w1*cv_wb + cv_w2*cv_wc + cv_w3*xv;
        yv = yv * (1.0f / (1.0f + exp(-yv)));
        cv_wa = cv_wb; cv_wb = cv_wc; cv_wc = xv;

        // ── 2. Gating: g and beta (thread 0 computes, all threads read) ───
        // barrier(1 of 7): sync tg_gbeta write
        if (j == 0u) {
            const float a_h = proj_buf[rb + 8208u + h];
            const float b_h = proj_buf[rb + 8192u + h];
            const float sp_arg = a_h + dt_bias_h;
            const float sp_val = (sp_arg > 20.0f) ? sp_arg : log(1.0f + exp(sp_arg));
            tg_gbeta[0] = -exp(A_log_h) * sp_val;
            tg_gbeta[1] = 1.0f / (1.0f + exp(-b_h));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 1
        const float g_t    = tg_gbeta[0];
        const float beta_t = tg_gbeta[1];

        // ── 3. L2-norm of k (sum not mean, simd_sum → 1 barrier) ──────────
        {
            float partial = simd_sum(yk * yk);
            if (lane == 0u) scratch[sg_id] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 2
        const float inv_k = rsqrt(scratch[0] + scratch[1] + scratch[2] + scratch[3] + 1e-6f);
        tg_knorm[j] = yk * inv_k;

        // ── 4. L2-norm of q (combined with 1/sqrt(DK) scale) ──────────────
        {
            float partial = simd_sum(yq * yq);
            if (lane == 0u) scratch[sg_id] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 3
        const float inv_q = rsqrt(scratch[0] + scratch[1] + scratch[2] + scratch[3] + 1e-6f)
                          * rsqrt((float)DK);
        tg_qnorm[j] = yq * inv_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 4: sync knorm + qnorm

        // ── 5. Delta-rule recurrence ──────────────────────────────────────
        const float decay = exp(g_t);

        float kv_mem_j = 0.0f;
        for (uint dk = 0u; dk < DK; dk++) {
            S_col[dk] *= decay;
            kv_mem_j += S_col[dk] * tg_knorm[dk];
        }
        const float delta_j = (yv - kv_mem_j) * beta_t;

        float o_j = 0.0f;
        for (uint dk = 0u; dk < DK; dk++) {
            S_col[dk] += tg_knorm[dk] * delta_j;
            o_j += S_col[dk] * tg_qnorm[dk];
        }

        // ── 6. SAVE_STEP_STATES snapshot after consuming token t ──────────
        if (GDNF_SAVE_STEP_STATES && t < T - 1u) {
            const uint snap_base = t * H * DK * DV + h * DK * DV;
            for (uint dk = 0u; dk < DK; dk++) {
                step_states[snap_base + dk * DV + j] = S_col[dk];
            }
            const uint csnap = t * 6144u * 3u;
            step_conv[csnap + q_ch * 3u + 0u] = cq_wa;
            step_conv[csnap + q_ch * 3u + 1u] = cq_wb;
            step_conv[csnap + q_ch * 3u + 2u] = cq_wc;
            step_conv[csnap + k_ch * 3u + 0u] = ck_wa;
            step_conv[csnap + k_ch * 3u + 1u] = ck_wb;
            step_conv[csnap + k_ch * 3u + 2u] = ck_wc;
            step_conv[csnap + v_ch * 3u + 0u] = cv_wa;
            step_conv[csnap + v_ch * 3u + 1u] = cv_wb;
            step_conv[csnap + v_ch * 3u + 2u] = cv_wc;
        }

        // ── 7. Gated RMSNorm: mean(o^2) → inv_rms ────────────────────────
        {
            float partial = simd_sum(o_j * o_j);
            if (lane == 0u) scratch[sg_id] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 5
        const float mean_sq = (scratch[0] + scratch[1] + scratch[2] + scratch[3]) / (float)DV;
        const float inv_rms = rsqrt(mean_sq + 1e-6f);

        const float z_j    = proj_buf[rb + 6144u + h * DV + j];
        const float silu_z = z_j * (1.0f / (1.0f + exp(-z_j)));

        out_buf[t * (H * DV) + h * DV + j] = nw_j * (o_j * inv_rms) * silu_z;
        // barriers 6-7 are the simd_sum barriers for the next token's k/q norms
        // (the last token doesn't need them, but the loop structure keeps count consistent)
    }

    // ── Write back conv state ──────────────────────────────────────────────
    conv_state[q_ch * 3u + 0u] = cq_wa;
    conv_state[q_ch * 3u + 1u] = cq_wb;
    conv_state[q_ch * 3u + 2u] = cq_wc;
    conv_state[k_ch * 3u + 0u] = ck_wa;
    conv_state[k_ch * 3u + 1u] = ck_wb;
    conv_state[k_ch * 3u + 2u] = ck_wc;
    conv_state[v_ch * 3u + 0u] = cv_wa;
    conv_state[v_ch * 3u + 1u] = cv_wb;
    conv_state[v_ch * 3u + 2u] = cv_wc;

    // ── Write back recurrent state column ─────────────────────────────────
    for (uint dk = 0u; dk < DK; dk++) {
        gdn_state[state_base + dk * DV + j] = S_col[dk];
    }
}
