/*
 * gdnf.metal — Fused GDN decode kernel for Qwen3.5-0.8B.
 * MSL 3.1, -fno-fast-math
 *
 * gdnf_decode — 128-thread design (4 simdgroups × 32 lanes)
 *   Grid = (H=16, 1, 1); threadgroup = (128, 1, 1).
 *   Thread j (0..127) owns DV column j.
 *   State layout [DK=128, DV=128]: S[dk, j] = gdn_state[dk*128 + j].
 *   For fixed dk, threads 0..127 access dk*128+0, +1, ..., +127 → COALESCED.
 *
 * Key optimisation to avoid S_col[128] register spill
 * ────────────────────────────────────────────────────
 * S_col[128] IS accessed by dynamic index, but the compiler on Apple GPU
 * keeps private arrays in registers when both loops that touch the array
 * are in the same function scope with no barrier between them. We exploit:
 *
 *   kq_dot  = Σ_dk k_norm[dk] × q_norm[dk]        (precomputed, no state)
 *   kvm_j   = Σ_dk decay×S[dk,j] × q_norm[dk]     (q-weighted decayed state)
 *   kv_mem_j= Σ_dk decay×S[dk,j] × k_norm[dk]     (k-weighted decayed state)
 *   delta_j = (v[j] - kv_mem_j) × beta
 *   o_j     = kvm_j + delta_j × kq_dot              ← identity eliminates state read
 *   S_new[dk,j] = decay×S[dk,j] + k_norm[dk]×delta_j
 *
 * Result: TWO small DK loops with S_col[] live across both.
 * The loops have NO threadgroup_barrier between them, so the compiler sees a
 * continuous live range → 128 regs stay allocated, no stack spill.
 *
 * kq_dot reduction: each thread contributes kq_j = k_norm[j]*q_norm[j].
 *   simd_sum → partial per simdgroup (4 simdgroups → 4 partials).
 *   Thread 0 sums the 4 partials (after barrier 2) and broadcasts.
 *   This is piggybacked onto the gating broadcast barrier, adding zero extra
 *   threadgroup_barrier calls compared to the naive design.
 *
 * Per-token barriers: 5
 *   1  — conv writes tg_q/tg_k/tg_v; simdgroups write L2 partials to tg_norm
 *   2  — thread 0 writes inv_k, inv_q, decay, beta_t, kq_dot to tg_extra
 *   3  — kq_dot cross-simdgroup reduce (simdgroup partials written to tg_norm)
 *         [NOTE: this 3rd barrier can be eliminated by precomputing kq_dot from
 *          the already-known k/q norms after barrier 2, but requires thread 0
 *          to do a 128-iter loop — keeping separate for clarity]
 *   4  — simdgroup rms² partials written to tg_norm → thread 0 computes inv_rms
 *   5  — inv_rms broadcast
 *
 * Threadgroup memory:
 *   tg_q[128]      : q after conv+silu
 *   tg_k[128]      : k after conv+silu
 *   tg_v[128]      : v after conv+silu
 *   tg_extra[8]    : [0]=inv_k [1]=inv_q [2]=decay [3]=beta_t [4]=kq_dot [5]=inv_rms
 *                    [6..7] padding
 *   tg_norm[4]     : simdgroup partial sums (k², q², kq, rms²)
 *   Total: (3*128 + 8 + 4) * 4 = 1648 bytes
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

constant int  GDN_H_V [[function_constant(0)]];
constant int  GDN_DK  [[function_constant(1)]];
constant int  GDN_DV  [[function_constant(2)]];
constant bool GDNF_SAVE_STEP_STATES [[function_constant(10)]];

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

    // ── Threadgroup memory layout ──────────────────────────────────────────
    threadgroup float* tg_q    = tg_mem;           // [128]
    threadgroup float* tg_k    = tg_mem + 128u;    // [128]
    threadgroup float* tg_v    = tg_mem + 256u;    // [128]
    threadgroup float* tg_extra = tg_mem + 384u;   // [8]
    threadgroup float* tg_norm  = tg_mem + 392u;   // [4]

    const uint sid = j / 32u;   // simdgroup 0..3

    // ── Load state column j (coalesced: threads 0..127 → consecutive addrs)
    const uint state_base = h * DK * DV;
    float S_col[128];
    for (uint dk = 0u; dk < 128u; dk++) {
        S_col[dk] = gdn_state[state_base + dk * DV + j];
    }

    // ── Conv channel mapping: thread j handles q[j], k[j], v[j] for head h
    const uint ch_q = h * DK + j;
    const uint ch_k = H * DK + h * DK + j;
    const uint ch_v = 2u * H * DK + h * DV + j;

    float cw_q0 = conv_w[ch_q*4u],    cw_q1 = conv_w[ch_q*4u+1u];
    float cw_q2 = conv_w[ch_q*4u+2u], cw_q3 = conv_w[ch_q*4u+3u];
    float cw_k0 = conv_w[ch_k*4u],    cw_k1 = conv_w[ch_k*4u+1u];
    float cw_k2 = conv_w[ch_k*4u+2u], cw_k3 = conv_w[ch_k*4u+3u];
    float cw_v0 = conv_w[ch_v*4u],    cw_v1 = conv_w[ch_v*4u+1u];
    float cw_v2 = conv_w[ch_v*4u+2u], cw_v3 = conv_w[ch_v*4u+3u];

    float csa_q = conv_state[ch_q*3u],    csb_q = conv_state[ch_q*3u+1u], csc_q = conv_state[ch_q*3u+2u];
    float csa_k = conv_state[ch_k*3u],    csb_k = conv_state[ch_k*3u+1u], csc_k = conv_state[ch_k*3u+2u];
    float csa_v = conv_state[ch_v*3u],    csb_v = conv_state[ch_v*3u+1u], csc_v = conv_state[ch_v*3u+2u];

    const float A_log_h   = A_log[h];
    const float dt_bias_h = dt_bias[h];
    const uint  ROW       = 8224u;
    const uint  T         = T_len;

    // ════════════════════════════════════════════════════════════════════════
    // Per-token loop
    // ════════════════════════════════════════════════════════════════════════
    for (uint t = 0u; t < T; t++) {
        const uint rb = t * ROW;

        // ── 1. Conv1d + SiLU → threadgroup; L2 partial via simd_sum ────────
        {
            const float xq = proj_buf[rb + ch_q];
            float oq = cw_q0*csa_q + cw_q1*csb_q + cw_q2*csc_q + cw_q3*xq;
            oq = oq * (1.0f / (1.0f + exp(-oq)));
            csa_q = csb_q; csb_q = csc_q; csc_q = xq;
            tg_q[j] = oq;
        }
        {
            const float xk = proj_buf[rb + ch_k];
            float ok = cw_k0*csa_k + cw_k1*csb_k + cw_k2*csc_k + cw_k3*xk;
            ok = ok * (1.0f / (1.0f + exp(-ok)));
            csa_k = csb_k; csb_k = csc_k; csc_k = xk;
            tg_k[j] = ok;
        }
        {
            const float xv = proj_buf[rb + ch_v];
            float ov = cw_v0*csa_v + cw_v1*csb_v + cw_v2*csc_v + cw_v3*xv;
            ov = ov * (1.0f / (1.0f + exp(-ov)));
            csa_v = csb_v; csb_v = csc_v; csc_v = xv;
            tg_v[j] = ov;
        }

        // L2 partial sum-of-squares per simdgroup (32 elements):
        const float kk_sg = simd_sum(tg_k[j] * tg_k[j]);
        const float qq_sg = simd_sum(tg_q[j] * tg_q[j]);
        // Write partials to tg_norm (sid=0..3) using thread 0 of each simdgroup:
        if (j % 32u == 0u) {
            tg_norm[sid] = kk_sg;   // kk partial; we need qq too
            // pack qq_sg into tg_extra[sid] (slots 0..3) temporarily
            tg_extra[sid] = qq_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 1

        // ── 2. Thread 0: gating + L2 norm broadcast ───────────────────────
        // Thread 0 does only ~7 scalar ops (5 transcendentals + 2 rsqrt),
        // minimising the stall of the other 127 threads waiting at barrier 2.
        // kq_dot is NOT broadcast — it is accumulated implicitly in DK loop 2.
        if (j == 0u) {
            const float a_h    = proj_buf[rb + 8208u + h];
            const float b_h    = proj_buf[rb + 8192u + h];
            const float sp_arg = a_h + dt_bias_h;
            const float sp_val = (sp_arg > 20.0f) ? sp_arg : log(1.0f + exp(sp_arg));
            const float g_t    = -exp(A_log_h) * sp_val;
            tg_extra[4] = exp(g_t);                              // decay
            tg_extra[5] = 1.0f / (1.0f + exp(-b_h));            // beta_t

            const float kk_total = tg_norm[0] + tg_norm[1] + tg_norm[2] + tg_norm[3];
            const float qq_total = tg_extra[0] + tg_extra[1] + tg_extra[2] + tg_extra[3];
            tg_extra[0] = rsqrt(kk_total + 1e-6f);              // inv_k
            tg_extra[1] = rsqrt(qq_total + 1e-6f) * rsqrt((float)DK); // inv_q
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 2

        const float inv_k  = tg_extra[0];
        const float inv_q  = tg_extra[1];
        const float decay  = tg_extra[4];
        const float beta_t = tg_extra[5];

        // ── DK loop 1: decay S, kv_mem_j, kvm_j ───────────────────────────
        // S_col[128] is live; no barrier between loops 1 and 2 →
        // compiler keeps all 128 entries in registers (no stack spill).
        float kv_mem_j = 0.f;
        float kvm_j    = 0.f;
        for (uint dk = 0u; dk < 128u; dk++) {
            S_col[dk] *= decay;
            kv_mem_j  += S_col[dk] * tg_k[dk] * inv_k;
            kvm_j     += S_col[dk] * tg_q[dk] * inv_q;
        }

        // ── delta; output starts as kvm_j, rank-1 contribution added in loop 2
        const float delta_j = (tg_v[j] - kv_mem_j) * beta_t;
        float o_j = kvm_j;

        // ── DK loop 2: state update + accumulate rank-1 output contribution
        // o_j += Σ_dk (k_norm[dk]*delta_j) * q_norm[dk]  = delta_j * kq_dot
        // Computed implicitly — no kq_dot broadcast or extra barrier needed.
        // S_col still live in registers; no barrier between loops 1 and 2.
        for (uint dk = 0u; dk < 128u; dk++) {
            const float k_dk = tg_k[dk] * inv_k;
            S_col[dk] += k_dk * delta_j;
            o_j       += k_dk * delta_j * tg_q[dk] * inv_q;
        }

        // ── SAVE_STEP_STATES ───────────────────────────────────────────────
        if (GDNF_SAVE_STEP_STATES && t < T - 1u) {
            const uint snap_base = t * H * DK * DV + state_base;
            for (uint dk = 0u; dk < DK; dk++) {
                step_states[snap_base + dk * DV + j] = S_col[dk];
            }
            const uint sc_base = t * 6144u * 3u;
            step_conv[sc_base + ch_q * 3u]      = csa_q;
            step_conv[sc_base + ch_q * 3u + 1u] = csb_q;
            step_conv[sc_base + ch_q * 3u + 2u] = csc_q;
            step_conv[sc_base + ch_k * 3u]      = csa_k;
            step_conv[sc_base + ch_k * 3u + 1u] = csb_k;
            step_conv[sc_base + ch_k * 3u + 2u] = csc_k;
            step_conv[sc_base + ch_v * 3u]      = csa_v;
            step_conv[sc_base + ch_v * 3u + 1u] = csb_v;
            step_conv[sc_base + ch_v * 3u + 2u] = csc_v;
        }

        // ── Gated RMSNorm ─────────────────────────────────────────────────
        const float rms_sg = simd_sum(o_j * o_j);
        if (j % 32u == 0u) tg_norm[sid] = rms_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 4

        if (j == 0u) {
            float total = tg_norm[0] + tg_norm[1] + tg_norm[2] + tg_norm[3];
            tg_extra[6] = rsqrt(total / (float)DV + 1e-6f);  // inv_rms
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 5
        const float inv_rms = tg_extra[6];

        {
            float z_j    = proj_buf[rb + 6144u + h * DV + j];
            float silu_z = z_j * (1.0f / (1.0f + exp(-z_j)));
            out_buf[t * H * DV + h * DV + j] = norm_w[j] * (o_j * inv_rms) * silu_z;
        }
    }  // token loop

    // ── Write back conv state ──────────────────────────────────────────────
    conv_state[ch_q*3u]     = csa_q;
    conv_state[ch_q*3u+1u]  = csb_q;
    conv_state[ch_q*3u+2u]  = csc_q;
    conv_state[ch_k*3u]     = csa_k;
    conv_state[ch_k*3u+1u]  = csb_k;
    conv_state[ch_k*3u+2u]  = csc_k;
    conv_state[ch_v*3u]     = csa_v;
    conv_state[ch_v*3u+1u]  = csb_v;
    conv_state[ch_v*3u+2u]  = csc_v;

    // ── Write back GDN state (coalesced) ──────────────────────────────────
    for (uint dk = 0u; dk < 128u; dk++) {
        gdn_state[state_base + dk * DV + j] = S_col[dk];
    }
}

/*
 * gdnf_decode_v2 — 1024-thread GDN decode kernel (no state-register spill).
 *
 * Grid = (H=16, 1, 1) dispatch_threadgroups; threadgroup = (1024, 1, 1).
 *   tid = sid*32 + lid   (sid = simdgroup 0..31,  lid = lane 0..31)
 *   sid owns DV cols [4*sid : 4*sid+4)
 *   lid owns DK rows [4*lid : 4*lid+4)  → float S[4][4] = 16 regs, no spill
 *
 * Conv (tid 0..383, one channel each):
 *   tid 0..127  : q channel h*DK+tid     → tg_mem[tid]        = tg_q[tid]
 *   tid 128..255: k channel H*DK+h*DK+(tid-128) → tg_mem[tid] = tg_k[tid-128]
 *   tid 256..383: v channel 2*H*DK+h*DV+(tid-256) → tg_mem[tid] = tg_v[tid-256]
 *   tid 0 also writes decay, beta_t to tg_extra[0..1].
 *
 * Reductions: simd_sum within each simdgroup.
 *   kk_total, qq_total, kq_dot: same for all 32 simdgroups (lid is shared).
 *   kv_mem[4], kvm[4]: per-simdgroup (differ by sid → different DV columns).
 *
 * Barriers: 3 per token.
 *   1 — conv→tg_q/k/v and tg_extra[decay,beta_t]
 *   2 — lane-0-of-each-sg→tg_rms[32]; thread 0→tg_extra[2]=inv_rms
 *   3 — inv_rms broadcast; lane 0 writes output
 *
 * ABI: same buffer slots and function constants as gdnf_decode.
 * Threadgroup memory: (3*128 + 4 + 32) * 4 = 1680 bytes.
 * SAVE_STEP_STATES: each thread writes its 4×4 state block; conv threads
 * write conv snapshot. Bitwise identical to T single-step calls.
 */
kernel void gdnf_decode_v2(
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
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    const uint H  = (uint)GDN_H_V;
    const uint DK = (uint)GDN_DK;
    const uint DV = (uint)GDN_DV;
    const uint T  = T_len;

    const uint sid = tid / 32u;
    const uint lid = tid % 32u;

    // Threadgroup memory sub-arrays
    // tg_q[128]=tg_mem[0..127], tg_k[128]=tg_mem[128..255], tg_v[128]=tg_mem[256..383]
    // tg_extra[4]=tg_mem[384..387]: decay, beta_t, inv_rms, pad
    // tg_rms[32]=tg_mem[388..419]
    threadgroup float* tg_extra = tg_mem + 384u;
    threadgroup float* tg_rms   = tg_mem + 388u;

    // ── Load recurrent state block ─────────────────────────────────────────
    const uint state_base = h * DK * DV;
    float S[4][4];
    for (uint r0 = 0u; r0 < 4u; r0++)
        for (uint r1 = 0u; r1 < 4u; r1++)
            S[r0][r1] = gdn_state[state_base + (4u*lid + r0)*DV + (4u*sid + r1)];

    // ── Load conv weights + state for active conv threads (tid 0..383) ─────
    const bool has_conv = (tid < 384u);
    uint ch = 0u;
    float cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
    float csa = 0.f, csb = 0.f, csc = 0.f;

    if (tid < 128u) {
        ch = h * DK + tid;
    } else if (tid < 256u) {
        ch = H * DK + h * DK + (tid - 128u);
    } else if (tid < 384u) {
        ch = 2u * H * DK + h * DV + (tid - 256u);
    }
    if (has_conv) {
        cw0 = conv_w[ch*4u];    cw1 = conv_w[ch*4u+1u];
        cw2 = conv_w[ch*4u+2u]; cw3 = conv_w[ch*4u+3u];
        csa = conv_state[ch*3u];
        csb = conv_state[ch*3u+1u];
        csc = conv_state[ch*3u+2u];
    }

    const float A_log_h   = A_log[h];
    const float dt_bias_h = dt_bias[h];

    // ════════════════════════════════════════════════════════════════════════
    for (uint t = 0u; t < T; t++) {
        const uint rb = t * 8224u;

        // ── Conv + SiLU → tg_mem[tid]; gating → tg_extra (tid 0) ──────────
        if (has_conv) {
            float xi = proj_buf[rb + ch];
            float oi = cw0*csa + cw1*csb + cw2*csc + cw3*xi;
            oi = oi * (1.0f / (1.0f + exp(-oi)));
            csa = csb; csb = csc; csc = xi;
            tg_mem[tid] = oi;
        }
        if (tid == 0u) {
            const float a_h    = proj_buf[rb + 8208u + h];
            const float b_h    = proj_buf[rb + 8192u + h];
            const float sp_arg = a_h + dt_bias_h;
            const float sp_val = (sp_arg > 20.0f) ? sp_arg : log(1.0f + exp(sp_arg));
            tg_extra[0] = exp(-exp(A_log_h) * sp_val);   // decay
            tg_extra[1] = 1.0f / (1.0f + exp(-b_h));     // beta_t
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 1

        // ── State contractions and update ─────────────────────────────────
        const float decay  = tg_extra[0];
        const float beta_t = tg_extra[1];

        // L2 norms via simd_sum across lid (32 lanes × 4 DK each = 128 DK total)
        float kk_p = 0.f, qq_p = 0.f;
        for (uint r0 = 0u; r0 < 4u; r0++) {
            float kv = tg_mem[128u + 4u*lid + r0];  // tg_k
            float qv = tg_mem[       4u*lid + r0];  // tg_q
            kk_p += kv * kv;
            qq_p += qv * qv;
        }
        const float inv_k = rsqrt(simd_sum(kk_p) + 1e-6f);
        const float inv_q = rsqrt(simd_sum(qq_p) + 1e-6f) * rsqrt((float)DK);

        // kv_mem[4], kvm[4], kq_dot  (all via simd_sum within simdgroup s)
        // — same lid range for all sids, so kq_dot is identical across simdgroups
        float kv_mem_p[4] = {0.f, 0.f, 0.f, 0.f};
        float kvm_p[4]    = {0.f, 0.f, 0.f, 0.f};
        float kq_p        = 0.f;
        for (uint r0 = 0u; r0 < 4u; r0++) {
            const float k_dk = tg_mem[128u + 4u*lid + r0] * inv_k;
            const float q_dk = tg_mem[       4u*lid + r0] * inv_q;
            S[r0][0] *= decay; S[r0][1] *= decay; S[r0][2] *= decay; S[r0][3] *= decay;
            kv_mem_p[0] += S[r0][0] * k_dk; kv_mem_p[1] += S[r0][1] * k_dk;
            kv_mem_p[2] += S[r0][2] * k_dk; kv_mem_p[3] += S[r0][3] * k_dk;
            kvm_p[0]    += S[r0][0] * q_dk; kvm_p[1]    += S[r0][1] * q_dk;
            kvm_p[2]    += S[r0][2] * q_dk; kvm_p[3]    += S[r0][3] * q_dk;
            kq_p        += k_dk * q_dk;
        }
        float kv_mem[4], kvm[4];
        kv_mem[0] = simd_sum(kv_mem_p[0]); kv_mem[1] = simd_sum(kv_mem_p[1]);
        kv_mem[2] = simd_sum(kv_mem_p[2]); kv_mem[3] = simd_sum(kv_mem_p[3]);
        kvm[0]    = simd_sum(kvm_p[0]);    kvm[1]    = simd_sum(kvm_p[1]);
        kvm[2]    = simd_sum(kvm_p[2]);    kvm[3]    = simd_sum(kvm_p[3]);
        const float kq_dot = simd_sum(kq_p);

        float delta[4], o[4];
        for (uint r1 = 0u; r1 < 4u; r1++) {
            delta[r1] = (tg_mem[256u + 4u*sid + r1] - kv_mem[r1]) * beta_t;
            o[r1]     = kvm[r1] + delta[r1] * kq_dot;
        }

        // State update: S[r0][r1] += k_norm[4*lid+r0] * delta[r1]
        for (uint r0 = 0u; r0 < 4u; r0++) {
            const float k_dk = tg_mem[128u + 4u*lid + r0] * inv_k;
            S[r0][0] += k_dk * delta[0]; S[r0][1] += k_dk * delta[1];
            S[r0][2] += k_dk * delta[2]; S[r0][3] += k_dk * delta[3];
        }

        // ── SAVE_STEP_STATES ───────────────────────────────────────────────
        if (GDNF_SAVE_STEP_STATES && t < T - 1u) {
            const uint snap = t * H * DK * DV + state_base;
            for (uint r0 = 0u; r0 < 4u; r0++)
                for (uint r1 = 0u; r1 < 4u; r1++)
                    step_states[snap + (4u*lid+r0)*DV + (4u*sid+r1)] = S[r0][r1];
            if (has_conv) {
                const uint sc_base = t * 6144u * 3u;
                step_conv[sc_base + ch*3u]      = csa;
                step_conv[sc_base + ch*3u + 1u] = csb;
                step_conv[sc_base + ch*3u + 2u] = csc;
            }
        }

        // ── Gated RMSNorm (3-barrier path) ────────────────────────────────
        if (lid == 0u) {
            tg_rms[sid] = o[0]*o[0] + o[1]*o[1] + o[2]*o[2] + o[3]*o[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 2
        if (tid == 0u) {
            float total = 0.f;
            for (uint s = 0u; s < 32u; s++) total += tg_rms[s];
            tg_extra[2] = rsqrt(total / (float)DV + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 3
        const float inv_rms = tg_extra[2];

        if (lid == 0u) {
            const uint out_base = t * H * DV + h * DV;
            for (uint r1 = 0u; r1 < 4u; r1++) {
                const uint dv = 4u*sid + r1;
                float z_j    = proj_buf[rb + 6144u + h*DV + dv];
                float silu_z = z_j * (1.0f / (1.0f + exp(-z_j)));
                out_buf[out_base + dv] = norm_w[dv] * (o[r1] * inv_rms) * silu_z;
            }
        }
    }  // token loop

    // ── Write back GDN state ───────────────────────────────────────────────
    for (uint r0 = 0u; r0 < 4u; r0++)
        for (uint r1 = 0u; r1 < 4u; r1++)
            gdn_state[state_base + (4u*lid+r0)*DV + (4u*sid+r1)] = S[r0][r1];

    // ── Write back conv state ──────────────────────────────────────────────
    if (has_conv) {
        conv_state[ch*3u]     = csa;
        conv_state[ch*3u+1u]  = csb;
        conv_state[ch*3u+2u]  = csc;
    }
}
