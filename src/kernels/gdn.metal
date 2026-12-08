/*
 * gdn.metal — Gated DeltaNet (GDN / linear_attention) kernels for Qwen3.5.
 *
 * MSL 3.1, -fno-fast-math, activations fp32, weights fp32 (A_log/dt_bias/norm.weight)
 * or bf16 (via uint16 bit patterns) for the conv weight, all passed as fp32 here.
 *
 * All kernels assume B=1 (single-sequence inference). Sizes are passed as uint
 * scalar buffers (constant T& pattern matching linear.metal) except for head/dim
 * counts which are function constants so the same kernel binary serves other
 * Qwen3.5 sizes (different H, DK, DV).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 1  —  gdn_conv1d
 * ═══════════════════════════════════════════════════════════════════════════
 * Causal depthwise conv1d (kernel-size K=4) + SiLU over [T, C=6144].
 * Reads incoming conv state as left context; writes updated state back.
 * Same kernel handles T=1 decode and T>1 prefill chunks.
 *
 * Buffers
 * -------
 *   0 : device const float*  qkv_in     [T, C]      fp32 input (time-major)
 *   1 : device const float*  weight     [C, 4]      fp32 conv weights (oldest→newest)
 *   2 : device       float*  conv_state [C, 3]      fp32 state (read & write)
 *   3 : device       float*  qkv_out    [T, C]      fp32 output (silu applied)
 *   4 : constant     uint&   T_len                  sequence length
 *
 * Function constants: none (C=6144 and K=4 are architecturally fixed for now;
 *   future: add FC(0)=CONV_C, FC(1)=CONV_K if other Qwen3.5 sizes differ)
 *
 * Grid / threadgroup
 * ------------------
 *   grid      = (C, 1, 1)  — total threads = C = 6144
 *   threadgroup = (64, 1, 1)
 *   dispatch_threadgroups = false
 *
 * One thread per channel c. Loops over all T time steps in order. Reads
 * state[c,0..2] once; writes updated state once at end. No barriers needed.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 2  —  gdn_gating
 * ═══════════════════════════════════════════════════════════════════════════
 * Compute log-domain decay g and update gate beta from (a, b, A_log, dt_bias).
 *
 *   g[t,h]    = -exp(A_log[h]) * softplus(a[t,h] + dt_bias[h])
 *   beta[t,h] = sigmoid(b[t,h])
 *   softplus(x) = log(1 + exp(x))  [numerically stable via log1p]
 *
 * Buffers
 * -------
 *   0 : device const float*  a_in      [T, H]  fp32
 *   1 : device const float*  b_in      [T, H]  fp32
 *   2 : device const float*  A_log     [H]     fp32  (checkpoint dtype: float32)
 *   3 : device const float*  dt_bias   [H]     fp32  (checkpoint dtype: float32)
 *   4 : device       float*  g_out     [T, H]  fp32
 *   5 : device       float*  beta_out  [T, H]  fp32
 *   6 : constant     uint&   T_len
 *
 * Function constants
 * ------------------
 *   0 : uint H_V  — number of heads (Qwen3.5-0.8B: 16)
 *
 * Grid / threadgroup
 * ------------------
 *   grid      = (T * H, 1, 1)  — total threads
 *   threadgroup = (64, 1, 1)
 *   dispatch_threadgroups = false
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 3  —  gdn_recurrent
 * ═══════════════════════════════════════════════════════════════════════════
 * L2-normalise q and k, scale q, then run the Gated Delta Rule recurrence
 * over T tokens, reading and writing the fp32 recurrent state.
 *
 * Key structural insight: each value-column j of a head's state matrix
 * S[:,j] (shape [Dk]) updates independently across all T steps.
 * This kernel assigns one thread per (head, j) pair so the entire column
 * lives in registers throughout the T loop — state read once, written once.
 *
 * NOTE: this single-kernel form (sequential over T within each threadgroup)
 * is the v0 reference. A chunked matmul-form prefill kernel is planned as a
 * speed-phase replacement for large T (the per-time-step barrier cost of the
 * l2norm reductions limits throughput at T ≳ 512).
 *
 * Buffers
 * -------
 *   0 : device const float*  qkv_conv [T, 6144]       fp32 (layout: [q|k|v])
 *                            q = qkv_conv[t, 0      : H*DK]
 *                            k = qkv_conv[t, H*DK   : 2*H*DK]
 *                            v = qkv_conv[t, 2*H*DK : 2*H*DK+H*DV]
 *   1 : device const float*  g        [T, H]           fp32  (< 0 always)
 *   2 : device const float*  beta     [T, H]           fp32  (∈ (0,1))
 *   3 : device       float*  state    [H, DK, DV]      fp32  HF layout, read+write
 *   4 : device       float*  o_out    [T, H, DV]       fp32
 *   5 : constant     uint&   T_len
 *
 * Function constants
 * ------------------
 *   0 : uint H_V  — number of heads            (Qwen3.5-0.8B: 16)
 *   1 : uint DK   — key head dim               (Qwen3.5-0.8B: 128)
 *   2 : uint DV   — value head dim             (Qwen3.5-0.8B: 128)
 *
 * Grid / threadgroup
 * ------------------
 *   grid        = (H, 1, 1)                 — one threadgroup per head
 *   threadgroup = (DV, 1, 1) = (128, 1, 1) — one thread per value dim j
 *   dispatch_threadgroups = true
 *   threadgroup_memory[0] = 3 * DK * sizeof(float) = 3*128*4 = 1536 bytes
 *                           (scratch | k_norm | q_norm)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 4  —  gdn_gated_norm
 * ═══════════════════════════════════════════════════════════════════════════
 * Gated RMSNorm (Qwen3_5RMSNormGated, ones-init weight) fused with silu gate.
 *
 * Formula per 128-dim block (t, head):
 *   var   = mean(o²)                     — MEAN over DV=128 dims (not sum)
 *   inv_r = rsqrt(var + ε)
 *   out   = w ⊙ (o * inv_r) ⊙ silu(z)  — all fp32 (activations are fp32)
 *
 * Note: weight w is ones-initialized (direct scale, NOT 1+w residual form).
 * The 1+w form is for Qwen3_5RMSNorm (decoder LN); GDN uses w directly.
 *
 * Buffers
 * -------
 *   0 : device const float*  o_in     [T*H, DV]  fp32  (recurrent output, flat)
 *   1 : device const float*  z_in     [T*H, DV]  fp32  (gate from in_proj_z,
 *                            same flat layout: z[t,h*DV+j] == z_in[row*DV+j]
 *                            where row = t*H + h)
 *   2 : device const float*  norm_w   [DV]        fp32  (ones-init weight)
 *   3 : device       float*  out      [T*H, DV]   fp32
 *   (T and H encoded in grid: grid.x = T*H threadgroups)
 *
 * Function constants
 * ------------------
 *   0 : uint DV — value head dim (Qwen3.5-0.8B: 128)
 *
 * Grid / threadgroup
 * ------------------
 *   grid        = (T*H, 1, 1)             — one threadgroup per (t, head)
 *   threadgroup = (DV, 1, 1) = (128, 1, 1)
 *   dispatch_threadgroups = true
 *   threadgroup_memory[0] = DV * sizeof(float) = 512 bytes  (reduction scratch)
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 1 — gdn_conv1d
// ─────────────────────────────────────────────────────────────────────────────

kernel void gdn_conv1d(
    device  const float*  qkv_in     [[buffer(0)]],
    device  const float*  weight     [[buffer(1)]],
    device        float*  conv_state [[buffer(2)]],
    device        float*  qkv_out    [[buffer(3)]],
    constant      uint&   T_len      [[buffer(4)]],
    uint   c                         [[thread_position_in_grid]])
{
    // Each thread handles one channel c (0 .. C-1 = 6143).
    // Reads state[c, 0..2], loops over T time steps, writes qkv_out,
    // then writes the updated state back.

    const uint C = 6144u;
    const uint K = 4u;
    const uint state_len = K - 1u;  // 3

    // Load conv weights for channel c: w[k] where k=0 is oldest, k=3 is newest.
    float w0 = weight[c * K + 0u];
    float w1 = weight[c * K + 1u];
    float w2 = weight[c * K + 2u];
    float w3 = weight[c * K + 3u];

    // Load incoming conv state (left context from previous chunk/init).
    // conv_state layout: [C, 3], row-major.
    float s0 = conv_state[c * state_len + 0u];
    float s1 = conv_state[c * state_len + 1u];
    float s2 = conv_state[c * state_len + 2u];

    // Process all T time steps.
    // Input layout: qkv_in[t * C + c] = element at time t, channel c.
    uint T = T_len;

    // Keep a 3-slot register window for the two left-context inputs needed
    // by the next iteration.  After loading x[t], the window is [x[t-2], x[t-1], x[t]]
    // relative to the current state.
    //
    // Before t=0: window = [s0, s1, s2]  (from previous chunk)
    // At t:       window = [win_a, win_b, x_t]
    //             out[t] = w0*win_a + w1*win_b + w2*x_{t-1_or_s2} + w3*x_t
    //
    // We track the two previous inputs in registers wa, wb, and the oldest
    // in wc, rotating after each step.

    float wa = s0, wb = s1, wc = s2;  // wc is the most recent "left" sample

    for (uint t = 0u; t < T; t++) {
        float xt = qkv_in[t * C + c];

        // Convolution: out = w[0]*wa + w[1]*wb + w[2]*wc + w[3]*xt
        float y = w0 * wa + w1 * wb + w2 * wc + w3 * xt;

        // SiLU: y * sigmoid(y) = y / (1 + exp(-y))
        float sig = 1.0f / (1.0f + exp(-y));
        qkv_out[t * C + c] = y * sig;

        // Rotate register window
        wa = wb;
        wb = wc;
        wc = xt;
    }

    // Write updated conv state: last K-1 inputs of the extended stream
    // [s0,s1,s2, x[0],...,x[T-1]].
    // new_state[j] = element at position (T + j) in the padded stream, for j=0,1,2.
    //   position T+j:
    //     j=0: T    → s1 if T==1, s2 if T==2, x[T-3] if T>=3
    //     j=1: T+1  → s2 if T==1, x[0] if T==2, x[T-2] if T>=3
    //     j=2: T+2  → x[T-1] always (always ≥1 token)
    // After the loop wa=x[T-3 or s], wb=x[T-2 or s], wc=x[T-1].
    // Exactly: wa=new_s0, wb=new_s1, wc=new_s2.
    conv_state[c * state_len + 0u] = wa;
    conv_state[c * state_len + 1u] = wb;
    conv_state[c * state_len + 2u] = wc;
}


// ─────────────────────────────────────────────────────────────────────────────
// File-wide function constants (unique indices across all kernels in this TU)
// ─────────────────────────────────────────────────────────────────────────────
//   FC(0) : uint  — H_V  number of GDN heads          (Qwen3.5-0.8B: 16)
//   FC(1) : uint  — DK   key head dim                  (Qwen3.5-0.8B: 128)
//   FC(2) : uint  — DV   value head dim                (Qwen3.5-0.8B: 128)
//
// gdn_gating  uses: FC(0)
// gdn_recurrent uses: FC(0), FC(1), FC(2)
// gdn_gated_norm uses: FC(2)

// Python binding passes ints; Metal sees int and promotes inside kernels via (uint).
constant int GDN_H_V [[function_constant(0)]];
constant int GDN_DK  [[function_constant(1)]];
constant int GDN_DV  [[function_constant(2)]];

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 2 — gdn_gating
// ─────────────────────────────────────────────────────────────────────────────

kernel void gdn_gating(
    device  const float*  a_in      [[buffer(0)]],
    device  const float*  b_in      [[buffer(1)]],
    device  const float*  A_log     [[buffer(2)]],
    device  const float*  dt_bias   [[buffer(3)]],
    device        float*  g_out     [[buffer(4)]],
    device        float*  beta_out  [[buffer(5)]],
    constant      uint&   T_len     [[buffer(6)]],
    uint   idx                      [[thread_position_in_grid]])
{
    // idx = t * H + h
    uint H = (uint)GDN_H_V;
    if (idx >= T_len * H) return;

    uint h = idx % H;
    // float t_idx = idx / H;  — unused, we index directly

    float a_val    = a_in[idx];
    float b_val    = b_in[idx];
    float a_log_h  = A_log[h];
    float dt_b_h   = dt_bias[h];

    // g = -exp(A_log[h]) * softplus(a + dt_bias[h])
    // softplus(x) = log(1 + exp(x)) — use log1p for stability
    float sp_arg = a_val + dt_b_h;
    float softplus_val;
    // Numerically stable softplus:
    if (sp_arg > 20.0f) {
        softplus_val = sp_arg;          // log(1+exp(x)) ≈ x for large x
    } else {
        softplus_val = log(1.0f + exp(sp_arg));
    }
    g_out[idx] = -exp(a_log_h) * softplus_val;

    // beta = sigmoid(b)
    beta_out[idx] = 1.0f / (1.0f + exp(-b_val));
}


// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 3 — gdn_recurrent
// ─────────────────────────────────────────────────────────────────────────────

kernel void gdn_recurrent(
    device  const float*   qkv_conv [[buffer(0)]],
    device  const float*   g        [[buffer(1)]],
    device  const float*   beta     [[buffer(2)]],
    device        float*   state    [[buffer(3)]],
    device        float*   o_out    [[buffer(4)]],
    constant      uint&    T_len    [[buffer(5)]],
    threadgroup   float*   tg_mem   [[threadgroup(0)]],
    uint   h                        [[threadgroup_position_in_grid]],
    uint   j                        [[thread_position_in_threadgroup]])
{
    // Thread (h, j): head h (0..H-1), value dim j (0..DV-1).
    // S_col[dk] = state[h, dk, j] in registers throughout all T steps.
    // Shared memory layout: 3 * DK floats
    //   tg_mem[0 .. DK-1]       = scratch (for reductions)
    //   tg_mem[DK .. 2*DK-1]    = k_norm (normalised k for current t)
    //   tg_mem[2*DK .. 3*DK-1]  = q_norm (normalised q for current t)

    uint H  = (uint)GDN_H_V;
    uint DK = (uint)GDN_DK;
    uint DV = (uint)GDN_DV;

    threadgroup float* scratch = tg_mem;           // [DK]
    threadgroup float* k_norm  = tg_mem + DK;      // [DK]
    threadgroup float* q_norm  = tg_mem + 2u * DK; // [DK]

    // qkv_conv layout: [T, H*DK + H*DK + H*DV] = [T, 6144]
    //   q starts at col 0
    //   k starts at col H*DK
    //   v starts at col 2*H*DK
    uint q_head_offset = h * DK;              // base col for q of head h
    uint k_head_offset = H * DK + h * DK;    // base col for k of head h
    uint v_head_offset = 2u * H * DK + h * DV; // base col for v of head h
    uint qkv_stride    = 2u * H * DK + H * DV; // = 6144 columns per time step

    // Load this thread's state column from global: state[h, dk, j]
    // state layout: [H, DK, DV], row-major → index = h*DK*DV + dk*DV + j
    uint state_head_base = h * DK * DV;

    // Register array for the state column S[:,j] of head h.
    // DK=128 elements. The compiler may spill to device scratch; that is
    // acceptable for this v0 correctness reference kernel.
    float S_col[128];   // sized at max DK; elements 0..DK-1 are live

    for (uint dk = 0u; dk < DK; dk++) {
        S_col[dk] = state[state_head_base + dk * DV + j];
    }

    // Main T-loop
    uint T = T_len;

    for (uint t = 0u; t < T; t++) {
        uint qkv_base = t * qkv_stride;

        // ── Load raw q[j] and k[j] for this thread ──────────────────────
        float q_raw_j = qkv_conv[qkv_base + q_head_offset + j];
        float k_raw_j = qkv_conv[qkv_base + k_head_offset + j];

        // ── L2-norm of k (sum, not mean) across DK dims ─────────────────
        scratch[j] = k_raw_j * k_raw_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = DK >> 1u; s >= 1u; s >>= 1u) {
            if (j < s) scratch[j] += scratch[j + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_k = rsqrt(scratch[0] + 1e-6f);
        k_norm[j] = k_raw_j * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── L2-norm of q (sum, not mean) across DK dims ─────────────────
        // Reuse scratch; q_norm written separately.
        scratch[j] = q_raw_j * q_raw_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = DK >> 1u; s >= 1u; s >>= 1u) {
            if (j < s) scratch[j] += scratch[j + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // inv_q * (1/sqrt(DK)) combined
        float inv_q = rsqrt(scratch[0] + 1e-6f) / sqrt((float)DK);
        q_norm[j] = q_raw_j * inv_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── Recurrent delta-rule update ──────────────────────────────────
        float g_t    = g   [t * H + h];
        float beta_t = beta[t * H + h];
        float v_j    = qkv_conv[qkv_base + v_head_offset + j];

        float decay = exp(g_t);  // g_t < 0, so decay ∈ (0,1)

        // Decay the state column
        for (uint dk = 0u; dk < DK; dk++) S_col[dk] *= decay;

        // kv_mem_j = S[:,j]^T · k  =  Σ_dk S_col[dk] * k_norm[dk]
        float kv_mem_j = 0.0f;
        for (uint dk = 0u; dk < DK; dk++) kv_mem_j += S_col[dk] * k_norm[dk];

        // delta_j = (v_j - kv_mem_j) * beta_t
        float delta_j = (v_j - kv_mem_j) * beta_t;

        // S[:,j] += k ⊗ delta_j  =  S_col[dk] += k_norm[dk] * delta_j
        for (uint dk = 0u; dk < DK; dk++) S_col[dk] += k_norm[dk] * delta_j;

        // o[t,h,j] = S[:,j]^T · q  =  Σ_dk S_col[dk] * q_norm[dk]
        float o_j = 0.0f;
        for (uint dk = 0u; dk < DK; dk++) o_j += S_col[dk] * q_norm[dk];

        // Write output: o_out layout [T, H, DV]
        o_out[(t * H + h) * DV + j] = o_j;
    }

    // Write updated state column back to global memory
    for (uint dk = 0u; dk < DK; dk++) {
        state[state_head_base + dk * DV + j] = S_col[dk];
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 4 — gdn_gated_norm
// ─────────────────────────────────────────────────────────────────────────────

kernel void gdn_gated_norm(
    device  const float*   o_in     [[buffer(0)]],
    device  const float*   z_in     [[buffer(1)]],
    device  const float*   norm_w   [[buffer(2)]],
    device        float*   out      [[buffer(3)]],
    threadgroup   float*   sq_buf   [[threadgroup(0)]],
    uint   row                      [[threadgroup_position_in_grid]],
    uint   j                        [[thread_position_in_threadgroup]])
{
    // row = t * H + h, j = dim index (0..DV-1).
    // Both o_in and z_in are addressed as flat[row * DV + j].
    // norm_w: [DV], ones-initialized (direct scale, not 1+w residual).

    uint DV = (uint)GDN_DV;
    uint base = row * DV;

    float x_j = o_in[base + j];   // recurrent output, fp32
    float z_j = z_in[base + j];   // gate from in_proj_z, fp32

    // ── Compute mean(x²) over DV dims via reduction ──────────────────────
    sq_buf[j] = x_j * x_j;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = DV >> 1u; s >= 1u; s >>= 1u) {
        if (j < s) sq_buf[j] += sq_buf[j + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean_sq = sq_buf[0] / (float)DV;
    float inv_rms = rsqrt(mean_sq + 1e-6f);

    // ── Gated norm output ─────────────────────────────────────────────────
    // out = w * (x * inv_rms) * silu(z)
    // silu(z) = z * sigmoid(z)
    float norm_x  = x_j * inv_rms;
    float silu_z  = z_j * (1.0f / (1.0f + exp(-z_j)));

    out[base + j] = norm_w[j] * norm_x * silu_z;
}
