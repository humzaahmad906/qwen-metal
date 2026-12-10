/*
 * pointwise.metal — Qwen3.5 normalization, RoPE, and pointwise kernels (QIE).
 *
 * Compile flags: -std=metal3.1 -fno-fast-math
 *
 * Function-constant index ranges (non-overlapping to avoid type conflicts in
 * the shared metallib):
 *   rms_norm:      indices 0–2
 *   qk_norm_rope:  indices 10–15
 *   (swiglu / sigmoid_gate_mul / add_f32 have no function constants)
 *
 * ============================================================
 * KERNEL: rms_norm
 * ============================================================
 * Operation (Qwen3_5RMSNorm, (1+w) form, HF lines 916–934):
 *   For each row t:
 *     x_norm[t,:] = x[t,:] * rsqrt(mean(x[t,:]^2) + eps)
 *     out[t,:]    = x_norm[t,:] * (1 + w[:])
 *   All arithmetic in fp32; output fp32.
 *
 * Fused residual variant (FUSED_RESIDUAL=true):
 *   s = x + r;  r[:] = s;  out = rms_norm(s)
 *   Implements the decoder chain: residual += sublayer_out; normed = norm(residual).
 *
 * Buffers:
 *   0: device const float*    x    — activations  [T, H]  fp32
 *   1: device const uint16_t* w    — norm weight   [H]     bf16 raw bits
 *   2: device float*          out  — output        [T, H]  fp32
 *   3: device float*          r    — residual      [T, H]  fp32  (read+write if FUSED_RESIDUAL)
 *      (must be a valid fp32 buffer of size ≥ T*H even when FUSED_RESIDUAL=false; not accessed)
 *   4: constant uint&         T    — number of rows (runtime)
 *
 * Function constants:
 *   0 (uint)  FC_RN_H         — hidden dim H (compile-time; multiple of 32)
 *   1 (bool)  FUSED_RESIDUAL  — enable residual-add fusion
 *   2 (float) FC_RN_EPS       — epsilon (default 1e-6)
 *
 * Dispatch: dispatch_threadgroups=True
 *   grid       = (T, 1, 1)   — one threadgroup per row
 *   threadgroup = (32, 1, 1) — one simdgroup per row
 *   Requires H % 32 == 0.
 *
 * ============================================================
 * KERNEL: qk_norm_rope
 * ============================================================
 * Operation (full-attention layer, Qwen3_5Attention):
 *   q_proj layout (input): [T, Hq * hd * 2], per-head-interleaved.
 *     For head h:  q  = q_proj[t, h*2*hd : h*2*hd+hd]
 *                  gate = q_proj[t, h*2*hd+hd : h*2*hd+2*hd]
 *   For each q-head h and k-head h:
 *     1. Load q (or k) slice — hd elements, fp32
 *     2. RMS Norm (1+w form): q = q * rsqrt(mean(q^2)+eps) * (1+w)
 *     3. M-RoPE (split-half, partial rotary, dim=FC_ROT=64 of 256):
 *          Interleaved T/H/W frequencies; mrope_section=[11,11,10]:
 *            channel(i) = i % 3  (i ∈ 0..FC_ROT/2-1)
 *            inv_freq[i] = 1 / theta^(2i/FC_ROT)
 *            angle_i = pos_ids[channel(i), t] * inv_freq[i]
 *            cos/sin doubled: cos[i] == cos[i+FC_ROT/2]
 *          Rotation pairs (split-half):
 *            out[i]           = x[i]           * cos_i - x[i+FC_ROT/2] * sin_i
 *            out[i+FC_ROT/2]  = x[i+FC_ROT/2]  * cos_i + x[i]          * sin_i
 *          Dims FC_ROT..hd-1 are unmodified (pass-through).
 *     4. Write to q_out / k_out.
 *     5. (q-heads only) Copy gate to gate_out.
 *
 * Assumption: FC_ROT/2 == 32 (threadgroup size). Valid when FC_ROT=64, FC_HD=256.
 * inv_freq computed on-the-fly per threadgroup (32 values, negligible cost).
 * pos_ids layout: row-major [3][T] → pos_ids[channel * T + tok].
 *
 * Buffers:
 *   0: device const float*    q_proj   — [T, Hq*hd*2]  fp32
 *   1: device const float*    k_proj   — [T, Hk*hd]    fp32
 *   2: device const uint16_t* q_norm_w — [hd]           bf16 raw bits
 *   3: device const uint16_t* k_norm_w — [hd]           bf16 raw bits
 *   4: device const int*      pos_ids  — [3*T] int32, row-major [3][T]
 *      pos_ids[ch*T + t] = position of token t in channel ch (0=T,1=H,2=W)
 *   5: device float*          q_out    — [T, Hq, hd]   fp32
 *   6: device float*          k_out    — [T, Hk, hd]   fp32
 *   7: device float*          gate_out — [T, Hq*hd]    fp32
 *   8: constant uint&         T        — number of tokens (runtime)
 *
 * Buffer:
 *   9: device const float* inv_freq — [FC_ROT/2 = 32]  fp32, precomputed on host
 *      inv_freq[i] = 1 / (rope_theta ^ (2*i / FC_ROT))  — identical to HF's
 *      rotary_emb.inv_freq; avoids GPU pow() ULP divergence at large positions.
 *
 * Function constants:
 *   10 (uint)  FC_HQ    — num query heads   (default 8)
 *   11 (uint)  FC_HK    — num kv heads      (default 2)
 *   12 (uint)  FC_HD    — head dim          (default 256)
 *   13 (uint)  FC_ROT   — rotary dim        (default 64; FC_ROT/2 must == 32)
 *   15 (float) FC_QKEPS — norm epsilon      (default 1e-6)
 *   (index 14 / FC_THETA removed: inv_freq now comes from buffer(9))
 *
 * Dispatch: dispatch_threadgroups=True
 *   grid       = (T, Hq+Hk, 1) — one threadgroup per (token, head)
 *   threadgroup = (32, 1, 1)
 *
 * ============================================================
 * KERNEL: swiglu
 * ============================================================
 * Operation: out[i] = silu(gate[i]) * up[i]
 *   where silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
 *
 * Buffers:
 *   0: device const float* gate — [T*I]  fp32
 *   1: device const float* up   — [T*I]  fp32
 *   2: device float*       out  — [T*I]  fp32
 *   3: constant uint&      n    — total elements T*I (runtime)
 *
 * Dispatch: dispatch_threadgroups=False
 *   grid       = (n, 1, 1)   total threads
 *   threadgroup = (256, 1, 1)
 *
 * ============================================================
 * KERNEL: sigmoid_gate_mul
 * ============================================================
 * Operation: out[i] = x[i] * sigmoid(gate[i])
 *   (Qwen3.5 full-attention output gate on flat [T, 2048] output, HF line 894)
 *
 * Buffers:
 *   0: device const float* x    — [T*N]  fp32
 *   1: device const float* gate — [T*N]  fp32
 *   2: device float*       out  — [T*N]  fp32
 *   3: constant uint&      n    — total elements T*N (runtime)
 *
 * Dispatch: dispatch_threadgroups=False
 *   grid       = (n, 1, 1)
 *   threadgroup = (256, 1, 1)
 *
 * ============================================================
 * KERNEL: add_f32
 * ============================================================
 * Operation: out[i] = a[i] + b[i]  (fp32 residual add)
 *
 * Buffers:
 *   0: device const float* a   — [n]  fp32
 *   1: device const float* b   — [n]  fp32
 *   2: device float*       out — [n]  fp32
 *   3: constant uint&      n   — total elements (runtime)
 *
 * Dispatch: dispatch_threadgroups=False
 *   grid       = (n, 1, 1)
 *   threadgroup = (256, 1, 1)
 */

#include <metal_stdlib>
#include "common.h"

using namespace metal;

// ---------------------------------------------------------------------------
// Function constants — rms_norm  (indices 0–2)
// Python int → MTLDataTypeInt, so declare as int (not uint) to match.
// ---------------------------------------------------------------------------
constant int   FC_RN_H        [[function_constant(0)]];
constant bool  FUSED_RESIDUAL [[function_constant(1)]];
constant float FC_RN_EPS      [[function_constant(2)]];

// ---------------------------------------------------------------------------
// Function constants — qk_norm_rope  (indices 10–15, non-overlapping)
// Index 14 (FC_THETA) removed; inv_freq is now a precomputed buffer.
// ---------------------------------------------------------------------------
constant int   FC_HQ    [[function_constant(10)]];
constant int   FC_HK    [[function_constant(11)]];
constant int   FC_HD    [[function_constant(12)]];
constant int   FC_ROT   [[function_constant(13)]];
constant float FC_QKEPS [[function_constant(15)]];

// FC 29: QKN_HF_OUT — when true, write Q and gate in head-first [HQ, T, hd] layout.
//        Uses T from buffer(8) for the stride.  k_out stays token-first.
// FC 30: QKN_Q_BF16 — when QKN_HF_OUT=true and this is true, cast Q to bfloat16
//        before writing (plain steel mode).  Gate is always fp32.
constant bool _qkn_hf_fc   [[function_constant(29)]];
constant bool _qkn_bf16_fc [[function_constant(30)]];
constant bool QKN_HF_OUT   = is_function_constant_defined(_qkn_hf_fc)   && _qkn_hf_fc;
constant bool QKN_Q_BF16   = is_function_constant_defined(_qkn_bf16_fc) && _qkn_bf16_fc;

// ---------------------------------------------------------------------------
// KERNEL: rms_norm
// ---------------------------------------------------------------------------
kernel void rms_norm(
    device const float*    x    [[buffer(0)]],
    device const uint16_t* w    [[buffer(1)]],
    device float*          out  [[buffer(2)]],
    device float*          r    [[buffer(3)]],
    constant uint&         T    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_position_in_threadgroup]])
{
    uint row = tg_id;
    if (row >= T) return;

    uint H     = FC_RN_H;
    uint n_per = H / 32u;   // elements per thread (H must be multiple of 32)

    device const float* x_row = x   + row * H;
    device float*       o_row = out + row * H;
    device float*       r_row = r   + row * H;

    // --- Pass 1: load input, optionally fuse residual, accumulate variance ---
    // Keep values in registers to avoid a second memory read in pass 2.
    float vals[32];  // max n_per = 32 for H = 1024
    float var_accum = 0.0f;

    for (uint e = 0; e < n_per; ++e) {
        uint col = lane + e * 32u;
        float xi = x_row[col];
        if (FUSED_RESIDUAL) {
            xi = xi + r_row[col];
            r_row[col] = xi;  // write updated residual in-place
        }
        vals[e] = xi;
        var_accum += xi * xi;
    }

    // Simdgroup reduce (one full simdgroup == this threadgroup)
    float mean_sq = simd_sum(var_accum) / float(H);
    float inv_rms = rsqrt(mean_sq + FC_RN_EPS);

    // --- Pass 2: normalize × (1 + w) ---
    for (uint e = 0; e < n_per; ++e) {
        uint col = lane + e * 32u;
        float wi = bf16_to_f32_bits(w[col]);
        o_row[col] = vals[e] * inv_rms * (1.0f + wi);
    }
}

// ---------------------------------------------------------------------------
// KERNEL: qk_norm_rope
// ---------------------------------------------------------------------------
kernel void qk_norm_rope(
    device const float*    q_proj   [[buffer(0)]],
    device const float*    k_proj   [[buffer(1)]],
    device const uint16_t* q_norm_w [[buffer(2)]],
    device const uint16_t* k_norm_w [[buffer(3)]],
    device const int*      pos_ids  [[buffer(4)]],
    device float*          q_out    [[buffer(5)]],
    device float*          k_out    [[buffer(6)]],
    device float*          gate_out [[buffer(7)]],
    constant uint&         T        [[buffer(8)]],
    device const float*    inv_freq [[buffer(9)]],
    uint3 tg_pos    [[threadgroup_position_in_grid]],
    uint3 thread_in_tg [[thread_position_in_threadgroup]])
{
    uint tok       = tg_pos.x;
    uint head_slot = tg_pos.y;
    uint lane      = thread_in_tg.x;   // 0..31
    if (tok >= T) return;

    uint hd       = FC_HD;         // 256
    uint n_per    = hd / 32u;      // 8 for hd=256

    uint uHQ  = (uint)FC_HQ;
    bool is_q = (head_slot < uHQ);
    uint head = is_q ? head_slot : (head_slot - uHQ);

    // --- Load head data into registers (strided; each thread gets 8 elements) ---
    float vals[8];  // hd/32 = 8 max (for hd=256)

    if (is_q) {
        // q_proj: [T, Hq * hd * 2]; head h → offset h*hd*2, length hd
        uint base = tok * FC_HQ * hd * 2u + head * hd * 2u;
        for (uint e = 0; e < n_per; ++e) {
            vals[e] = q_proj[base + lane + e * 32u];
        }
    } else {
        // k_proj: [T, Hk * hd]; head h → offset h*hd, length hd
        uint base = tok * FC_HK * hd + head * hd;
        for (uint e = 0; e < n_per; ++e) {
            vals[e] = k_proj[base + lane + e * 32u];
        }
    }

    // --- RMS Norm (1+w form, all fp32) ---
    {
        float var_accum = 0.0f;
        for (uint e = 0; e < n_per; ++e) {
            var_accum += vals[e] * vals[e];
        }
        float mean_sq = simd_sum(var_accum) / float(hd);
        float inv_rms = rsqrt(mean_sq + FC_QKEPS);

        device const uint16_t* norm_w = is_q ? q_norm_w : k_norm_w;
        for (uint e = 0; e < n_per; ++e) {
            uint col = lane + e * 32u;
            float wi = bf16_to_f32_bits(norm_w[col]);
            vals[e] = vals[e] * inv_rms * (1.0f + wi);
        }
    }

    // --- M-RoPE (split-half, partial) ---
    // Thread `lane` (0..31) handles rotary pair at indices (lane, lane+rot/2).
    // With rot=64: lane ∈ [0..31], pair indices ∈ [0..31] and [32..63] — both
    // in the rotary slice (cols 0..63 out of 256), so vals[0] and vals[1] are
    // the two rotary elements for this thread; vals[2..7] are pass-through.
    //
    // Channel interleaving: channel = lane % 3 → 0=T, 1=H, 2=W.
    // For mrope_section=[11,11,10]: exactly 11 T, 11 H, 10 W slots in [0..31].
    {
        uint  ch    = lane % 3u;      // 0=T, 1=H, 2=W
        int   pos   = pos_ids[ch * T + tok];
        // inv_freq is precomputed on the host (bit-identical to HF's rotary_emb.inv_freq)
        float inv_f = inv_freq[lane];
        float angle = float(pos) * inv_f;
        float c = cos(angle);
        float s = sin(angle);

        // vals[0] = col=lane        (rotary first half,  index = lane)
        // vals[1] = col=lane+rot/2  (rotary second half, index = lane + 32)
        // cos[i] == cos[i+rot/2] and sin[i] == sin[i+rot/2] (from cat([f,f]))
        float v0 = vals[0];
        float v1 = vals[1];
        vals[0] = v0 * c - v1 * s;   // out[lane]
        vals[1] = v1 * c + v0 * s;   // out[lane + rot/2]
        // vals[2..7] unchanged (cols >= rot, pass-through)
    }

    // --- Write outputs ---
    if (is_q) {
        // QKN_HF_OUT=true  → head-first [HQ, T, hd]: stride = head * T * hd + tok * hd
        // QKN_HF_OUT=false → token-first [T, HQ, hd]: stride = tok * HQ * hd + head * hd
        uint base_out = QKN_HF_OUT
            ? (head * T * hd + tok * hd)
            : (tok * (uint)FC_HQ * hd + head * hd);

        for (uint e = 0; e < n_per; ++e) {
            uint idx = base_out + lane + e * 32u;
            if (QKN_Q_BF16) {
                // Plain steel mode: cast fp32 → bf16 raw bits and write as uint16
                reinterpret_cast<device uint16_t*>(q_out)[idx] = f32_to_bf16_bits(vals[e]);
            } else {
                q_out[idx] = vals[e];
            }
        }

        // Copy gate from q_proj second half → gate_out (fp32 always, no norm/rope).
        uint gate_src = tok * (uint)FC_HQ * hd * 2u + head * hd * 2u + hd;
        uint gate_dst = QKN_HF_OUT
            ? (head * T * hd + tok * hd)
            : (tok * (uint)FC_HQ * hd + head * hd);
        for (uint e = 0; e < n_per; ++e) {
            gate_out[gate_dst + lane + e * 32u] = q_proj[gate_src + lane + e * 32u];
        }
    } else {
        uint base_out = tok * (uint)FC_HK * hd + head * hd;
        for (uint e = 0; e < n_per; ++e) {
            k_out[base_out + lane + e * 32u] = vals[e];
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL: swiglu
// ---------------------------------------------------------------------------
kernel void swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      n    [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    float g = gate[idx];
    // silu(g) = g * sigmoid(g) = g / (1 + exp(-g))
    out[idx] = g * (1.0f / (1.0f + exp(-g))) * up[idx];
}

// ---------------------------------------------------------------------------
// KERNEL: sigmoid_gate_mul
// ---------------------------------------------------------------------------
kernel void sigmoid_gate_mul(
    device const float* x    [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      n    [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    float g = gate[idx];
    out[idx] = x[idx] * (1.0f / (1.0f + exp(-g)));
}

// ---------------------------------------------------------------------------
// KERNEL: add_f32
// ---------------------------------------------------------------------------
kernel void add_f32(
    device const float* a   [[buffer(0)]],
    device const float* b   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant uint&      n   [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    out[idx] = a[idx] + b[idx];
}
