/*
 * gemvf.metal — High-bandwidth fused GEMV kernels for Qwen3.5-0.8B decode.
 *
 * Compile flags: -std=metal3.1 -fno-fast-math
 *
 * Function-constant index range (non-overlapping within qie.metallib):
 *   linear.metal  : 0        (ACCUMULATE bool)
 *   pointwise.metal: 0–2, 10–15
 *   gemvf.metal   : 20–27   (defined here)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 1  —  gemvf_bf16
 * ═══════════════════════════════════════════════════════════════════════════
 * Standard mode:  y[b, n]  = (opt +=) dot(W_seg[n, :], x_in[b, :])
 * SWIGLU-out mode: h[b, n] = (opt +=) silu(dot(W0[n,:],x)) * dot(W1[n,:],x)
 *   used for the gate_up projection; down_proj then runs PLAIN+ACCUMULATE on h.
 *
 * INPUT_MODE controls what x_in represents:
 *   PLAIN  : x  [B, K]  fp32 activations
 *   RMSNORM: x  [B, K]  fp32 raw residual; kernel fuses rms_norm (1+w form)
 *
 * Design (B=1 optimized, up to B=8 supported):
 *   • GEMVF_ROWS_PER_TG rows of W (or output pairs) per threadgroup.
 *   • TG has GEMVF_ROWS_PER_TG × 32 threads = GEMVF_ROWS_PER_TG simdgroups.
 *   • RMSNORM: all threads cache x_norm into TG memory once (3 barriers).
 *   • PLAIN: x read directly from device; W and x loads interleaved in the
 *     hot loop for maximum pipeline overlap (no barrier, no TG memory used).
 *   • FUSE_SWIGLU_OUT: each simdgroup reads W_gate[n] and W_up[n] in one
 *     interleaved pass, computes gate_j and up_j, writes silu(gate)*up.
 *   • simd_sum for reduction — no TG barrier in the GEMV hot loop.
 *
 * ABI (Buffers):
 *   buffer(0)  : device const bfloat*   W0      [N0, K]        segment 0
 *   buffer(1)  : device const float*    x       [B, K|2K]      input
 *   buffer(2)  : device const uint16_t* norm_w  [K]            bf16 norm weight
 *   buffer(3)  : device       float*    y       [B, N_total]   output
 *   buffer(4)  : constant     uint&     N0      seg 0 row count
 *   buffer(5)  : constant     uint&     N1      seg 1 row count (0 if unused)
 *   buffer(6)  : constant     uint&     N2      seg 2 row count (0 if unused)
 *   buffer(7)  : constant     uint&     N3      seg 3 row count (0 if unused)
 *   buffer(8)  : constant     uint&     N_total sum N0+N1+N2+N3
 *   buffer(9)  : constant     uint&     K
 *   buffer(10) : constant     uint&     B       batch size (1..8)
 *   buffer(11) : device const bfloat*   W1      [N1, K]        segment 1
 *   buffer(12) : device const bfloat*   W2      [N2, K]        segment 2
 *   buffer(13) : device const bfloat*   W3      [N3, K]        segment 3
 *
 * Function constants:
 *   20 (int)  GEMVF_INPUT_MODE      0=PLAIN, 1=RMSNORM
 *   21 (bool) GEMVF_ACCUMULATE      true → y += result  (residual-add fusion)
 *   22 (int)  GEMVF_N_SEGS          1..4  (ignored when FUSE_SWIGLU_OUT=true)
 *   23 (int)  GEMVF_ROWS_PER_TG     rows (or pairs) per threadgroup
 *   25 (bool) GEMVF_FUSE_SWIGLU_OUT true → paired gate/up output fusion:
 *               W0=gate[N,K], W1=up[N,K], N_total=N
 *               output h[b,n] = silu(dot(W0[n],x)) * dot(W1[n],x)
 *
 * TG memory [threadgroup(0)] layout (all float, contiguous):
 *   RMSNORM: (K + ROWS_PER_TG + 1) × 4 bytes
 *     [0..K-1] x_norm, [K..K+rpt-1] sg_sums, [K+rpt] inv_rms
 *   PLAIN / FUSE_SWIGLU_OUT+PLAIN: 4 bytes (tg_buf allocated but unused)
 *
 * Recommended per-(N,K) class:
 *   K=1024, N≥2048  → ROWS_PER_TG=8, TG=256, TG_MEM=4132 (RMSNORM) / 4 (PLAIN)
 *   K=1024, N≤1024  → ROWS_PER_TG=1, TG=32,  TG_MEM=1028 (RMSNORM) / 4 (PLAIN)
 *   K=2048, any N   → ROWS_PER_TG=4, TG=128, TG_MEM=8212 (RMSNORM) / 4 (PLAIN)
 *   K=3584, N≥2048  → ROWS_PER_TG=4, TG=128, TG_MEM=14356 (RMSNORM) / 4 (PLAIN)
 *   K=3584, N≤1024  → ROWS_PER_TG=1, TG=32,  TG_MEM=14340 (RMSNORM) / 4 (PLAIN)
 *
 * Dispatch (dispatch_threadgroups=True):
 *   grid        = (ceil(N_total / GEMVF_ROWS_PER_TG) * B, 1, 1)
 *   threadgroup = (GEMVF_ROWS_PER_TG * 32, 1, 1)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 2  —  gemvf_lmhead_argmax
 * ═══════════════════════════════════════════════════════════════════════════
 * Fuses final RMSNorm + LM-head GEMV + per-threadgroup argmax partial.
 * B=1 only.  One dispatch covers the full vocabulary.
 *
 * ABI (Buffers):
 *   buffer(0)  : device const bfloat*   W      [N_vocab, K]   bf16 LM head
 *   buffer(1)  : device const float*    x      [K]            fp32 residual
 *   buffer(2)  : device const uint16_t* norm_w [K]            bf16 final norm weight
 *   buffer(3)  : device       float*    partial_vals [N_TG]   per-TG max logit
 *   buffer(4)  : device       uint*     partial_idxs [N_TG]   per-TG argmax token
 *   buffer(5)  : device       float*    logits [N_vocab]       full logits (optional)
 *   buffer(6)  : constant     uint&     N_vocab
 *   buffer(7)  : constant     uint&     K
 *   buffer(8)  : constant     uint&     N_TG   ceil(N_vocab / GEMVF_ROWS_PER_TG)
 *
 * Function constants:
 *   23 (int)  GEMVF_ROWS_PER_TG  8 recommended
 *   24 (bool) GEMVF_EMIT_LOGITS  true → also write full logits to buffer(5)
 *
 * TG memory layout:
 *   [0 .. K-1]                                : x_norm    [K]
 *   [K .. K+rpt-1]                            : sg_sums   [rpt]
 *   [K+rpt]                                   : inv_rms   [1]
 *   [K+rpt+1 .. K+2*rpt]                      : dot_vals  [rpt] (per-simdgroup logit)
 *   [K+2*rpt+1 .. K+3*rpt]  (recast as uint*) : dot_idxs  [rpt] (per-simdgroup token idx)
 *   Total: (K + 3*rpt + 1) × 4 bytes   (rpt = GEMVF_ROWS_PER_TG)
 *
 * Dispatch (dispatch_threadgroups=True):
 *   grid        = (N_TG, 1, 1)
 *   threadgroup = (GEMVF_ROWS_PER_TG * 32, 1, 1)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 3  —  gemvf_argmax_reduce
 * ═══════════════════════════════════════════════════════════════════════════
 * Reduces per-threadgroup (max, argmax) partials to a single token index.
 * Ties resolve to the lowest index (matches numpy.argmax).
 *
 * ABI (Buffers):
 *   buffer(0) : device const float* partial_vals [N_TG]
 *   buffer(1) : device const uint*  partial_idxs [N_TG]
 *   buffer(2) : device       uint*  result_idx   [1]
 *   buffer(3) : constant     uint&  N_TG
 *
 * TG memory [threadgroup(0)]: REDUCE_TG * 8 bytes
 *   [0 .. REDUCE_TG-1]       : tg_vals [REDUCE_TG] float
 *   [REDUCE_TG .. 2*REDUCE_TG-1] : tg_idxs [REDUCE_TG] uint  (cast from float*)
 *
 * Dispatch (dispatch_threadgroups=True):
 *   grid        = (1, 1, 1)
 *   threadgroup = (REDUCE_TG, 1, 1)   where REDUCE_TG = 1024 (or ceil_pow2(N_TG))
 */

#include <metal_stdlib>
#include "common.h"

using namespace metal;

// ── Function constants (indices 20–25) ─────────────────────────────────────
// Declared as int to match Python int → MTLDataTypeInt (see dev.md note).
constant int  GEMVF_INPUT_MODE      [[function_constant(20)]];  // 0=PLAIN 1=RMSNORM
constant bool GEMVF_ACCUMULATE      [[function_constant(21)]];
constant int  GEMVF_N_SEGS          [[function_constant(22)]];  // 1..4
constant int  GEMVF_ROWS_PER_TG     [[function_constant(23)]];  // 1/4/8
constant bool GEMVF_EMIT_LOGITS     [[function_constant(24)]];  // lmhead only
constant bool GEMVF_FUSE_SWIGLU_OUT [[function_constant(25)]];  // gate/up paired output
constant int  GEMVF_SPLITK_S        [[function_constant(26)]];  // split-K: num K-slices (1..8)
// FC 27 is optional: not setting it is equivalent to GEMVF_BATCH_IN_TG=false.
// Pattern from attention.metal (is_function_constant_defined for backward compat).
constant bool _gemvf_bit_fc [[function_constant(27)]];
constant bool GEMVF_BATCH_IN_TG =
    is_function_constant_defined(_gemvf_bit_fc) && _gemvf_bit_fc;

// ── Input mode constants ───────────────────────────────────────────────────
constant constexpr int GEMVF_MODE_PLAIN   = 0;
constant constexpr int GEMVF_MODE_RMSNORM = 1;

// RMSNorm epsilon — fixed for Qwen3.5 (matches 1e-6 in qwen35_math.md §1.1)
constant constexpr float GEMVF_RN_EPS = 1e-6f;

// ── Shared helper: select weight-segment pointer and local row ──────────────
// Returns the base pointer for the row's weight segment.
// Called once per simdgroup, outside the hot loop.
inline device const bfloat* gemvf_select_seg(
    uint n,
    uint N0, uint N1, uint N2,
    device const bfloat* W0,
    device const bfloat* W1,
    device const bfloat* W2,
    device const bfloat* W3,
    uint K,
    int  n_segs,
    thread uint& local_row)
{
    uint N01  = N0 + N1;
    uint N012 = N0 + N1 + N2;
    if (n < N0) {
        local_row = n;
        return W0;
    } else if (n_segs >= 2 && n < N01) {
        local_row = n - N0;
        return W1;
    } else if (n_segs >= 3 && n < N012) {
        local_row = n - N01;
        return W2;
    } else {
        local_row = n - N012;
        return W3;
    }
}

// ── Core GEMV dot — variant A: x from TG memory (RMSNORM path) ─────────────
// Used when x has been pre-normalized into threadgroup memory.
// 2× bfloat4 W loads + 2× float4 TG reads per step.
inline float gemvf_dot_tg(
    device const bfloat*     W_row,
    threadgroup const float* tg_x,
    uint K,
    uint simd_lane)
{
    float dot_acc = 0.0f;
    uint K_main = (K >> 8u) << 8u;
    for (uint k_base = 0u; k_base < K_main; k_base += 256u) {
        uint k = k_base + simd_lane * 8u;
        bfloat4 w0 = *((device const bfloat4*)(W_row + k));
        bfloat4 w1 = *((device const bfloat4*)(W_row + k + 4u));
        float4  x0 = *((threadgroup const float4*)(tg_x + k));
        float4  x1 = *((threadgroup const float4*)(tg_x + k + 4u));
        dot_acc += dot(float4(w0), x0) + dot(float4(w1), x1);
    }
    for (uint k = K_main + simd_lane; k < K; k += 32u) {
        dot_acc = fma(float(W_row[k]), tg_x[k], dot_acc);
    }
    return simd_sum(dot_acc);
}

// ── Core GEMV dot — variant B: x from device memory (PLAIN path) ────────────
// No barrier needed; W and x loads are interleaved for better pipeline overlap.
// Both W (bfloat4) and x (float4) are issued together per step.
inline float gemvf_dot_plain(
    device const bfloat* W_row,
    device const float*  x_row,
    uint K,
    uint simd_lane)
{
    float dot_acc = 0.0f;
    uint K_main = (K >> 8u) << 8u;
    for (uint k_base = 0u; k_base < K_main; k_base += 256u) {
        uint k = k_base + simd_lane * 8u;
        bfloat4 w0 = *((device const bfloat4*)(W_row + k));
        bfloat4 w1 = *((device const bfloat4*)(W_row + k + 4u));
        float4  x0 = *((device const float4*)(x_row + k));
        float4  x1 = *((device const float4*)(x_row + k + 4u));
        dot_acc += dot(float4(w0), x0) + dot(float4(w1), x1);
    }
    for (uint k = K_main + simd_lane; k < K; k += 32u) {
        dot_acc = fma(float(W_row[k]), x_row[k], dot_acc);
    }
    return simd_sum(dot_acc);
}

// ── Paired dot — variant D: gate + up together, TG-memory x (RMSNORM path) ─
// Each simdgroup computes BOTH gate_j = dot(W_gate[j], x_norm) and
// up_j = dot(W_up[j], x_norm) in one interleaved pass.  Issuing 4 bfloat4 W
// loads per step (vs 2) exposes more memory-level parallelism to the DRAM
// controller.  Used when GEMVF_FUSE_SWIGLU_OUT = true.
inline void gemvf_dot_paired(
    device const bfloat*     W_gate,
    device const bfloat*     W_up,
    threadgroup const float* tg_x,
    uint K,
    uint simd_lane,
    thread float& gate_out,
    thread float& up_out)
{
    float gate_acc = 0.0f, up_acc = 0.0f;
    uint K_main = (K >> 8u) << 8u;
    for (uint k_base = 0u; k_base < K_main; k_base += 256u) {
        uint k = k_base + simd_lane * 8u;
        bfloat4 wg0 = *((device const bfloat4*)(W_gate + k));
        bfloat4 wg1 = *((device const bfloat4*)(W_gate + k + 4u));
        bfloat4 wu0 = *((device const bfloat4*)(W_up   + k));
        bfloat4 wu1 = *((device const bfloat4*)(W_up   + k + 4u));
        float4  x0  = *((threadgroup const float4*)(tg_x + k));
        float4  x1  = *((threadgroup const float4*)(tg_x + k + 4u));
        gate_acc += dot(float4(wg0), x0) + dot(float4(wg1), x1);
        up_acc   += dot(float4(wu0), x0) + dot(float4(wu1), x1);
    }
    for (uint k = K_main + simd_lane; k < K; k += 32u) {
        float xk = tg_x[k];
        gate_acc = fma(float(W_gate[k]), xk, gate_acc);
        up_acc   = fma(float(W_up[k]),   xk, up_acc);
    }
    gate_out = simd_sum(gate_acc);
    up_out   = simd_sum(up_acc);
}

// ── Paired dot — variant E: gate + up together, device x (PLAIN path) ───────
// Same as variant D but reads x directly from device memory (no TG caching).
inline void gemvf_dot_paired_plain(
    device const bfloat* W_gate,
    device const bfloat* W_up,
    device const float*  x_row,
    uint K,
    uint simd_lane,
    thread float& gate_out,
    thread float& up_out)
{
    float gate_acc = 0.0f, up_acc = 0.0f;
    uint K_main = (K >> 8u) << 8u;
    for (uint k_base = 0u; k_base < K_main; k_base += 256u) {
        uint k = k_base + simd_lane * 8u;
        bfloat4 wg0 = *((device const bfloat4*)(W_gate + k));
        bfloat4 wg1 = *((device const bfloat4*)(W_gate + k + 4u));
        bfloat4 wu0 = *((device const bfloat4*)(W_up   + k));
        bfloat4 wu1 = *((device const bfloat4*)(W_up   + k + 4u));
        float4  x0  = *((device const float4*)(x_row + k));
        float4  x1  = *((device const float4*)(x_row + k + 4u));
        gate_acc += dot(float4(wg0), x0) + dot(float4(wg1), x1);
        up_acc   += dot(float4(wu0), x0) + dot(float4(wu1), x1);
    }
    for (uint k = K_main + simd_lane; k < K; k += 32u) {
        float xk = x_row[k];
        gate_acc = fma(float(W_gate[k]), xk, gate_acc);
        up_acc   = fma(float(W_up[k]),   xk, up_acc);
    }
    gate_out = simd_sum(gate_acc);
    up_out   = simd_sum(up_acc);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1  —  gemvf_bf16
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemvf_bf16(
    device const bfloat*    W0       [[buffer(0)]],
    device const float*     x        [[buffer(1)]],
    device const uint16_t*  norm_w   [[buffer(2)]],
    device       float*     y        [[buffer(3)]],
    constant     uint&      N0       [[buffer(4)]],
    constant     uint&      N1       [[buffer(5)]],
    constant     uint&      N2       [[buffer(6)]],
    constant     uint&      N3       [[buffer(7)]],
    constant     uint&      N_total  [[buffer(8)]],
    constant     uint&      K        [[buffer(9)]],
    constant     uint&      B        [[buffer(10)]],
    device const bfloat*    W1       [[buffer(11)]],
    device const bfloat*    W2       [[buffer(12)]],
    device const bfloat*    W3       [[buffer(13)]],
    threadgroup  float*     tg_buf   [[threadgroup(0)]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    uint rows_per_tg = (uint)GEMVF_ROWS_PER_TG;
    uint tg_size     = rows_per_tg * 32u;
    uint n_tgs_per_batch = (N_total + rows_per_tg - 1u) / rows_per_tg;

    // ── Decode TG id — two modes ─────────────────────────────────────────
    // BATCH_IN_TG=false (default): each TG handles one (b, row-block) pair.
    //   grid = (n_tgs_per_batch * B, 1, 1)
    // BATCH_IN_TG=true: each TG handles one row-block for ALL B tokens.
    //   grid = (n_tgs_per_batch, 1, 1); inner B loop in Phase 1 + Phase 2.
    uint b, n_start, b_hi;
    if (GEMVF_BATCH_IN_TG) {
        b       = 0u;
        n_start = tg_id * rows_per_tg;
        b_hi    = B;
        // For PLAIN mode there are no Phase 1 barriers → safe early exit.
        if (GEMVF_INPUT_MODE == GEMVF_MODE_PLAIN && n_start >= N_total) return;
    } else {
        b       = tg_id / n_tgs_per_batch;
        n_start = (tg_id % n_tgs_per_batch) * rows_per_tg;
        b_hi    = b + 1u;
        if (b >= B) return;
    }

    // ── Phase 1: RMSNorm (RMSNORM mode only) ─────────────────────────────
    // PLAIN: no Phase 1 — x is read directly in Phase 2 (no TG memory used).
    // RMSNORM: 2-pass normalize; ALL threads must participate in every barrier.
    if (GEMVF_INPUT_MODE == GEMVF_MODE_RMSNORM) {
        if (GEMVF_BATCH_IN_TG) {
            // B separate norm passes stored contiguously:
            //   tg_buf[0..B*K-1] = x_norms[0..B-1],
            //   tg_buf[B*K..B*K+rpt-1] = sg_sums (reused per pass),
            //   tg_buf[B*K+rpt] = inv_rms (reused per pass).
            threadgroup float* tg_sg_sums = tg_buf + B * K;
            threadgroup float* tg_inv_rms = tg_buf + B * K + rows_per_tg;
            for (uint bb = 0u; bb < B; ++bb) {
                threadgroup float* tg_xb  = tg_buf + bb * K;
                device const float* x_row = x + bb * K;
                float partial_sq = 0.0f;
                for (uint k = tid; k < K; k += tg_size) {
                    float v = x_row[k];
                    tg_xb[k] = v;
                    partial_sq = fma(v, v, partial_sq);
                }
                float sg_sq = simd_sum(partial_sq);
                if (simd_lane == 0u) tg_sg_sums[simd_id] = sg_sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float total_sq = 0.0f;
                    for (uint s = 0u; s < rows_per_tg; ++s) total_sq += tg_sg_sums[s];
                    tg_inv_rms[0] = rsqrt(total_sq / float(K) + GEMVF_RN_EPS);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_rms = tg_inv_rms[0];
                for (uint k = tid; k < K; k += tg_size) {
                    float wi = bf16_to_f32_bits(norm_w[k]);
                    tg_xb[k] = tg_xb[k] * inv_rms * (1.0f + wi);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            threadgroup float* tg_x       = tg_buf;
            threadgroup float* tg_sg_sums = tg_buf + K;
            threadgroup float* tg_inv_rms = tg_buf + K + rows_per_tg;

            device const float* x_row = x + b * K;
            float partial_sq = 0.0f;
            for (uint k = tid; k < K; k += tg_size) {
                float v = x_row[k];
                tg_x[k] = v;
                partial_sq = fma(v, v, partial_sq);
            }
            float sg_sq = simd_sum(partial_sq);
            if (simd_lane == 0u) {
                tg_sg_sums[simd_id] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float total_sq = 0.0f;
                for (uint s = 0u; s < rows_per_tg; ++s) {
                    total_sq += tg_sg_sums[s];
                }
                tg_inv_rms[0] = rsqrt(total_sq / float(K) + GEMVF_RN_EPS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float inv_rms = tg_inv_rms[0];
            for (uint k = tid; k < K; k += tg_size) {
                float wi = bf16_to_f32_bits(norm_w[k]);
                tg_x[k] = tg_x[k] * inv_rms * (1.0f + wi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // All threads past Phase 1; early return is safe below.
        }
    }

    // ── Phase 2: Each simdgroup dot-products for b in [b..b_hi) ─────────
    // BATCH_IN_TG=false: b_hi = b+1, runs once (identical to previous code).
    // BATCH_IN_TG=true:  b_hi = B,   runs B times; W loaded once, reused.
    uint n = n_start + simd_id;
    if (n >= N_total) return;

    if (GEMVF_FUSE_SWIGLU_OUT) {
        device const bfloat* W_gate_row = W0 + n * K;
        device const bfloat* W_up_row   = W1 + n * K;
        for (uint bb = b; bb < b_hi; ++bb) {
            threadgroup const float* tg_xb =
                GEMVF_BATCH_IN_TG ? (tg_buf + bb * K) : tg_buf;
            float gate_j, up_j;
            if (GEMVF_INPUT_MODE == GEMVF_MODE_PLAIN) {
                gemvf_dot_paired_plain(W_gate_row, W_up_row,
                                       x + bb * K, K, simd_lane, gate_j, up_j);
            } else {
                gemvf_dot_paired(W_gate_row, W_up_row,
                                 tg_xb, K, simd_lane, gate_j, up_j);
            }
            if (simd_lane == 0u) {
                float silu_val = gate_j / (1.0f + exp(-gate_j));
                float h = silu_val * up_j;
                uint out_idx = bb * N_total + n;
                if (GEMVF_ACCUMULATE) y[out_idx] += h;
                else                  y[out_idx]  = h;
            }
        }
    } else {
        uint local_row;
        device const bfloat* W_seg = gemvf_select_seg(
            n, N0, N1, N2, W0, W1, W2, W3, K, GEMVF_N_SEGS, local_row);
        device const bfloat* W_row = W_seg + local_row * K;
        for (uint bb = b; bb < b_hi; ++bb) {
            threadgroup const float* tg_xb =
                GEMVF_BATCH_IN_TG ? (tg_buf + bb * K) : tg_buf;
            float result;
            if (GEMVF_INPUT_MODE == GEMVF_MODE_PLAIN) {
                result = gemvf_dot_plain(W_row, x + bb * K, K, simd_lane);
            } else {
                result = gemvf_dot_tg(W_row, tg_xb, K, simd_lane);
            }
            if (simd_lane == 0u) {
                uint out_idx = bb * N_total + n;
                if (GEMVF_ACCUMULATE) y[out_idx] += result;
                else                  y[out_idx]  = result;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 2  —  gemvf_lmhead_argmax
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemvf_lmhead_argmax(
    device const bfloat*    W            [[buffer(0)]],
    device const float*     x            [[buffer(1)]],
    device const uint16_t*  norm_w       [[buffer(2)]],
    device       float*     partial_vals [[buffer(3)]],
    device       uint*      partial_idxs [[buffer(4)]],
    device       float*     logits       [[buffer(5)]],
    constant     uint&      N_vocab      [[buffer(6)]],
    constant     uint&      K            [[buffer(7)]],
    constant     uint&      N_TG         [[buffer(8)]],
    // buffer(9) = B: only bound when GEMVF_BATCH_IN_TG=true; unused otherwise.
    constant     uint&      B            [[buffer(9)]],
    threadgroup  float*     tg_buf       [[threadgroup(0)]],
    uint tid       [[thread_position_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    uint rpt      = (uint)GEMVF_ROWS_PER_TG;
    uint tg_size  = rpt * 32u;
    uint n_start  = tg_id * rpt;

    if (GEMVF_BATCH_IN_TG) {
        // ── BATCH_IN_TG path: B separate norms + B dot products per TG ──
        //
        // TG memory layout (B tokens, all float unless noted):
        //   [0 .. B*K-1]                       x_norms[0..B-1]  [B*K]
        //   [B*K .. B*K+rpt-1]                 sg_sums (reused) [rpt]
        //   [B*K+rpt]                          inv_rms (reused) [1]
        //   [B*K+rpt+1 .. B*K+rpt+1+B*rpt-1]  dot_vals         [B*rpt]
        //   [B*K+rpt+1+B*rpt ..]  (uint cast)  dot_idxs         [B*rpt]
        threadgroup float* tg_sg_sums = tg_buf + B * K;
        threadgroup float* tg_inv_rms = tg_buf + B * K + rpt;
        threadgroup float* tg_dot_val = tg_buf + B * K + rpt + 1u;
        threadgroup uint*  tg_dot_idx = (threadgroup uint*)(tg_buf + B * K + rpt + 1u + B * rpt);

        // ── Phase 1: B sequential RMSNorm passes ─────────────────────────
        for (uint bb = 0u; bb < B; ++bb) {
            threadgroup float* tg_xb  = tg_buf + bb * K;
            device const float* x_row = x + bb * K;
            float partial_sq = 0.0f;
            for (uint k = tid; k < K; k += tg_size) {
                float v = x_row[k];
                tg_xb[k] = v;
                partial_sq = fma(v, v, partial_sq);
            }
            float sg_sq = simd_sum(partial_sq);
            if (simd_lane == 0u) tg_sg_sums[simd_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total_sq = 0.0f;
                for (uint s = 0u; s < rpt; ++s) total_sq += tg_sg_sums[s];
                tg_inv_rms[0] = rsqrt(total_sq / float(K) + GEMVF_RN_EPS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_rms = tg_inv_rms[0];
            for (uint k = tid; k < K; k += tg_size) {
                float wi = bf16_to_f32_bits(norm_w[k]);
                tg_xb[k] = tg_xb[k] * inv_rms * (1.0f + wi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ── Phase 2: B dot products — W row loaded once, reused ──────────
        uint n = n_start + simd_id;
        device const bfloat* W_row = (n < N_vocab) ? W + n * K : W;  // safe ptr
        for (uint bb = 0u; bb < B; ++bb) {
            float logit_val = -INFINITY;
            if (n < N_vocab) {
                logit_val = gemvf_dot_tg(W_row, tg_buf + bb * K, K, simd_lane);
                if (simd_lane == 0u && GEMVF_EMIT_LOGITS)
                    logits[bb * N_vocab + n] = logit_val;
            }
            if (simd_lane == 0u) {
                tg_dot_val[bb * rpt + simd_id] = logit_val;
                tg_dot_idx[bb * rpt + simd_id] = n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── Phase 3: Per-TG argmax for each b ────────────────────────────
        if (tid == 0u) {
            for (uint bb = 0u; bb < B; ++bb) {
                float best_val = tg_dot_val[bb * rpt];
                uint  best_idx = tg_dot_idx[bb * rpt];
                for (uint s = 1u; s < rpt; ++s) {
                    float v = tg_dot_val[bb * rpt + s];
                    uint  i = tg_dot_idx[bb * rpt + s];
                    if (v > best_val || (v == best_val && i < best_idx)) {
                        best_val = v;
                        best_idx = i;
                    }
                }
                partial_vals[bb * N_TG + tg_id] = best_val;
                partial_idxs[bb * N_TG + tg_id] = best_idx;
            }
        }
    } else {
        // ── B=1 path (unchanged) ─────────────────────────────────────────
        //
        // TG memory layout (B=1):
        //   [0 .. K-1]            x_norm    [K]
        //   [K .. K+rpt-1]        sg_sums   [rpt]
        //   [K+rpt]               inv_rms   [1]
        //   [K+rpt+1 .. K+2*rpt]  dot_vals  [rpt]
        //   [K+2*rpt+1 ..] (uint) dot_idxs  [rpt]
        threadgroup float* tg_x       = tg_buf;
        threadgroup float* tg_sg_sums = tg_buf + K;
        threadgroup float* tg_inv_rms = tg_buf + K + rpt;
        threadgroup float* tg_dot_val = tg_buf + K + rpt + 1u;
        threadgroup uint*  tg_dot_idx =
            (threadgroup uint*)(tg_buf + K + rpt + 1u + rpt);

        // ── Phase 1: RMSNorm ─────────────────────────────────────────────
        {
            float partial_sq = 0.0f;
            for (uint k = tid; k < K; k += tg_size) {
                float v = x[k];
                tg_x[k] = v;
                partial_sq = fma(v, v, partial_sq);
            }
            float sg_sq = simd_sum(partial_sq);
            if (simd_lane == 0u) {
                tg_sg_sums[simd_id] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float total_sq = 0.0f;
                for (uint s = 0u; s < rpt; ++s) {
                    total_sq += tg_sg_sums[s];
                }
                tg_inv_rms[0] = rsqrt(total_sq / float(K) + GEMVF_RN_EPS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float inv_rms = tg_inv_rms[0];
            for (uint k = tid; k < K; k += tg_size) {
                float wi = bf16_to_f32_bits(norm_w[k]);
                tg_x[k] = tg_x[k] * inv_rms * (1.0f + wi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ── Phase 2: GEMV dot per simdgroup ──────────────────────────────
        uint n = n_start + simd_id;
        float logit_val = -INFINITY;
        if (n < N_vocab) {
            device const bfloat* W_row = W + n * K;
            logit_val = gemvf_dot_tg(W_row, tg_x, K, simd_lane);

            if (simd_lane == 0u && GEMVF_EMIT_LOGITS) {
                logits[n] = logit_val;
            }
        }

        // ── Phase 3: Per-TG max+argmax across rpt rows ───────────────────
        if (simd_lane == 0u) {
            tg_dot_val[simd_id] = logit_val;
            tg_dot_idx[simd_id] = n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_val = tg_dot_val[0];
            uint  best_idx = tg_dot_idx[0];
            for (uint s = 1u; s < rpt; ++s) {
                float v = tg_dot_val[s];
                uint  i = tg_dot_idx[s];
                if (v > best_val || (v == best_val && i < best_idx)) {
                    best_val = v;
                    best_idx = i;
                }
            }
            partial_vals[tg_id] = best_val;
            partial_idxs[tg_id] = best_idx;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 3  —  gemvf_argmax_reduce
// ═══════════════════════════════════════════════════════════════════════════
// REDUCE_TG = 1024 (must be power of two, set at dispatch time).
kernel void gemvf_argmax_reduce(
    device const float* partial_vals [[buffer(0)]],
    device const uint*  partial_idxs [[buffer(1)]],
    device       uint*  result_idx   [[buffer(2)]],
    constant     uint&  N_TG         [[buffer(3)]],
    threadgroup  float* tg_vals      [[threadgroup(0)]],
    uint tid      [[thread_position_in_threadgroup]],
    uint tg_size  [[threads_per_threadgroup]])
{
    // tg_idxs lives immediately after tg_vals
    threadgroup uint* tg_idxs = (threadgroup uint*)(tg_vals + tg_size);

    // Each thread scans its share of partial_vals with a grid-strided loop
    float best_val = -INFINITY;
    uint  best_idx = 0u;
    for (uint i = tid; i < N_TG; i += tg_size) {
        float v = partial_vals[i];
        uint  idx = partial_idxs[i];
        if (v > best_val || (v == best_val && idx < best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }

    tg_vals[tid] = best_val;
    tg_idxs[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Power-of-two tree reduction
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = tg_vals[tid + stride];
            uint  oi = tg_idxs[tid + stride];
            if (ov > tg_vals[tid] ||
                (ov == tg_vals[tid] && oi < tg_idxs[tid])) {
                tg_vals[tid] = ov;
                tg_idxs[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        result_idx[0] = tg_idxs[0];
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 4  —  gemvf_splitk_p1  (split-K pass 1)
// ═══════════════════════════════════════════════════════════════════════════
// Deterministic split-K pass 1 for PLAIN GEMV on small-N shapes.
// Each TG handles one (k-slice s, batch b, row n) triple.
// Writes partial_dot to partials[s, b, n] (no atomics, no conflicts).
//
// ABI (Buffers):
//   buffer(0): device const bfloat* W        [N, K]
//   buffer(1): device const float*  x        [B, K]
//   buffer(2): device       float*  partials [S*B*N]  (layout: [S][B][N])
//   buffer(3): constant uint& N
//   buffer(4): constant uint& K
//   buffer(5): constant uint& B
//
// Function constants:
//   23 (int)  GEMVF_ROWS_PER_TG   1 recommended for small-N
//   26 (int)  GEMVF_SPLITK_S      number of K-slices S (1..8)
//
// Dispatch (dispatch_threadgroups=True):
//   grid        = (ceil(N/rpt) * B * S, 1, 1)
//   threadgroup = (rpt * 32, 1, 1)
kernel void gemvf_splitk_p1(
    device const bfloat* W        [[buffer(0)]],
    device const float*  x        [[buffer(1)]],
    device       float*  partials  [[buffer(2)]],
    constant     uint&   N         [[buffer(3)]],
    constant     uint&   K         [[buffer(4)]],
    constant     uint&   B         [[buffer(5)]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint tg_id     [[threadgroup_position_in_grid]])
{
    uint rpt = (uint)GEMVF_ROWS_PER_TG;
    uint S   = (uint)GEMVF_SPLITK_S;

    // ── Decode TG id ─────────────────────────────────────────────────────
    // BATCH_IN_TG=false (default):
    //   grid = (n_tgs * B * S, 1, 1)
    //   tg_id = s * (B * n_tgs) + b * n_tgs + tg_in_batch
    // BATCH_IN_TG=true:
    //   grid = (n_tgs * S, 1, 1)
    //   tg_id = s * n_tgs + tg_in_slice; inner B loop for dot products.
    uint n_tgs = (N + rpt - 1u) / rpt;
    uint s_idx, b_start, n_base;
    if (GEMVF_BATCH_IN_TG) {
        s_idx   = tg_id / n_tgs;
        n_base  = (tg_id % n_tgs) * rpt;
        b_start = 0u;
    } else {
        s_idx   = tg_id / (B * n_tgs);
        uint rem = tg_id % (B * n_tgs);
        b_start = rem / n_tgs;
        n_base  = (rem % n_tgs) * rpt;
    }
    uint n = n_base + simd_id;
    if (n >= N) return;

    // K-slice range  [k_start, k_end)
    uint K_per_slice = (K + S - 1u) / S;
    uint k_start = s_idx * K_per_slice;
    if (k_start >= K) return;
    uint k_end   = min(k_start + K_per_slice, K);
    uint K_slice = k_end - k_start;

    uint b_hi = GEMVF_BATCH_IN_TG ? B : b_start + 1u;

    // W row for this n (same for all b; loaded once per TG when BATCH_IN_TG=true)
    device const bfloat* W_row = W + n * K + k_start;

    for (uint bb = b_start; bb < b_hi; ++bb) {
        device const float* x_row = x + bb * K + k_start;
        float dot_acc = 0.0f;
        uint K_main = (K_slice >> 8u) << 8u;
        for (uint k_base = 0u; k_base < K_main; k_base += 256u) {
            uint k = k_base + simd_lane * 8u;
            bfloat4 w0 = *((device const bfloat4*)(W_row + k));
            bfloat4 w1 = *((device const bfloat4*)(W_row + k + 4u));
            float4  x0 = *((device const float4*)(x_row + k));
            float4  x1 = *((device const float4*)(x_row + k + 4u));
            dot_acc += dot(float4(w0), x0) + dot(float4(w1), x1);
        }
        for (uint k = K_main + simd_lane; k < K_slice; k += 32u) {
            dot_acc = fma(float(W_row[k]), x_row[k], dot_acc);
        }
        // simd_sum must be called uniformly by all lanes in the simdgroup
        float partial = simd_sum(dot_acc);
        if (simd_lane == 0u) {
            // partials layout: [S][B][N]
            partials[s_idx * B * N + bb * N + n] = partial;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 5  —  gemvf_splitk_p2  (split-K pass 2)
// ═══════════════════════════════════════════════════════════════════════════
// Sums S partials for each (b,n) in FIXED order s=0..S-1 → deterministic.
// Batch-invariant: (b,n) ↔ global thread index; S constant per shape.
//
// ABI (Buffers):
//   buffer(0): device const float* partials [S*B*N]  (layout: [S][B][N])
//   buffer(1): device       float* y        [B*N]    (layout: [B][N])
//   buffer(2): constant uint& N
//   buffer(3): constant uint& B
//
// Function constants:
//   21 (bool) GEMVF_ACCUMULATE   true → y += sum  (residual-add fusion)
//   26 (int)  GEMVF_SPLITK_S     number of K-slices S
//
// Dispatch (dispatch_threadgroups=True):
//   grid        = (ceil(N * B / 256), 1, 1)
//   threadgroup = (256, 1, 1)
kernel void gemvf_splitk_p2(
    device const float* partials [[buffer(0)]],
    device       float* y        [[buffer(1)]],
    constant     uint&  N        [[buffer(2)]],
    constant     uint&  B        [[buffer(3)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint idx = tg_id * 256u + tid;    // global index = b * N + n
    if (idx >= N * B) return;

    uint S = (uint)GEMVF_SPLITK_S;
    // Sequential fixed-order sum → deterministic regardless of scheduling
    float sum = 0.0f;
    for (uint s = 0u; s < S; ++s) {
        sum += partials[s * N * B + idx];
    }

    if (GEMVF_ACCUMULATE) y[idx] += sum;
    else                  y[idx]  = sum;
}
