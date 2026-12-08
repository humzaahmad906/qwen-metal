/*
 * gdnf_prefill.metal — Chunked GDN prefill kernel for Qwen3.5-0.8B.
 * MSL 3.1, -fno-fast-math
 *
 * gdnf_prefill_chunked: Implements the HF torch_chunk_gated_delta_rule
 * algorithm. Chunk size C=16 chosen for 2× better arithmetic intensity
 * vs C=8 (MLX), while keeping the C×C intra-chunk matrices small and
 * the Neumann solve (4 squarings for C=16) cheap.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * ALGORITHM (per chunk c, one threadgroup per head h)
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Inputs at start of chunk: S_col[dk] = state[h, dk, j] in registers.
 * valid = min(C, T - c*C) tokens in this chunk (handles T % C != 0).
 *
 * Step 1 — Thread 0 (sequential, then broadcast via barrier 1):
 *   gamma[i]       = cumsum of g[t0+i, h] over i=0..valid-1
 *   ut_sys[i,r]    = beta[i] * dot(k[i],k[r]) * exp(gamma[i]-gamma[r])  r<=i
 *   intra[i,r]     = dot(q[i],k[r]) * exp(gamma[i]-gamma[r])            r<=i
 *
 * Step 2 — All threads j (parallel, independent per j column):
 *   stored_v[i]  := fwd_subst(ut_sys, beta[i]*v[t0+i,h,j])  for i=0..valid-1
 *   k_cdec_tg[i*DK+j] := fwd_subst(ut_sys, beta[i]*k[i,j]*exp(gamma[i]))
 *   (barrier 2 after: syncs k_cdec_tg for cross-thread read)
 *
 * Step 3 — All threads j (parallel):
 *   v_new[i] := stored_v[i] - sum_dk k_cdec_tg[i*DK+dk] * S_col[dk]
 *   inter[i] := sum_dk q[i,dk]*exp(gamma[i]) * S_col[dk]
 *   intra[i] := sum_r intra_tg[i*C+r] * v_new[r]
 *   o[t0+i, h*DV+j] = inter[i] + intra[i]
 *
 * Step 4 — All threads j (parallel):
 *   S_col[dk] = chunk_decay * S_col[dk]
 *               + sum_i k[t0+i,h,dk]*exp(gamma_last-gamma[i]) * v_new[i]
 *
 * Total barriers: 2 per chunk (vs v0's ~18 per token = 18*C per chunk).
 * For T=2048, C=16: 256 barriers vs v0's 36864.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * BUFFER ABI
 * ═══════════════════════════════════════════════════════════════════════════
 *   0 : device const float*  qkv_conv [T, 6144]   post-conv (SiLU applied) raw q/k/v;
 *                            L2-norm of q and k and q-scale (1/sqrt(DK)) are
 *                            applied INSIDE this kernel by thread 0 for each
 *                            chunk.  Layout matches gdn_recurrent:
 *                            q = qkv_conv[t, h*DK : (h+1)*DK]
 *                            k = qkv_conv[t, H*DK+h*DK : H*DK+(h+1)*DK]
 *                            v = qkv_conv[t, 2*H*DK+h*DV : 2*H*DK+(h+1)*DV]
 *   1 : device const float*  g_buf    [T, H]   decay in log space (fp32, <=0)
 *   2 : device const float*  beta_buf [T, H]   update gate (0,1)
 *   3 : device       float*  state    [H,DK,DV]  recurrent state (read+write)
 *   4 : device       float*  o_out    [T,H,DV]   output
 *   5 : constant     uint&   T_len
 *
 * Function constants: FC(0)=GDN_H_V, FC(1)=GDN_DK, FC(2)=GDN_DV (same as gdn.metal)
 *
 * Grid / threadgroup
 *   grid        = (H=16, 1, 1)   dispatch_threadgroups = true
 *   threadgroup = (DV=128, 1, 1)
 *   threadgroup_memory[0] = (C + C + C + C*C + C*C + C*DK) * sizeof(float)
 *                         = (16+16+16 + 256 + 256 + 2048) * 4 = 10432 bytes
 *   Layout:
 *     tg[0   .. C-1]           : gamma[C=16]
 *     tg[C   .. 2C-1]          : inv_k_norm[C=16]  (1/||k[i]||, per token)
 *     tg[2C  .. 3C-1]          : inv_q_norm[C=16]  (1/||q[i]||/sqrt(DK))
 *     tg[3C  .. 3C+C*C-1]     : ut_sys[C*C=256]  lower-tri (using normed k)
 *     tg[3C+C*C .. 3C+2*C*C-1]: intra_tg[C*C=256]
 *     tg[3C+2*C*C ..]         : k_cdec_tg[C*DK=2048]
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

constant int GDN_H_V [[function_constant(0)]];
constant int GDN_DK  [[function_constant(1)]];
constant int GDN_DV  [[function_constant(2)]];

#define GDNF_C 16u   // chunk size

kernel void gdnf_prefill_chunked(
    device  const float*  qkv_conv [[buffer(0)]],
    device  const float*  g_buf    [[buffer(1)]],
    device  const float*  beta_buf [[buffer(2)]],
    device        float*  state    [[buffer(3)]],
    device        float*  o_out    [[buffer(4)]],
    constant      uint&   T_len    [[buffer(5)]],
    threadgroup   float*  tg_mem   [[threadgroup(0)]],
    uint h [[threadgroup_position_in_grid]],
    uint j [[thread_position_in_threadgroup]])
{
    const uint H  = (uint)GDN_H_V;
    const uint DK = (uint)GDN_DK;
    const uint DV = (uint)GDN_DV;
    const uint C  = GDNF_C;

    // ── Threadgroup memory sub-arrays ─────────────────────────────────────
    threadgroup float* gamma_tg      = tg_mem;
    threadgroup float* inv_k_norm_tg = tg_mem + C;
    threadgroup float* inv_q_norm_tg = tg_mem + 2u*C;
    threadgroup float* ut_sys_tg     = tg_mem + 3u*C;
    threadgroup float* intra_tg      = tg_mem + 3u*C + C*C;
    threadgroup float* k_cdec_tg     = tg_mem + 3u*C + 2u*C*C;

    // ── Strides and offsets ───────────────────────────────────────────────
    const uint QKV_STRIDE = 2u * H * DK + H * DV;   // = 6144
    const uint q_off      = h * DK;
    const uint k_off      = H * DK + h * DK;
    const uint v_off      = 2u * H * DK + h * DV;

    // ── Load recurrent state column S[h, :, j] into registers ────────────
    const uint state_base = h * DK * DV;
    float S_col[128];
    for (uint dk = 0u; dk < DK; dk++) {
        S_col[dk] = state[state_base + dk * DV + j];
    }

    const uint T         = T_len;
    const uint num_chunks = (T + C - 1u) / C;

    // ════════════════════════════════════════════════════════════════════════
    // Chunk loop
    // ════════════════════════════════════════════════════════════════════════
    for (uint chunk = 0u; chunk < num_chunks; chunk++) {
        const uint t0    = chunk * C;
        const uint t_end = (t0 + C < T) ? (t0 + C) : T;
        const uint valid = t_end - t0;

        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        // STEP 1: Thread 0 computes gamma, ut_sys, intra_tg sequentially.
        //         All other threads wait for barrier 1.
        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if (j == 0u) {
            // gamma: cumulative log-decay
            float cum = 0.0f;
            for (uint i = 0u; i < valid; i++) {
                cum += g_buf[(t0 + i) * H + h];
                gamma_tg[i] = cum;
            }
            for (uint i = valid; i < C; i++) gamma_tg[i] = cum;

            // L2 norms of k[i] and q[i] for each token in chunk
            for (uint i = 0u; i < valid; i++) {
                float kk = 0.0f, qq = 0.0f;
                for (uint dk = 0u; dk < DK; dk++) {
                    float kv = qkv_conv[(t0+i)*QKV_STRIDE + k_off + dk];
                    float qv = qkv_conv[(t0+i)*QKV_STRIDE + q_off + dk];
                    kk += kv * kv;
                    qq += qv * qv;
                }
                inv_k_norm_tg[i] = rsqrt(kk + 1e-6f);
                inv_q_norm_tg[i] = rsqrt(qq + 1e-6f) * rsqrt((float)DK);
            }
            for (uint i = valid; i < C; i++) {
                inv_k_norm_tg[i] = 1.0f;
                inv_q_norm_tg[i] = 1.0f;
            }

            // ut_sys[i,r] = beta_i * dot(k_norm[i], k_norm[r]) * pairwise(i,r)
            // intra_tg[i,r] = dot(q_scaled[i], k_norm[r]) * pairwise(i,r)
            for (uint i = 0u; i < valid; i++) {
                float beta_i  = beta_buf[(t0 + i) * H + h];
                float gamma_i = gamma_tg[i];
                float ink_i   = inv_k_norm_tg[i];
                float inq_i   = inv_q_norm_tg[i];

                for (uint r = 0u; r <= i; r++) {
                    float gamma_r = gamma_tg[r];
                    float pair    = exp(gamma_i - gamma_r);
                    float ink_r   = inv_k_norm_tg[r];

                    float dot_kk = 0.0f, dot_qk = 0.0f;
                    for (uint dk = 0u; dk < DK; dk++) {
                        float k_i = qkv_conv[(t0+i)*QKV_STRIDE + k_off + dk] * ink_i;
                        float k_r = qkv_conv[(t0+r)*QKV_STRIDE + k_off + dk] * ink_r;
                        float q_i = qkv_conv[(t0+i)*QKV_STRIDE + q_off + dk] * inq_i;
                        dot_kk += k_i * k_r;
                        dot_qk += q_i * k_r;
                    }
                    ut_sys_tg[i * C + r] = beta_i * dot_kk * pair;
                    intra_tg[i * C + r]  = dot_qk * pair;
                }
                // upper triangle: zero
                for (uint r = i+1u; r < C; r++) {
                    ut_sys_tg[i * C + r] = 0.0f;
                    intra_tg[i * C + r]  = 0.0f;
                }
            }
            for (uint i = valid; i < C; i++) {
                for (uint r = 0u; r < C; r++) {
                    ut_sys_tg[i * C + r] = 0.0f;
                    intra_tg[i * C + r]  = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 1

        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        // STEP 2: All 128 threads run forward substitution in parallel.
        //         Each thread j works on its own j-column independently.
        //         Writes stored_v[0..C-1] to local registers, k_cdec_tg to tg.
        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        // stored_v_local[i] = Neumann-solved new_values[i, j]
        // k_cdec_tg[i*DK+j] = Neumann-solved k_cumdecay[i, j]  (j < DK)
        float stored_v[GDNF_C];

        for (uint i = 0u; i < C; i++) {
            float rhs_v = 0.0f;
            float rhs_k = 0.0f;
            if (i < valid) {
                float beta_i = beta_buf[(t0 + i) * H + h];
                float v_ij   = qkv_conv[(t0 + i) * QKV_STRIDE + v_off + j];
                // k and q are l2-normed using per-token scale from tg
                float k_ij   = qkv_conv[(t0 + i) * QKV_STRIDE + k_off + j]
                              * inv_k_norm_tg[i];
                float g_cum  = gamma_tg[i];
                rhs_v = beta_i * v_ij;
                rhs_k = beta_i * k_ij * exp(g_cum);
            }
            for (uint r = 0u; r < i; r++) {
                float l_ir = ut_sys_tg[i * C + r];
                rhs_v -= l_ir * stored_v[r];
                rhs_k -= l_ir * k_cdec_tg[r * DK + j];
            }
            stored_v[i]            = rhs_v;
            k_cdec_tg[i * DK + j]  = rhs_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 2: sync k_cdec_tg

        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        // STEP 3: Compute v_new, output, then state update. All local.
        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        const float gamma_last  = gamma_tg[valid > 0u ? valid - 1u : 0u];
        const float chunk_decay = exp(gamma_last);

        // v_new[i] = stored_v[i] - sum_dk k_cdec[i,dk] * S_col[dk]
        float v_new_local[GDNF_C];
        for (uint i = 0u; i < valid; i++) {
            float v_corr = 0.0f;
            for (uint dk = 0u; dk < DK; dk++) {
                v_corr += k_cdec_tg[i * DK + dk] * S_col[dk];
            }
            v_new_local[i] = stored_v[i] - v_corr;
        }

        // Output: o[i,j] = inter[i,j] + intra[i,j]
        for (uint i = 0u; i < valid; i++) {
            float gamma_i = gamma_tg[i];
            float exp_gi  = exp(gamma_i);

            // inter: q_dec[i] . S_col  (q_dec[i,dk] = q_norm[i,dk] * exp_gi)
            float inq_i   = inv_q_norm_tg[i];  // includes 1/sqrt(DK)
            float inter_j = 0.0f;
            for (uint dk = 0u; dk < DK; dk++) {
                float q_i_dk = qkv_conv[(t0 + i) * QKV_STRIDE + q_off + dk] * inq_i;
                inter_j += q_i_dk * exp_gi * S_col[dk];
            }

            // intra: sum_r intra_tg[i,r] * v_new[r]
            float intra_j = 0.0f;
            for (uint r = 0u; r <= i; r++) {
                intra_j += intra_tg[i * C + r] * v_new_local[r];
            }

            o_out[(t0 + i) * H * DV + h * DV + j] = inter_j + intra_j;
        }

        // State update: S[dk,j] = chunk_decay*S[dk,j] + sum_i k_inv[i,dk]*v_new[i,j]
        // k_inv[i,dk] = k_norm[i,dk] * exp(gamma_last - gamma[i])
        for (uint dk = 0u; dk < DK; dk++) {
            float acc = 0.0f;
            for (uint i = 0u; i < valid; i++) {
                float k_i_dk  = qkv_conv[(t0 + i) * QKV_STRIDE + k_off + dk]
                              * inv_k_norm_tg[i];
                float scale_i = exp(gamma_last - gamma_tg[i]);
                acc += k_i_dk * scale_i * v_new_local[i];
            }
            S_col[dk] = chunk_decay * S_col[dk] + acc;
        }

        // Barrier 3: the state update (above) reads gamma_tg and inv_k_norm_tg from
        // threadgroup memory.  Without this barrier, simd-group 0 can loop back and
        // thread-0 can overwrite those arrays for the NEXT chunk while simd-groups
        // 1-3 are still reading them for THIS chunk.  Barrier 3 ensures every simd
        // group finishes reading before thread-0 may write.
        threadgroup_barrier(mem_flags::mem_threadgroup);  // barrier 3
    }  // chunk loop

    // ── Write back recurrent state ─────────────────────────────────────────
    for (uint dk = 0u; dk < DK; dk++) {
        state[state_base + dk * DV + j] = S_col[dk];
    }
}
