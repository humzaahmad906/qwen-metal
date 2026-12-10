/*
 * attns_steel.metal — Steel-attention prefill for head_dim=256.
 *
 * Copyright © 2024-25 Apple Inc. (steel_attention structure — MIT License)
 * See THIRD_PARTY_NOTICES.md for the full Apple Inc. MIT notice.
 * QIE adaptations: bf16/fp32 Q buffer (FC28), [HK,cap,HD] KV-cache layout,
 *   chunked prefill via pos0, GQA, fused sigmoid gate (fp32 O),
 *   split-bf16 mode (Q = Q_hi + Q_lo, P = P_hi + P_lo MMAs).
 *
 * Tile params (match steel_attention structure, chosen to fit 32 KB TGSM):
 *   BQ = 32   Q rows per threadgroup
 *   BK = 16   KV rows per tile
 *   BD = 256  head dim
 *   WM = 4, WN = 1  → 4 simdgroups, TQ = BQ/(WM*WN*8) = 1
 *   TK = BK/8 = 2   K fragments per tile
 *   TD = BD/8 = 32  head-dim fragments
 *
 * TGSM:
 *   Q_smem  : BQ*(BD+padQ) = 32*264 bfloats = 16896 bytes  (plain mode; unused in split)
 *   KV_smem : S_LDK*BD     = 24*256 bfloats = 12288 bytes
 *   Total   : 29184 bytes  (< 32768)
 *
 * Grid  : (ceil(T_new/BQ), HQ, 1)
 * TGroup: (128, 1, 1)
 *
 * Function constants:
 *   FC 27 = STEEL_FUSE_GATE
 *   FC 28 = STEEL_SPLIT_BF16  (plain=False → Q buffer is bfloat*;
 *                               split=True  → Q buffer is float*, Q=hi+lo MMAs)
 *   FC200 = align_Q  (T_new % BQ == 0)
 *   FC201 = align_K  (kL    % BK == 0)
 *
 * Split-bf16 mode (FC28=True):
 *   KV must be bf16 (K/V buffers are const device bfloat*).
 *   Q is fp32 (buffer 0 is const device float*).
 *   Q_hi = bfloat(Q_fp32), Q_lo = bfloat(Q_fp32 - Q_hi):
 *     S  += Q_hi * K  +  Q_lo * K  (two bf16 MMAs, fp32 accum)
 *   P_hi = bfloat(P),    P_lo = bfloat(P - P_hi):
 *     O  += P_hi * V  +  P_lo * V  (two bf16 MMAs, fp32 accum)
 *   K and V are exact bf16 — no K/V splitting needed.
 *   TGSM: Q_smem allocated but unused (29184 bytes, < 32KB).
 */

#include <metal_stdlib>
#include "mlx/backend/metal/kernels/steel/attn/attn.h"
#include "common.h"

using namespace metal;
using namespace mlx::steel;

constant bool STEEL_FUSE_GATE   [[function_constant(27)]];
constant bool STEEL_SPLIT_BF16  [[function_constant(28)]];
constant bool _steel_tf_out     [[function_constant(29)]];
constant bool STEEL_TF_OUTPUT   = is_function_constant_defined(_steel_tf_out) && _steel_tf_out;
constant bool align_Q_steel     [[function_constant(200)]];
constant bool align_K_steel     [[function_constant(201)]];

// ---- tile dimensions ----
#define STEEL_BQ   32u
#define STEEL_BK   16u
#define STEEL_BD  256u
#define STEEL_WM    4u
#define STEEL_WN    1u

static constant constexpr short S_padQ = 8;
static constant constexpr short S_padK = 8;
static constant constexpr short S_padV = 8;
static constant constexpr short S_LDQ  = STEEL_BD + S_padQ;   // 264
static constant constexpr short S_LDK  = STEEL_BK + S_padK;   // 24
static constant constexpr short S_LDV  = STEEL_BD + S_padV;   // 264
static constant constexpr short S_TQ   = 1;
static constant constexpr short S_TK   = STEEL_BK / 8;        // 2
static constant constexpr short S_TD   = STEEL_BD / 8;        // 32

// ---- softmax ops (mirror steel_attention.h) ----
struct S_MaxOp {
  template<typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct S_SumOp {
  template<typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct S_MulOp {
  template<typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct S_ExpSubOp {
  template<typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); }
};
struct S_DivOp {
  template<typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x / y; }
};

// ===========================================================================
[[kernel, max_total_threads_per_threadgroup(STEEL_WM * STEEL_WN * 32)]]
void attns_steel_prefill(
    const device uchar*  Q_buf      [[buffer(0)]],  // bfloat* (plain) or float* (split)
    const device bfloat* K_cache    [[buffer(1)]],  // [HK, capacity, HD]
    const device bfloat* V_cache    [[buffer(2)]],  // [HK, capacity, HD]
    const device float*  gate_in    [[buffer(3)]],  // [HQ, T_new, HD]
    device float*        O_out      [[buffer(4)]],  // [HQ, T_new, HD] or [T_new, HQ, HD]
    constant uint&       T_new      [[buffer(5)]],
    constant uint&       pos0       [[buffer(6)]],
    constant uint&       capacity   [[buffer(7)]],
    constant uint&       gqa_factor [[buffer(8)]],
    constant uint&       hq_total   [[buffer(9)]],  // = HQ; used for token-first O stride
    uint simd_lane_id  [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid          [[threadgroup_position_in_grid]])
{
    constexpr int BQ = STEEL_BQ, BK = STEEL_BK, BD = STEEL_BD;
    constexpr int tgp_size = STEEL_WM * STEEL_WN * 32;   // 128
    constexpr short TQ = S_TQ, TK = S_TK, TD = S_TD;

    uint q_block = tid.x;
    uint h_q     = tid.y;
    uint h_k     = h_q / gqa_factor;

    if (q_block * BQ >= T_new) return;

    int kL = int(pos0) + int(T_new);
    int NK = (kL + BK - 1) / BK;
    int NK_aligned = NK - 1;
    int kL_rem = kL - NK_aligned * BK;

    int qL_rows_in_block = int(T_new) - int(q_block) * BQ;
    if (qL_rows_in_block > BQ) qL_rows_in_block = BQ;
    bool is_last_q_block = !align_Q_steel && (int(q_block) == (int(T_new + BQ - 1) / BQ - 1));
    uint q_valid_rows = uint(qL_rows_in_block);

    // ---- source pointers ----
    const device bfloat* Q_bf16_base = reinterpret_cast<const device bfloat*>(Q_buf)
        + h_q * T_new * BD + q_block * BQ * BD;
    const device float*  Q_fp32_base = reinterpret_cast<const device float*>(Q_buf)
        + h_q * T_new * BD + q_block * BQ * BD;
    const device bfloat* K_base = K_cache + h_k * capacity * BD;
    const device bfloat* V_base = V_cache + h_k * capacity * BD;
    device float*        O_base = O_out + h_q * T_new * BD + q_block * BQ * BD;

    // ---- TGSM ----
    // Q_smem: used in plain mode; allocated always (keeps single kernel, 29184 < 32KB).
    // KV_smem: shared K/V staging buffer.
    threadgroup bfloat Q_smem[STEEL_BQ * S_LDQ];           // 16896 bytes
    threadgroup bfloat KV_smem[S_LDK * STEEL_BD];          // 12288 bytes
    threadgroup bfloat* Ks = KV_smem;
    threadgroup bfloat* Vs = KV_smem;

    // ---- K/V loaders ----
    using KBlockLoader = BlockLoaderT<bfloat, STEEL_BK, STEEL_BD,
                                      /*kDstStrRow=*/1, /*kDstStrCol=*/S_LDK,
                                      /*reduction_dim=*/0, tgp_size>;
    using VBlockLoader = BlockLoaderT<bfloat, STEEL_BK, STEEL_BD,
                                      /*kDstStrRow=*/S_LDV, /*kDstStrCol=*/1,
                                      /*reduction_dim=*/0, tgp_size>;
    KBlockLoader loader_k(K_base, BD, Ks, simd_group_id, simd_lane_id);
    VBlockLoader loader_v(V_base, BD, Vs, simd_group_id, simd_lane_id);

    // ---- MMA types ----
    using MMAFrag_t = BaseMMAFrag<float, 8, 8>;
    MMATile<float, TQ, 1,  MMAFrag_t> Qtile;
    MMATile<float, 1,  TK, MMAFrag_t> Ktile;
    MMATile<float, TQ, TK, MMAFrag_t> Stile;
    MMATile<float, TQ, TD, MMAFrag_t> Otile;
    Otile.clear();

    // ---- simd coordinates (needed before Q load in split mode) ----
    const short2 simd_coord = MMAFrag_t::get_coord(simd_lane_id);
    const short sm = simd_coord.y;
    const short sn = simd_coord.x;
    const short tm = 8 * int(simd_group_id);   // TQ=1 → 8 rows per simdgroup

    const short Qs_offset        = (tm + sm) * S_LDQ + sn;
    const short Ks_offset        = sm * S_LDK + sn;
    const short Vs_offset        = sm * S_LDV + sn;
    constexpr short Qs_tile_stride = 8;
    constexpr short Ks_tile_stride = 8 * S_LDK;

    // ---- attention scale (log2 domain) ----
    const float scale = 1.0f / sqrt(float(BD)) * 1.44269504089f;

    // ---- online softmax state ----
    constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;  // TQ * 1 = 1
    float max_score[kRowsPT], sum_score[kRowsPT] = {0};
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) max_score[i] = -65504.0f;

    // ================================================================
    // Plain mode (STEEL_SPLIT_BF16=False):
    //   Load Q bf16 into TGSM via QBlockLoader; Q_fp32_reg not used.
    // Split mode (STEEL_SPLIT_BF16=True):
    //   Load Q fp32 into registers per simdgroup; Q_smem not written.
    // ================================================================

    // Plain: Q → TGSM
    if (!STEEL_SPLIT_BF16) {
        using QBlockLoader = BlockLoaderT<bfloat, STEEL_BQ, STEEL_BD,
                                          /*kDstStrRow=*/S_LDQ, /*kDstStrCol=*/1,
                                          /*reduction_dim=*/1, tgp_size>;
        QBlockLoader loader_q(Q_bf16_base, BD, Q_smem, simd_group_id, simd_lane_id);
        if (is_last_q_block)
            loader_q.load_safe(short2(BD, q_valid_rows));
        else
            loader_q.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Split: Q → fp32 registers (per simdgroup, no barrier needed)
    simdgroup_matrix<float,8,8> Q_fp32_reg[S_TD];
    if (STEEL_SPLIT_BF16) {
        uint q_row_local = uint(tm + sm);
        bool q_valid_reg = (q_block * BQ + q_row_local < T_new);
        STEEL_PRAGMA_UNROLL
        for (short td = 0; td < S_TD; td++) {
            if (q_valid_reg) {
                uint base = q_row_local * BD + uint(td * 8 + sn);
                Q_fp32_reg[td].thread_elements()[0] = Q_fp32_base[base];
                Q_fp32_reg[td].thread_elements()[1] = Q_fp32_base[base + 1u];
            } else {
                Q_fp32_reg[td].thread_elements()[0] = 0.0f;
                Q_fp32_reg[td].thread_elements()[1] = 0.0f;
            }
        }
    }

    // Split: explicit O accumulator (simdgroup_matrix; Otile used for normalize/store)
    simdgroup_matrix<float,8,8> O_sg[S_TD];
    if (STEEL_SPLIT_BF16) {
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < S_TD; id++) {
            O_sg[id].thread_elements()[0] = 0.0f;
            O_sg[id].thread_elements()[1] = 0.0f;
        }
    }

    // ---- causal limit ----
    int kb_lim = NK;
    {
        int q_max = int(q_block) * BQ + int(pos0) + BQ;
        int kb_causal = (q_max + BK - 1) / BK;
        if (kb_causal < kb_lim) kb_lim = kb_causal;
    }

    // ---- main KV loop ----
    for (int kb = 0; kb < kb_lim; kb++) {
        bool is_last_k = !align_K_steel && (kb == NK_aligned);

        // load K
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_last_k)
            loader_k.load_safe(short2(BD, kL_rem));
        else
            loader_k.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- S = Q @ K^T ----
        Stile.clear();

        if (!STEEL_SPLIT_BF16) {
            // Plain: load Q tile from TGSM, K tile from TGSM, tile_matmad
            STEEL_PRAGMA_UNROLL
            for (short dd = 0; dd < TD; dd++) {
                simdgroup_barrier(mem_flags::mem_none);
                Qtile.template load<bfloat, 1, 1, S_LDQ, 1>(
                    &Q_smem[Qs_offset + dd * Qs_tile_stride]);
                Ktile.template load<bfloat, 1, 1, S_LDK, 1>(
                    &Ks[Ks_offset + dd * Ks_tile_stride]);
                simdgroup_barrier(mem_flags::mem_none);
                tile_matmad(Stile, Qtile, Ktile, Stile);
            }
        } else {
            // Split: Q_hi*K + Q_lo*K  (explicit simdgroup_matrix MMAs)
            simdgroup_matrix<float,8,8> S_sg[S_TK];
            STEEL_PRAGMA_UNROLL
            for (short tk = 0; tk < S_TK; tk++) {
                S_sg[tk].thread_elements()[0] = 0.0f;
                S_sg[tk].thread_elements()[1] = 0.0f;
            }
            STEEL_PRAGMA_UNROLL
            for (short dd = 0; dd < S_TD; dd++) {
                // Load K^T 8×8 blocks: K is stored column-major in TGSM
                // Ks[di * S_LDK + ki] = K[ki, di]; K^T[di, ki] = same address
                simdgroup_matrix<bfloat,8,8> Kt_hi[S_TK];
                STEEL_PRAGMA_UNROLL
                for (short tk = 0; tk < S_TK; tk++) {
                    simdgroup_load(Kt_hi[tk],
                        Ks + dd * 8 * S_LDK + tk * 8,
                        S_LDK, ulong2(0,0), false);
                }
                float qe0 = Q_fp32_reg[dd].thread_elements()[0];
                float qe1 = Q_fp32_reg[dd].thread_elements()[1];
                simdgroup_matrix<bfloat,8,8> Q_hi, Q_lo;
                Q_hi.thread_elements()[0] = bfloat(qe0);
                Q_hi.thread_elements()[1] = bfloat(qe1);
                Q_lo.thread_elements()[0] = bfloat(qe0 - float(Q_hi.thread_elements()[0]));
                Q_lo.thread_elements()[1] = bfloat(qe1 - float(Q_hi.thread_elements()[1]));
                STEEL_PRAGMA_UNROLL
                for (short tk = 0; tk < S_TK; tk++) {
                    simdgroup_multiply_accumulate(S_sg[tk], Q_hi, Kt_hi[tk], S_sg[tk]);
                    simdgroup_multiply_accumulate(S_sg[tk], Q_lo, Kt_hi[tk], S_sg[tk]);
                }
            }
            // Copy S_sg into Stile (same fragment layout: frag_at(0,tk)[0,1])
            STEEL_PRAGMA_UNROLL
            for (short tk = 0; tk < S_TK; tk++) {
                Stile.frag_at(0, tk)[0] = S_sg[tk].thread_elements()[0];
                Stile.frag_at(0, tk)[1] = S_sg[tk].thread_elements()[1];
            }
        }

        // scale (log2 domain for exp2 in softmax)
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++)
            Stile.elems()[ii] *= scale;

        // mask: K padding
        if (is_last_k) {
            constexpr float neg_inf = -65504.0f;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TQ; i++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < TK; j++) {
                    int col_base = sn + j * 8;
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < 2; jj++) {
                        if ((col_base + jj) >= kL_rem)
                            Stile.frag_at(i, j)[jj] = neg_inf;
                    }
                }
            }
        }

        // mask: causal
        {
            int causal_start = kb_lim - ((BQ + BK - 1) / BK) - (align_K_steel ? 0 : 1);
            if (kb >= causal_start) {
                constexpr float neg_inf = -65504.0f;
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < TQ; i++) {
                    int row_abs = int(q_block) * BQ + int(pos0) + tm + sm + i * 8;
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        int col_base = kb * BK + sn + j * 8;
                        STEEL_PRAGMA_UNROLL
                        for (short jj = 0; jj < 2; jj++) {
                            if (row_abs < (col_base + jj))
                                Stile.frag_at(i, j)[jj] = neg_inf;
                        }
                    }
                }
            }
        }

        // load V (overwrites K in TGSM)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_last_k)
            loader_v.load_safe(short2(BD, kL_rem));
        else
            loader_v.load_unsafe();

        // online softmax update
        float new_max[kRowsPT], factor[kRowsPT];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++) new_max[i] = max_score[i];
        Stile.template row_reduce<S_MaxOp>(new_max);
        Stile.template row_bin_op<S_ExpSubOp>(new_max);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++) {
            factor[i] = fast::exp2(max_score[i] - new_max[i]);
            max_score[i] = new_max[i];
        }
        float sum_tmp[kRowsPT] = {0};
        Stile.template row_reduce<S_SumOp>(sum_tmp);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++)
            sum_score[i] = sum_score[i] * factor[i] + sum_tmp[i];

        // rescale O
        if (!STEEL_SPLIT_BF16) {
            Otile.template row_bin_op<S_MulOp>(factor);
        } else {
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < S_TD; id++) {
                O_sg[id].thread_elements()[0] *= factor[0];
                O_sg[id].thread_elements()[1] *= factor[0];
            }
        }

        // O += P @ V
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!STEEL_SPLIT_BF16) {
            // Plain: load V from TGSM into Vtile, MMAFrag_t::mma
            STEEL_PRAGMA_UNROLL
            for (short iq = 0; iq < TQ; iq++) {
                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < TD; id++) {
                    STEEL_PRAGMA_UNROLL
                    for (short ik = 0; ik < TK; ik++) {
                        int kk = ik * 8, dd_off = id * 8;
                        MMATile<float, 1, 1, MMAFrag_t> Vtile;
                        Vtile.template load<bfloat, 1, 1, S_LDV, 1>(
                            &Vs[Vs_offset + kk * S_LDV + dd_off]);
                        MMAFrag_t::mma(
                            Otile.frag_at(iq, id),
                            Stile.frag_at(iq, ik),
                            Vtile.frag_at(0, 0),
                            Otile.frag_at(iq, id));
                    }
                }
            }
        } else {
            // Split: P_hi*V + P_lo*V  (explicit simdgroup_matrix MMAs)
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < S_TK; ik++) {
                float s0 = Stile.frag_at(0, ik)[0];
                float s1 = Stile.frag_at(0, ik)[1];
                simdgroup_matrix<bfloat,8,8> P_hi, P_lo;
                P_hi.thread_elements()[0] = bfloat(s0);
                P_hi.thread_elements()[1] = bfloat(s1);
                P_lo.thread_elements()[0] = bfloat(s0 - float(P_hi.thread_elements()[0]));
                P_lo.thread_elements()[1] = bfloat(s1 - float(P_hi.thread_elements()[1]));
                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < S_TD; id++) {
                    // V[ik*8..ik*8+7, id*8..id*8+7] from row-major TGSM
                    simdgroup_matrix<bfloat,8,8> V_hi;
                    simdgroup_load(V_hi,
                        Vs + ik * 8 * S_LDV + id * 8,
                        S_LDV, ulong2(0,0), false);
                    simdgroup_multiply_accumulate(O_sg[id], P_hi, V_hi, O_sg[id]);
                    simdgroup_multiply_accumulate(O_sg[id], P_lo, V_hi, O_sg[id]);
                }
            }
        }

        loader_k.next();
        loader_v.next();
    }

    // ---- copy O_sg → Otile (split mode) ----
    if (STEEL_SPLIT_BF16) {
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < S_TD; id++) {
            Otile.frag_at(0, id)[0] = O_sg[id].thread_elements()[0];
            Otile.frag_at(0, id)[1] = O_sg[id].thread_elements()[1];
        }
    }

    // ---- normalize ----
    Otile.template row_bin_op<S_DivOp>(sum_score);
    threadgroup_barrier(mem_flags::mem_none);

    // ---- store O (fp32, fused gate, head-first or token-first) ----
    //
    // STEEL_TF_OUTPUT=true: write O in token-first [T_new, HQ, BD].
    //   Always called with STEEL_FUSE_GATE=true; gate_in is head-first [HQ, T_new, BD].
    //   Each thread writes its TQ*TD MMA elements with explicit token-first addresses.
    //   TQ=1 so iq=0 is implicit; t_abs = q_block*BQ + tm + sm.
    //
    // STEEL_TF_OUTPUT=false: original head-first path unchanged.
    if (STEEL_TF_OUTPUT) {
        // Guard: this thread's row may be beyond the last valid token in the last Q block.
        if (is_last_q_block && (int(tm + sm) >= qL_rows_in_block)) return;
        uint t_abs = uint(q_block) * BQ + uint(tm + sm);
        // gate_in is head-first [HQ, T_new, BD]; row pointer for this token.
        const device float* G_row = gate_in + h_q * T_new * BD + t_abs * BD + sn;
        uint o_base_tf = t_abs * hq_total * BD + h_q * BD;
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TD; id++) {
            uint d = uint(sn) + uint(id) * 8u;
            float v0 = Otile.frag_at(0, id).x;
            float v1 = Otile.frag_at(0, id).y;
            int g_off = id * 8;
            v0 *= 1.0f / (1.0f + exp(-G_row[g_off]));
            v1 *= 1.0f / (1.0f + exp(-G_row[g_off + 1]));
            O_out[o_base_tf + d    ] = v0;
            O_out[o_base_tf + d + 1] = v1;
        }
        return;
    }

    device float* O_ptr = O_base + (tm + sm) * BD + sn;

    if (is_last_q_block) {
        auto dst_dims = short2(BD - sn, qL_rows_in_block - (tm + sm));
        if (dst_dims.x <= 0 || dst_dims.y <= 0) return;
        if (STEEL_FUSE_GATE) {
            const device float* G_ptr = gate_in
                + h_q * T_new * BD + q_block * BQ * BD
                + (tm + sm) * BD + sn;
            STEEL_PRAGMA_UNROLL
            for (short iq = 0; iq < TQ; iq++) {
                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < TD; id++) {
                    int off = iq * 8 * BD + id * 8;
                    float v0 = Otile.frag_at(iq, id).x;
                    float v1 = Otile.frag_at(iq, id).y;
                    v0 *= 1.0f / (1.0f + exp(-G_ptr[off]));
                    v1 *= 1.0f / (1.0f + exp(-G_ptr[off + 1]));
                    O_ptr[off]     = v0;
                    O_ptr[off + 1] = v1;
                }
            }
        } else {
            Otile.template store_safe<float, 1, 1>(O_ptr, BD, dst_dims);
        }
    } else if (STEEL_FUSE_GATE) {
        const device float* G_ptr = gate_in
            + h_q * T_new * BD + q_block * BQ * BD
            + (tm + sm) * BD + sn;
        STEEL_PRAGMA_UNROLL
        for (short iq = 0; iq < TQ; iq++) {
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < TD; id++) {
                int off = iq * 8 * BD + id * 8;
                float v0 = Otile.frag_at(iq, id).x;
                float v1 = Otile.frag_at(iq, id).y;
                v0 *= 1.0f / (1.0f + exp(-G_ptr[off]));
                v1 *= 1.0f / (1.0f + exp(-G_ptr[off + 1]));
                O_ptr[off]     = v0;
                O_ptr[off + 1] = v1;
            }
        }
    } else {
        Otile.template store<float, 1, 1>(O_ptr, BD);
    }
}
