/*
 * attnf_prefill.metal — Flash-attention prefill for Qwen3.5 full-attention.
 *   MSL 3.1, -fno-fast-math.  Kernel: attnf_prefill.
 *
 * Design
 * ------
 * One threadgroup per (kv_h, q_tile) where q_tile covers BQ=4 consecutive
 * query tokens.  Inside, GQA_GROUP (4) query heads share each loaded K/V tile.
 * This gives 4× from GQA sharing × ~4× from Q-tiling = ~16× less KV bandwidth
 * vs v0 (which uses one TG per (head, query) with no GQA sharing).
 *
 * Function constants 20-26 are shared with attnf.metal (same metallib).
 *   See attnf.metal for declarations.
 * Function constant 27 is new here:
 *   27 (bool) ATTNF_FUSE_GATE  — fuse sigmoid(gate) into output epilogue
 *
 * ABI
 * ---
 *   buffer  0: device const float*     q_in     [T, HQ, HD]      fp32
 *   buffer  1: device const uchar*     k_cache  [HK*cap*HD * sz]  fp32|bf16
 *   buffer  2: device const uchar*     v_cache  same
 *   buffer  3: device const float*     gate_in  [T, HQ*HD]        fp32  (ignored if !FUSE_GATE)
 *   buffer  4: device float*           o_out    [T, HQ*HD]         fp32
 *   buffer  5: constant uint&          T_new    tokens being prefilled
 *   buffer  6: constant uint&          pos0     abs pos of q_in[0] (chunked prefill ok)
 *   buffer  7: constant uint&          capacity KV cache capacity
 *   threadgroup_memory[0]: ATTNF_KTF * HD * sizeof(float) = 8*256*4 = 8192 bytes
 *
 * Dispatch: dispatch_threadgroups=True
 *   grid        = (ceil(T_new / BQ), HK, 1)   — tgid: (q_tile, kv_h, 0)
 *   threadgroup = (32, 1, 1)
 *
 * Tile parameters (compile-time)
 *   BQ         = 4   query rows per TG
 *   ATTNF_KTF  = 8   keys per tile (keeps 8*256*4=8KB TG memory; 128 score regs)
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ---------------------------------------------------------------------------
// Function constants (indices 20-26 declared in attnf.metal — same metallib).
// Re-declare here because each .metal file is compiled independently.
// ---------------------------------------------------------------------------
constant bool  KV_BF16   [[function_constant(20)]];
constant int   ATTNF_HQ  [[function_constant(21)]];
constant int   ATTNF_HK  [[function_constant(22)]];
constant int   ATTNF_GQA [[function_constant(23)]];
constant int   ATTNF_HD  [[function_constant(24)]];
constant float ATTNF_EPS [[function_constant(26)]];   // unused here, silence FC req
constant bool  ATTNF_FUSE_GATE [[function_constant(27)]];

// ---------------------------------------------------------------------------
// Compile-time tile sizes  (v2: 128-thread TG, 4 simdgroups × 1 head each)
// ---------------------------------------------------------------------------
#define ATTNF_BQ      4u   // query rows per TG (unchanged)
#define ATTNF_KTF    16u   // K tile rows in TG (16 KB; TG has 32 KB total)
#define ATTNF_NSG     4u   // simdgroups per TG = GQA_GROUP
#define ATTNF_PTH   128u   // threads per TG = NSG * 32
#define ATTNF_EPT2    8u   // HD(256) / 32  (elements per lane)

// ---------------------------------------------------------------------------
// KV cache helpers (identical to attnf.metal — cannot share across files)
// ---------------------------------------------------------------------------
inline uint kv_off(uint kv_h, uint pos, uint d, uint cap) {
    return kv_h * cap * (uint)ATTNF_HD + pos * (uint)ATTNF_HD + d;
}
inline float kv_ldp(device const uchar* buf, uint idx) {
    return KV_BF16
        ? bf16_to_f32_bits(reinterpret_cast<device const uint16_t*>(buf)[idx])
        : reinterpret_cast<device const float*>(buf)[idx];
}

// ===========================================================================
// KERNEL: attnf_prefill  v2
// ===========================================================================
//
// 128-thread / 4-simdgroup redesign to eliminate register spilling.
//
// Key changes vs v1:
//   - TG = 128 threads (4 simdgroups × 32 lanes), one simdgroup per GQA head.
//   - Each simdgroup holds q_reg[BQ=4][8]=32 floats + acc[4][8]=32 + m/l[4+4]=8
//     → ~72 floats/lane (no spills; v1 had 416 floats/lane).
//   - K tile [BK=16, HD=256] loaded collectively by all 128 threads into TG
//     (16 KB); V loaded key-by-key from device (broadcast-cached by all SGs).
//   - Per-key online softmax: score via simd_sum then immediate V accumulate,
//     eliminating the scores[] array entirely.
//
// Grid  : (ceil(T_new / BQ), HK, 1) — tgid: (q_tile, kv_h, 0)
// TG    : (128, 1, 1)
// TG mem: ATTNF_KTF * HD * sizeof(float) = 16 * 256 * 4 = 16384 bytes
//
// ABI (buffers 0-7) unchanged.
// ===========================================================================
kernel void attnf_prefill(
    device const float*   q_in     [[buffer(0)]],
    device const uchar*   k_cache  [[buffer(1)]],
    device const uchar*   v_cache  [[buffer(2)]],
    device const float*   gate_in  [[buffer(3)]],
    device float*         o_out    [[buffer(4)]],
    constant uint&        T_new    [[buffer(5)]],
    constant uint&        pos0     [[buffer(6)]],
    constant uint&        capacity [[buffer(7)]],
    threadgroup float*    tg_buf   [[threadgroup(0)]],   // ATTNF_KTF * HD floats = 16 KB
    uint3  tgid  [[threadgroup_position_in_grid]],
    uint3  tid   [[thread_position_in_threadgroup]])
{
    uint q_tile = tgid.x;
    uint kv_h   = tgid.y;
    uint sid    = tid.x;              // 0..127
    uint sg_id  = sid / 32u;         // simdgroup 0..3 = GQA head index
    uint lane   = sid % 32u;         // lane within simdgroup 0..31

    uint hq     = (uint)ATTNF_HQ;
    uint hd     = (uint)ATTNF_HD;
    uint gqa    = (uint)ATTNF_GQA;
    uint t0     = q_tile * ATTNF_BQ;
    uint abs_q0 = pos0 + t0;

    float scale = 1.0f / sqrt(float(hd));

    // Each simdgroup handles one GQA head: h = kv_h * GQA + sg_id
    uint h = kv_h * gqa + sg_id;

    // ----- Load this simdgroup's BQ q-vectors into registers (32 floats/lane) -----
    float q_reg[ATTNF_BQ][ATTNF_EPT2];   // [4][8] per simdgroup
    bool  qi_valid[ATTNF_BQ];
    for (uint r = 0; r < ATTNF_BQ; ++r) {
        qi_valid[r] = (t0 + r < T_new);
        if (qi_valid[r]) {
            uint base = (t0 + r) * hq * hd + h * hd + lane * ATTNF_EPT2;
            for (uint e = 0; e < ATTNF_EPT2; ++e)
                q_reg[r][e] = q_in[base + e];
        } else {
            for (uint e = 0; e < ATTNF_EPT2; ++e) q_reg[r][e] = 0.0f;
        }
    }

    // ----- Online softmax state (8 floats/lane for m+l, 32 for acc) -----
    float m_r[ATTNF_BQ];
    float l_r[ATTNF_BQ];
    float acc[ATTNF_BQ][ATTNF_EPT2];
    for (uint r = 0; r < ATTNF_BQ; ++r) {
        m_r[r] = -INFINITY;
        l_r[r] = 0.0f;
        for (uint e = 0; e < ATTNF_EPT2; ++e) acc[r][e] = 0.0f;
    }

    // L_max: furthest key any row in this tile needs
    uint L_max = abs_q0 + ATTNF_BQ;

    // ----- K-tile loop -----
    for (uint tile_base = 0; tile_base < L_max; tile_base += ATTNF_KTF) {
        uint tile_end = min(tile_base + ATTNF_KTF, L_max);
        uint tile_len = tile_end - tile_base;

        // All 128 threads load K tile [tile_len, HD] into TG memory.
        // Thread sid loads elements at positions sid, sid+128, sid+256, ...
        // → coalesced: adjacent threads load adjacent dims of the same key.
        uint tl_hd = tile_len * hd;
        for (uint i = sid; i < tl_hd; i += ATTNF_PTH) {
            uint kj = i / hd;
            uint d  = i % hd;
            tg_buf[i] = kv_ldp(k_cache,
                                kv_h * capacity * hd + (tile_base + kj) * hd + d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Per-key compute: score (via simd_sum), online softmax, V accumulate.
        for (uint kj = 0; kj < tile_len; ++kj) {
            uint abs_k   = tile_base + kj;
            uint tg_base = kj * hd + lane * ATTNF_EPT2;

            // Load K[kj][lane*8..lane*8+7] from TG (fast)
            float kv[ATTNF_EPT2];
            for (uint e = 0; e < ATTNF_EPT2; ++e) kv[e] = tg_buf[tg_base + e];

            for (uint r = 0; r < ATTNF_BQ; ++r) {
                uint abs_q = abs_q0 + r;
                // Only update when this key is causal for this row.
                // Skipping masked keys avoids exp(NaN) from -INF - (-INF) when
                // m_r[r] is still -INFINITY and score would also be -INFINITY.
                if (abs_k > abs_q) continue;

                float dot = 0.0f;
                for (uint e = 0; e < ATTNF_EPT2; ++e)
                    dot += q_reg[r][e] * kv[e];
                float score = simd_sum(dot) * scale;

                float m_new = max(m_r[r], score);
                float alpha = exp(m_r[r] - m_new);
                l_r[r] = alpha * l_r[r];
                m_r[r] = m_new;
                for (uint e = 0; e < ATTNF_EPT2; ++e) acc[r][e] *= alpha;

                float w = exp(score - m_new);
                l_r[r] += w;
                uint v_off = kv_h * capacity * hd + abs_k * hd + lane * ATTNF_EPT2;
                for (uint e = 0; e < ATTNF_EPT2; ++e)
                    acc[r][e] += w * kv_ldp(v_cache, v_off + e);
            }
        }
        // Guard: all simdgroups must finish reading tg_buf (K data) before
        // the next iteration's K tile load overwrites it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ----- Normalize and write outputs -----
    for (uint r = 0; r < ATTNF_BQ; ++r) {
        if (!qi_valid[r]) continue;
        float inv_l = (l_r[r] > 0.0f) ? (1.0f / l_r[r]) : 0.0f;
        uint o_base = (t0 + r) * hq * hd + h * hd + lane * ATTNF_EPT2;
        if (ATTNF_FUSE_GATE) {
            for (uint e = 0; e < ATTNF_EPT2; ++e) {
                float gv = gate_in[o_base + e];
                o_out[o_base + e] = acc[r][e] * inv_l
                                  * (1.0f / (1.0f + exp(-gv)));
            }
        } else {
            for (uint e = 0; e < ATTNF_EPT2; ++e)
                o_out[o_base + e] = acc[r][e] * inv_l;
        }
    }
}

// ===========================================================================
// KERNEL: attnf_prefill_mma  — MMA flash-attention for HD=256
// ===========================================================================
//
// Uses simdgroup_matrix 8x8 MMA to compute S=QK^T and O=PV in bf16.
// BQ=32 query rows per TG (8 per simdgroup), BK=32 keys per tile.
// K re-reads: ceil(T/32) vs ceil(T/4) for attnf_prefill → 8x fewer BW.
//
// Grid        : (ceil(T_new / 32), HQ, 1)   — one TG per (q_tile, q_head)
// TG          : (128, 1, 1)   — 4 simdgroups × 32 lanes
// TG memory   : 32768 bytes  = Q tile(16KB bf16) + KV tile(16KB bf16)
//   threadgroup(0)[0..8191]  : Q  tile [32 × 256] bf16
//   threadgroup(0)[8192..16383]: KV tile [32 × 256] bf16 (K then V)
//
// ABI: same buffers 0-7 as attnf_prefill.
// Function constants 20-27 same as attnf_prefill.
// ===========================================================================

#define ATTNF_MMA_BQ    32u    // query rows per TG
#define ATTNF_MMA_BK    32u    // key/value rows per tile
#define ATTNF_MMA_HD   256u    // head dim (hardcoded for Qwen3.5-0.8B)
#define ATTNF_MMA_PTH  128u    // threads per TG (4 simdgroups × 32)
#define ATTNF_MMA_J      4u    // BK/8: key column fragments per k-step
#define ATTNF_MMA_DOUT  32u    // HD/8:  output dim fragments per lane
#define ATTNF_MMA_KSTEP 32u    // HD/8:  inner k-steps for QK product

// Load one element from KV cache (fp32 or bf16) as bfloat.
inline bfloat kv_mma_load(device const uchar* buf, uint idx) {
    if (KV_BF16) {
        uint16_t bits = reinterpret_cast<device const uint16_t*>(buf)[idx];
        return *reinterpret_cast<thread const bfloat*>(&bits);
    } else {
        return bfloat(reinterpret_cast<device const float*>(buf)[idx]);
    }
}

kernel void attnf_prefill_mma(
    device const float*   q_in     [[buffer(0)]],
    device const uchar*   k_cache  [[buffer(1)]],
    device const uchar*   v_cache  [[buffer(2)]],
    device const float*   gate_in  [[buffer(3)]],
    device float*         o_out    [[buffer(4)]],
    constant uint&        T_new    [[buffer(5)]],
    constant uint&        pos0     [[buffer(6)]],
    constant uint&        capacity [[buffer(7)]],
    threadgroup bfloat*   tg_buf   [[threadgroup(0)]],  // 32768 bytes
    uint3  tgid  [[threadgroup_position_in_grid]],
    uint3  tid   [[thread_position_in_threadgroup]],
    uint   simd_lane_id  [[thread_index_in_simdgroup]],
    uint   simd_group_id [[simdgroup_index_in_threadgroup]])
{
    uint sid   = tid.x;
    uint sg_id = simd_group_id;   // 0..3, owns rows [sg_id*8, sg_id*8+7]
    uint lane  = simd_lane_id;    // 0..31

    uint q_tile_base = tgid.x * ATTNF_MMA_BQ;  // local T index of first row
    uint head        = tgid.y;                   // query head (0..HQ-1)
    uint kv_h        = head / (uint)ATTNF_GQA;  // KV head (0..HK-1)
    uint hq          = (uint)ATTNF_HQ;
    uint L_ctx       = pos0 + T_new;             // total valid keys

    // TG memory: Q tile [BQ×HD] bf16, then KV tile [BK×HD] bf16
    threadgroup bfloat* q_tg  = tg_buf;
    threadgroup bfloat* kv_tg = tg_buf + ATTNF_MMA_BQ * ATTNF_MMA_HD;

    // Fragment coordinate for this lane (from Metal 8×8 simdgroup_matrix layout)
    // fm: row in [0..7] within the 8×8 fragment this lane represents
    // fn: base column in {0,2,4,6} (lane owns cols fn and fn+1)
    ushort qid = lane / 4u;
    ushort fm  = (ushort)((qid & 4u) + ((lane / 2u) % 4u));
    ushort fn  = (ushort)((qid & 2u) * 2u + (lane % 2u) * 2u);

    // --- Load Q tile into TG (all 128 threads, coalesced) ---
    float scale = rsqrt(float(ATTNF_MMA_HD));
    for (uint i = sid; i < ATTNF_MMA_BQ * ATTNF_MMA_HD; i += ATTNF_MMA_PTH) {
        uint row = i / ATTNF_MMA_HD;
        uint col = i % ATTNF_MMA_HD;
        uint lq  = q_tile_base + row;    // local T position
        bfloat val = 0;
        if (lq < T_new) {
            val = bfloat(q_in[lq * hq * ATTNF_MMA_HD + head * ATTNF_MMA_HD + col] * scale);
        }
        q_tg[i] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Per-lane online softmax state and O accumulator ---
    simdgroup_matrix<float,8,8> o_frags[ATTNF_MMA_DOUT];
    for (uint d = 0; d < ATTNF_MMA_DOUT; ++d) {
        o_frags[d].thread_elements()[0] = 0.0f;
        o_frags[d].thread_elements()[1] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    // This simdgroup's absolute query base (for causal masking)
    uint q_abs_sg = pos0 + q_tile_base + sg_id * 8u;

    // --- K block loop ---
    uint num_kb = (q_abs_sg + 8u + ATTNF_MMA_BQ - sg_id*8u + ATTNF_MMA_BK - 1u)
                  / ATTNF_MMA_BK;
    // Simpler: iterate over all blocks visible to the LAST query in this TG
    num_kb = (pos0 + q_tile_base + ATTNF_MMA_BQ + ATTNF_MMA_BK - 1u) / ATTNF_MMA_BK;

    for (uint kb = 0; kb < num_kb; ++kb) {
        uint k_base = kb * ATTNF_MMA_BK;

        // Load K block into kv_tg (row-major, all 128 threads)
        for (uint i = sid; i < ATTNF_MMA_BK * ATTNF_MMA_HD; i += ATTNF_MMA_PTH) {
            uint r  = i / ATTNF_MMA_HD;
            uint d  = i % ATTNF_MMA_HD;
            uint ak = k_base + r;
            kv_tg[i] = (ak < L_ctx)
                ? kv_mma_load(k_cache, kv_h * capacity * ATTNF_MMA_HD + ak * ATTNF_MMA_HD + d)
                : bfloat(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // QK product: S(8×32) = Q_sg(8×256) × K^T(256×32)
        simdgroup_matrix<float,8,8> s_frags[ATTNF_MMA_J];
        for (uint j = 0; j < ATTNF_MMA_J; ++j) {
            s_frags[j].thread_elements()[0] = 0.0f;
            s_frags[j].thread_elements()[1] = 0.0f;
        }
        for (uint kk = 0; kk < ATTNF_MMA_HD; kk += 8u) {
            simdgroup_matrix<bfloat,8,8> q_mat;
            simdgroup_load(q_mat, q_tg + sg_id * 8u * ATTNF_MMA_HD + kk,
                           ATTNF_MMA_HD, ulong2(0,0), false);
            for (uint j = 0; j < ATTNF_MMA_J; ++j) {
                simdgroup_matrix<bfloat,8,8> kT_mat;
                // transpose=true: loads K[j*8:j*8+8, kk:kk+8] as K^T
                simdgroup_load(kT_mat, kv_tg + j * 8u * ATTNF_MMA_HD + kk,
                               ATTNF_MMA_HD, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s_frags[j], q_mat, kT_mat, s_frags[j]);
            }
        }

        // Causal + bounds masking (per lane, per key column)
        uint abs_q_lane = q_abs_sg + fm;
        for (uint j = 0; j < ATTNF_MMA_J; ++j) {
            uint ak0 = k_base + j * 8u + fn;
            uint ak1 = ak0 + 1u;
            if (ak0 > abs_q_lane || ak0 >= L_ctx)
                s_frags[j].thread_elements()[0] = -INFINITY;
            if (ak1 > abs_q_lane || ak1 >= L_ctx)
                s_frags[j].thread_elements()[1] = -INFINITY;
        }

        // Online softmax — row max via XOR 1 then XOR 8
        float row_max = -INFINITY;
        for (uint j = 0; j < ATTNF_MMA_J; ++j) {
            row_max = max(row_max, s_frags[j].thread_elements()[0]);
            row_max = max(row_max, s_frags[j].thread_elements()[1]);
        }
        row_max = max(row_max, simd_shuffle_xor(row_max, 1u));
        row_max = max(row_max, simd_shuffle_xor(row_max, 8u));

        float m_new = max(m_val, row_max);
        float alpha = (m_new > -INFINITY) ? exp(m_val - m_new) : 1.0f;
        m_val = m_new;
        l_val *= alpha;

        // Rescale O
        for (uint d = 0; d < ATTNF_MMA_DOUT; ++d) {
            o_frags[d].thread_elements()[0] *= alpha;
            o_frags[d].thread_elements()[1] *= alpha;
        }

        // Convert S → P = exp(S - m_val), accumulate row sum
        float row_sum = 0.0f;
        for (uint j = 0; j < ATTNF_MMA_J; ++j) {
            float v0 = s_frags[j].thread_elements()[0];
            float v1 = s_frags[j].thread_elements()[1];
            float p0 = (v0 > -INFINITY) ? exp(v0 - m_val) : 0.0f;
            float p1 = (v1 > -INFINITY) ? exp(v1 - m_val) : 0.0f;
            s_frags[j].thread_elements()[0] = p0;
            s_frags[j].thread_elements()[1] = p1;
            row_sum += p0 + p1;
        }
        row_sum += simd_shuffle_xor(row_sum, 1u);
        row_sum += simd_shuffle_xor(row_sum, 8u);
        l_val += row_sum;

        // Load V block (overwrite K in kv_tg)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = sid; i < ATTNF_MMA_BK * ATTNF_MMA_HD; i += ATTNF_MMA_PTH) {
            uint r  = i / ATTNF_MMA_HD;
            uint dv = i % ATTNF_MMA_HD;
            uint ak = k_base + r;
            kv_tg[i] = (ak < L_ctx)
                ? kv_mma_load(v_cache, kv_h * capacity * ATTNF_MMA_HD + ak * ATTNF_MMA_HD + dv)
                : bfloat(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // SV accumulate: O(8×256) += P(8×32) × V(32×256)
        for (uint j = 0; j < ATTNF_MMA_J; ++j) {
            simdgroup_matrix<bfloat,8,8> p_mat;
            p_mat.thread_elements()[0] = bfloat(s_frags[j].thread_elements()[0]);
            p_mat.thread_elements()[1] = bfloat(s_frags[j].thread_elements()[1]);
            for (uint d = 0; d < ATTNF_MMA_DOUT; ++d) {
                simdgroup_matrix<bfloat,8,8> v_mat;
                simdgroup_load(v_mat, kv_tg + j * 8u * ATTNF_MMA_HD + d * 8u,
                               ATTNF_MMA_HD, ulong2(0,0), false);
                simdgroup_multiply_accumulate(o_frags[d], p_mat, v_mat, o_frags[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // --- Epilogue: normalize, optional gate, store ---
    uint sg_lq_base = q_tile_base + sg_id * 8u;   // local T base for this SG
    bool sg_has_rows = (sg_lq_base < T_new);
    if (!sg_has_rows) return;

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    bool sg_full = (sg_lq_base + 8u <= T_new);
    uint out_row_stride = hq * ATTNF_MMA_HD;

    for (uint d = 0; d < ATTNF_MMA_DOUT; ++d) {
        o_frags[d].thread_elements()[0] *= inv_l;
        o_frags[d].thread_elements()[1] *= inv_l;

        uint col0 = d * 8u;
        uint out_base = sg_lq_base * out_row_stride + head * ATTNF_MMA_HD + col0;

        if (ATTNF_FUSE_GATE) {
            if (sg_full) {
                // Load gate 8×8 tile from device via simdgroup_load
                simdgroup_matrix<float,8,8> g_mat;
                simdgroup_load(g_mat,
                               gate_in + sg_lq_base * out_row_stride + head * ATTNF_MMA_HD + col0,
                               out_row_stride, ulong2(0,0), false);
                o_frags[d].thread_elements()[0] /= 1.0f + exp(-g_mat.thread_elements()[0]);
                o_frags[d].thread_elements()[1] /= 1.0f + exp(-g_mat.thread_elements()[1]);
            } else {
                uint lq_lane = sg_lq_base + fm;
                if (lq_lane < T_new) {
                    float g0 = gate_in[lq_lane * out_row_stride + head * ATTNF_MMA_HD + col0 + fn];
                    float g1 = gate_in[lq_lane * out_row_stride + head * ATTNF_MMA_HD + col0 + fn + 1u];
                    o_frags[d].thread_elements()[0] /= 1.0f + exp(-g0);
                    o_frags[d].thread_elements()[1] /= 1.0f + exp(-g1);
                }
            }
        }

        if (sg_full) {
            simdgroup_store(o_frags[d], o_out + out_base, out_row_stride,
                            ulong2(0,0), false);
        } else {
            uint lq_lane = sg_lq_base + fm;
            if (lq_lane < T_new) {
                o_out[lq_lane * out_row_stride + head * ATTNF_MMA_HD + col0 + fn]      = o_frags[d].thread_elements()[0];
                o_out[lq_lane * out_row_stride + head * ATTNF_MMA_HD + col0 + fn + 1u] = o_frags[d].thread_elements()[1];
            }
        }
    }
}
