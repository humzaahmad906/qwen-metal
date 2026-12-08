/*
 * attnf.metal — Fast attention kernels for Qwen3.5 full-attention layers.
 *   MSL 3.1, -fno-fast-math.  Prefix: attnf_.
 *
 * Kernels in this file:
 *   attnf_qkv_prep        — fused q/k-norm + M-RoPE + KV-cache append (T>=1)
 *   attnf_decode          — GQA-aware split-KV partial attention (decode, Q>=1)
 *   attnf_decode_combine  — fuse partial results + sigmoid gate → o_proj input
 *
 * See attnf_prefill.metal for the prefill kernel.
 *
 * ── Model config (Qwen3.5-0.8B full-attn layers 3,7,11,15,19,23) ──────────
 *   Hq=8, Hk=2, GQA=4, hd=256, rot=64, rope_theta=1e7, mrope_section=[11,11,10]
 *   q_proj layout: [T, Hq*hd*2], per-head-interleaved [q0|gate0|q1|gate1...]
 *   Input to attnf_qkv_prep: [T, Hq*hd*2 + Hk*hd + Hk*hd] (q|k|v concatenated)
 *
 * ── Function constants (FC indices 20-26) ───────────────────────────────────
 *   20 (bool)  KV_BF16      false → fp32 KV cache; true → bf16 KV cache
 *   21 (int)   ATTNF_HQ     num query heads             (default 8)
 *   22 (int)   ATTNF_HK     num kv heads                (default 2)
 *   23 (int)   ATTNF_GQA    GQA group = HQ/HK           (default 4)
 *   24 (int)   ATTNF_HD     head dim                    (default 256)
 *   25 (int)   ATTNF_ROT    rotary dim (must be HD/4)   (default 64)
 *   26 (float) ATTNF_EPS    q/k-norm epsilon            (default 1e-6)
 *
 * ── KV cache layout ─────────────────────────────────────────────────────────
 *   [kv_h][seq_pos][hd]  — head-major, contiguous along hd.
 *   kv_cache_offset_f() encapsulates this; replace body for paged KV.
 *   Cache dtype is fp32 when KV_BF16=false; uint16 (bf16 raw bits) otherwise.
 *   Buffers are passed as `device uchar*`; reinterpret_cast inside helpers.
 *
 * ── attnf_qkv_prep ABI ──────────────────────────────────────────────────────
 *   buffer  0: device const float*     qkv_proj  [T, Hq*hd*2 + Hk*hd + Hk*hd]
 *   buffer  1: device const uint16_t*  q_norm_w  [hd]  bf16 raw bits
 *   buffer  2: device const uint16_t*  k_norm_w  [hd]  bf16 raw bits
 *   buffer  3: device const int*       pos_ids   [3*T] int32, row-major [3][T]
 *   buffer  4: device const float*     inv_freq  [32]  fp32 (host-computed)
 *   buffer  5: device float*           q_out     [T, Hq, hd]  fp32
 *   buffer  6: device float*           gate_out  [T, Hq*hd]   fp32
 *   buffer  7: device uchar*           k_cache   [Hk*capacity*hd * (KV_BF16?2:4)]
 *   buffer  8: device uchar*           v_cache   same
 *   buffer  9: constant uint&          T_new     tokens to process
 *   buffer 10: constant uint&          pos0      first sequence position
 *   buffer 11: constant uint&          capacity  KV cache capacity
 *
 *   Dispatch: dispatch_threadgroups=True
 *     grid        = (T_new, Hq+Hk, 1)
 *     threadgroup = (32, 1, 1)
 *   tgid.x = token t, tgid.y = head_slot
 *     [0, Hq) → q-head (norm, rope, write q_out + gate_out)
 *     [Hq, Hq+Hk) → kv-head: k-norm+rope→k_cache; v raw→v_cache
 *
 * ── attnf_decode ABI ────────────────────────────────────────────────────────
 *   buffer  0: device const float*  q_in      [Q, Hq, hd]  fp32
 *   buffer  1: device const uchar*  k_cache   [Hk*capacity*hd * ...]
 *   buffer  2: device const uchar*  v_cache   same
 *   buffer  3: device float*        part_max  [Q*Hq*MAX_SPLITS]  fp32
 *   buffer  4: device float*        part_lse  [Q*Hq*MAX_SPLITS]  fp32
 *   buffer  5: device float*        part_out  [Q*Hq*MAX_SPLITS*hd]  fp32
 *   buffer  6: constant uint&       Q_len     query count (1..4)
 *   buffer  7: constant uint&       pos0      absolute position of q[0]
 *   buffer  8: constant uint&       capacity
 *   threadgroup_memory[0]: ATTNF_KTILE * hd * 4 bytes
 *
 *   Dispatch: dispatch_threadgroups=True
 *     grid        = (max_splits, Hk, Q_len)   — tgid: (split_s, kv_h, q)
 *     threadgroup = (32, 1, 1)
 *   Split rule:  ATTNF_CHUNK=256; max_splits = max(1, min(ceil(L_max/256), 128))
 *     where L_max = pos0 + Q_len.  Query q has L_q = pos0 + q + 1.
 *     split_s >= ceil(L_q/256) → write identity and return.
 *   Each TG reads ONE KV chunk for ONE kv_h and processes GQA q-heads together.
 *
 * ── attnf_decode_combine ABI ────────────────────────────────────────────────
 *   buffer  0: device const float*  part_max  [Q*Hq*MAX_SPLITS]
 *   buffer  1: device const float*  part_lse  [Q*Hq*MAX_SPLITS]
 *   buffer  2: device const float*  part_out  [Q*Hq*MAX_SPLITS*hd]
 *   buffer  3: device const float*  gate_in   [Q, Hq*hd]  fp32
 *   buffer  4: device float*        o_out     [Q, Hq*hd]  fp32
 *   buffer  5: constant uint&       Q_len
 *   buffer  6: constant uint&       pos0      (to derive L_q per query)
 *
 *   Dispatch: dispatch_threadgroups=True
 *     grid        = (Hq, Q_len, 1)   — tgid: (h, q)
 *     threadgroup = (32, 1, 1)
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ---------------------------------------------------------------------------
// Function constants (indices 20-26, non-overlapping with pointwise/attention)
// ---------------------------------------------------------------------------
constant bool  KV_BF16   [[function_constant(20)]];
constant int   ATTNF_HQ  [[function_constant(21)]];   // 8
constant int   ATTNF_HK  [[function_constant(22)]];   // 2
constant int   ATTNF_GQA [[function_constant(23)]];   // 4
constant int   ATTNF_HD  [[function_constant(24)]];   // 256
constant int   ATTNF_ROT [[function_constant(25)]];   // 64
constant float ATTNF_EPS [[function_constant(26)]];   // 1e-6

// ---------------------------------------------------------------------------
// Compile-time tile parameters
// ---------------------------------------------------------------------------
#define ATTNF_THREADS       32u   // threads per simdgroup
#define ATTNF_EPT            8u   // HD(256) / THREADS(32)
// --- decode parameters ---
#define ATTNF_CHUNK         64u   // keys per split  (was 256; smaller = more parallelism)
#define ATTNF_MAX_SPLITS   512u   // ceil(32768/64)  (was 128)
#define ATTNF_DECODE_NSG     4u   // simdgroups per decode TG
#define ATTNF_DECODE_TG    128u   // = DECODE_NSG * THREADS
#define ATTNF_K_SG          16u   // keys per simdgroup = CHUNK / DECODE_NSG
// TG memory for simdgroup merge: float[8 + 32*4*8] = 1032 floats = 4128 bytes
#define ATTNF_MERGE_SZ    1032u

// ---------------------------------------------------------------------------
// KV cache helpers — inline, encapsulate layout for future paged-KV swap.
// ---------------------------------------------------------------------------
inline uint kv_cache_offset_f(uint kv_h, uint seq_pos, uint d, uint capacity) {
    return kv_h * capacity * (uint)ATTNF_HD + seq_pos * (uint)ATTNF_HD + d;
}

// Store a fp32 value into the KV cache (fp32 or bf16 based on KV_BF16).
inline void kv_store(device uchar* buf, uint idx, float val) {
    if (KV_BF16)
        reinterpret_cast<device uint16_t*>(buf)[idx] = f32_to_bf16_bits(val);
    else
        reinterpret_cast<device float*>(buf)[idx] = val;
}

// Load a fp32 value from the KV cache (fp32 or bf16 based on KV_BF16).
inline float kv_load(device const uchar* buf, uint idx) {
    if (KV_BF16)
        return bf16_to_f32_bits(reinterpret_cast<device const uint16_t*>(buf)[idx]);
    else
        return reinterpret_cast<device const float*>(buf)[idx];
}

// ===========================================================================
// KERNEL: attnf_qkv_prep
// ===========================================================================
kernel void attnf_qkv_prep(
    device const float*     qkv_proj  [[buffer(0)]],
    device const uint16_t*  q_norm_w  [[buffer(1)]],
    device const uint16_t*  k_norm_w  [[buffer(2)]],
    device const int*        pos_ids  [[buffer(3)]],
    device const float*      inv_freq [[buffer(4)]],
    device float*            q_out    [[buffer(5)]],
    device float*            gate_out [[buffer(6)]],
    device uchar*            k_cache  [[buffer(7)]],
    device uchar*            v_cache  [[buffer(8)]],
    constant uint&           T_new    [[buffer(9)]],
    constant uint&           pos0     [[buffer(10)]],
    constant uint&           capacity [[buffer(11)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid   [[thread_position_in_threadgroup]])
{
    uint tok       = tgid.x;
    uint head_slot = tgid.y;
    uint lane      = tid.x;
    if (tok >= T_new) return;

    uint hd   = (uint)ATTNF_HD;
    uint hq   = (uint)ATTNF_HQ;
    uint hk   = (uint)ATTNF_HK;
    uint ept  = hd / ATTNF_THREADS; // 8 for hd=256

    bool is_q = (head_slot < hq);
    uint head = is_q ? head_slot : (head_slot - hq);  // local head index

    // Row stride of qkv_proj: [T, Hq*hd*2 + Hk*hd + Hk*hd]
    uint row_stride  = hq * hd * 2u + hk * hd * 2u;  // 5120 for Qwen3.5-0.8B

    // ----- Load head slice into registers -----
    // ept elements per thread, strided by 32
    float vals[ATTNF_EPT];

    if (is_q) {
        // q_proj portion: layout [T, Hq*hd*2] per-head-interleaved.
        // For head h within token: q at h*hd*2, gate at h*hd*2+hd.
        uint base = tok * row_stride + head * hd * 2u;
        for (uint e = 0; e < ept; ++e)
            vals[e] = qkv_proj[base + lane + e * ATTNF_THREADS];
    } else {
        // k_proj portion: starts at Hq*hd*2 within token row.
        uint k_offset = hq * hd * 2u;
        uint base = tok * row_stride + k_offset + head * hd;
        for (uint e = 0; e < ept; ++e)
            vals[e] = qkv_proj[base + lane + e * ATTNF_THREADS];
    }

    // ----- RMSNorm (1+w form, fp32) -----
    {
        float var_accum = 0.0f;
        for (uint e = 0; e < ept; ++e) var_accum += vals[e] * vals[e];
        float mean_sq  = simd_sum(var_accum) / float(hd);
        float inv_rms  = rsqrt(mean_sq + ATTNF_EPS);
        device const uint16_t* nw = is_q ? q_norm_w : k_norm_w;
        for (uint e = 0; e < ept; ++e) {
            uint col = lane + e * ATTNF_THREADS;
            vals[e] = vals[e] * inv_rms * (1.0f + bf16_to_f32_bits(nw[col]));
        }
    }

    // ----- M-RoPE (split-half, partial, first rot=64 dims) -----
    // Thread `lane` (0..31) handles pair (lane, lane+hrot).
    // Both are in the rotary slice (cols 0..63 of 256), so vals[0]=col lane,
    // vals[1]=col lane+32=lane+hrot; vals[2..7] are pass-through.
    {
        uint  ch    = lane % 3u;          // 0=T, 1=H, 2=W  (mrope_section=[11,11,10])
        int   pos   = pos_ids[ch * T_new + tok];
        float inv_f = inv_freq[lane];     // inv_freq[lane] where lane∈[0,31]
        float angle = float(pos) * inv_f;
        float c = cos(angle);
        float s = sin(angle);
        float v0 = vals[0];   // col = lane        (first half)
        float v1 = vals[1];   // col = lane + hrot (second half)
        vals[0] = v0 * c - v1 * s;
        vals[1] = v1 * c + v0 * s;
        // vals[2..7]: cols >= rot (64), pass-through
    }

    // ----- Write outputs -----
    if (is_q) {
        // q_out: [T, Hq, hd]
        uint base_q = tok * hq * hd + head * hd;
        for (uint e = 0; e < ept; ++e)
            q_out[base_q + lane + e * ATTNF_THREADS] = vals[e];

        // gate_out: [T, Hq*hd] flat → token block at tok*Hq*hd, head h at h*hd
        uint base_g_in  = tok * row_stride + head * hd * 2u + hd;
        uint base_g_out = tok * hq * hd + head * hd;
        for (uint e = 0; e < ept; ++e)
            gate_out[base_g_out + lane + e * ATTNF_THREADS] =
                qkv_proj[base_g_in + lane + e * ATTNF_THREADS];
    } else {
        // k_cache: [Hk, capacity, hd] with kv_cache_offset_f
        uint cache_pos = pos0 + tok;
        uint kv_h = head;
        for (uint e = 0; e < ept; ++e) {
            uint d   = lane + e * ATTNF_THREADS;
            uint idx = kv_cache_offset_f(kv_h, cache_pos, d, capacity);
            kv_store(k_cache, idx, vals[e]);
        }

        // v_cache: same layout, raw v_proj (no norm, no rope).
        // v_proj in qkv_proj starts after q_proj (hq*hd*2) and k_proj (hk*hd).
        uint v_offset = hq * hd * 2u + hk * hd;
        uint base_v = tok * row_stride + v_offset + kv_h * hd;
        for (uint e = 0; e < ept; ++e) {
            uint d   = lane + e * ATTNF_THREADS;
            uint idx = kv_cache_offset_f(kv_h, cache_pos, d, capacity);
            kv_store(v_cache, idx, qkv_proj[base_v + d]);
        }
    }
}

// ===========================================================================
// KERNEL: attnf_decode  v2
// ===========================================================================
//
// 128-thread / 4-simdgroup redesign for better GPU parallelism.
//
// Split rule: ATTNF_CHUNK=64 keys/split, MAX_SPLITS=512 → supports 32768 keys.
//   num_splits_q = max(1, min(ceil(L_q/64), 512))
//   TGs with split_s >= num_splits_q write identity (-inf/0) and exit.
//
// Each TG = 4 simdgroups of 32 threads.  The 64 keys of the split are
// partitioned into 4 contiguous ranges of 16 (ATTNF_K_SG) across simdgroups.
// Each simdgroup does its own online softmax over its 16 keys.
// After the key loop the 4 partial results are merged in fixed order
// (sg0 ← sg1 ← sg2 ← sg3) through threadgroup memory, so reduction order
// is deterministic → bitwise multi-query equality holds.
//
// Register budget per lane (no spills):
//   q_reg[4][8]=32  acc[4][8]=32  m[4]+l[4]=8  temps≈8   total≈80 floats
//
// Threadgroup memory: ATTNF_MERGE_SZ=1032 floats = 4128 bytes
//   [0..3]   : m[4] from writing simdgroup
//   [4..7]   : l[4]
//   [8..1031]: acc[lane][4][8]  (1024 floats, lane=0..31, 4 heads, 8 dims)
//
// ABI unchanged (buffers 0-8), threadgroup=(128,1,1).
// ===========================================================================
kernel void attnf_decode(
    device const float*   q_in      [[buffer(0)]],   // [Q, HQ, HD]
    device const uchar*   k_cache   [[buffer(1)]],
    device const uchar*   v_cache   [[buffer(2)]],
    device float*         part_max  [[buffer(3)]],   // [Q*HQ*MAX_SPLITS]
    device float*         part_lse  [[buffer(4)]],
    device float*         part_out  [[buffer(5)]],   // [Q*HQ*MAX_SPLITS*HD]
    constant uint&        Q_len     [[buffer(6)]],
    constant uint&        pos0      [[buffer(7)]],
    constant uint&        capacity  [[buffer(8)]],
    threadgroup float*    tg_buf    [[threadgroup(0)]],   // ATTNF_MERGE_SZ floats
    uint3  tgid  [[threadgroup_position_in_grid]],
    uint3  tid   [[thread_position_in_threadgroup]])
{
    uint split_s = tgid.x;
    uint kv_h    = tgid.y;
    uint q       = tgid.z;
    uint sid     = tid.x;              // 0..127
    uint sg_id   = sid / ATTNF_THREADS; // simdgroup 0..3
    uint lane    = sid % ATTNF_THREADS; // lane within simdgroup 0..31

    uint hq  = (uint)ATTNF_HQ;
    uint hd  = (uint)ATTNF_HD;
    uint gqa = (uint)ATTNF_GQA;

    // Determine L_q and num_splits_q for this query
    uint L_q = pos0 + q + 1u;
    uint num_splits_q = max(1u, min((L_q + ATTNF_CHUNK - 1u) / ATTNF_CHUNK,
                                   ATTNF_MAX_SPLITS));

    // Write identity if this split is beyond the query's range.
    // All 128 threads participate to stay in lockstep for barriers.
    if (split_s >= num_splits_q) {
        // Only sg0 (lane=0) writes the scalar sentinel values.
        if (sg_id == 0) {
            for (uint g = 0; g < gqa; ++g) {
                uint h       = kv_h * gqa + g;
                uint out_idx = (q * hq + h) * ATTNF_MAX_SPLITS + split_s;
                if (lane == 0) {
                    part_max[out_idx] = -INFINITY;
                    part_lse[out_idx] = 0.0f;
                }
                for (uint e = 0; e < ATTNF_EPT; ++e)
                    part_out[out_idx * hd + lane * ATTNF_EPT + e] = 0.0f;
            }
        }
        return;
    }

    // Key range for the whole split and for this simdgroup's slice
    uint chunk_start  = split_s * ATTNF_CHUNK;
    uint chunk_end    = min(chunk_start + ATTNF_CHUNK, L_q);
    uint sg_k_start   = chunk_start + sg_id * ATTNF_K_SG;
    uint sg_k_end     = min(sg_k_start + ATTNF_K_SG, chunk_end);

    float scale = 1.0f / sqrt(float(hd));

    // Load all 4 GQA q-vectors into registers (32 floats/lane)
    float q_reg[4][ATTNF_EPT];
    for (uint g = 0; g < gqa; ++g) {
        uint h       = kv_h * gqa + g;
        uint q_base  = (q * hq + h) * hd + lane * ATTNF_EPT;
        for (uint e = 0; e < ATTNF_EPT; ++e)
            q_reg[g][e] = q_in[q_base + e];
    }

    // Per-simdgroup online softmax state (32 floats/lane)
    float m_sg[4];
    float l_sg[4];
    float acc[4][ATTNF_EPT];
    for (uint g = 0; g < gqa; ++g) {
        m_sg[g]  = -INFINITY;
        l_sg[g]  = 0.0f;
        for (uint e = 0; e < ATTNF_EPT; ++e) acc[g][e] = 0.0f;
    }

    // ---- Key loop for this simdgroup's slice ----
    for (uint k = sg_k_start; k < sg_k_end; ++k) {
        // Load K[k][lane*8..lane*8+7] from device (vectorized via float4×2)
        uint k_off = kv_cache_offset_f(kv_h, k, lane * ATTNF_EPT, capacity);
        float kv[ATTNF_EPT];
        for (uint e = 0; e < ATTNF_EPT; ++e)
            kv[e] = kv_load(k_cache, k_off + e);

        // Scores for all 4 GQA heads (simd_sum → broadcast within simdgroup)
        float score[4];
        for (uint g = 0; g < gqa; ++g) {
            float dot = 0.0f;
            for (uint e = 0; e < ATTNF_EPT; ++e)
                dot += q_reg[g][e] * kv[e];
            score[g] = simd_sum(dot) * scale;
        }

        // Load V[k][lane*8..lane*8+7] from device
        uint v_off = kv_cache_offset_f(kv_h, k, lane * ATTNF_EPT, capacity);
        float vv[ATTNF_EPT];
        for (uint e = 0; e < ATTNF_EPT; ++e)
            vv[e] = kv_load(v_cache, v_off + e);

        // Online softmax update + accumulate V
        for (uint g = 0; g < gqa; ++g) {
            float m_new = max(m_sg[g], score[g]);
            float alpha = exp(m_sg[g] - m_new);
            float w     = exp(score[g] - m_new);
            l_sg[g]  = alpha * l_sg[g] + w;
            m_sg[g]  = m_new;
            for (uint e = 0; e < ATTNF_EPT; ++e)
                acc[g][e] = alpha * acc[g][e] + w * vv[e];
        }
    }

    // ---- Merge simdgroups in fixed order: sg0 ← sg1 ← sg2 ← sg3 ----
    // TG memory layout (1032 floats):
    //   [0..3]   : m[4]  (from writing simdgroup)
    //   [4..7]   : l[4]
    //   [8..1031]: acc[lane][4][8]
    for (uint merge_sg = 1u; merge_sg < ATTNF_DECODE_NSG; ++merge_sg) {
        if (sg_id == merge_sg) {
            if (lane == 0) {
                for (uint g = 0; g < gqa; ++g) {
                    tg_buf[g]     = m_sg[g];
                    tg_buf[4u + g] = l_sg[g];
                }
            }
            for (uint g = 0; g < gqa; ++g)
                for (uint e = 0; e < ATTNF_EPT; ++e)
                    tg_buf[8u + lane * (gqa * ATTNF_EPT) + g * ATTNF_EPT + e] = acc[g][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
            float tg_m[4], tg_l[4];
            for (uint g = 0; g < gqa; ++g) {
                tg_m[g] = tg_buf[g];
                tg_l[g] = tg_buf[4u + g];
            }
            for (uint g = 0; g < gqa; ++g) {
                float m_new = max(m_sg[g], tg_m[g]);
                float alpha = exp(m_sg[g] - m_new);
                float beta  = exp(tg_m[g]  - m_new);
                l_sg[g] = alpha * l_sg[g] + beta * tg_l[g];
                m_sg[g] = m_new;
                for (uint e = 0; e < ATTNF_EPT; ++e)
                    acc[g][e] = alpha * acc[g][e]
                              + beta * tg_buf[8u + lane * (gqa * ATTNF_EPT) + g * ATTNF_EPT + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- sg0 writes split partial to global memory ----
    if (sg_id == 0) {
        for (uint g = 0; g < gqa; ++g) {
            uint h       = kv_h * gqa + g;
            uint out_idx = (q * hq + h) * ATTNF_MAX_SPLITS + split_s;
            if (lane == 0) {
                part_max[out_idx] = m_sg[g];
                part_lse[out_idx] = l_sg[g];
            }
            for (uint e = 0; e < ATTNF_EPT; ++e)
                part_out[out_idx * hd + lane * ATTNF_EPT + e] = acc[g][e];
        }
    }
}

// ===========================================================================
// KERNEL: attnf_decode_combine
// ===========================================================================
//
// Reduces split partial results for one (q-head, query) and fuses sigmoid gate.
// Grid: (HQ, Q_len, 1).  tgid: (h, q).  One simdgroup (32 threads) per TG.
// Writes o_out[q, h*HD : (h+1)*HD] = normalize(combined) * sigmoid(gate[q,h*HD:]).
// ===========================================================================
kernel void attnf_decode_combine(
    device const float*  part_max  [[buffer(0)]],   // [Q*HQ*MAX_SPLITS]
    device const float*  part_lse  [[buffer(1)]],
    device const float*  part_out  [[buffer(2)]],   // [Q*HQ*MAX_SPLITS*HD]
    device const float*  gate_in   [[buffer(3)]],   // [Q, HQ*HD]
    device float*        o_out     [[buffer(4)]],   // [Q, HQ*HD]
    constant uint&       Q_len     [[buffer(5)]],
    constant uint&       pos0      [[buffer(6)]],
    uint3  tgid  [[threadgroup_position_in_grid]],
    uint3  tid   [[thread_position_in_threadgroup]])
{
    uint h   = tgid.x;
    uint q   = tgid.y;
    uint sid = tid.x;

    uint hq  = (uint)ATTNF_HQ;
    uint hd  = (uint)ATTNF_HD;

    // Derive num_splits for this query (same rule as attnf_decode)
    uint L_q = pos0 + q + 1u;
    uint num_splits_q = max(1u, min((L_q + ATTNF_CHUNK - 1u) / ATTNF_CHUNK,
                                   ATTNF_MAX_SPLITS));

    float m     = -INFINITY;
    float l_sum = 0.0f;
    float acc[ATTNF_EPT];
    for (uint e = 0; e < ATTNF_EPT; ++e) acc[e] = 0.0f;

    for (uint s = 0; s < num_splits_q; ++s) {
        uint idx  = (q * hq + h) * ATTNF_MAX_SPLITS + s;
        float m_s = part_max[idx];
        float l_s = part_lse[idx];
        if (l_s == 0.0f) continue;

        float m_new = max(m, m_s);
        float alpha = exp(m - m_new);
        float beta  = exp(m_s - m_new);
        l_sum = alpha * l_sum + beta * l_s;
        for (uint e = 0; e < ATTNF_EPT; ++e)
            acc[e] = alpha * acc[e]
                   + beta * part_out[idx * hd + sid * ATTNF_EPT + e];
        m = m_new;
    }

    // Normalize + fuse sigmoid gate
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint o_base = (q * hq + h) * hd + sid * ATTNF_EPT;
    uint g_base = q * hq * hd + h * hd + sid * ATTNF_EPT;
    for (uint e = 0; e < ATTNF_EPT; ++e) {
        float gv = gate_in[g_base + e];
        o_out[o_base + e] = (acc[e] * inv_l) * (1.0f / (1.0f + exp(-gv)));
    }
}
