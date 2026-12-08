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
                float score = -INFINITY;
                if (abs_k <= abs_q) {
                    float dot = 0.0f;
                    for (uint e = 0; e < ATTNF_EPT2; ++e)
                        dot += q_reg[r][e] * kv[e];
                    score = simd_sum(dot) * scale;
                }

                float m_new = max(m_r[r], score);
                float alpha = exp(m_r[r] - m_new);
                l_r[r] *= alpha;
                m_r[r]  = m_new;
                for (uint e = 0; e < ATTNF_EPT2; ++e) acc[r][e] *= alpha;

                if (abs_k <= abs_q) {
                    float w = exp(score - m_new);
                    l_r[r] += w;
                    // Load V[abs_k][lane*8..lane*8+7] from device (broadcast-cached)
                    uint v_off = kv_h * capacity * hd + abs_k * hd + lane * ATTNF_EPT2;
                    for (uint e = 0; e < ATTNF_EPT2; ++e)
                        acc[r][e] += w * kv_ldp(v_cache, v_off + e);
                }
            }
        }
        // No barrier needed here: compute loop only reads from TG.
        // The load at the top of the next iteration has its own barrier.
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
