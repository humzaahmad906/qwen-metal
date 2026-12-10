/*
 * attention.metal — Full-attention kernels for Qwen3.5 (MSL 3.1, -fno-fast-math).
 *
 * Implements four kernels:
 *   kv_append               — write T new k/v tokens into KV cache at positions [pos0, pos0+T)
 *   attention_prefill       — causal flash-style prefill with online softmax and GQA
 *   attention_decode_partial — split-KV partial attention over one chunk of keys (decode T=1)
 *   attention_decode_combine — reduce partial attention results into the final output
 *
 * Engine conventions
 * ------------------
 * - All activations and KV cache entries are fp32.
 * - KV cache layout: [kv_heads][capacity][head_dim]  (head-major; contiguous along head_dim).
 *   The helper kv_cache_offset() encapsulates this mapping; replace it for paged KV.
 * - Input q:  [T, NUM_HEADS,  HEAD_DIM] fp32   (q-normed and RoPE'd)
 * - Input k:  [T, KV_HEADS,  HEAD_DIM] fp32   (k-normed and RoPE'd)
 * - Input v:  [T, KV_HEADS * HEAD_DIM] fp32   (straight from v_proj)
 * - Output o: [T, NUM_HEADS * HEAD_DIM] fp32   (pre-gate; sigmoid gate + o_proj are elsewhere)
 * - Attention scale = 1 / sqrt(HEAD_DIM)  (= 0.0625 for HEAD_DIM=256, Qwen3.5 §5.4).
 * - GQA:  query head h uses KV head  h / GQA_GROUP.
 *
 * Function constants (FC) — provided at pipeline creation; default to Qwen3.5-0.8B values.
 *   FC 0 : uint KV_HEADS    = 2    (num key/value heads)
 *   FC 1 : uint NUM_HEADS   = 8    (num query heads)
 *   FC 2 : uint GQA_GROUP   = 4    (NUM_HEADS / KV_HEADS)
 *   FC 3 : uint HEAD_DIM    = 256  (head dimension)
 *
 * Tile parameters (compile-time constants for HEAD_DIM=256, threadgroup=32)
 *   KTILE          = 16   (keys per tile in the inner loop)
 *   THREADS_PER_TG = 32   (must equal simdgroup width on Apple Silicon)
 *   ELEM_PER_THREAD = 8   (HEAD_DIM / THREADS_PER_TG = 256 / 32)
 *
 * Split-KV rule (decode)
 *   CHUNK_SIZE = 1024, MAX_SPLITS = 128
 *   num_splits = max(1, min(ceil(L / CHUNK_SIZE), MAX_SPLITS))
 *   Computed in Python before dispatch; passes num_splits as a buffer.
 *   L=1→1, L=1024→1, L=4096→4, L=32768→32, L=131072→128.
 *
 * ═══════════════════════════════════════════════════════════════════════════════════
 *
 * KERNEL: kv_append
 * -----------------
 *   buffer(0) : device const float*  k_in      [T_new, KV_HEADS, HEAD_DIM]
 *   buffer(1) : device const float*  v_in      [T_new, KV_HEADS * HEAD_DIM]
 *   buffer(2) : device       uchar*  k_cache   [KV_HEADS * capacity * HEAD_DIM] (float* or bf16* per FC 4)
 *   buffer(3) : device       uchar*  v_cache   [KV_HEADS * capacity * HEAD_DIM] (float* or bf16* per FC 4)
 *   buffer(4) : constant     uint&   pos0      (first sequence position to write)
 *   buffer(5) : constant     uint&   T_new     (number of tokens to append)
 *   buffer(6) : constant     uint&   capacity  (KV cache capacity)
 *
 *   Dispatch (dispatch_threadgroups = true)
 *     grid        = (T_new * KV_HEADS, 1, 1)   threadgroups
 *     threadgroup = (HEAD_DIM, 1, 1)            = (256, 1, 1) for Qwen3.5
 *   Thread indexing:
 *     tg_pos.x = t * KV_HEADS + kv_h
 *     lid      = d  (element within head, 0 .. HEAD_DIM-1)
 *
 * ═══════════════════════════════════════════════════════════════════════════════════
 *
 * KERNEL: attention_prefill
 * -------------------------
 *   buffer(0) : device const float*  q_in      [T_new, NUM_HEADS, HEAD_DIM]
 *   buffer(1) : device const float*  k_cache   [KV_HEADS * capacity * HEAD_DIM]
 *   buffer(2) : device const float*  v_cache   [KV_HEADS * capacity * HEAD_DIM]
 *   buffer(3) : device       float*  o_out     [T_new, NUM_HEADS * HEAD_DIM]
 *   buffer(4) : constant     uint&   pos0      (absolute position of q[0])
 *   buffer(5) : constant     uint&   T_new
 *   buffer(6) : constant     uint&   capacity
 *   threadgroup_memory[0]: KTILE * HEAD_DIM * sizeof(float) = 16384 bytes
 *
 *   Dispatch (dispatch_threadgroups = true)
 *     grid        = (NUM_HEADS, T_new, 1)
 *     threadgroup = (32, 1, 1)             — one simdgroup
 *   Thread indexing:
 *     tgid.x = h (query head, 0 .. NUM_HEADS-1)
 *     tgid.y = t (query token, 0 .. T_new-1)
 *     sid    = thread index in threadgroup (0 .. 31)
 *
 *   Algorithm: online softmax (flash-attention style), one tile of K then V at a time.
 *   Each simdgroup processes one (h, t) pair.  The 32 threads cover HEAD_DIM in strides
 *   of ELEM_PER_THREAD=8.  simd_sum() reduces the dot product across all 32 threads.
 *   simdgroup_matrix is not used here because the 1×256 × 256×1 inner product yields
 *   a scalar and the scalar SIMD reduction path is cheaper than matrix setup overhead.
 *
 * ═══════════════════════════════════════════════════════════════════════════════════
 *
 * KERNEL: attention_decode_partial
 * ---------------------------------
 *   buffer(0) : device const float*  q_in         [1, NUM_HEADS, HEAD_DIM]  (T=1)
 *   buffer(1) : device const float*  k_cache      [KV_HEADS * capacity * HEAD_DIM]
 *   buffer(2) : device const float*  v_cache      [KV_HEADS * capacity * HEAD_DIM]
 *   buffer(3) : device       float*  partial_max  [NUM_HEADS * MAX_SPLITS]
 *   buffer(4) : device       float*  partial_lse  [NUM_HEADS * MAX_SPLITS]
 *   buffer(5) : device       float*  partial_out  [NUM_HEADS * MAX_SPLITS * HEAD_DIM]
 *   buffer(6) : constant     uint&   L            (total KV sequence length)
 *   buffer(7) : constant     uint&   num_splits
 *   buffer(8) : constant     uint&   capacity
 *   threadgroup_memory[0]: KTILE * HEAD_DIM * sizeof(float) = 16384 bytes
 *
 *   Dispatch (dispatch_threadgroups = true)
 *     grid        = (NUM_HEADS * num_splits, 1, 1)
 *     threadgroup = (32, 1, 1)
 *   Thread indexing:
 *     h       = tg_pos.x / num_splits
 *     split_s = tg_pos.x % num_splits
 *     Key range = [split_s * CHUNK_SIZE, min((split_s+1)*CHUNK_SIZE, L))
 *
 * ═══════════════════════════════════════════════════════════════════════════════════
 *
 * KERNEL: attention_decode_combine
 * ---------------------------------
 *   buffer(0) : device const float*  partial_max  [NUM_HEADS * MAX_SPLITS]
 *   buffer(1) : device const float*  partial_lse  [NUM_HEADS * MAX_SPLITS]
 *   buffer(2) : device const float*  partial_out  [NUM_HEADS * MAX_SPLITS * HEAD_DIM]
 *   buffer(3) : device       float*  o_out        [1, NUM_HEADS * HEAD_DIM]  (T=1)
 *   buffer(4) : constant     uint&   num_splits
 *
 *   Dispatch (dispatch_threadgroups = true)
 *     grid        = (NUM_HEADS, 1, 1)
 *     threadgroup = (32, 1, 1)
 *   Thread indexing:
 *     h   = tg_pos.x  (one threadgroup per query head)
 *     sid = thread index in threadgroup (0 .. 31)
 *   Each thread independently reduces its own ELEM_PER_THREAD=8 elements of head_dim.
 *   No simd communication needed: m/l_sum are replicated scalars, acc is per-thread.
 */

#include <metal_stdlib>
#include "common.h"

using namespace metal;

// ---------------------------------------------------------------------------
// Function constants — specialised at pipeline creation.
// Declared as int to match Python's signed-integer dispatch values.
// All values are small positive integers; uint casts below are safe.
// Defaults match Qwen3.5-0.8B text model.
// ---------------------------------------------------------------------------
constant int KV_HEADS  [[function_constant(0)]];   // = 2
constant int NUM_HEADS [[function_constant(1)]];   // = 8
constant int GQA_GROUP [[function_constant(2)]];   // = 4
constant int HEAD_DIM  [[function_constant(3)]];   // = 256
// FC 4 : bool KV_BF16 — kv_append writes bf16 (2 B/elem) instead of fp32.
// Optional; defaults to false when not supplied by the pipeline creator.
constant bool _kv_bf16_fc [[function_constant(4)]];
constant bool KV_BF16 = is_function_constant_defined(_kv_bf16_fc) && _kv_bf16_fc;

// ---------------------------------------------------------------------------
// Tile parameters.
// KTILE and ELEM_PER_THREAD assume HEAD_DIM=256 with 32 threads per TG.
// If HEAD_DIM changes, also change ELEM_PER_THREAD = HEAD_DIM / 32.
// ---------------------------------------------------------------------------
#define KTILE            16u
#define THREADS_PER_TG   32u
#define ELEM_PER_THREAD   8u    // HEAD_DIM / THREADS_PER_TG
#define MAX_SPLITS       128u
#define CHUNK_SIZE      1024u

// ---------------------------------------------------------------------------
// KV cache address helper.
// Layout: [kv_heads][capacity][head_dim]  — head-major.
// Replace this function body to support paged KV; keep the signature.
// ---------------------------------------------------------------------------
inline uint kv_cache_offset(uint kv_h, uint seq_pos, uint d, uint capacity)
{
    return kv_h * capacity * uint(HEAD_DIM) + seq_pos * uint(HEAD_DIM) + d;
}

// ===========================================================================
// KERNEL: kv_append
// ===========================================================================
kernel void kv_append(
    device const float*  k_in      [[buffer(0)]],
    device const float*  v_in      [[buffer(1)]],
    device       uchar*  k_cache   [[buffer(2)]],  // float* or bfloat16* layout
    device       uchar*  v_cache   [[buffer(3)]],
    constant     uint&   pos0      [[buffer(4)]],
    constant     uint&   T_new     [[buffer(5)]],
    constant     uint&   capacity  [[buffer(6)]],
    uint  tg_id                    [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_position_in_threadgroup]])
{
    // tg_id = t * KV_HEADS + kv_h  (linearised over T_new × KV_HEADS)
    uint t    = tg_id / KV_HEADS;
    uint kv_h = tg_id % KV_HEADS;
    uint d    = lid;   // element within head: 0 .. HEAD_DIM-1

    if (d >= uint(HEAD_DIM) || t >= T_new) return;

    uint cache_pos = pos0 + t;

    // Source indices — k_in and v_in both have layout [T, KV_HEADS, HEAD_DIM]
    // (v_in is [T, KV_HEADS * HEAD_DIM], same flat indexing)
    uint src = t * uint(KV_HEADS) * uint(HEAD_DIM) + kv_h * uint(HEAD_DIM) + d;
    uint dst = kv_cache_offset(kv_h, cache_pos, d, capacity);

    float kv = k_in[src];
    float vv = v_in[src];

    if (KV_BF16) {
        // Round-to-nearest-even bf16: add rounding bias then shift.
        uint kbits = as_type<uint>(kv);
        uint vbits = as_type<uint>(vv);
        uint krnd  = kbits + 0x7FFFu + ((kbits >> 16u) & 1u);
        uint vrnd  = vbits + 0x7FFFu + ((vbits >> 16u) & 1u);
        ((device ushort*)k_cache)[dst] = (ushort)(krnd >> 16u);
        ((device ushort*)v_cache)[dst] = (ushort)(vrnd >> 16u);
    } else {
        ((device float*)k_cache)[dst] = kv;
        ((device float*)v_cache)[dst] = vv;
    }
}

// ===========================================================================
// KERNEL: attention_prefill
// ===========================================================================
//
// Online-softmax flash attention.  One simdgroup (32 threads) per (head, query-token).
// Inner loop tiles the KV dimension in blocks of KTILE=16.
// Two threadgroup-memory passes per tile: K pass (compute scores), V pass (update acc).
// Threadgroup memory: KTILE * HEAD_DIM * sizeof(float) = 16384 bytes.
//
// Causal masking is implicit: for query token t at absolute position (pos0+t),
// only keys at positions 0 .. pos0+t are accessed (L = pos0 + t + 1).
// ===========================================================================
kernel void attention_prefill(
    device const float*  q_in      [[buffer(0)]],
    device const float*  k_cache   [[buffer(1)]],
    device const float*  v_cache   [[buffer(2)]],
    device       float*  o_out     [[buffer(3)]],
    constant     uint&   pos0      [[buffer(4)]],
    constant     uint&   T_new     [[buffer(5)]],
    constant     uint&   capacity  [[buffer(6)]],
    threadgroup  float*  tg_buf    [[threadgroup(0)]],
    uint2  tgid                    [[threadgroup_position_in_grid]],
    uint2  tid2                    [[thread_position_in_threadgroup]])
{
    uint h   = tgid.x;    // query head: 0 .. NUM_HEADS-1
    uint t   = tgid.y;    // query token: 0 .. T_new-1
    uint sid = tid2.x;    // lane: 0 .. 31

    if (h >= uint(NUM_HEADS) || t >= T_new) return;

    uint kv_h    = h / uint(GQA_GROUP);
    uint abs_pos = pos0 + t;
    uint L       = abs_pos + 1;   // number of KV pairs to attend to (causal)

    float scale = 1.0f / sqrt(float(HEAD_DIM));

    // Load q[t, h, :] — thread sid owns elements [sid*8, sid*8+8)
    float q_reg[ELEM_PER_THREAD];
    {
        uint q_base = t * uint(NUM_HEADS) * uint(HEAD_DIM) + h * uint(HEAD_DIM) + sid * ELEM_PER_THREAD;
        for (uint i = 0; i < ELEM_PER_THREAD; i++) {
            q_reg[i] = q_in[q_base + i];
        }
    }

    // Online softmax state (replicated across all 32 threads)
    float m     = -INFINITY;
    float l_sum = 0.0f;

    // Accumulator — each thread owns ELEM_PER_THREAD elements of the output
    float acc[ELEM_PER_THREAD];
    for (uint i = 0; i < ELEM_PER_THREAD; i++) acc[i] = 0.0f;

    // ---- Tile loop over keys ----
    for (uint tile_base = 0; tile_base < L; tile_base += KTILE) {
        uint tile_end = min(tile_base + KTILE, L);
        uint tile_len = tile_end - tile_base;

        // --- K pass: load K tile into tg_buf, compute dot products ---
        for (uint kj = 0; kj < tile_len; kj++) {
            uint src = kv_cache_offset(kv_h, tile_base + kj, sid * ELEM_PER_THREAD, capacity);
            uint dst = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                tg_buf[dst + i] = k_cache[src + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute one score per key in tile (simd_sum across the 32 threads)
        float scores[KTILE];
        for (uint kj = 0; kj < tile_len; kj++) {
            float dot = 0.0f;
            uint  tg_base = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                dot += q_reg[i] * tg_buf[tg_base + i];
            }
            scores[kj] = simd_sum(dot) * scale;
        }

        // Find tile max and update running max
        float tile_max = -INFINITY;
        for (uint kj = 0; kj < tile_len; kj++) {
            tile_max = max(tile_max, scores[kj]);
        }
        float m_new = max(m, tile_max);
        // Rescale old accumulator and l_sum
        float alpha = exp(m - m_new);   // = 0 when m == -INFINITY (first tile)
        for (uint i = 0; i < ELEM_PER_THREAD; i++) acc[i] *= alpha;
        l_sum = alpha * l_sum;
        m = m_new;

        // --- V pass: load V tile into tg_buf (reuse), update accumulator ---
        threadgroup_barrier(mem_flags::mem_threadgroup); // ensure K reads are done
        for (uint kj = 0; kj < tile_len; kj++) {
            uint src = kv_cache_offset(kv_h, tile_base + kj, sid * ELEM_PER_THREAD, capacity);
            uint dst = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                tg_buf[dst + i] = v_cache[src + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kj = 0; kj < tile_len; kj++) {
            float w       = exp(scores[kj] - m);
            uint  tg_base = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            l_sum += w;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                acc[i] += w * tg_buf[tg_base + i];
            }
        }
    }

    // Normalize and write output: o[t, h, :]
    float inv_l  = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint  o_base = t * NUM_HEADS * HEAD_DIM + h * HEAD_DIM + sid * ELEM_PER_THREAD;
    for (uint i = 0; i < ELEM_PER_THREAD; i++) {
        o_out[o_base + i] = acc[i] * inv_l;
    }
}

// ===========================================================================
// KERNEL: attention_decode_partial
// ===========================================================================
//
// One simdgroup (32 threads) handles one (query-head, key-chunk) pair.
// Processes keys in [chunk_start, chunk_end) using online softmax, then
// writes partial (m, l_sum, acc) to device memory for the combine pass.
// No causal mask: in decode mode, all L cached keys are valid for the query.
// Threadgroup memory: KTILE * HEAD_DIM * sizeof(float) = 16384 bytes.
// ===========================================================================
kernel void attention_decode_partial(
    device const float*  q_in         [[buffer(0)]],
    device const float*  k_cache      [[buffer(1)]],
    device const float*  v_cache      [[buffer(2)]],
    device       float*  partial_max  [[buffer(3)]],
    device       float*  partial_lse  [[buffer(4)]],
    device       float*  partial_out  [[buffer(5)]],
    constant     uint&   L            [[buffer(6)]],
    constant     uint&   num_splits   [[buffer(7)]],
    constant     uint&   capacity     [[buffer(8)]],
    threadgroup  float*  tg_buf       [[threadgroup(0)]],
    uint  tg_id                       [[threadgroup_position_in_grid]],
    uint  sid                         [[thread_position_in_threadgroup]])
{
    uint linear   = tg_id;
    uint h        = linear / num_splits;
    uint split_s  = linear % num_splits;
    uint kv_h     = h / GQA_GROUP;

    uint chunk_start = split_s * CHUNK_SIZE;
    uint chunk_end   = min(chunk_start + CHUNK_SIZE, L);
    uint out_idx     = h * MAX_SPLITS + split_s;

    // If this split falls entirely beyond L, write identity values and exit.
    if (chunk_start >= L) {
        if (sid == 0) {
            partial_max[out_idx] = -INFINITY;
            partial_lse[out_idx] = 0.0f;
        }
        for (uint i = 0; i < ELEM_PER_THREAD; i++) {
            partial_out[out_idx * HEAD_DIM + sid * ELEM_PER_THREAD + i] = 0.0f;
        }
        return;
    }

    float scale = 1.0f / sqrt(float(HEAD_DIM));

    // Load q[0, h, :] — single query token
    float q_reg[ELEM_PER_THREAD];
    {
        uint q_base = h * HEAD_DIM + sid * ELEM_PER_THREAD;
        for (uint i = 0; i < ELEM_PER_THREAD; i++) {
            q_reg[i] = q_in[q_base + i];
        }
    }

    float m     = -INFINITY;
    float l_sum = 0.0f;
    float acc[ELEM_PER_THREAD];
    for (uint i = 0; i < ELEM_PER_THREAD; i++) acc[i] = 0.0f;

    // ---- Tile loop over assigned key chunk ----
    for (uint tile_base = chunk_start; tile_base < chunk_end; tile_base += KTILE) {
        uint tile_end = min(tile_base + KTILE, chunk_end);
        uint tile_len = tile_end - tile_base;

        // K pass
        for (uint kj = 0; kj < tile_len; kj++) {
            uint src = kv_cache_offset(kv_h, tile_base + kj, sid * ELEM_PER_THREAD, capacity);
            uint dst = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                tg_buf[dst + i] = k_cache[src + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[KTILE];
        for (uint kj = 0; kj < tile_len; kj++) {
            float dot = 0.0f;
            uint  tg_base = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                dot += q_reg[i] * tg_buf[tg_base + i];
            }
            scores[kj] = simd_sum(dot) * scale;
        }

        float tile_max = -INFINITY;
        for (uint kj = 0; kj < tile_len; kj++) {
            tile_max = max(tile_max, scores[kj]);
        }
        float m_new = max(m, tile_max);
        float alpha = exp(m - m_new);
        for (uint i = 0; i < ELEM_PER_THREAD; i++) acc[i] *= alpha;
        l_sum = alpha * l_sum;
        m = m_new;

        // V pass
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kj = 0; kj < tile_len; kj++) {
            uint src = kv_cache_offset(kv_h, tile_base + kj, sid * ELEM_PER_THREAD, capacity);
            uint dst = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                tg_buf[dst + i] = v_cache[src + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kj = 0; kj < tile_len; kj++) {
            float w       = exp(scores[kj] - m);
            uint  tg_base = kj * HEAD_DIM + sid * ELEM_PER_THREAD;
            l_sum += w;
            for (uint i = 0; i < ELEM_PER_THREAD; i++) {
                acc[i] += w * tg_buf[tg_base + i];
            }
        }
    }

    // Write partial results — thread 0 owns the scalar m and l_sum
    if (sid == 0) {
        partial_max[out_idx] = m;
        partial_lse[out_idx] = l_sum;
    }
    for (uint i = 0; i < ELEM_PER_THREAD; i++) {
        partial_out[out_idx * HEAD_DIM + sid * ELEM_PER_THREAD + i] = acc[i];
    }
}

// ===========================================================================
// KERNEL: attention_decode_combine
// ===========================================================================
//
// One simdgroup per query head.  Reduces num_splits partial (m, lse, acc)
// tuples into the final output using the log-sum-exp combination rule.
// All 32 threads independently process their own ELEM_PER_THREAD elements;
// no simd communication is needed.
// ===========================================================================
kernel void attention_decode_combine(
    device const float*  partial_max  [[buffer(0)]],
    device const float*  partial_lse  [[buffer(1)]],
    device const float*  partial_out  [[buffer(2)]],
    device       float*  o_out        [[buffer(3)]],
    constant     uint&   num_splits   [[buffer(4)]],
    uint  tg_id                       [[threadgroup_position_in_grid]],
    uint  sid                         [[thread_position_in_threadgroup]])
{
    uint h = tg_id;   // query head

    float m     = -INFINITY;
    float l_sum = 0.0f;
    float acc[ELEM_PER_THREAD];
    for (uint i = 0; i < ELEM_PER_THREAD; i++) acc[i] = 0.0f;

    for (uint s = 0; s < num_splits; s++) {
        uint idx  = h * MAX_SPLITS + s;
        float m_s = partial_max[idx];
        float l_s = partial_lse[idx];

        // Skip splits that wrote no keys (l_s == 0 means chunk_start >= L)
        if (l_s == 0.0f) continue;

        float m_new = max(m, m_s);
        float alpha = exp(m - m_new);   // weight for existing accumulator
        float beta  = exp(m_s - m_new); // weight for incoming partial

        l_sum = alpha * l_sum + beta * l_s;
        for (uint i = 0; i < ELEM_PER_THREAD; i++) {
            acc[i] = alpha * acc[i]
                   + beta * partial_out[idx * HEAD_DIM + sid * ELEM_PER_THREAD + i];
        }
        m = m_new;
    }

    // Normalize and write o[0, h, :]
    float inv_l  = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint  o_base = h * HEAD_DIM + sid * ELEM_PER_THREAD;
    for (uint i = 0; i < ELEM_PER_THREAD; i++) {
        o_out[o_base + i] = acc[i] * inv_l;
    }
}

// ---------------------------------------------------------------------------
// Layout transpose: [dim_a, dim_b, dim_c] → [dim_b, dim_a, dim_c]
//
// q_tf_to_hf_bf16 — float[T, Hq, hd] → bfloat[Hq, T, hd]
//   Used to convert Q from token-first to head-first (plain steel mode).
//
// q_tf_to_hf_f32  — float[dim_a, dim_b, dim_c] → float[dim_b, dim_a, dim_c]
//   Used for:
//     • Q token→head (split steel mode)
//     • gate token→head
//     • O head→token (reverse: pass dim_a=Hq, dim_b=T)
//
// Grid: (ceil(dim_a*dim_b*dim_c / 256), 1, 1), TGroup: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void q_tf_to_hf_bf16(
    device const float*  src   [[buffer(0)]],
    device       bfloat* dst   [[buffer(1)]],
    constant uint&       dim_a [[buffer(2)]],
    constant uint&       dim_b [[buffer(3)]],
    constant uint&       dim_c [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= dim_a * dim_b * dim_c) return;
    uint c   = idx % dim_c;
    uint tmp = idx / dim_c;
    uint b   = tmp % dim_b;
    uint a   = tmp / dim_b;
    dst[b * dim_a * dim_c + a * dim_c + c] = bfloat(src[a * dim_b * dim_c + b * dim_c + c]);
}

kernel void q_tf_to_hf_f32(
    device const float*  src   [[buffer(0)]],
    device       float*  dst   [[buffer(1)]],
    constant uint&       dim_a [[buffer(2)]],
    constant uint&       dim_b [[buffer(3)]],
    constant uint&       dim_c [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= dim_a * dim_b * dim_c) return;
    uint c   = idx % dim_c;
    uint tmp = idx / dim_c;
    uint b   = tmp % dim_b;
    uint a   = tmp / dim_b;
    dst[b * dim_a * dim_c + a * dim_c + c] = src[a * dim_b * dim_c + b * dim_c + c];
}
