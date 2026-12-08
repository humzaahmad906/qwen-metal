/*
 * linear.metal — Linear-algebra kernels for Qwen3.5 inference (MSL 3.1).
 *
 * Weights: bf16, row-major [out_features, in_features].
 * Activations/outputs: fp32.  Accumulation: fp32.
 * Compiled with -fno-fast-math.
 *
 * All indices are uint32; the largest buffer (LM head, 248320×1024, bf16)
 * is 248320*1024*2 ≈ 508 MB; max element index ≈ 254 M < 2^32, so uint
 * arithmetic never overflows.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 1  —  gemv_bf16w_f32
 * ═══════════════════════════════════════════════════════════════════════════
 *   y[b, n] += (optional) W[n, :] · x[b, :]
 *
 *   buffer(0) : device const bfloat*  W  [N, K]  bf16 weights
 *   buffer(1) : device const float*   x  [B, K]  fp32 activations
 *   buffer(2) : device       float*   y  [B, N]  fp32 output (read-write when ACCUMULATE)
 *   buffer(3) : constant     uint&    N
 *   buffer(4) : constant     uint&    K
 *   buffer(5) : constant     uint&    B
 *
 *   function_constant(0) : bool ACCUMULATE  — if true, y += W·x
 *
 *   threadgroup_memory[0] : TG_SIZE * sizeof(float)  =  128 * 4 = 512 bytes
 *
 *   Dispatch  (dispatch_threadgroups = true)
 *     grid        = (N * B, 1, 1)   — one threadgroup per (n, b) pair, linearised
 *                                     n = tg_id % N,  b = tg_id / N
 *     threadgroup = (128, 1, 1)     — TG_SIZE must be a power of two
 *
 *   TG_SIZE threads stride over K and do a tree reduction on the dot product.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 2  —  gemm_bf16w_f32
 * ═══════════════════════════════════════════════════════════════════════════
 *   Y[m, n] += (optional) X[m, :] · W[n, :]^T          (W is [N, K])
 *
 *   buffer(0) : device const bfloat*  W  [N, K]  bf16 weights
 *   buffer(1) : device const float*   X  [M, K]  fp32 activations
 *   buffer(2) : device       float*   Y  [M, N]  fp32 output
 *   buffer(3) : constant     uint&    M
 *   buffer(4) : constant     uint&    N
 *   buffer(5) : constant     uint&    K
 *
 *   function_constant(0) : bool ACCUMULATE  — if true, Y += X·W^T
 *
 *   Tile sizes (compile-time): TILE_M=8, TILE_N=8, TILE_K=32
 *
 *   threadgroup_memory[0] : (TILE_M + TILE_N) * TILE_K * sizeof(float)
 *                         = (8 + 8) * 32 * 4 = 2048 bytes
 *   Layout: [0 .. TILE_M*TILE_K)  → X tile (fp32)
 *            [TILE_M*TILE_K .. 2*TILE_M*TILE_K) → W tile (fp32)
 *   After the K-loop the first 64 floats of tg_mem are reused to stage
 *   the 8×8 accumulator before writing back to Y.
 *
 *   Dispatch  (dispatch_threadgroups = true)
 *     grid        = (ceil(N/8), ceil(M/8), 1)
 *     threadgroup = (32, 1, 1)   — exactly one simdgroup; uses simdgroup_matrix
 *   All positional built-ins use uint2 (2D dispatch); .x = N-tile, .y = M-tile.
 *
 *   Each threadgroup computes one 8×8 tile of Y via simdgroup_float8x8 ops.
 *   Boundary rows/cols (M, N not multiples of 8) are handled with guards.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 3  —  embedding_gather_bf16
 * ═══════════════════════════════════════════════════════════════════════════
 *   out[t, h] = float(table[ids[t], h])
 *
 *   buffer(0) : device const bfloat*  table  [V, H]  bf16
 *   buffer(1) : device const uint*    ids    [T]      uint32 token ids
 *   buffer(2) : device       float*   out    [T, H]   fp32 output
 *   buffer(3) : constant     uint&    H
 *
 *   Dispatch  (dispatch_threadgroups = false  — total threads)
 *     grid        = (T * H, 1, 1)
 *     threadgroup = (256, 1, 1)
 *   Each thread handles one element out[t, h]  (gid = t*H + h).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 4  —  argmax_f32
 * ═══════════════════════════════════════════════════════════════════════════
 *   ids[b] = argmin_index{v : logits[b,v] == max_v logits[b,v]}
 *   (ties resolve to the lowest index, matching numpy.argmax)
 *
 *   buffer(0) : device const float*  logits  [B, V]   fp32
 *   buffer(1) : device       uint*   ids     [B]       uint32 output
 *   buffer(2) : constant     uint&   V
 *
 *   threadgroup_memory[0] : ARGMAX_TG * (sizeof(float) + sizeof(uint))
 *                         = 256 * 8 = 2048 bytes
 *   Layout: [0 .. ARGMAX_TG)        → float  tg_vals
 *            [ARGMAX_TG .. 2*ARGMAX_TG) → uint  tg_idxs  (cast pointer)
 *
 *   Dispatch  (dispatch_threadgroups = true)
 *     grid        = (B, 1, 1)         — one threadgroup per batch row
 *     threadgroup = (256, 1, 1)       — ARGMAX_TG; must be power of two
 */

#include <metal_stdlib>
#include "common.h"

using namespace metal;

// ── Shared function constant ────────────────────────────────────────────────
constant bool ACCUMULATE [[function_constant(0)]];

// ── Compile-time tile sizes for GEMM ───────────────────────────────────────
constant constexpr uint TILE_M  = 8u;
constant constexpr uint TILE_N  = 8u;
constant constexpr uint TILE_K  = 32u;    // K-strip width; 4 simdgroup_matrix blocks

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1  —  gemv_bf16w_f32
// ═══════════════════════════════════════════════════════════════════════════

kernel void gemv_bf16w_f32(
    device  const bfloat* W         [[buffer(0)]],
    device  const float*  x         [[buffer(1)]],
    device        float*  y         [[buffer(2)]],
    constant      uint&   N         [[buffer(3)]],
    constant      uint&   K         [[buffer(4)]],
    constant      uint&   B         [[buffer(5)]],
    threadgroup   float*  tg_buf    [[threadgroup(0)]],
    uint   tid                      [[thread_position_in_threadgroup]],
    uint   tg_size                  [[threads_per_threadgroup]],
    uint   tg_linear                [[threadgroup_position_in_grid]])
{
    // Linearised (n, b) pair: tg_linear = b * N + n
    uint n = tg_linear % N;
    uint b = tg_linear / N;
    if (n >= N || b >= B) return;

    device const bfloat* Wrow = W + n * K;
    device const float*  xrow = x + b * K;

    // Each thread accumulates partial dot product over its stripe of K
    float acc = 0.0f;
    for (uint k = tid; k < K; k += tg_size) {
        acc = fma(float(Wrow[k]), xrow[k], acc);
    }

    tg_buf[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Power-of-two tree reduction (caller must pass power-of-two threadgroup)
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_buf[tid] += tg_buf[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint idx = b * N + n;
        if (ACCUMULATE) {
            y[idx] += tg_buf[0];
        } else {
            y[idx] = tg_buf[0];
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 2  —  gemm_bf16w_f32
//
// Threadgroup = one simdgroup (32 threads).
// Computes one 8×8 tile of Y using simdgroup_matrix ops.
// ═══════════════════════════════════════════════════════════════════════════

kernel void gemm_bf16w_f32(
    device  const bfloat* W         [[buffer(0)]],  // [N, K] bf16
    device  const float*  X         [[buffer(1)]],  // [M, K] fp32
    device        float*  Y         [[buffer(2)]],  // [M, N] fp32
    constant      uint&   M         [[buffer(3)]],
    constant      uint&   N         [[buffer(4)]],
    constant      uint&   K         [[buffer(5)]],
    threadgroup   float*  tg_mem    [[threadgroup(0)]],
    uint   lane                     [[thread_index_in_simdgroup]],
    uint2  tg_id                    [[threadgroup_position_in_grid]])
{
    // Output tile origin
    uint tile_m = tg_id.y * TILE_M;   // first row in Y
    uint tile_n = tg_id.x * TILE_N;   // first col in Y

    // Threadgroup memory layout
    threadgroup float* tg_X = tg_mem;                     // [TILE_M, TILE_K]
    threadgroup float* tg_W = tg_mem + TILE_M * TILE_K;   // [TILE_N, TILE_K]

    // 8×8 fp32 accumulator, all lanes share the same simdgroup_float8x8
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += TILE_K) {

        // ── Stage X tile: TILE_M rows × TILE_K cols ─────────────────────
        // 32 lanes fill 8*32 = 256 elements, 8 each
        for (uint i = lane; i < TILE_M * TILE_K; i += 32u) {
            uint row = tile_m + i / TILE_K;
            uint col = k0    + i % TILE_K;
            tg_X[i] = (row < M && col < K) ? X[row * K + col] : 0.0f;
        }

        // ── Stage W tile: TILE_N rows × TILE_K cols (from bf16) ─────────
        for (uint i = lane; i < TILE_N * TILE_K; i += 32u) {
            uint row = tile_n + i / TILE_K;
            uint col = k0    + i % TILE_K;
            tg_W[i] = (row < N && col < K) ? float(W[row * K + col]) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ── Multiply via four 8×8 simdgroup_matrix blocks ───────────────
        // For each 8-wide K-block b:
        //   sg_x[m, k] = X[tile_m+m, k0+b*8+k]
        //   sg_w loaded transposed: sg_w[k, n] = W[tile_n+n, k0+b*8+k]
        //   acc += sg_x * sg_w  →  acc[m,n] += Σ_k X[..] * W[..]
        for (uint b = 0u; b < TILE_K / 8u; ++b) {
            simdgroup_float8x8 sg_x, sg_w;
            // Load X block (no transpose): row-major with stride TILE_K=32
            simdgroup_load(sg_x, tg_X + b * 8u, TILE_K, ulong2(0, 0));
            // Load W block transposed: sg_w[k,n] = tg_W[b*8 + n*TILE_K + k]
            simdgroup_load(sg_w, tg_W + b * 8u, TILE_K, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, sg_x, sg_w, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── Store 8×8 accumulator via tg_X (reused, 64 floats needed < 256) ─
    // stride = TILE_N = 8: element (r, c) → tg_X[r*8 + c]
    simdgroup_store(acc, tg_X, TILE_N, ulong2(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── Write back to Y with boundary guards ────────────────────────────
    for (uint i = lane; i < TILE_M * TILE_N; i += 32u) {
        uint m_local = i / TILE_N;
        uint n_local = i % TILE_N;
        uint row = tile_m + m_local;
        uint col = tile_n + n_local;
        if (row < M && col < N) {
            uint idx = row * N + col;
            if (ACCUMULATE) {
                Y[idx] += tg_X[i];
            } else {
                Y[idx] = tg_X[i];
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 3  —  embedding_gather_bf16
// ═══════════════════════════════════════════════════════════════════════════

kernel void embedding_gather_bf16(
    device  const bfloat* table     [[buffer(0)]],  // [V, H] bf16
    device  const uint*   ids       [[buffer(1)]],  // [T]    uint32 token ids
    device        float*  out       [[buffer(2)]],  // [T, H] fp32
    constant      uint&   H         [[buffer(3)]],
    uint   gid                      [[thread_position_in_grid]])
{
    // gid = t * H + h
    uint t        = gid / H;
    uint h        = gid % H;
    uint token_id = ids[t];
    out[gid] = float(table[token_id * H + h]);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 4  —  argmax_f32
// ═══════════════════════════════════════════════════════════════════════════

kernel void argmax_f32(
    device  const float*  logits    [[buffer(0)]],  // [B, V] fp32
    device        uint*   ids       [[buffer(1)]],  // [B]    uint32
    constant      uint&   V         [[buffer(2)]],
    threadgroup   float*  tg_vals   [[threadgroup(0)]],  // ARGMAX_TG floats
    uint   tid                      [[thread_position_in_threadgroup]],
    uint   tg_size                  [[threads_per_threadgroup]],
    uint   b                        [[threadgroup_position_in_grid]])
{
    // The uint array lives immediately after the float array in the same buffer
    threadgroup uint* tg_idxs = (threadgroup uint*)(tg_vals + tg_size);

    device const float* row = logits + b * V;

    // Each thread finds its local best over its stride of V
    float best_val = -INFINITY;
    uint  best_idx = 0u;

    for (uint v = tid; v < V; v += tg_size) {
        float val = row[v];
        // Keep lower index on tie (matches numpy.argmax)
        if (val > best_val || (val == best_val && v < best_idx)) {
            best_val = val;
            best_idx = v;
        }
    }

    tg_vals[tid] = best_val;
    tg_idxs[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Power-of-two tree reduction (caller must pass power-of-two threadgroup)
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float  ov = tg_vals[tid + stride];
            uint   oi = tg_idxs[tid + stride];
            if (ov > tg_vals[tid] ||
                (ov == tg_vals[tid] && oi < tg_idxs[tid])) {
                tg_vals[tid] = ov;
                tg_idxs[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        ids[b] = tg_idxs[0];
    }
}
