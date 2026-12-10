/*
 * gemmf_bf16.metal — Fast tiled GEMM kernels for Qwen3.5 prefill (MSL 3.1).
 *
 * All kernels: Y[M,N] = X[M,K] · W[N,K]^T  (W bf16, X fp32, Y fp32)
 * Compiled with -fno-fast-math.
 *
 * Design: BM=64, BN=64, BK=16, 4 simdgroups (WM=2 × WN=2).
 * Each simdgroup computes a [32 × 32] = 4×4 blocks of simdgroup_float8x8.
 * Double-buffered K-loop in 8 KB of threadgroup memory (2 × 4 KB buffers,
 * each BK=16 deep), leaving no need for a writeback staging buffer —
 * accumulators are written directly to device memory, using the per-thread
 * element accessor for boundary tiles.
 *
 * Threadgroup memory: 2 × (BM+BN) × BK × sizeof(float)
 *                   = 2 × 128 × 16 × 4 = 16384 bytes  (mode a)
 *                   = 2 × 128 × 16 × 2 = 8192 bytes   (mode b, bfloat TG)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 1: gemmf_bf16  (mode a: fp32 TG + fp32 MMA)
 * ═══════════════════════════════════════════════════════════════════════════
 * buffer(0): device const bfloat* W  [N, K]  bf16 weights
 * buffer(1): device const float*  X  [M, K]  fp32 activations
 * buffer(2): device       float*  Y  [M, N]  fp32 output
 * buffer(3): constant     uint&   M
 * buffer(4): constant     uint&   N
 * buffer(5): constant     uint&   K
 * function_constant(0): bool ACCUMULATE  (Y += X·W^T)
 *
 * threadgroup_memory[0]: 16384 bytes
 * Dispatch (dispatch_threadgroups = true):
 *   grid        = (ceil(N/BN), ceil(M/BM), 1)
 *   threadgroup = (128, 1, 1)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 2: gemmf_bf16_bfmma  (mode b: bfloat TG + float MMA)
 * ═══════════════════════════════════════════════════════════════════════════
 * Same ABI as gemmf_bf16.
 * X is quantised fp32→bfloat on load; W is copied as-is.
 * simdgroup_bfloat8x8 fragments are promoted to float via thread_elements()
 * before simdgroup_float8x8 MMA — float accumulate, bfloat inputs.
 * threadgroup_memory[0]: 8192 bytes
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 3: gemmf_swiglu  (fused gate+up → silu(gate)*up)
 * ═══════════════════════════════════════════════════════════════════════════
 * buffer(0): device const bfloat* W_gate [N, K]
 * buffer(1): device const float*  X      [M, K]
 * buffer(2): device       float*  Y      [M, N]  out: silu(gate)*up
 * buffer(3): constant     uint&   M
 * buffer(4): constant     uint&   N
 * buffer(5): constant     uint&   K
 * buffer(6): device const bfloat* W_up   [N, K]
 * function_constant(0): bool ACCUMULATE  (unused; Y always overwritten)
 *
 * threadgroup_memory[0]: 2 × (BM + 2×BN) × BK × 4 = 2 × 192 × 16 × 4 = 24576 bytes
 * Same grid/threadgroup as gemmf_bf16.
 * Writeback serialised per-simdgroup (4 phases of 32×32) to fit in 32 KB TG.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 4: gemmf_mseg  (multi-segment, up to 4 W segments, shared X read)
 * ═══════════════════════════════════════════════════════════════════════════
 * buffer(0):  device const bfloat* W0 [N0, K]
 * buffer(1):  device const float*  X  [M,  K]
 * buffer(2):  device       float*  Y  [M,  N0+N1+N2+N3]
 * buffer(3):  constant     uint&   M
 * buffer(4):  constant     uint&   K
 * buffer(5):  constant     uint&   N0
 * buffer(6):  device const bfloat* W1 [N1, K]   (unused if NUM_SEGS < 2)
 * buffer(7):  constant     uint&   N1            (0 if unused)
 * buffer(8):  device const bfloat* W2 [N2, K]   (unused if NUM_SEGS < 3)
 * buffer(9):  constant     uint&   N2            (0 if unused)
 * buffer(10): device const bfloat* W3 [N3, K]   (unused if NUM_SEGS < 4)
 * buffer(11): constant     uint&   N3            (0 if unused)
 * function_constant(0): bool ACCUMULATE
 * function_constant(3): int  NUM_SEGS  (1–4)
 *
 * N_total = N0+N1+N2+N3
 * grid = (ceil(N_total/BN), ceil(M/BM), 1)
 * threadgroup_memory[0]: 16384 bytes
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ── Compile-time tile parameters ─────────────────────────────────────────────
constant constexpr uint BM       = 64u;
constant constexpr uint BN       = 64u;
constant constexpr uint BK       = 16u;   // K-slice depth (all kernels)
constant constexpr uint WM       = 2u;    // simdgroups in M direction
constant constexpr uint WN       = 2u;    // simdgroups in N direction
constant constexpr uint TG_SIZE  = WM * WN * 32u;  // 128 threads
constant constexpr uint SG_M     = BM / WM;   // 32 rows per simdgroup
constant constexpr uint SG_N     = BN / WN;   // 32 cols per simdgroup
constant constexpr uint MMAM     = SG_M / 8u; // 4 MMA blocks in M
constant constexpr uint MMAN     = SG_N / 8u; // 4 MMA blocks in N

// ── Function constants ───────────────────────────────────────────────────────
constant bool GF_ACCUMULATE [[function_constant(0)]];

// ── Apple Silicon simdgroup_matrix lane→element coordinate ───────────────────
// Each lane (0–31) in an 8×8 simdgroup_matrix holds 2 elements.
// Element 0 is at (fm, fn), element 1 at (fm, fn+1).
static inline uint2 sg_coord(uint lane) {
    uint qid = lane / 4u;
    uint fm  = (qid & 4u) + ((lane / 2u) % 4u);
    uint fn  = (qid & 2u) * 2u + (lane % 2u) * 2u;
    return uint2(fm, fn);
}

// ── Writeback helpers ─────────────────────────────────────────────────────────
// Write a 4×4 array of simdgroup_float8x8 accumulators to device memory.
// For full tiles: direct simdgroup_store (fast path).
// For boundary tiles: per-element writes with bounds check.
static inline void write_tile(
    device float*         Y,
    simdgroup_float8x8    acc[MMAM][MMAN],
    uint tile_m, uint tile_n,  // global origin of this simdgroup's 32×32 sub-tile
    uint M, uint N,
    bool accumulate,
    uint lane,
    bool full_m, bool full_n)
{
    if (full_m && full_n) {
        // Fast path: direct simdgroup_store to device memory
        for (uint i = 0u; i < MMAM; i++)
            for (uint j = 0u; j < MMAN; j++) {
                uint row = tile_m + i * 8u;
                uint col = tile_n + j * 8u;
                if (accumulate) {
                    // Load existing, add, store — no fused path; use element-wise
                    uint2 coord = sg_coord(lane);
                    float v0 = acc[i][j].thread_elements()[0];
                    float v1 = acc[i][j].thread_elements()[1];
                    uint gr = row + coord.x;
                    uint gc0 = col + coord.y;
                    uint gc1 = gc0 + 1u;
                    Y[gr * N + gc0] += v0;
                    Y[gr * N + gc1] += v1;
                } else {
                    simdgroup_store(acc[i][j], Y + row * N + col, N);
                }
            }
    } else {
        // Boundary path: per-element with bounds check
        uint2 coord = sg_coord(lane);
        for (uint i = 0u; i < MMAM; i++)
            for (uint j = 0u; j < MMAN; j++) {
                uint gr  = tile_m + i * 8u + coord.x;
                uint gc0 = tile_n + j * 8u + coord.y;
                uint gc1 = gc0 + 1u;
                float v0 = acc[i][j].thread_elements()[0];
                float v1 = acc[i][j].thread_elements()[1];
                if (gr < M && gc0 < N) {
                    if (accumulate) Y[gr * N + gc0] += v0;
                    else            Y[gr * N + gc0]  = v0;
                }
                if (gr < M && gc1 < N) {
                    if (accumulate) Y[gr * N + gc1] += v1;
                    else            Y[gr * N + gc1]  = v1;
                }
            }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1: gemmf_bf16  (fp32 TG, BK=16, double-buffer, fp32 MMA)
//
// TG memory layout: 2 × (tg_A[BM][BK] | tg_B[BN][BK])  (fp32)
//   = 2 × (64+64) × 16 × 4 = 16384 bytes  →  2 TGs per core.
// X loaded to fp32 TG (no precision loss); W loaded via float(bfloat).
// Double-buffer overlaps device-memory loads with simdgroup MMA.
//
// buffer(0): device const bfloat* W  [N, K]  bf16 weights
// buffer(1): device const float*  X  [M, K]  fp32 activations
// buffer(2): device       float*  Y  [M, N]  fp32 output
// buffer(3-5): M, N, K
// function_constant(0): bool GF_ACCUMULATE
// threadgroup_memory[0]: 16384 bytes
// Dispatch: grid=(ceil(N/64),ceil(M/64),1), TG=(128,1,1)
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemmf_bf16(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   float*  tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * BM;
    uint tile_n = tg_id.x * BN;
    uint sg_m   = sg_id / WN;
    uint sg_n   = sg_id % WN;
    uint tid    = sg_id * 32u + lane;

    // Double-buffer: 2 × (tg_A[BM][BK] | tg_B[BN][BK]) fp32
    // Each half = (BM+BN)*BK*4 = 128*16*4 = 8192 bytes. Total: 16384 bytes.
    const uint DB_STRIDE = (BM + BN) * BK;
    threadgroup float* buf0 = tg_mem;
    threadgroup float* buf1 = tg_mem + DB_STRIDE;

    // Float accumulators; 4×4 simdgroup_float8x8 per simdgroup.
    simdgroup_float8x8 acc[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint K_tiles = (K + BK - 1u) / BK;

    // ── Pre-load K-slice 0 into buf0 ─────────────────────────────────────────
    for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_m + r;
        buf0[idx] = (gr < M && c < K) ? X[gr * K + c] : 0.0f;
    }
    for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_n + r;
        buf0[BM * BK + idx] = (gr < N && c < K) ? float(W[gr * K + c]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── K-loop (double-buffered) ──────────────────────────────────────────────
    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t % 2u;
        threadgroup float* tg_A = (cur == 0u) ? buf0 : buf1;
        threadgroup float* tg_B = tg_A + BM * BK;

        // Load next K-slice into the other buffer (overlaps with MMA below).
        if (t + 1u < K_tiles) {
            uint k0_next = (t + 1u) * BK;
            threadgroup float* nxt_A = (cur == 0u) ? buf1 : buf0;
            threadgroup float* nxt_B = nxt_A + BM * BK;
            for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_m + r, gc = k0_next + c;
                nxt_A[idx] = (gr < M && gc < K) ? X[gr * K + gc] : 0.0f;
            }
            for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_n + r, gc = k0_next + c;
                nxt_B[idx] = (gr < N && gc < K) ? float(W[gr * K + gc]) : 0.0f;
            }
        }

        // ── MMA: BK/8 inner steps ────────────────────────────────────────────
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 sg_x[MMAM], sg_w[MMAN];
            for (uint i = 0u; i < MMAM; i++) {
                uint row = sg_m * SG_M + i * 8u;
                simdgroup_load(sg_x[i], tg_A + row * BK + kk, BK);
            }
            for (uint j = 0u; j < MMAN; j++) {
                uint row = sg_n * SG_N + j * 8u;
                simdgroup_load(sg_w[j], tg_B + row * BK + kk, BK, ulong2(0, 0), true);
            }
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], sg_x[i], sg_w[j], acc[i][j]);
        }

        // Barrier: ensure nxt buffer fully loaded before next iteration's MMA.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── Writeback ─────────────────────────────────────────────────────────────
    uint sg_tile_m = tile_m + sg_m * SG_M;
    uint sg_tile_n = tile_n + sg_n * SG_N;
    bool sg_full_m = (sg_tile_m + SG_M <= M);
    bool sg_full_n = (sg_tile_n + SG_N <= N);
    write_tile(Y, acc, sg_tile_m, sg_tile_n, M, N,
               GF_ACCUMULATE, lane, sg_full_m, sg_full_n);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1b: gemmf_bf16_m32  (BM=32, BN=32, 1 simdgroup, fp32 TG, BK=16)
//
// Motivation: gemmf_bf16 at BM=BN=64 uses 16 KB TG → 2 TGs/core → both TGs
// hit the double-buffer barrier at the same time → stall.  Halving the tile
// to 32×32 uses 8 KB TG → 4 TGs/core → staggered barriers hide latency.
//
// Same ABI as gemmf_bf16, but dispatch uses tile 32:
//   grid        = (ceil(N/32), ceil(M/32), 1)
//   threadgroup = (32, 1, 1)
//   threadgroup_memory[0] = 2*(32+32)*16*4 = 8192 bytes
// ═══════════════════════════════════════════════════════════════════════════
constant constexpr uint BM2      = 32u;
constant constexpr uint BN2      = 32u;
constant constexpr uint TG2_SIZE = 32u;   // 1 simdgroup

kernel void gemmf_bf16_m32(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   float*  tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * BM2;
    uint tile_n = tg_id.x * BN2;

    // Double-buffer: 2 × (BM2+BN2)*BK fp32 = 2 × 1024 × 4 = 8192 bytes
    const uint DB2 = (BM2 + BN2) * BK;
    threadgroup float* buf0 = tg_mem;
    threadgroup float* buf1 = tg_mem + DB2;

    // Accumulators: 4×4 blocks of 8×8 spanning the 32×32 tile
    simdgroup_float8x8 acc[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + BK - 1u) / BK;

    // Pre-load K-slice 0 into buf0
    for (uint idx = lane; idx < BM2 * BK; idx += TG2_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_m + r;
        buf0[idx] = (gr < M && c < K) ? X[gr * K + c] : 0.0f;
    }
    for (uint idx = lane; idx < BN2 * BK; idx += TG2_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_n + r;
        buf0[BM2 * BK + idx] = (gr < N && c < K) ? float(W[gr * K + c]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t % 2u;
        threadgroup float* tg_A = (cur == 0u) ? buf0 : buf1;
        threadgroup float* tg_B = tg_A + BM2 * BK;

        if (t + 1u < K_tiles) {
            uint k0n = (t + 1u) * BK;
            threadgroup float* nA = (cur == 0u) ? buf1 : buf0;
            threadgroup float* nB = nA + BM2 * BK;
            for (uint idx = lane; idx < BM2 * BK; idx += TG2_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_m + r, gc = k0n + c;
                nA[idx] = (gr < M && gc < K) ? X[gr * K + gc] : 0.0f;
            }
            for (uint idx = lane; idx < BN2 * BK; idx += TG2_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_n + r, gc = k0n + c;
                nB[idx] = (gr < N && gc < K) ? float(W[gr * K + gc]) : 0.0f;
            }
        }

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 sg_x[MMAM], sg_w[MMAN];
            for (uint i = 0u; i < MMAM; i++)
                simdgroup_load(sg_x[i], tg_A + i * 8u * BK + kk, BK);
            for (uint j = 0u; j < MMAN; j++)
                simdgroup_load(sg_w[j], tg_B + j * 8u * BK + kk, BK,
                               ulong2(0,0), true);
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], sg_x[i], sg_w[j],
                                                 acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool full_m = (tile_m + BM2 <= M);
    bool full_n = (tile_n + BN2 <= N);
    write_tile(Y, acc, tile_m, tile_n, M, N, GF_ACCUMULATE, lane, full_m, full_n);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1c: gemmf_bf16_sb  (single-buffer fp32 TG → 4 TGs/core, 16 sg/core)
//
// Motivation: gemmf_bf16 double-buffer uses 16 KB TG → 2 TGs/core → 8 sg/core.
// v0 achieves 16 sg/core (16 TGs × 1 sg each).  Single-buffer uses only
// 8 KB TG → 4 TGs/core × 4 sg/TG = 16 sg/core = same occupancy as v0,
// but each sg computes 32×32 = 16 MMA ops vs v0's single MMA per inner step.
// Two barriers per K-slice (after-load + after-MMA) replace the double-buffer's
// single barrier; the extra barrier is offset by 2× the number of TGs/core.
//
// Same ABI as gemmf_bf16, different threadgroup_memory:
//   threadgroup_memory[0] = (BM+BN)*BK*4 = 128*16*4 = 8192 bytes
// Same grid/threadgroup as gemmf_bf16.
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemmf_bf16_sb(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   float*  tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * BM;
    uint tile_n = tg_id.x * BN;
    uint sg_m   = sg_id / WN;
    uint sg_n   = sg_id % WN;
    uint tid    = sg_id * 32u + lane;

    // Single buffer: (tg_A[BM][BK] | tg_B[BN][BK]) fp32 = 8192 bytes
    // → 32768/8192 = 4 TGs/core × 4 sg/TG = 16 sg/core (= v0 occupancy)
    threadgroup float* tg_A = tg_mem;
    threadgroup float* tg_B = tg_mem + BM * BK;

    simdgroup_float8x8 acc[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + BK - 1u) / BK;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * BK;

        // Load K-slice t (concurrent threads fill tg_A and tg_B)
        for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
            uint r = idx / BK, c = idx % BK;
            uint gr = tile_m + r, gc = k0 + c;
            tg_A[idx] = (gr < M && gc < K) ? X[gr * K + gc] : 0.0f;
        }
        for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
            uint r = idx / BK, c = idx % BK;
            uint gr = tile_n + r, gc = k0 + c;
            tg_B[idx] = (gr < N && gc < K) ? float(W[gr * K + gc]) : 0.0f;
        }
        // Barrier 1: ensure loads complete before MMA reads TG
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 sg_x[MMAM], sg_w[MMAN];
            for (uint i = 0u; i < MMAM; i++) {
                uint row = sg_m * SG_M + i * 8u;
                simdgroup_load(sg_x[i], tg_A + row * BK + kk, BK);
            }
            for (uint j = 0u; j < MMAN; j++) {
                uint row = sg_n * SG_N + j * 8u;
                simdgroup_load(sg_w[j], tg_B + row * BK + kk, BK,
                               ulong2(0,0), true);
            }
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], sg_x[i], sg_w[j],
                                                 acc[i][j]);
        }
        // Barrier 2: ensure MMA is complete before next iteration overwrites TG
        // (omit on last K-tile: writeback does not read TG)
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * SG_M;
    uint sg_tile_n = tile_n + sg_n * SG_N;
    bool sg_full_m = (sg_tile_m + SG_M <= M);
    bool sg_full_n = (sg_tile_n + SG_N <= N);
    write_tile(Y, acc, sg_tile_m, sg_tile_n, M, N,
               GF_ACCUMULATE, lane, sg_full_m, sg_full_n);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 1d: gemmf_bf16_sbbf  (single-buffer bfloat TG, BK=32 → fewer barriers)
//
// Builds on gemmf_bf16_sb occupancy analysis but doubles BK and uses bfloat
// storage in threadgroup memory, achieving two improvements simultaneously:
//
//   BK=16 (fp32 sb)  : 64 K-tiles × 2 barriers = 128 barriers per TG
//   BK=32 (bfloat sb): 32 K-tiles × 2 barriers =  64 barriers per TG  ← 2× less
//
// TG memory: (BM+BN) × BK_SBBF × sizeof(bfloat) = 128 × 32 × 2 = 8192 bytes
//   → 32768/8192 = 4 TGs/core × 4 sg/TG = 16 sg/core (= sb occupancy = v0 occupancy)
//
// Arithmetic per barrier: 4 sg × 4 kk-steps × 16 MMA = 256 MMA ops (vs 64 for v0)
//
// Same ABI and grid as gemmf_bf16.
// threadgroup_memory[0] = 8192 bytes
// ═══════════════════════════════════════════════════════════════════════════
constant constexpr uint BK_SBBF = 32u;

kernel void gemmf_bf16_sbbf(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * BM;
    uint tile_n = tg_id.x * BN;
    uint sg_m   = sg_id / WN;
    uint sg_n   = sg_id % WN;
    uint tid    = sg_id * 32u + lane;

    // Single bfloat buffer: tg_A[BM][BK_SBBF] | tg_B[BN][BK_SBBF]
    // = (64+64)*32*2 = 8192 bytes  →  4 TGs/core × 4 sg/TG = 16 sg/core
    threadgroup bfloat* tg_A = tg_mem;
    threadgroup bfloat* tg_B = tg_mem + BM * BK_SBBF;

    simdgroup_float8x8 acc[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + BK_SBBF - 1u) / BK_SBBF;

    for (uint t = 0u; t < K_tiles; t++) {
        uint k0 = t * BK_SBBF;

        // Load K-slice t: X fp32 → bfloat in tg_A; W bf16 → bfloat in tg_B (direct)
        for (uint idx = tid; idx < BM * BK_SBBF; idx += TG_SIZE) {
            uint r = idx / BK_SBBF, c = idx % BK_SBBF;
            uint gr = tile_m + r, gc = k0 + c;
            tg_A[idx] = (gr < M && gc < K) ? bfloat(X[gr * K + gc]) : bfloat(0.0f);
        }
        for (uint idx = tid; idx < BN * BK_SBBF; idx += TG_SIZE) {
            uint r = idx / BK_SBBF, c = idx % BK_SBBF;
            uint gr = tile_n + r, gc = k0 + c;
            tg_B[idx] = (gr < N && gc < K) ? W[gr * K + gc] : bfloat(0.0f);
        }
        // Barrier 1: loads complete
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // MMA over BK_SBBF/8 = 4 inner steps
        for (uint kk = 0u; kk < BK_SBBF; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[MMAM], sg_wb[MMAN];
            simdgroup_float8x8  sg_xf[MMAM], sg_wf[MMAN];
            for (uint i = 0u; i < MMAM; i++) {
                uint row = sg_m * SG_M + i * 8u;
                simdgroup_load(sg_xb[i], tg_A + row * BK_SBBF + kk, BK_SBBF);
                sg_xf[i].thread_elements()[0] = float(sg_xb[i].thread_elements()[0]);
                sg_xf[i].thread_elements()[1] = float(sg_xb[i].thread_elements()[1]);
            }
            for (uint j = 0u; j < MMAN; j++) {
                uint row = sg_n * SG_N + j * 8u;
                simdgroup_load(sg_wb[j], tg_B + row * BK_SBBF + kk, BK_SBBF,
                               ulong2(0,0), true);
                sg_wf[j].thread_elements()[0] = float(sg_wb[j].thread_elements()[0]);
                sg_wf[j].thread_elements()[1] = float(sg_wb[j].thread_elements()[1]);
            }
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], sg_xf[i], sg_wf[j], acc[i][j]);
        }
        // Barrier 2: MMA done before next load (omit on last tile)
        if (t + 1u < K_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_tile_m = tile_m + sg_m * SG_M;
    uint sg_tile_n = tile_n + sg_n * SG_N;
    bool sg_full_m = (sg_tile_m + SG_M <= M);
    bool sg_full_n = (sg_tile_n + SG_N <= N);
    write_tile(Y, acc, sg_tile_m, sg_tile_n, M, N,
               GF_ACCUMULATE, lane, sg_full_m, sg_full_n);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 2: gemmf_bf16_bfmma  (mode b: bfloat TG + float MMA)
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemmf_bf16_bfmma(
    device  const bfloat* W      [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    threadgroup   bfloat* tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * BM;
    uint tile_n = tg_id.x * BN;
    uint sg_m   = sg_id / WN;
    uint sg_n   = sg_id % WN;
    uint tid    = sg_id * 32u + lane;

    // Double-buffer: 2 × (BM+BN)*BK bfloat = 2 × 128×16×2 = 8192 bytes
    threadgroup bfloat* buf0b = tg_mem;
    threadgroup bfloat* buf1b = tg_mem + (BM + BN) * BK;

    simdgroup_float8x8 acc[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + BK - 1u) / BK;

    // Pre-load K-slice 0 into buf0b
    for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_m + r;
        buf0b[idx] = (gr < M && c < K) ? bfloat(X[gr * K + c]) : bfloat(0.0f);
    }
    for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_n + r;
        buf0b[BM * BK + idx] = (gr < N && c < K) ? W[gr * K + c] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t % 2u;
        threadgroup bfloat* tg_A = (cur == 0u) ? buf0b : buf1b;
        threadgroup bfloat* tg_B = tg_A + BM * BK;

        if (t + 1u < K_tiles) {
            uint k0n = (t + 1u) * BK;
            threadgroup bfloat* nA = (cur == 0u) ? buf1b : buf0b;
            threadgroup bfloat* nB = nA + BM * BK;
            for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_m + r, gc = k0n + c;
                nA[idx] = (gr < M && gc < K) ? bfloat(X[gr * K + gc]) : bfloat(0.0f);
            }
            for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_n + r, gc = k0n + c;
                nB[idx] = (gr < N && gc < K) ? W[gr * K + gc] : bfloat(0.0f);
            }
        }

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 sg_xb[MMAM], sg_wb[MMAN];
            simdgroup_float8x8  sg_x[MMAM],  sg_w[MMAN];

            for (uint i = 0u; i < MMAM; i++) {
                uint row = sg_m * SG_M + i * 8u;
                simdgroup_load(sg_xb[i], tg_A + row * BK + kk, BK);
                sg_x[i].thread_elements()[0] = float(sg_xb[i].thread_elements()[0]);
                sg_x[i].thread_elements()[1] = float(sg_xb[i].thread_elements()[1]);
            }
            for (uint j = 0u; j < MMAN; j++) {
                uint row = sg_n * SG_N + j * 8u;
                simdgroup_load(sg_wb[j], tg_B + row * BK + kk, BK, ulong2(0,0), true);
                sg_w[j].thread_elements()[0] = float(sg_wb[j].thread_elements()[0]);
                sg_w[j].thread_elements()[1] = float(sg_wb[j].thread_elements()[1]);
            }
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], sg_x[i], sg_w[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Writeback (same as mode a)
    uint sg_tile_m = tile_m + sg_m * SG_M;
    uint sg_tile_n = tile_n + sg_n * SG_N;
    bool sg_full_m = (sg_tile_m + SG_M <= M);
    bool sg_full_n = (sg_tile_n + SG_N <= N);
    write_tile(Y, acc, sg_tile_m, sg_tile_n, M, N,
               GF_ACCUMULATE, lane, sg_full_m, sg_full_n);
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 3: gemmf_swiglu  (fused gate+up → silu(gate)*up)
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemmf_swiglu(
    device  const bfloat* W_gate [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   N      [[buffer(4)]],
    constant      uint&   K      [[buffer(5)]],
    device  const bfloat* W_up   [[buffer(6)]],
    threadgroup   float*  tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m = tg_id.y * BM;
    uint tile_n = tg_id.x * BN;
    uint sg_m   = sg_id / WN;
    uint sg_n   = sg_id % WN;
    uint tid    = sg_id * 32u + lane;

    // Double-buffer: 2 × (BM + 2*BN)*BK floats = 2 × 192*16*4 = 24576 bytes
    const uint SW_STRIDE = (BM + 2u * BN) * BK;
    threadgroup float* sw_buf0 = tg_mem;
    threadgroup float* sw_buf1 = tg_mem + SW_STRIDE;

    simdgroup_float8x8 acc_g[MMAM][MMAN];
    simdgroup_float8x8 acc_u[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        }

    uint K_tiles = (K + BK - 1u) / BK;

    // Pre-load K-slice 0 into sw_buf0
    for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_m + r;
        sw_buf0[idx] = (gr < M && c < K) ? X[gr * K + c] : 0.0f;
    }
    for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_n + r;
        sw_buf0[BM * BK + idx]        = (gr < N && c < K) ? float(W_gate[gr * K + c]) : 0.0f;
        sw_buf0[BM * BK + BN*BK + idx] = (gr < N && c < K) ? float(W_up  [gr * K + c]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t % 2u;
        threadgroup float* cur_buf = (cur == 0u) ? sw_buf0 : sw_buf1;
        threadgroup float* tg_A  = cur_buf;
        threadgroup float* tg_Bg = cur_buf + BM * BK;
        threadgroup float* tg_Bu = cur_buf + BM * BK + BN * BK;

        if (t + 1u < K_tiles) {
            uint k0n = (t + 1u) * BK;
            threadgroup float* nxt_buf = (cur == 0u) ? sw_buf1 : sw_buf0;
            threadgroup float* nA  = nxt_buf;
            threadgroup float* nBg = nxt_buf + BM * BK;
            threadgroup float* nBu = nxt_buf + BM * BK + BN * BK;
            for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_m + r, gc = k0n + c;
                nA[idx] = (gr < M && gc < K) ? X[gr * K + gc] : 0.0f;
            }
            for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_n + r, gc = k0n + c;
                nBg[idx] = (gr < N && gc < K) ? float(W_gate[gr * K + gc]) : 0.0f;
                nBu[idx] = (gr < N && gc < K) ? float(W_up  [gr * K + gc]) : 0.0f;
            }
        }

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 sg_x[MMAM], sg_wg[MMAN], sg_wu[MMAN];
            for (uint i = 0u; i < MMAM; i++) {
                uint row = sg_m * SG_M + i * 8u;
                simdgroup_load(sg_x[i], tg_A + row * BK + kk, BK);
            }
            for (uint j = 0u; j < MMAN; j++) {
                uint row = sg_n * SG_N + j * 8u;
                simdgroup_load(sg_wg[j], tg_Bg + row * BK + kk, BK, ulong2(0,0), true);
                simdgroup_load(sg_wu[j], tg_Bu + row * BK + kk, BK, ulong2(0,0), true);
            }
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++) {
                    simdgroup_multiply_accumulate(acc_g[i][j], sg_x[i], sg_wg[j], acc_g[i][j]);
                    simdgroup_multiply_accumulate(acc_u[i][j], sg_x[i], sg_wu[j], acc_u[i][j]);
                }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Writeback: fuse silu(gate)*up, write directly to Y
    // Serialise per-simdgroup to avoid needing a 64×64 staging buffer.
    // Uses first SG_M * SG_N * 2 floats (gate + up) of tg_mem as a 32×32 staging.
    threadgroup float* stage_g = tg_mem;
    threadgroup float* stage_u = tg_mem + SG_M * SG_N;

    for (uint sg = 0u; sg < WM * WN; sg++) {
        if (sg_id == sg) {
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++) {
                    simdgroup_store(acc_g[i][j], stage_g + (i*8u)*SG_N + j*8u, SG_N);
                    simdgroup_store(acc_u[i][j], stage_u + (i*8u)*SG_N + j*8u, SG_N);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cur_sg_m = sg / WN, cur_sg_n = sg % WN;
        for (uint idx = tid; idx < SG_M * SG_N; idx += TG_SIZE) {
            uint r = idx / SG_N, c = idx % SG_N;
            uint gr = tile_m + cur_sg_m * SG_M + r;
            uint gc = tile_n + cur_sg_n * SG_N + c;
            if (gr < M && gc < N) {
                float gate = stage_g[idx];
                float silu = gate * (1.0f / (1.0f + exp(-gate)));
                Y[gr * N + gc] = silu * stage_u[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// KERNEL 4: gemmf_mseg  (multi-segment, up to 4 W segments, shared X read)
// ═══════════════════════════════════════════════════════════════════════════
constant int MSEG_NUM_SEGS [[function_constant(3)]];

kernel void gemmf_mseg(
    device  const bfloat* W0     [[buffer(0)]],
    device  const float*  X      [[buffer(1)]],
    device        float*  Y      [[buffer(2)]],
    constant      uint&   M      [[buffer(3)]],
    constant      uint&   K      [[buffer(4)]],
    constant      uint&   N0     [[buffer(5)]],
    device  const bfloat* W1     [[buffer(6)]],
    constant      uint&   N1     [[buffer(7)]],
    device  const bfloat* W2     [[buffer(8)]],
    constant      uint&   N2     [[buffer(9)]],
    device  const bfloat* W3     [[buffer(10)]],
    constant      uint&   N3     [[buffer(11)]],
    threadgroup   float*  tg_mem [[threadgroup(0)]],
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint2  tg_id  [[threadgroup_position_in_grid]])
{
    uint tile_m    = tg_id.y * BM;
    uint tile_n_gl = tg_id.x * BN;
    uint tid       = sg_id * 32u + lane;

    // Find which segment this tile falls into
    uint seg_start1 = N0;
    uint seg_start2 = N0 + N1;
    uint seg_start3 = N0 + N1 + N2;

    uint tile_n_local = tile_n_gl;
    uint N_seg        = N0;
    device const bfloat* W_seg = W0;

    if (MSEG_NUM_SEGS >= 2 &&
        tile_n_gl >= seg_start1 && tile_n_gl < seg_start1 + N1) {
        tile_n_local = tile_n_gl - seg_start1;
        N_seg = N1; W_seg = W1;
    } else if (MSEG_NUM_SEGS >= 3 &&
               tile_n_gl >= seg_start2 && tile_n_gl < seg_start2 + N2) {
        tile_n_local = tile_n_gl - seg_start2;
        N_seg = N2; W_seg = W2;
    } else if (MSEG_NUM_SEGS >= 4 &&
               tile_n_gl >= seg_start3 && tile_n_gl < seg_start3 + N3) {
        tile_n_local = tile_n_gl - seg_start3;
        N_seg = N3; W_seg = W3;
    } else if (tile_n_gl >= N0) {
        return;  // out of range
    }

    uint sg_m = sg_id / WN;
    uint sg_n = sg_id % WN;

    // Double-buffer: same as gemmf_bf16 (16384 bytes)
    const uint MS_STRIDE = (BM + BN) * BK;
    threadgroup float* ms_buf0 = tg_mem;
    threadgroup float* ms_buf1 = tg_mem + MS_STRIDE;

    simdgroup_float8x8 acc[MMAM][MMAN];
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    uint K_tiles = (K + BK - 1u) / BK;

    // Pre-load K-slice 0 into ms_buf0
    for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_m + r;
        ms_buf0[idx] = (gr < M && c < K) ? X[gr * K + c] : 0.0f;
    }
    for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
        uint r = idx / BK, c = idx % BK;
        uint gr = tile_n_local + r;
        ms_buf0[BM * BK + idx] = (gr < N_seg && c < K) ? float(W_seg[gr * K + c]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < K_tiles; t++) {
        uint cur = t % 2u;
        threadgroup float* tg_A = (cur == 0u) ? ms_buf0 : ms_buf1;
        threadgroup float* tg_B = tg_A + BM * BK;

        if (t + 1u < K_tiles) {
            uint k0n = (t + 1u) * BK;
            threadgroup float* nA = (cur == 0u) ? ms_buf1 : ms_buf0;
            threadgroup float* nB = nA + BM * BK;
            for (uint idx = tid; idx < BM * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_m + r, gc = k0n + c;
                nA[idx] = (gr < M && gc < K) ? X[gr * K + gc] : 0.0f;
            }
            for (uint idx = tid; idx < BN * BK; idx += TG_SIZE) {
                uint r = idx / BK, c = idx % BK;
                uint gr = tile_n_local + r, gc = k0n + c;
                nB[idx] = (gr < N_seg && gc < K) ? float(W_seg[gr * K + gc]) : 0.0f;
            }
        }

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 sg_x[MMAM], sg_w[MMAN];
            for (uint i = 0u; i < MMAM; i++) {
                uint row = sg_m * SG_M + i * 8u;
                simdgroup_load(sg_x[i], tg_A + row * BK + kk, BK);
            }
            for (uint j = 0u; j < MMAN; j++) {
                uint row = sg_n * SG_N + j * 8u;
                simdgroup_load(sg_w[j], tg_B + row * BK + kk, BK, ulong2(0,0), true);
            }
            for (uint i = 0u; i < MMAM; i++)
                for (uint j = 0u; j < MMAN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], sg_x[i], sg_w[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Writeback to global N_total = N0+N1+N2+N3
    uint N_total = N0 + N1 + N2 + N3;
    uint sg_tile_m = tile_m + sg_m * SG_M;
    uint sg_tile_ng = tile_n_gl + sg_n * SG_N;   // global col in Y
    uint sg_tile_nl = tile_n_local + sg_n * SG_N; // local col in W_seg
    uint2 coord = sg_coord(lane);
    for (uint i = 0u; i < MMAM; i++)
        for (uint j = 0u; j < MMAN; j++) {
            uint gr  = sg_tile_m  + i * 8u + coord.x;
            uint gcg = sg_tile_ng + j * 8u + coord.y;
            uint gc1 = gcg + 1u;
            float v0 = acc[i][j].thread_elements()[0];
            float v1 = acc[i][j].thread_elements()[1];
            uint gcl  = sg_tile_nl + j * 8u + coord.y;
            if (gr < M && gcl < N_seg && gcg < N_total) {
                if (GF_ACCUMULATE) Y[gr * N_total + gcg] += v0;
                else               Y[gr * N_total + gcg]  = v0;
            }
            if (gr < M && gcl+1u < N_seg && gc1 < N_total) {
                if (GF_ACCUMULATE) Y[gr * N_total + gc1] += v1;
                else               Y[gr * N_total + gc1]  = v1;
            }
        }
}
