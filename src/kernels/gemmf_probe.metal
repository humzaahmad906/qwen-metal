/*
 * gemmf_probe.metal — Peak FMA and MMA throughput probes (MSL 3.1).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL: gemmf_probe_fma
 * ═══════════════════════════════════════════════════════════════════════════
 *   Measures sustained fp32 FMA throughput by running N_ITER rounds of
 *   8 independent FMA chains per thread (ILP=8), preventing compiler removal
 *   via a final reduction into the output buffer.
 *
 *   buffer(0) : device const float*  seeds  [threads]   per-thread seed
 *   buffer(1) : device       float*  out    [threads]   sink (write to prevent DCE)
 *   buffer(2) : constant     uint&   N_ITER             iterations per thread
 *
 *   Dispatch (dispatch_threadgroups = false — total threads)
 *     grid        = (N_THREADS, 1, 1)
 *     threadgroup = (256, 1, 1)
 *
 *   Caller computes:
 *     FLOPs_total = N_THREADS * N_ITER * 8 * 2   (8 chains × 2 FLOPs/FMA)
 *     GFLOP/s     = FLOPs_total / (gpu_ms * 1e-3) / 1e9
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL: gemmf_probe_mma
 * ═══════════════════════════════════════════════════════════════════════════
 *   Measures sustained simdgroup_float8x8 MMA throughput by running N_ITER
 *   rounds of 4 independent accumulate ops per simdgroup (ILP=4).
 *
 *   buffer(0) : device const float*  seeds  [threads]   per-thread seed
 *   buffer(1) : device       float*  out    [threads]   sink (write to prevent DCE)
 *   buffer(2) : constant     uint&   N_ITER
 *
 *   Dispatch (dispatch_threadgroups = false — total threads)
 *     grid        = (N_THREADS, 1, 1)   where N_THREADS = N_SG * 32
 *     threadgroup = (128, 1, 1)         — 4 simdgroups per threadgroup
 *
 *   Caller computes:
 *     N_SG        = N_THREADS / 32
 *     FLOPs_total = N_SG * N_ITER * 4 * (8*8*8*2)   (4 MMA chains × 1024 FLOP each)
 *     GFLOP/s     = FLOPs_total / (gpu_ms * 1e-3) / 1e9
 */

#include <metal_stdlib>
#include "common.h"
using namespace metal;

// ═══════════════════════════════════════════════════════════════════════════
// gemmf_probe_fma
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemmf_probe_fma(
    device  const float*  seeds   [[buffer(0)]],
    device        float*  out     [[buffer(1)]],
    constant      uint&   N_ITER  [[buffer(2)]],
    uint   gid   [[thread_position_in_grid]])
{
    float s = seeds[gid];

    // 8 independent FMA chains → ILP=8 to saturate execution units
    float a0 = s + 0.1f,  a1 = s + 0.2f,  a2 = s + 0.3f,  a3 = s + 0.4f;
    float a4 = s + 0.5f,  a5 = s + 0.6f,  a6 = s + 0.7f,  a7 = s + 0.8f;

    // multipliers vary slightly to prevent CSE
    float m0 = 1.0f + s * 1e-6f;
    float m1 = 1.0f + s * 1.1e-6f;
    float m2 = 1.0f + s * 1.2e-6f;
    float m3 = 1.0f + s * 1.3e-6f;
    float m4 = 1.0f + s * 1.4e-6f;
    float m5 = 1.0f + s * 1.5e-6f;
    float m6 = 1.0f + s * 1.6e-6f;
    float m7 = 1.0f + s * 1.7e-6f;

    for (uint i = 0; i < N_ITER; i++) {
        a0 = fma(a0, m0, 1e-7f);
        a1 = fma(a1, m1, 1e-7f);
        a2 = fma(a2, m2, 1e-7f);
        a3 = fma(a3, m3, 1e-7f);
        a4 = fma(a4, m4, 1e-7f);
        a5 = fma(a5, m5, 1e-7f);
        a6 = fma(a6, m6, 1e-7f);
        a7 = fma(a7, m7, 1e-7f);
    }

    // Fold to prevent DCE
    out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// ═══════════════════════════════════════════════════════════════════════════
// gemmf_probe_mma
// ═══════════════════════════════════════════════════════════════════════════
kernel void gemmf_probe_mma(
    device  const float*  seeds   [[buffer(0)]],
    device        float*  out     [[buffer(1)]],
    constant      uint&   N_ITER  [[buffer(2)]],
    threadgroup   float*  tg_ab   [[threadgroup(0)]],  // 2 * 8 * 8 * 4 = 512 bytes
    uint   lane   [[thread_index_in_simdgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   gid    [[thread_position_in_grid]])
{
    // Each simdgroup gets its own 8×8 A and B tiles in threadgroup memory
    // Layout: [sg_id][A|B][8][8] with sg_id offset * 128 floats
    threadgroup float* sg_A = tg_ab + sg_id * 128u;        // [8,8]
    threadgroup float* sg_B = tg_ab + sg_id * 128u + 64u;  // [8,8]

    // Initialise A and B from seeds (lane covers 2 elements of each 8×8 matrix)
    float seed_val = seeds[gid];
    // All 32 lanes together cover 64 elements: each holds indices lane and lane+32
    if (lane < 64u) {
        sg_A[lane] = seed_val + float(lane) * 1e-6f;
    }
    if (lane < 64u) {
        sg_B[lane] = 1.0f + float(lane) * 1e-7f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 independent MMA chains (ILP=4)
    simdgroup_float8x8 A, B;
    simdgroup_load(A, sg_A, 8u);
    simdgroup_load(B, sg_B, 8u);

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float,8,8>(1e-6f);
    simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float,8,8>(2e-6f);
    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float,8,8>(3e-6f);

    for (uint i = 0; i < N_ITER; i++) {
        simdgroup_multiply_accumulate(c0, A, B, c0);
        simdgroup_multiply_accumulate(c1, A, B, c1);
        simdgroup_multiply_accumulate(c2, A, B, c2);
        simdgroup_multiply_accumulate(c3, A, B, c3);
    }

    // Store to prevent DCE
    simdgroup_store(c0, sg_A, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 2u) {
        out[gid] = sg_A[lane] + c1.thread_elements()[0] +
                   c2.thread_elements()[0] + c3.thread_elements()[0];
    } else {
        out[gid] = 0.0f;
    }
}
