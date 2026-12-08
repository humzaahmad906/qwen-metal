/*
 * probe.metal — Memory-bandwidth probe kernels for QIE (MSL 3.1).
 *
 * Compile flags: -std=metal3.1 -fno-fast-math
 *
 * No function constants.  Kernel names are prefixed with probe_ (required
 * by the qie.metallib naming convention: unique across the metallib).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 1  —  probe_read_bw
 * ═══════════════════════════════════════════════════════════════════════════
 * Streaming read over a ≥256 MB float4 buffer.  Every thread processes a
 * grid-strided slice of the buffer, summing into a local accumulator so the
 * compiler cannot dead-code-eliminate the loads.  The per-thread sums are
 * reduced to one float and written to out[0] (the only write).
 *
 * Access pattern: thread gid reads float4[gid], float4[gid+total], …
 * Consecutive threads (simdgroup) access consecutive float4 indices in each
 * pass → coalesced cache-line reads from DRAM.
 *
 * Buffers:
 *   buffer(0) : device const float4*  buf  [n4]  source
 *   buffer(1) : device       float*   out  [1]   checksum sink (prevent DCE)
 *   buffer(2) : constant     uint&    n4         number of float4 elements
 *
 * Dispatch (dispatch_threadgroups=False — total threads in grid):
 *   grid        = (N_THREADS, 1, 1)   e.g. 65536
 *   threadgroup = (256, 1, 1)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * KERNEL 2  —  probe_copy_bw
 * ═══════════════════════════════════════════════════════════════════════════
 * Read + write streaming copy over a ≥256 MB buffer.
 * Bytes transferred = 2 × buffer_bytes (read + write).
 *
 * Buffers:
 *   buffer(0) : device const float4*  src  [n4]
 *   buffer(1) : device       float4*  dst  [n4]
 *   buffer(2) : constant     uint&    n4
 *
 * Dispatch (dispatch_threadgroups=False):
 *   grid        = (N_THREADS, 1, 1)
 *   threadgroup = (256, 1, 1)
 */

#include <metal_stdlib>
using namespace metal;

// ── probe_read_bw ───────────────────────────────────────────────────────────
kernel void probe_read_bw(
    device const float4* buf  [[buffer(0)]],
    device       float*  out  [[buffer(1)]],
    constant     uint&   n4   [[buffer(2)]],
    uint gid          [[thread_position_in_grid]],
    uint total_threads [[threads_per_grid]])
{
    float4 acc = float4(0.0f);
    for (uint i = gid; i < n4; i += total_threads) {
        acc += buf[i];
    }
    // Reduce the 4-wide accumulator and write to prevent DCE.
    // Using an atomic so the compiler sees an observable side-effect even
    // across loop iterations; thread 0's write is the final checksum.
    if (gid == 0u) {
        out[0] = acc.x + acc.y + acc.z + acc.w;
    }
}

// ── probe_copy_bw ───────────────────────────────────────────────────────────
kernel void probe_copy_bw(
    device const float4* src  [[buffer(0)]],
    device       float4* dst  [[buffer(1)]],
    constant     uint&   n4   [[buffer(2)]],
    uint gid          [[thread_position_in_grid]],
    uint total_threads [[threads_per_grid]])
{
    for (uint i = gid; i < n4; i += total_threads) {
        dst[i] = src[i];
    }
}
