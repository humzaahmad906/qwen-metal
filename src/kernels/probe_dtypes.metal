// Peak simdgroup-matrix throughput per operand type (fp32 / bf16 / fp16 operands,
// fp32 accumulation). Used to decide whether exact prefill should use fp32 MMA
// directly or split-bf16 (two bf16 MMAs per fp32 activation).
//
// ABI (all three kernels):
//   buffer(0) device const float* seed  [2]   operand values (defeats constant folding)
//   buffer(1) device float*       out   [n_threadgroups * 4 * 64]
//   buffer(2) constant uint&      iters loop count
//   dispatch_threadgroups grid (n_threadgroups, 1, 1), threadgroup (128, 1, 1)
// FLOPs = n_threadgroups * 4 simdgroups * iters * 8 MMAs * 1024.
#include <metal_stdlib>
using namespace metal;

template <typename T>
static inline void probe_mma_body(device const float* seed, device float* out,
                                  uint iters, uint tg_id, uint sg_id) {
    simdgroup_matrix<T, 8, 8> a = make_filled_simdgroup_matrix<T, 8, 8>(T(seed[0]));
    simdgroup_matrix<T, 8, 8> b = make_filled_simdgroup_matrix<T, 8, 8>(T(seed[1]));
    simdgroup_float8x8 c[8];
    for (int k = 0; k < 8; ++k) c[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint i = 0; i < iters; ++i) {
        for (int k = 0; k < 8; ++k) {
            simdgroup_multiply_accumulate(c[k], a, b, c[k]);
        }
    }
    for (int k = 1; k < 8; ++k) {
        simdgroup_multiply_accumulate(c[0], make_filled_simdgroup_matrix<float, 8, 8>(1.0f), c[k], c[0]);
    }
    simdgroup_store(c[0], out + (tg_id * 4 + sg_id) * 64, 8);
}

kernel void probe_mma_f32(device const float* seed [[buffer(0)]], device float* out [[buffer(1)]],
                          constant uint& iters [[buffer(2)]],
                          uint tg_id [[threadgroup_position_in_grid]],
                          uint sg_id [[simdgroup_index_in_threadgroup]]) {
    probe_mma_body<float>(seed, out, iters, tg_id, sg_id);
}

kernel void probe_mma_bf16(device const float* seed [[buffer(0)]], device float* out [[buffer(1)]],
                           constant uint& iters [[buffer(2)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint sg_id [[simdgroup_index_in_threadgroup]]) {
    probe_mma_body<bfloat>(seed, out, iters, tg_id, sg_id);
}

kernel void probe_mma_f16(device const float* seed [[buffer(0)]], device float* out [[buffer(1)]],
                          constant uint& iters [[buffer(2)]],
                          uint tg_id [[threadgroup_position_in_grid]],
                          uint sg_id [[simdgroup_index_in_threadgroup]]) {
    probe_mma_body<half>(seed, out, iters, tg_id, sg_id);
}
