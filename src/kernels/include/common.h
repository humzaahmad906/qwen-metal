/*
 * common.h — shared helpers for QIE Metal kernels (MSL 3.1).
 *
 * Include path: src/kernels/include/ is on the xcrun metal -I path.
 */
#pragma once
#include <metal_stdlib>
using namespace metal;

/*
 * Load a bfloat value from a raw uint16 bit-pattern pointer.
 * Useful when a buffer is typed as uint16_t for cross-language compatibility.
 */
inline float bf16_to_f32_bits(uint16_t bits) {
    uint32_t u32 = static_cast<uint32_t>(bits) << 16;
    return as_type<float>(u32);
}

/*
 * Store a float as a bfloat bit pattern (round-to-nearest-even).
 */
inline uint16_t f32_to_bf16_bits(float v) {
    bfloat bf = static_cast<bfloat>(v);
    return as_type<uint16_t>(bf);
}

/*
 * Clamp a value to [lo, hi].
 */
template<typename T>
inline T qie_clamp(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
