/*
 * smoke.metal — AXPY smoke-test kernel for QIE scaffold validation.
 *
 * Operation: y[i] = a * x[i] + y[i]  (bf16 in/out, fp32 math)
 *
 * Buffers
 * -------
 *   0 : device bfloat*  x          (read-only)
 *   1 : device bfloat*  y          (read-write)
 *   2 : constant float& a          (scalar multiplier, 1-element buffer)
 *
 * Function constants
 * ------------------
 *   0 : bool USE_FMA  — use fma() instead of a*x+y (same result, tests FC path)
 */
#include <metal_stdlib>
#include "common.h"

constant bool USE_FMA [[function_constant(0)]];

kernel void smoke_axpy_bf16(
    device  const bfloat* x  [[buffer(0)]],
    device        bfloat* y  [[buffer(1)]],
    constant      float&  a  [[buffer(2)]],
    uint   idx               [[thread_position_in_grid]])
{
    float xf = float(x[idx]);
    float yf = float(y[idx]);
    float result;
    if (USE_FMA) {
        result = fma(a, xf, yf);
    } else {
        result = a * xf + yf;
    }
    y[idx] = bfloat(result);
}
