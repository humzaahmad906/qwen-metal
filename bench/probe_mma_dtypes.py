"""Measure peak simdgroup-matrix throughput for fp32, bf16 and fp16 operands (fp32 accumulate).

Decides whether exact prefill should use fp32 MMA directly or split-bf16 (two bf16 MMAs).
Runs the three kernels interleaved, best of N, so shared-GPU noise affects them equally.

Usage:
    PYTHONPATH=build .venv/bin/python bench/probe_mma_dtypes.py
"""

import logging

import numpy as np

import _qie

log = logging.getLogger("probe_mma")

N_TG = 2048
ITERS = 2048
REPEATS = 10
KERNELS = ["probe_mma_f32", "probe_mma_bf16", "probe_mma_f16"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dev = _qie.Device()
    seed = np.array([0.5, 0.25], dtype=np.float32)
    out = np.zeros(N_TG * 4 * 64, dtype=np.float32)
    iters = np.array([ITERS], dtype=np.uint32)
    flops = N_TG * 4 * ITERS * 8 * 1024
    best = {k: float("inf") for k in KERNELS}
    for _ in range(REPEATS):
        for k in KERNELS:
            ms = dev.dispatch(k, [seed, out, iters], grid=(N_TG, 1, 1), threadgroup=(128, 1, 1),
                              outputs=[], dispatch_threadgroups=True)
            best[k] = min(best[k], ms)
    for k in KERNELS:
        log.info("%-16s %6.2f TFLOP/s  (%.2f ms)", k, flops / (best[k] * 1e-3) / 1e12, best[k])
    log.info("bf16 / fp32 = %.2fx   fp16 / fp32 = %.2fx",
             best["probe_mma_f32"] / best["probe_mma_bf16"], best["probe_mma_f32"] / best["probe_mma_f16"])


if __name__ == "__main__":
    main()
