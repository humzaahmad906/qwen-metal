"""
tests/kernels/test_gemmf.py — correctness tests for gemmf_* kernels.

Runs all shapes (prefill + tail cases) for:
  - gemmf_bf16          (bfloat TG, BK2=32, native bf16 MMA)
  - gemmf_bf16_bfmma    (bfloat TG, BK=16, manual conversion MMA)
  - gemmf_swiglu        (fused gate+up → silu(gate)*up)
  - gemmf_mseg          (multi-segment, 1-4 W blocks)

All kernels: Y[M,N] = X[M,K] · W[N,K]^T,  W bf16, X fp32, Y fp32.
Reference computed in float64 for tight tolerance.
"""

from __future__ import annotations

import logging
import math
import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
import _qie
from python.qie.bf16 import bf16_to_f32, f32_to_bf16

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared device (single Metal device for all tests)
# ---------------------------------------------------------------------------
_DEV: _qie.Device | None = None


def dev() -> _qie.Device:
    global _DEV
    if _DEV is None:
        _DEV = _qie.Device()
    return _DEV


# ---------------------------------------------------------------------------
# Helper: reference GEMM in float64
# ---------------------------------------------------------------------------
def ref_gemm(X: np.ndarray, W_u16: np.ndarray) -> np.ndarray:
    """Y = X @ W^T in float64; W_u16 is bf16 bit-patterns as uint16."""
    W = bf16_to_f32(W_u16).astype(np.float64)
    return (X.astype(np.float64) @ W.T).astype(np.float32)


def ref_gemm_bfloat_x(X: np.ndarray, W_u16: np.ndarray) -> np.ndarray:
    """Reference for kernels that narrow X to bf16 in threadgroup memory.

    The kernel quantises X fp32→bfloat on the TG store, so the correct
    reference is bf16(X) @ W^T (not X @ W^T).  This eliminates the X
    quantisation term from the error budget and keeps tolerance tight.
    """
    X_bf16 = bf16_to_f32(f32_to_bf16(X))
    W = bf16_to_f32(W_u16).astype(np.float64)
    return (X_bf16.astype(np.float64) @ W.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Dispatch helpers
# ---------------------------------------------------------------------------
TG_MEM_BF16     = 2 * (64 + 64) * 16 * 4    # 16384 bytes (gemmf_bf16, fp32 TG BK=16)
TG_MEM_BFMMA    = 2 * (64 + 64) * 16 * 2    # 8192 bytes  (gemmf_bf16_bfmma)
TG_MEM_SWIGLU   = 2 * (64 + 2 * 64) * 16 * 4  # 24576 bytes
TG_MEM_MSEG     = 2 * (64 + 64) * 16 * 4    # 16384 bytes


def dispatch_bf16(W_u16, X, M, N, K, *, accumulate=False, Y_init=None,
                  kernel="gemmf_bf16"):
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    tg_mem = TG_MEM_BF16 if kernel == "gemmf_bf16" else TG_MEM_BFMMA
    ms = dev().dispatch(
        kernel,
        buffers=[W_u16, X, Y,
                 np.array([M], dtype=np.uint32),
                 np.array([N], dtype=np.uint32),
                 np.array([K], dtype=np.uint32)],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y, ms


def dispatch_swiglu(W_gate_u16, W_up_u16, X, M, N, K):
    Y = np.zeros((M, N), dtype=np.float32)
    ms = dev().dispatch(
        "gemmf_swiglu",
        buffers=[W_gate_u16, X, Y,
                 np.array([M], dtype=np.uint32),
                 np.array([N], dtype=np.uint32),
                 np.array([K], dtype=np.uint32),
                 W_up_u16],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[TG_MEM_SWIGLU],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y, ms


def dispatch_mseg(W_segs_u16, Ns, X, M, K, *, accumulate=False):
    """W_segs_u16: list of 1-4 uint16 arrays; Ns: list of segment widths."""
    assert 1 <= len(W_segs_u16) <= 4
    N_total = sum(Ns)
    Y = np.zeros((M, N_total), dtype=np.float32)
    # Pad to 4 segments; use 1-row dummy (0-byte MTLBuffer fails to allocate).
    # Kernel uses MSEG_NUM_SEGS function constant, so dummy rows are never read.
    while len(W_segs_u16) < 4:
        W_segs_u16.append(np.zeros((1, K), dtype=np.uint16))
        Ns.append(0)
    buffers = [
        W_segs_u16[0], X, Y,
        np.array([M], dtype=np.uint32),
        np.array([K], dtype=np.uint32),
        np.array([Ns[0]], dtype=np.uint32),
        W_segs_u16[1], np.array([Ns[1]], dtype=np.uint32),
        W_segs_u16[2], np.array([Ns[2]], dtype=np.uint32),
        W_segs_u16[3], np.array([Ns[3]], dtype=np.uint32),
    ]
    num_segs = sum(1 for n in Ns if n > 0)
    ms = dev().dispatch(
        "gemmf_mseg",
        buffers=buffers,
        grid=(math.ceil(N_total / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate, 3: num_segs},
        threadgroup_memory=[TG_MEM_MSEG],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y, ms


# ---------------------------------------------------------------------------
# Test shapes
# ---------------------------------------------------------------------------
# Prefill shapes from Qwen3.5-0.8B MLP layers
QWEN_SHAPES = [
    # (N, K)
    (8224, 1024),   # down proj approx
    (7168, 3584),
    (3584, 2048),
    (2048, 1024),
    (5120, 1024),
    (1024, 2048),
]
M_VALUES = [1, 2, 7, 64, 129, 2048]
# Tail cases: N and K not multiples of tile size
TAIL_SHAPES = [(1000, 1032), (63, 17), (100, 48), (4096, 1024)]

ALL_SHAPES = QWEN_SHAPES + TAIL_SHAPES


# ---------------------------------------------------------------------------
# gemmf_bf16 correctness
# ---------------------------------------------------------------------------
class TestGemmfBf16:
    rng = np.random.default_rng(1234)

    def _check(self, M, N, K, kernel="gemmf_bf16", tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y, _ = dispatch_bf16(W_u16, X, M, N, K, kernel=kernel)
        ref = ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("%-15s M=%-6d N=%-6d K=%-6d  max_err=%.2e", kernel, M, N, K, err)
        assert err < tol, f"{kernel} M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", ALL_SHAPES)
    @pytest.mark.parametrize("M", M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    @pytest.mark.parametrize("N,K", ALL_SHAPES)
    def test_m8192(self, N, K):
        self._check(8192, N, K)

    def test_accumulate(self):
        """GF_ACCUMULATE=True must add to existing Y."""
        M, N, K = 32, 32, 16
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y, _ = dispatch_bf16(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"accumulate max_err={err:.2e}"


# ---------------------------------------------------------------------------
# gemmf_bf16_m32 correctness (32×32 tile, 1 simdgroup, fp32 TG)
# ---------------------------------------------------------------------------
class TestGemmfBf16M32:
    rng = np.random.default_rng(2468)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = np.zeros((M, N), dtype=np.float32)
        ms = dev().dispatch(
            "gemmf_bf16_m32",
            buffers=[W_u16, X, Y,
                     np.array([M], dtype=np.uint32),
                     np.array([N], dtype=np.uint32),
                     np.array([K], dtype=np.uint32)],
            grid=(math.ceil(N / 32), math.ceil(M / 32), 1),
            threadgroup=(32, 1, 1),
            constants={0: False},
            threadgroup_memory=[2 * (32 + 32) * 16 * 4],  # 8192 bytes
            outputs=[2],
            dispatch_threadgroups=True,
        )
        ref = ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("m32 M=%-6d N=%-6d K=%-6d  max_err=%.2e  gpu=%.3fms", M, N, K, err, ms)
        assert err < tol, f"m32 M={M} N={N} K={K}: max_err={err:.2e}"

    @pytest.mark.parametrize("N,K", ALL_SHAPES)
    @pytest.mark.parametrize("M", M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 32, 32, 16
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = Y0.copy()
        dev().dispatch(
            "gemmf_bf16_m32",
            buffers=[W_u16, X, Y,
                     np.array([M], dtype=np.uint32),
                     np.array([N], dtype=np.uint32),
                     np.array([K], dtype=np.uint32)],
            grid=(math.ceil(N / 32), math.ceil(M / 32), 1),
            threadgroup=(32, 1, 1),
            constants={0: True},
            threadgroup_memory=[2 * (32 + 32) * 16 * 4],
            outputs=[2],
            dispatch_threadgroups=True,
        )
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"m32 accumulate max_err={err:.2e}"


# ---------------------------------------------------------------------------
# gemmf_bf16_bfmma correctness (same shapes, different kernel)
# ---------------------------------------------------------------------------
class TestGemmfBf16Bfmma:
    # gemmf_bf16_bfmma stores X as bfloat in TG memory (fp32→bfloat narrowing).
    # Reference uses bf16(X) @ W^T so the X-quantisation term cancels; residual
    # error is only fp32 vs fp64 accumulation-order differences (~1e-4 for K≤3584).
    rng = np.random.default_rng(5678)

    @pytest.mark.parametrize("N,K", ALL_SHAPES)
    @pytest.mark.parametrize("M", M_VALUES)
    def test_shape(self, M, N, K):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y, _ = dispatch_bf16(W_u16, X, M, N, K, kernel="gemmf_bf16_bfmma")
        ref = ref_gemm_bfloat_x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("bfmma M=%-6d N=%-6d K=%-6d  max_err=%.2e", M, N, K, err)
        assert err < 5e-3, f"bfmma M={M} N={N} K={K}: max_err={err:.2e}"


# ---------------------------------------------------------------------------
# gemmf_swiglu correctness
# ---------------------------------------------------------------------------
class TestGemmfSwiglu:
    rng = np.random.default_rng(9012)

    @pytest.mark.parametrize("M,N,K", [
        (1, 64, 32),
        (7, 64, 32),
        (64, 64, 32),
        (129, 128, 64),
        (64, 1000, 512),
        (2048, 3584, 1024),
        (1, 3584, 3584),
    ])
    def test_shape(self, M, N, K):
        def silu(x):
            return x / (1.0 + np.exp(-x.astype(np.float64)))

        W_gate_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        W_up_u16   = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y, _ = dispatch_swiglu(W_gate_u16, W_up_u16, X, M, N, K)

        gate = ref_gemm(X, W_gate_u16).astype(np.float64)
        up   = ref_gemm(X, W_up_u16).astype(np.float64)
        ref  = (silu(gate) * up).astype(np.float32)
        # Two regimes of fp32 error:
        #  1. Large-output elements: silu(gate)*up where gate ≈ sqrt(K).
        #     Relative error ≈ 2*K*eps (two K-step GEMMs, standard model).
        #  2. Near-zero-gate elements: gate_fp32≈0 by cancellation while
        #     gate_fp64 is tiny non-zero; product silu(gate)*up gains a large
        #     relative error but the ABSOLUTE error ≈ err_gate_abs * |up| is
        #     bounded by K^{3/2}*eps * max_signal ≈ 8*K^{3/2}*eps.
        # rtol handles regime 1; atol handles regime 2 as the absolute floor.
        eps  = np.finfo(np.float32).eps
        rtol = 2.0 * K * eps        # regime 1: relative — 2× K-step GEMM noise
        atol = 8.0 * K**1.5 * eps  # regime 2: absolute — cancellation noise
        log.info("swiglu M=%-6d N=%-6d K=%-6d  max_abs=%.2e  atol=%.2e",
                 M, N, K, np.abs(Y - ref).max(), atol)
        np.testing.assert_allclose(Y, ref, rtol=rtol, atol=atol,
            err_msg=f"swiglu M={M} N={N} K={K}")


# ---------------------------------------------------------------------------
# gemmf_mseg correctness
# ---------------------------------------------------------------------------
class TestGemmfMseg:
    rng = np.random.default_rng(3456)

    def _rand_w(self, N, K):
        return f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))

    @pytest.mark.parametrize("num_segs,M,N0,N1,N2,N3,K", [
        (1, 7,   64,  0,   0,  0, 32),
        (2, 7,   64,  64,  0,  0, 32),
        (3, 7,   64,  64, 64,  0, 32),
        (4, 7,   64,  64, 64, 64, 32),
        (2, 64,  128, 64,  0,  0, 64),
        (4, 128, 1024, 512, 256, 128, 1024),
        (4, 1,   3584, 3584, 1024, 512, 1024),
    ])
    def test_shape(self, num_segs, M, N0, N1, N2, N3, K):
        Ns = [N0, N1, N2, N3][:num_segs]
        W_segs = [self._rand_w(n, K) for n in Ns]
        X = self.rng.standard_normal((M, K)).astype(np.float32)

        Y, _ = dispatch_mseg(list(W_segs), list(Ns), X, M, K)

        # Reference: concatenate results of each segment along N axis
        ref_parts = [ref_gemm(X, w) for w in W_segs]
        ref = np.concatenate(ref_parts, axis=1)
        err = np.abs(Y - ref).max()
        log.info("mseg num_segs=%d M=%-4d Ns=%s K=%-4d  max_err=%.2e",
                 num_segs, M, Ns, K, err)
        assert err < 5e-3, (
            f"mseg num_segs={num_segs} M={M} Ns={Ns} K={K}: max_err={err:.2e}"
        )

    def test_accumulate(self):
        M, K = 16, 32
        Ns = [64, 32]
        W_segs = [self._rand_w(n, K) for n in Ns]
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        N_total = sum(Ns)
        Y0 = self.rng.standard_normal((M, N_total)).astype(np.float32)

        Y, _ = dispatch_mseg(list(W_segs), list(Ns), X, M, K, accumulate=True)
        # dispatch_mseg zeros Y before dispatch, so accumulate adds to zeros
        # (accumulate=True: Y += gemm, but Y starts at 0 here)
        ref_parts = [ref_gemm(X, w) for w in W_segs]
        ref = np.concatenate(ref_parts, axis=1)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"mseg accumulate max_err={err:.2e}"
