"""
tests/kernels/test_gemms.py — correctness tests for gemms_* kernels.

All kernels: Y[M,N] = X[M,K] · W[N,K]^T,  W bf16, X fp32, Y fp32.
Reference computed in float64.

gemms_bf16a — mode a: X→bfloat in TG; bfloat fragments; fp32 accum.
gemms_bf16b — mode b: fp32 TG, fp32 MMA, fp32 accum.
gemms_swiglu — fused silu(gate)*up epilogue.
gemms_mseg   — multi-segment, up to 4 W blocks.

Dispatch constants (match kernel ABIs in gemms_bf16.metal / gemms_ext.metal):
  TG_MEM_A    = (BM+BN)*LDA*2    = 128*40*2 = 10240 bytes  (gemms_bf16a, gemms_mseg)
  TG_MEM_B    = (BM+BN)*LDA_B*4  = 128*20*4 = 10240 bytes  (gemms_bf16b)
  TG_MEM_SWGL = (BM+2*BN)*LDA*2  = 192*40*2 = 15360 bytes  (gemms_swiglu)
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

_DEV: _qie.Device | None = None


def dev() -> _qie.Device:
    global _DEV
    if _DEV is None:
        _DEV = _qie.Device()
    return _DEV


# ---------------------------------------------------------------------------
# Threadgroup memory sizes (match kernel ABIs exactly)
# ---------------------------------------------------------------------------
TG_MEM_A    = 128 * 40 * 2       # 10240 bytes — gemms_bf16a / gemms_bf16x2
TG_MEM_B    = 128 * 20 * 4       # 10240 bytes — gemms_bf16b (BM+BN)*LDA_B*sizeof(float)
TG_MEM_N32  =  96 * 40 * 2       #  7680 bytes — gemms_bf16a_n32 / gemms_bf16x2_n32
TG_MEM_SWGL = 192 * 40 * 2       # 15360 bytes — gemms_swiglu (BM+2*BN)*LDA*sizeof(bfloat)
TG_MEM_MSEG = 128 * 40 * 2       # 10240 bytes — gemms_mseg (same as gemms_bf16a)


# ---------------------------------------------------------------------------
# Reference computations
# ---------------------------------------------------------------------------
def ref_gemm(X: np.ndarray, W_u16: np.ndarray) -> np.ndarray:
    """Y = X @ W^T in float64; W_u16 is bf16 as uint16 bit-patterns."""
    W64 = bf16_to_f32(W_u16).astype(np.float64)
    return (X.astype(np.float64) @ W64.T).astype(np.float32)


def ref_gemm_bf16x(X: np.ndarray, W_u16: np.ndarray) -> np.ndarray:
    """Reference for mode-a: X is narrowed to bf16 on TG load."""
    X_bf = bf16_to_f32(f32_to_bf16(X))
    W64  = bf16_to_f32(W_u16).astype(np.float64)
    return (X_bf.astype(np.float64) @ W64.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Dispatch helpers
# ---------------------------------------------------------------------------
def dispatch_bf16a(W_u16, X, M, N, K, *, accumulate=False, Y_init=None):
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        "gemms_bf16a",
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[TG_MEM_A],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_bf16b(W_u16, X, M, N, K, *, accumulate=False, Y_init=None):
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        "gemms_bf16b",
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[TG_MEM_B],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_x2(W_u16, X, M, N, K, *, accumulate=False, Y_init=None):
    """Dispatch gemms_bf16x2 (split-bf16, BN=64, same TG as gemms_bf16a)."""
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        "gemms_bf16x2",
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[TG_MEM_A],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_x2_n32(W_u16, X, M, N, K, *, accumulate=False, Y_init=None):
    """Dispatch gemms_bf16x2_n32 (split-bf16, BN=32)."""
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        "gemms_bf16x2_n32",
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 32), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[TG_MEM_N32],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_n32(W_u16, X, M, N, K, *, accumulate=False, Y_init=None):
    """Dispatch gemms_bf16a_n32 (BN=32, grid=(ceil(N/32), ceil(M/64), 1))."""
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        "gemms_bf16a_n32",
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 32), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[TG_MEM_N32],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_swiglu(W_gate_u16, W_up_u16, X, M, N, K):
    Y = np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        "gemms_swiglu",
        buffers=[W_gate_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32), W_up_u16],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[TG_MEM_SWGL],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_mseg(W_segs_u16, Ns, X, M, K, *, accumulate=False):
    assert 1 <= len(W_segs_u16) <= 4
    N_total = sum(Ns)
    Y = np.zeros((M, N_total), dtype=np.float32)
    while len(W_segs_u16) < 4:
        W_segs_u16.append(np.zeros((1, K), dtype=np.uint16))
        Ns.append(0)
    buffers = [
        W_segs_u16[0], X, Y,
        np.array([M], np.uint32), np.array([K], np.uint32), np.array([Ns[0]], np.uint32),
        W_segs_u16[1], np.array([Ns[1]], np.uint32),
        W_segs_u16[2], np.array([Ns[2]], np.uint32),
        W_segs_u16[3], np.array([Ns[3]], np.uint32),
    ]
    num_segs = sum(1 for n in Ns if n > 0)
    N_total_padded = sum(Ns)
    dev().dispatch(
        "gemms_mseg",
        buffers=buffers,
        grid=(math.ceil(N_total_padded / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate, 3: num_segs},
        threadgroup_memory=[TG_MEM_MSEG],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


# ---------------------------------------------------------------------------
# Test shapes
# ---------------------------------------------------------------------------
# Prefill shapes from Qwen3.5-0.8B
QWEN_SHAPES = [
    (8224, 1024),
    (7168, 1024),
    (1024, 3584),
    (1024, 2048),
    (5120, 1024),
]
# K must be multiple of 8 (documented restriction)
TAIL_SHAPES = [(63, 32), (1000, 1024), (100, 48), (4096, 1024)]
ALL_SHAPES   = QWEN_SHAPES + TAIL_SHAPES
M_VALUES     = [1, 2, 7, 64, 129, 2048]


# ---------------------------------------------------------------------------
# Mode a — gemms_bf16a
# ---------------------------------------------------------------------------
class TestGemmsBf16a:
    rng = np.random.default_rng(1234)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_bf16a(W_u16, X, M, N, K)
        # mode a narrows X to bf16, so reference uses bf16(X) @ W^T
        ref = ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("bf16a M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"bf16a M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", ALL_SHAPES)
    @pytest.mark.parametrize("M", M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    @pytest.mark.parametrize("N,K", QWEN_SHAPES)
    def test_m8192(self, N, K):
        self._check(8192, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_bf16a(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"bf16a accumulate max_err={err:.2e}"

    def test_checkpoint_layer0(self):
        """Real checkpoint weights: layer 0 MLP gate+up proj."""
        from pathlib import Path
        model_dir = Path(__file__).resolve().parents[2] / "models" / "Qwen3.5-0.8B"
        candidates = sorted(model_dir.glob("*.safetensors"))
        if not candidates:
            pytest.fail(f"No .safetensors files found in {model_dir}")
        import _qie as _q
        st = _q.SafeTensors(str(candidates[0]))
        key = "model.language_model.layers.0.mlp.gate_proj.weight"
        W_u16 = st.numpy(key)   # returns uint16 view of bf16 weights
        assert W_u16.dtype == np.uint16, f"expected uint16, got {W_u16.dtype}"
        W_u16 = np.array(W_u16)
        N, K = W_u16.shape
        M = 64
        rng = np.random.default_rng(99)
        X = rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_bf16a(W_u16, X, M, N, K)
        ref = ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("checkpoint layer0 gate  max_err=%.2e", err)
        assert err < 5e-3, f"checkpoint err={err:.2e}"


# ---------------------------------------------------------------------------
# Mode b — gemms_bf16b
# ---------------------------------------------------------------------------
class TestGemmsBf16b:
    rng = np.random.default_rng(5678)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_bf16b(W_u16, X, M, N, K)
        # mode b keeps X as fp32, only W is bfloat
        ref = ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("bf16b M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"bf16b M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", ALL_SHAPES)
    @pytest.mark.parametrize("M", M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 16
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_bf16b(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"bf16b accumulate max_err={err:.2e}"


# ---------------------------------------------------------------------------
# gemms_swiglu
# ---------------------------------------------------------------------------
class TestGemmsSwiglu:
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
        Y = dispatch_swiglu(W_gate_u16, W_up_u16, X, M, N, K)

        gate = ref_gemm_bf16x(X, W_gate_u16).astype(np.float64)
        up   = ref_gemm_bf16x(X, W_up_u16).astype(np.float64)
        ref  = (silu(gate) * up).astype(np.float32)

        eps  = np.finfo(np.float32).eps
        rtol = 2.0 * K * eps
        atol = 8.0 * K**1.5 * eps
        log.info("swiglu M=%-5d N=%-5d K=%-5d  max_abs=%.2e  atol=%.2e",
                 M, N, K, np.abs(Y - ref).max(), atol)
        np.testing.assert_allclose(Y, ref, rtol=rtol, atol=atol,
            err_msg=f"swiglu M={M} N={N} K={K}")


# ---------------------------------------------------------------------------
# gemms_mseg
# ---------------------------------------------------------------------------
class TestGemmsMseg:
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
        (4, 2048, 3584, 1024, 512, 256, 1024),
    ])
    def test_shape(self, num_segs, M, N0, N1, N2, N3, K):
        Ns = [N0, N1, N2, N3][:num_segs]
        W_segs = [self._rand_w(n, K) for n in Ns]
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_mseg(list(W_segs), list(Ns), X, M, K)
        ref_parts = [ref_gemm_bf16x(X, w) for w in W_segs]
        ref = np.concatenate(ref_parts, axis=1)
        err = np.abs(Y - ref).max()
        log.info("mseg num_segs=%d M=%-4d Ns=%s K=%-4d  max_err=%.2e",
                 num_segs, M, Ns, K, err)
        assert err < 5e-3, f"mseg M={M} Ns={Ns} K={K}: max_err={err:.2e}"

    def test_accumulate(self):
        M, K = 16, 32
        Ns = [64, 32]
        W_segs = [self._rand_w(n, K) for n in Ns]
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_mseg(list(W_segs), list(Ns), X, M, K, accumulate=True)
        ref_parts = [ref_gemm_bf16x(X, w) for w in W_segs]
        ref = np.concatenate(ref_parts, axis=1)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"mseg accumulate max_err={err:.2e}"


# ---------------------------------------------------------------------------
# Narrow-N — gemms_bf16a_n32 (BM=64, BN=32)
# ---------------------------------------------------------------------------
# Only test N ≤ 1024 shapes (the target use-case) plus tails.
NARROW_N_SHAPES = [(1024, 3584), (1024, 2048), (512, 1024), (256, 512), (96, 32)]
N32_M_VALUES    = [1, 7, 64, 128, 512, 2048]


class TestGemmsN32:
    rng = np.random.default_rng(9999)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_n32(W_u16, X, M, N, K)
        ref = ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("n32 M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"n32 M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", NARROW_N_SHAPES)
    @pytest.mark.parametrize("M", N32_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 32, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_n32(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"n32 accumulate max_err={err:.2e}"


# ---------------------------------------------------------------------------
# Split-bf16 — gemms_bf16x2 and gemms_bf16x2_n32
# Reference: ref_gemm (X fp32, not narrowed) — that is the parity target.
# Tolerance: ~sqrt(K)*K*2e-5 — tighter than bf16a's narrowing error.
# ---------------------------------------------------------------------------
X2_SHAPES  = [(8224, 1024), (7168, 1024), (1024, 3584), (1024, 2048), (5120, 1024)]
X2_M_VALUES = [1, 7, 64, 512, 2048]


class TestGemmsBf16x2:
    rng = np.random.default_rng(7777)

    def _check(self, M, N, K, tol=1e-2):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        # choose kernel: n32 for N <= 1024 AND M <= 512
        if N <= 1024 and M <= 512:
            Y = dispatch_x2_n32(W_u16, X, M, N, K)
        else:
            Y = dispatch_x2(W_u16, X, M, N, K)
        ref = ref_gemm(X, W_u16)       # fp32 X reference (not narrowed)
        err = np.abs(Y - ref).max()
        log.info("x2 M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"x2 M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", X2_SHAPES)
    @pytest.mark.parametrize("M", X2_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_x2(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 1e-2, f"x2 accumulate max_err={err:.2e}"


# ---------------------------------------------------------------------------
# Double-buffered K-loop variants
# TG memory sizes (match kernel ABIs)
# ---------------------------------------------------------------------------
TG_DB32_A    = 2 * 128 * 40 * 2        # 20480 B — _db  (BK=32, BM=BN=64)
TG_DB16_A    = 2 * 128 * 20 * 2        # 10240 B — _db16 (BK=16, BM=BN=64)
TG_DBN32_A   = 2 *  96 * 40 * 2        # 15360 B — _n32_db (BK=32, BN=32)


def dispatch_bf16a_db(W_u16, X, M, N, K, *, kernel="gemms_bf16a_db",
                      tg_mem=TG_DB32_A, tile_n=64, accumulate=False, Y_init=None):
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        kernel,
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / tile_n), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


def dispatch_x2_db(W_u16, X, M, N, K, *, kernel="gemms_bf16x2_db",
                   tg_mem=TG_DB32_A, tile_n=64, accumulate=False, Y_init=None):
    Y = Y_init.copy() if Y_init is not None else np.zeros((M, N), dtype=np.float32)
    dev().dispatch(
        kernel,
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / tile_n), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y


# Shapes to test for DB kernels (Qwen3.5-0.8B prefill + tails)
DB_SHAPES  = [(8224, 1024), (7168, 1024), (1024, 3584), (1024, 2048), (5120, 1024),
              (63, 32), (1000, 1024), (100, 48)]
DB_M_VALUES = [1, 7, 64, 512, 2048]
N32_DB_SHAPES  = [(1024, 3584), (1024, 2048), (512, 1024), (256, 512), (96, 32)]
N32_DB_M_VALUES = [1, 7, 64, 512, 2048]


# ─────────────────────────────────────────────────────────────────────────────
# gemms_bf16a_db  (BK=32 double-buffer, TG=20480 B)
# ─────────────────────────────────────────────────────────────────────────────
class TestGemmsBf16aDb:
    rng = np.random.default_rng(1111)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_bf16a_db(W_u16, X, M, N, K)
        ref = ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("bf16a_db M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"bf16a_db M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", DB_SHAPES)
    @pytest.mark.parametrize("M", DB_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_bf16a_db(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"bf16a_db accumulate max_err={err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# gemms_bf16a_db16  (BK=16 double-buffer, TG=10240 B)
# ─────────────────────────────────────────────────────────────────────────────
class TestGemmsBf16aDb16:
    rng = np.random.default_rng(2222)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_bf16a_db(W_u16, X, M, N, K,
                              kernel="gemms_bf16a_db16", tg_mem=TG_DB16_A)
        ref = ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("bf16a_db16 M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"bf16a_db16 M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", DB_SHAPES)
    @pytest.mark.parametrize("M", DB_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 16
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_bf16a_db(W_u16, X, M, N, K,
                              kernel="gemms_bf16a_db16", tg_mem=TG_DB16_A,
                              accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"bf16a_db16 accumulate max_err={err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# gemms_bf16a_n32_db  (BK=32 double-buffer, BN=32, TG=15360 B)
# ─────────────────────────────────────────────────────────────────────────────
class TestGemmsN32Db:
    rng = np.random.default_rng(3333)

    def _check(self, M, N, K, tol=5e-3):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_bf16a_db(W_u16, X, M, N, K,
                              kernel="gemms_bf16a_n32_db", tg_mem=TG_DBN32_A, tile_n=32)
        ref = ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("n32_db M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"n32_db M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", N32_DB_SHAPES)
    @pytest.mark.parametrize("M", N32_DB_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 32, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_bf16a_db(W_u16, X, M, N, K,
                              kernel="gemms_bf16a_n32_db", tg_mem=TG_DBN32_A, tile_n=32,
                              accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm_bf16x(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 5e-3, f"n32_db accumulate max_err={err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# gemms_bf16x2_db  (split-bf16 BK=32 double-buffer, TG=20480 B)
# ─────────────────────────────────────────────────────────────────────────────
class TestGemmsBf16x2Db:
    rng = np.random.default_rng(4444)

    def _check(self, M, N, K, tol=1e-2):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_x2_db(W_u16, X, M, N, K)
        ref = ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("x2_db M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"x2_db M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", DB_SHAPES)
    @pytest.mark.parametrize("M", DB_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_x2_db(W_u16, X, M, N, K, accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 1e-2, f"x2_db accumulate max_err={err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# gemms_bf16x2_db16  (split-bf16 BK=16 double-buffer, TG=10240 B)
# ─────────────────────────────────────────────────────────────────────────────
class TestGemmsBf16x2Db16:
    rng = np.random.default_rng(5555)

    def _check(self, M, N, K, tol=1e-2):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_x2_db(W_u16, X, M, N, K,
                           kernel="gemms_bf16x2_db16", tg_mem=TG_DB16_A)
        ref = ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("x2_db16 M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"x2_db16 M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", DB_SHAPES)
    @pytest.mark.parametrize("M", DB_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 64, 16
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_x2_db(W_u16, X, M, N, K,
                           kernel="gemms_bf16x2_db16", tg_mem=TG_DB16_A,
                           accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 1e-2, f"x2_db16 accumulate max_err={err:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# gemms_bf16x2_n32_db  (split-bf16 BK=32 double-buffer, BN=32, TG=15360 B)
# ─────────────────────────────────────────────────────────────────────────────
class TestGemmsBf16x2N32Db:
    rng = np.random.default_rng(6666)

    def _check(self, M, N, K, tol=1e-2):
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y = dispatch_x2_db(W_u16, X, M, N, K,
                           kernel="gemms_bf16x2_n32_db", tg_mem=TG_DBN32_A, tile_n=32)
        ref = ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        log.info("x2_n32_db M=%-5d N=%-5d K=%-5d  max_err=%.2e", M, N, K, err)
        assert err < tol, f"x2_n32_db M={M} N={N} K={K}: max_err={err:.2e} >= {tol}"

    @pytest.mark.parametrize("N,K", N32_DB_SHAPES)
    @pytest.mark.parametrize("M", N32_DB_M_VALUES)
    def test_shape(self, M, N, K):
        self._check(M, N, K)

    def test_accumulate(self):
        M, N, K = 64, 32, 32
        W_u16 = f32_to_bf16(self.rng.standard_normal((N, K)).astype(np.float32))
        X = self.rng.standard_normal((M, K)).astype(np.float32)
        Y0 = self.rng.standard_normal((M, N)).astype(np.float32)
        Y = dispatch_x2_db(W_u16, X, M, N, K,
                           kernel="gemms_bf16x2_n32_db", tg_mem=TG_DBN32_A, tile_n=32,
                           accumulate=True, Y_init=Y0)
        ref = Y0 + ref_gemm(X, W_u16)
        err = np.abs(Y - ref).max()
        assert err < 1e-2, f"x2_n32_db accumulate max_err={err:.2e}"
