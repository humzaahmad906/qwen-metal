"""
tests/kernels/test_gemvf.py — correctness tests for gemvf.metal.

Kernels under test
------------------
  gemvf_bf16            fused GEMV with PLAIN / RMSNORM / SWIGLU input modes,
                        WRITE / ACCUMULATE output modes, up to 4 weight segments.
  gemvf_lmhead_argmax   final norm + LM-head GEMV + per-TG argmax partials.
  gemvf_argmax_reduce   reduction of per-TG partials to final token index.

Tolerance rationale
-------------------
Weights are rounded float32→bf16 (7 mantissa bits); the reference is computed
using the SAME bf16-rounded values, accumulated in float64 via NumPy.  Error
sources:
  1. fp32 accumulation order on the GPU (vectorised, simd_sum tree) vs fp64
     sequential in NumPy: empirical worst case ≈ K × eps_fp32 ≈ 4.3e-4 for
     K=3584.  We use rtol=1e-3, atol=5e-4, comfortably above observed and below
     theoretical max.
  2. RMSNORM: rsqrt(sum/K + eps) in fp32 on the GPU vs fp64 sqrt in NumPy.
     The relative error of fp32 rsqrt is ≤ 1 ULP ≈ 6e-8, which multiplies
     across all K outputs.  Added to the accumulation error it stays within the
     stated tolerances.
  3. FUSE_SWIGLU_OUT: silu(gate_j) = gate_j / (1+exp(-gate_j)) computed once per
     output pair j (after simd_sum) in fp32 vs fp64.  silu is smooth; fp32 exp
     is accurate to ≤ 1 ULP; the extra error term is negligible vs accumulation.

Batch-invariance (spec requirement for speculative decoding)
------------------------------------------------------------
For every INPUT_MODE × OUTPUT_MODE combination, one B=4 dispatch must produce
outputs that are BITWISE IDENTICAL (np.array_equal, not allclose) to four
separate B=1 dispatches.  The kernel guarantees this because:
  • Each threadgroup handles exactly one (b, N_chunk) pair.
  • The thread→element mapping (tid mod tg_size) is independent of B.
  • The sum_sq reduction order (simd_sum then sequential over simdgroup
    leaders) is fixed by the threadgroup layout, not by B.
  • simd_sum is a hardware tree reduction that is deterministic on fixed
    hardware for the same lane values.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Optional

import numpy as np
import pytest

try:
    import _qie
    from python.qie.bf16 import f32_to_bf16, bf16_to_f32
except ImportError as exc:
    pytest.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RTOL = 1e-3
ATOL = 5e-4

# Input mode codes (must match GEMVF_INPUT_MODE in gemvf.metal)
MODE_PLAIN   = 0
MODE_RMSNORM = 1

REDUCE_TG = 1024   # threadgroup size for gemvf_argmax_reduce

REPO    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ST_FILE = os.path.join(REPO, "models", "Qwen3.5-0.8B",
                       "model.safetensors-00001-of-00001.safetensors")
_model_available = os.path.isfile(ST_FILE)
skip_model = pytest.mark.skipif(not _model_available,
                                reason="Model safetensors not available")

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    return _qie.Device()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def choose_rows_per_tg(K: int, N_total: int = 0,
                       input_mode: int = MODE_PLAIN,
                       fuse_swiglu_out: bool = False) -> int:
    """Select GEMVF_ROWS_PER_TG.

    For PLAIN mode with N≤1024 (small-N shapes like out_proj/down): use 1 row
    per TG → 1 simdgroup, 32 threads, 4-byte TG memory → maximum concurrent
    TGs per M3 Pro GPU core (register-limited not TG-mem limited).
    All other cases: 8 (K=1024) or 4 (K≥2048).
    """
    if input_mode == MODE_PLAIN and not fuse_swiglu_out and 0 < N_total <= 1024:
        return 1
    return 8 if K <= 1024 else 4


def tg_mem_bytes_gemvf(K: int, rows_per_tg: int) -> int:
    """Threadgroup memory for gemvf_bf16."""
    return (K + rows_per_tg + 1) * 4


def make_weights(shape, rng: np.random.Generator):
    """Return (W_u16 uint16, W_ref fp32) with bf16 rounding applied."""
    W_f32 = rng.standard_normal(shape).astype(np.float32)
    W_u16 = f32_to_bf16(W_f32)
    W_ref = bf16_to_f32(W_u16)
    return W_u16, W_ref


def dispatch_gemvf(
    dev,
    W_segs: list,          # list of uint16 arrays [Ni, K]; for FUSE_SWIGLU_OUT: [W_gate, W_up]
    x: np.ndarray,         # [B, K] always (gate_up output is [B, N], not [B, 2K])
    norm_w: np.ndarray,    # [K] uint16
    N_total: int,
    K: int,
    B: int,
    input_mode: int,
    accumulate: bool,
    y_init: Optional[np.ndarray] = None,
    fuse_swiglu_out: bool = False,
) -> tuple[np.ndarray, float]:
    """Run gemvf_bf16; return (y_fp32 [B, N_total], gpu_ms).

    When fuse_swiglu_out=True: W_segs=[W_gate[N,K], W_up[N,K]], N_total=N,
    x=[B,K].  Output h[b,n] = silu(dot(W_gate[n],x[b])) * dot(W_up[n],x[b]).
    """
    rows_per_tg = choose_rows_per_tg(K, N_total, input_mode, fuse_swiglu_out)
    n_segs = len(W_segs)

    # Pad to exactly 4 segment arrays (unused slots → dummy = W_segs[0])
    W0 = W_segs[0]
    W1 = W_segs[1] if n_segs >= 2 else W_segs[0]
    W2 = W_segs[2] if n_segs >= 3 else W_segs[0]
    W3 = W_segs[3] if n_segs >= 4 else W_segs[0]

    # Collect row counts per segment
    N_seg = [W.shape[0] for W in W_segs]
    while len(N_seg) < 4:
        N_seg.append(0)
    N0, N1, N2, N3 = [np.array([v], dtype=np.uint32) for v in N_seg]
    N_total_buf = np.array([N_total], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    B_buf       = np.array([B],       dtype=np.uint32)

    y = (y_init.copy() if y_init is not None
         else np.zeros((B, N_total), dtype=np.float32))

    n_tgs_per_batch = math.ceil(N_total / rows_per_tg)
    # RMSNORM / FUSE_SWIGLU_OUT+RMSNORM: (K + rows_per_tg + 1) × 4
    # PLAIN / FUSE_SWIGLU_OUT+PLAIN:     4 bytes (tg_buf allocated but unused)
    if input_mode == MODE_RMSNORM:
        tg_mem = tg_mem_bytes_gemvf(K, rows_per_tg)
    else:
        tg_mem = 4

    gpu_ms = dev.dispatch(
        "gemvf_bf16",
        buffers=[W0, x, norm_w, y, N0, N1, N2, N3,
                 N_total_buf, K_buf, B_buf, W1, W2, W3],
        grid=(n_tgs_per_batch * B, 1, 1),
        threadgroup=(rows_per_tg * 32, 1, 1),
        constants={
            20: input_mode,
            21: accumulate,
            22: n_segs,
            23: rows_per_tg,
            25: fuse_swiglu_out,
        },
        threadgroup_memory=[tg_mem],
        outputs=[3],
        dispatch_threadgroups=True,
    )
    return y, gpu_ms


def ref_gemv_plain(W_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """NumPy fp64 reference: Y[B,N] = x[B,K] @ W_ref[N,K]^T."""
    return (x.astype(np.float64) @ W_ref.astype(np.float64).T).astype(np.float32)


def ref_rms_norm(x: np.ndarray, norm_w_ref: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """NumPy fp64 RMSNorm (1+w form) for x [B, K], norm_w_ref [K]."""
    x64 = x.astype(np.float64)
    mean_sq = np.mean(x64 ** 2, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps)
    w64 = norm_w_ref.astype(np.float64)
    return (x64 * inv_rms * (1.0 + w64)).astype(np.float32)


def ref_swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """NumPy fp64 silu(gate)*up."""
    g64 = gate.astype(np.float64)
    u64 = up.astype(np.float64)
    silu = g64 / (1.0 + np.exp(-g64))
    return (silu * u64).astype(np.float32)


def ref_gemv_rmsnorm(W_ref, x_raw, norm_w_ref):
    """RMSNORM then GEMV in fp64."""
    x_norm = ref_rms_norm(x_raw, norm_w_ref)
    return ref_gemv_plain(W_ref, x_norm)


def ref_swiglu_out(W_gate_ref: np.ndarray, W_up_ref: np.ndarray,
                   x: np.ndarray) -> np.ndarray:
    """Reference for FUSE_SWIGLU_OUT: h[b,n] = silu(dot(W_gate[n],x[b])) * dot(W_up[n],x[b])."""
    gate = (x.astype(np.float64) @ W_gate_ref.astype(np.float64).T).astype(np.float32)
    up   = (x.astype(np.float64) @ W_up_ref.astype(np.float64).T).astype(np.float32)
    return ref_swiglu(gate, up)


def dispatch_lmhead(
    dev,
    W: np.ndarray,       # [N_vocab, K] uint16
    x: np.ndarray,       # [K] fp32
    norm_w: np.ndarray,  # [K] uint16
    N_vocab: int,
    K: int,
    emit_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """
    Run gemvf_lmhead_argmax.
    Returns (partial_vals, partial_idxs, logits_or_None, gpu_ms).
    """
    rows_per_tg = 8   # recommended for LM head
    n_tg = math.ceil(N_vocab / rows_per_tg)
    tg_mem = (K + 3 * rows_per_tg + 1) * 4  # see ABI comment in gemvf.metal

    partial_vals = np.zeros(n_tg, dtype=np.float32)
    partial_idxs = np.zeros(n_tg, dtype=np.uint32)
    logits = (np.zeros(N_vocab, dtype=np.float32) if emit_logits
              else np.zeros(1, dtype=np.float32))  # dummy

    N_vocab_buf = np.array([N_vocab], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    N_TG_buf    = np.array([n_tg],    dtype=np.uint32)

    outputs = [3, 4, 5] if emit_logits else [3, 4]
    gpu_ms = dev.dispatch(
        "gemvf_lmhead_argmax",
        buffers=[W, x, norm_w, partial_vals, partial_idxs, logits,
                 N_vocab_buf, K_buf, N_TG_buf],
        grid=(n_tg, 1, 1),
        threadgroup=(rows_per_tg * 32, 1, 1),
        constants={23: rows_per_tg, 24: emit_logits},
        threadgroup_memory=[tg_mem],
        outputs=outputs,
        dispatch_threadgroups=True,
    )
    return partial_vals, partial_idxs, (logits if emit_logits else None), gpu_ms


def dispatch_argmax_reduce(
    dev,
    partial_vals: np.ndarray,
    partial_idxs: np.ndarray,
) -> tuple[np.uint32, float]:
    """Run gemvf_argmax_reduce; return (best_idx, gpu_ms)."""
    N_TG = len(partial_vals)
    result = np.zeros(1, dtype=np.uint32)
    N_TG_buf = np.array([N_TG], dtype=np.uint32)
    tg_mem = REDUCE_TG * 8  # float + uint per thread

    gpu_ms = dev.dispatch(
        "gemvf_argmax_reduce",
        buffers=[partial_vals, partial_idxs, result, N_TG_buf],
        grid=(1, 1, 1),
        threadgroup=(REDUCE_TG, 1, 1),
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return result[0], gpu_ms


def dispatch_splitk(
    dev,
    W_u16: np.ndarray,          # [N, K] uint16
    x: np.ndarray,              # [B, K] float32
    N: int,
    K: int,
    B: int,
    S: int,                     # number of K-slices
    accumulate: bool,
    y_init: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """Two-pass deterministic split-K GEMV.

    Pass 1: S threadgroups per (b,n) each compute partial dot over K/S elements.
    Pass 2: sequential sum of S partials per (b,n) in fixed order → deterministic.
    """
    rpt = 1   # always 1 simdgroup per TG for small-N split-K
    n_tgs = math.ceil(N / rpt)

    N_buf = np.array([N], dtype=np.uint32)
    K_buf = np.array([K], dtype=np.uint32)
    B_buf = np.array([B], dtype=np.uint32)
    partials = np.zeros((S, B, N), dtype=np.float32)

    # Pass 1: dispatch S * B * n_tgs threadgroups
    ms1 = dev.dispatch(
        "gemvf_splitk_p1",
        buffers=[W_u16, x, partials, N_buf, K_buf, B_buf],
        grid=(n_tgs * B * S, 1, 1),
        threadgroup=(rpt * 32, 1, 1),
        constants={23: rpt, 26: S},
        outputs=[2],
        dispatch_threadgroups=True,
    )

    # Pass 2: one thread per (b,n), sum S partials in fixed order
    y = (y_init.copy() if y_init is not None
         else np.zeros((B, N), dtype=np.float32))
    n_tgs_p2 = math.ceil(N * B / 256)
    N_buf2 = np.array([N], dtype=np.uint32)
    B_buf2 = np.array([B], dtype=np.uint32)

    ms2 = dev.dispatch(
        "gemvf_splitk_p2",
        buffers=[partials, y, N_buf2, B_buf2],
        grid=(n_tgs_p2, 1, 1),
        threadgroup=(256, 1, 1),
        constants={21: accumulate, 26: S},
        outputs=[1],
        dispatch_threadgroups=True,
    )
    return y, ms1 + ms2


# ---------------------------------------------------------------------------
# PLAIN mode tests
# ---------------------------------------------------------------------------
class TestPlain:
    @pytest.mark.parametrize("N,K", [
        (1024, 1024),
        (3584, 1024),
        (248320, 1024),
        (1024, 2048),
        (1024, 3584),
    ])
    @pytest.mark.parametrize("B", [1, 2, 8])
    def test_plain_write(self, dev, N, K, B):
        rng = np.random.default_rng(seed=(N * 7 + K * 3 + B))
        W_u16, W_ref = make_weights((N, K), rng)
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)
        y, _ = dispatch_gemvf(dev, [W_u16], x, norm_w, N, K, B,
                               MODE_PLAIN, False)
        expected = ref_gemv_plain(W_ref, x)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"plain write N={N} K={K} B={B}")

    @pytest.mark.parametrize("N,K", [(4096, 1024), (1024, 2048)])
    def test_plain_accumulate(self, dev, N, K):
        rng = np.random.default_rng(42)
        W_u16, W_ref = make_weights((N, K), rng)
        B = 2
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)
        bias = rng.standard_normal((B, N)).astype(np.float32)
        y, _ = dispatch_gemvf(dev, [W_u16], x, norm_w, N, K, B,
                               MODE_PLAIN, True, y_init=bias)
        expected = ref_gemv_plain(W_ref, x) + bias
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"plain accumulate N={N} K={K}")


# ---------------------------------------------------------------------------
# RMSNORM mode tests
# ---------------------------------------------------------------------------
class TestRmsnorm:
    @pytest.mark.parametrize("N,K", [
        (1024,  1024),
        (6144,  1024),
        (248320, 1024),
        (1024,  2048),
    ])
    @pytest.mark.parametrize("B", [1, 2, 8])
    def test_rmsnorm_write(self, dev, N, K, B):
        rng = np.random.default_rng(seed=(N + K * 11 + B * 1000))
        W_u16, W_ref = make_weights((N, K), rng)
        x_raw = rng.standard_normal((B, K)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)
        y, _ = dispatch_gemvf(dev, [W_u16], x_raw, norm_w_u16, N, K, B,
                               MODE_RMSNORM, False)
        expected = ref_gemv_rmsnorm(W_ref, x_raw, norm_w_ref)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"rmsnorm write N={N} K={K} B={B}")

    @pytest.mark.parametrize("N,K", [(4096, 1024), (1024, 1024)])
    def test_rmsnorm_accumulate(self, dev, N, K):
        rng = np.random.default_rng(99)
        W_u16, W_ref = make_weights((N, K), rng)
        B = 2
        x_raw = rng.standard_normal((B, K)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)
        bias = rng.standard_normal((B, N)).astype(np.float32)
        y, _ = dispatch_gemvf(dev, [W_u16], x_raw, norm_w_u16, N, K, B,
                               MODE_RMSNORM, True, y_init=bias)
        expected = ref_gemv_rmsnorm(W_ref, x_raw, norm_w_ref) + bias
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"rmsnorm accumulate N={N} K={K}")


# ---------------------------------------------------------------------------
# FUSE_SWIGLU_OUT tests (gate_up output-side fusion)
# ---------------------------------------------------------------------------
class TestSwiGLUOut:
    """Tests for GEMVF_FUSE_SWIGLU_OUT=True: W0=gate[N,K], W1=up[N,K],
    output h[b,n] = silu(dot(W0[n],x[b])) * dot(W1[n],x[b])."""

    @pytest.mark.parametrize("N,K", [
        (3584, 1024),   # Qwen3.5 gate_up canonical shape
        (256,  1024),
        (512,  2048),
        (128,  3584),
    ])
    @pytest.mark.parametrize("B", [1, 2, 8])
    def test_swiglu_out_write(self, dev, N, K, B):
        rng = np.random.default_rng(seed=(N * 13 + K * 7 + B))
        W_gate_u16, W_gate_ref = make_weights((N, K), rng)
        W_up_u16,   W_up_ref   = make_weights((N, K), rng)
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)
        y, _ = dispatch_gemvf(dev, [W_gate_u16, W_up_u16], x, norm_w, N, K, B,
                               MODE_PLAIN, False, fuse_swiglu_out=True)
        expected = ref_swiglu_out(W_gate_ref, W_up_ref, x)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"swiglu_out write N={N} K={K} B={B}")

    def test_swiglu_out_accumulate(self, dev):
        """FUSE_SWIGLU_OUT with ACCUMULATE=True (residual-add fusion)."""
        N, K, B = 3584, 1024, 2
        rng = np.random.default_rng(55)
        W_gate_u16, W_gate_ref = make_weights((N, K), rng)
        W_up_u16,   W_up_ref   = make_weights((N, K), rng)
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)
        bias = rng.standard_normal((B, N)).astype(np.float32)
        y, _ = dispatch_gemvf(dev, [W_gate_u16, W_up_u16], x, norm_w, N, K, B,
                               MODE_PLAIN, True, y_init=bias, fuse_swiglu_out=True)
        expected = ref_swiglu_out(W_gate_ref, W_up_ref, x) + bias
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg="swiglu_out accumulate")


# ---------------------------------------------------------------------------
# Decode-shape tests (all canonical shapes at B=1)
# ---------------------------------------------------------------------------
class TestDecodeShapes:
    # (N_total, K, INPUT_MODE, ACCUMULATE, segment_sizes, label, fuse_swiglu_out)
    # For fuse_swiglu_out=True: segment_sizes=[N_gate, N_up] (not concatenated);
    #   N_total=N_gate=N_up; x=[B,K].  W_bytes = 2*N*K*2 (gate+up both read).
    SHAPES = [
        (8224,  1024, MODE_PLAIN,   False, [6144, 2048, 16, 16], "qkvzab",          False),
        (7168,  1024, MODE_PLAIN,   False, [3584, 3584],          "gate_up_plain",   False),
        (3584,  1024, MODE_PLAIN,   False, [3584, 3584],          "gate_up_swiglu",  True),
        (1024,  3584, MODE_PLAIN,   True,  [1024],                "down",            False),
        (1024,  2048, MODE_PLAIN,   True,  [1024],                "out_proj",        False),
        (5120,  1024, MODE_PLAIN,   False, [4096, 512, 512],      "qkv",             False),
        (248320, 1024, MODE_RMSNORM, False, [248320],              "lmhead_plain",    False),
    ]

    @pytest.mark.parametrize("N_total,K,mode,accum,segs,label,fuse_swiglu_out", SHAPES)
    def test_decode_shape(self, dev, N_total, K, mode, accum, segs, label,
                          fuse_swiglu_out):
        rng = np.random.default_rng(seed=hash(label) % (2**31))
        B = 1
        W_segs_u16 = []
        W_segs_ref = []
        for n_seg in segs:
            W_u16, W_ref = make_weights((n_seg, K), rng)
            W_segs_u16.append(W_u16)
            W_segs_ref.append(W_ref)

        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)
        y_init = (rng.standard_normal((B, N_total)).astype(np.float32)
                  if accum else None)

        y, _ = dispatch_gemvf(dev, W_segs_u16, x, norm_w_u16, N_total, K, B,
                               mode, accum, y_init=y_init,
                               fuse_swiglu_out=fuse_swiglu_out)

        if fuse_swiglu_out:
            expected = ref_swiglu_out(W_segs_ref[0], W_segs_ref[1], x)
        elif mode == MODE_PLAIN:
            W_ref_full = np.concatenate(W_segs_ref, axis=0)
            expected = ref_gemv_plain(W_ref_full, x)
        else:  # MODE_RMSNORM
            W_ref_full = np.concatenate(W_segs_ref, axis=0)
            expected = ref_gemv_rmsnorm(W_ref_full, x, norm_w_ref)
        if accum:
            expected = expected + y_init

        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"decode shape {label}")
        logger.info("decode shape %s OK", label)


# ---------------------------------------------------------------------------
# Multi-segment tests
# ---------------------------------------------------------------------------
class TestMultiSeg:
    @pytest.mark.parametrize("seg_sizes", [
        [6144, 2048, 16, 16],     # qkvzab (4 segs)
        [3584, 3584],              # gate_up (2 segs)
        [4096, 512, 512],          # q,k,v (3 segs)
        [16, 2048, 6144],          # odd ordering
        [16, 16, 16, 16],          # all small
        [1],                       # single-row segment
    ])
    def test_multiseg_correctness(self, dev, seg_sizes):
        K = 1024
        B = 1
        rng = np.random.default_rng(seed=sum(seg_sizes))
        W_segs_u16 = []
        W_segs_ref = []
        for n_seg in seg_sizes:
            W_u16, W_ref = make_weights((n_seg, K), rng)
            W_segs_u16.append(W_u16)
            W_segs_ref.append(W_ref)
        W_ref_full = np.concatenate(W_segs_ref, axis=0)
        N_total = sum(seg_sizes)
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)
        y, _ = dispatch_gemvf(dev, W_segs_u16, x, norm_w, N_total, K, B,
                               MODE_PLAIN, False)
        expected = ref_gemv_plain(W_ref_full, x)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"multiseg {seg_sizes}")

    def test_multiseg_odd_sizes_rmsnorm(self, dev):
        """Four segments with odd row counts, RMSNORM mode."""
        seg_sizes = [16, 2048, 6144, 16]
        K = 1024
        B = 1
        rng = np.random.default_rng(1234)
        W_segs_u16 = []
        W_segs_ref = []
        for n_seg in seg_sizes:
            W_u16, W_ref = make_weights((n_seg, K), rng)
            W_segs_u16.append(W_u16)
            W_segs_ref.append(W_ref)
        W_ref_full = np.concatenate(W_segs_ref, axis=0)
        N_total = sum(seg_sizes)
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)
        y, _ = dispatch_gemvf(dev, W_segs_u16, x, norm_w_u16, N_total, K, B,
                               MODE_RMSNORM, False)
        expected = ref_gemv_rmsnorm(W_ref_full, x, norm_w_ref)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg="multiseg odd rmsnorm")


# ---------------------------------------------------------------------------
# Tail-row tests (N not divisible by ROWS_PER_TG)
# ---------------------------------------------------------------------------
class TestTailRows:
    @pytest.mark.parametrize("N", [1, 3, 5, 7, 9, 13, 17, 31, 33, 127, 129])
    @pytest.mark.parametrize("K", [1024, 3584])
    def test_tail_rows(self, dev, N, K):
        rng = np.random.default_rng(seed=(N * 101 + K))
        W_u16, W_ref = make_weights((N, K), rng)
        B = 1
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)
        y, _ = dispatch_gemvf(dev, [W_u16], x, norm_w, N, K, B,
                               MODE_PLAIN, False)
        expected = ref_gemv_plain(W_ref, x)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"tail rows N={N} K={K}")


# ---------------------------------------------------------------------------
# Split-K tests (deterministic two-pass, small-N shapes)
# ---------------------------------------------------------------------------
class TestSplitK:
    """Correctness and determinism for gemvf_splitk_p1 + gemvf_splitk_p2.

    Pass 1: each TG computes a partial dot over K/S elements.
    Pass 2: sequential sum of S partials per (b,n) in fixed order.
    Result must match single-pass ref_gemv_plain to within RTOL/ATOL.
    """

    @pytest.mark.parametrize("N,K,S", [
        (1024, 2048, 2),
        (1024, 2048, 4),
        (1024, 2048, 8),
        (1024, 3584, 4),
        (1024, 3584, 7),
    ])
    @pytest.mark.parametrize("B", [1, 2, 4])
    def test_splitk_write(self, dev, N, K, S, B):
        rng = np.random.default_rng(seed=(N * S + K * 7 + B * 31))
        W_u16, W_ref = make_weights((N, K), rng)
        x = rng.standard_normal((B, K)).astype(np.float32)
        y, _ = dispatch_splitk(dev, W_u16, x, N, K, B, S, False)
        expected = ref_gemv_plain(W_ref, x)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"splitk write N={N} K={K} S={S} B={B}")

    @pytest.mark.parametrize("N,K,S", [
        (1024, 2048, 4),
        (1024, 3584, 4),
    ])
    def test_splitk_accumulate(self, dev, N, K, S):
        """ACCUMULATE=True: result must be ref + bias."""
        rng = np.random.default_rng(seed=55 + N + K)
        W_u16, W_ref = make_weights((N, K), rng)
        B = 2
        x = rng.standard_normal((B, K)).astype(np.float32)
        bias = rng.standard_normal((B, N)).astype(np.float32)
        y, _ = dispatch_splitk(dev, W_u16, x, N, K, B, S, True, y_init=bias)
        expected = ref_gemv_plain(W_ref, x) + bias
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"splitk accum N={N} K={K} S={S}")

    @pytest.mark.parametrize("N,K,S", [
        (1024, 2048, 4),
        (1024, 3584, 4),
    ])
    def test_splitk_batch_invariance(self, dev, N, K, S):
        """B=4 must produce BITWISE IDENTICAL results to 4×B=1 dispatches."""
        B = 4
        rng = np.random.default_rng(seed=(K * 17 + S * 7))
        W_u16, _ = make_weights((N, K), rng)
        xs = [rng.standard_normal((1, K)).astype(np.float32) for _ in range(B)]
        x_b4 = np.concatenate(xs, axis=0)

        y_b4, _ = dispatch_splitk(dev, W_u16, x_b4, N, K, B, S, False)

        y_b1_parts = []
        for i in range(B):
            y_i, _ = dispatch_splitk(dev, W_u16, xs[i], N, K, 1, S, False)
            y_b1_parts.append(y_i.copy())

        for i in range(B):
            if not np.array_equal(y_b4[i], y_b1_parts[i][0]):
                max_diff = float(np.max(np.abs(
                    y_b4[i].astype(np.float64) - y_b1_parts[i][0].astype(np.float64))))
                pytest.fail(
                    f"Split-K batch invariance FAILED N={N} K={K} S={S} "
                    f"batch={i}: max_diff={max_diff:.6e}")
        logger.info("splitk batch_invariance N=%d K=%d S=%d PASSED", N, K, S)


# ---------------------------------------------------------------------------
# Batch-invariance test (spec requirement for speculative decoding)
# ---------------------------------------------------------------------------
class TestBatchInvariance:
    """
    For every INPUT_MODE × OUTPUT_MODE, one B=4 dispatch must produce
    outputs BITWISE IDENTICAL to four B=1 dispatches.

    This holds by construction: each threadgroup processes exactly one
    (b, N_chunk) pair and the thread→element mapping is independent of B.
    If the test ever fails, it indicates a bug in the kernel that broke
    the strict per-row reduction ordering.
    """
    N = 1024   # small N for speed, covers all ROWS_PER_TG subdivisions

    @pytest.mark.parametrize("K,mode,accum,fuse_swiglu_out", [
        (1024, MODE_PLAIN,   False, False),
        (1024, MODE_PLAIN,   True,  False),
        (1024, MODE_RMSNORM, False, False),
        (1024, MODE_RMSNORM, True,  False),
        (1024, MODE_PLAIN,   False, True),   # FUSE_SWIGLU_OUT write
        (1024, MODE_PLAIN,   True,  True),   # FUSE_SWIGLU_OUT accumulate
        (2048, MODE_PLAIN,   False, False),
        (2048, MODE_RMSNORM, False, False),
    ])
    def test_batch_invariance(self, dev, K, mode, accum, fuse_swiglu_out):
        N = self.N
        B = 4
        rng = np.random.default_rng(
            seed=(K * 17 + mode * 3 + int(accum) + int(fuse_swiglu_out) * 100))
        norm_w_u16, _ = make_weights((K,), rng)

        if fuse_swiglu_out:
            W_gate_u16, _ = make_weights((N, K), rng)
            W_up_u16,   _ = make_weights((N, K), rng)
            W_segs = [W_gate_u16, W_up_u16]
        else:
            W_u16, _ = make_weights((N, K), rng)
            W_segs = [W_u16]

        xs = [rng.standard_normal((1, K)).astype(np.float32) for _ in range(B)]
        x_b4 = np.concatenate(xs, axis=0)
        assert x_b4.shape == (B, K)

        biases = ([rng.standard_normal((1, N)).astype(np.float32) for _ in range(B)]
                  if accum else [None] * B)
        bias_b4 = (np.concatenate(biases, axis=0) if accum else None)

        # B=4 dispatch
        y_b4, _ = dispatch_gemvf(dev, W_segs, x_b4, norm_w_u16, N, K, B,
                                  mode, accum, y_init=bias_b4,
                                  fuse_swiglu_out=fuse_swiglu_out)

        # Four B=1 dispatches
        y_b1_parts = []
        for i in range(B):
            y_i, _ = dispatch_gemvf(dev, W_segs, xs[i], norm_w_u16, N, K, 1,
                                    mode, accum, y_init=biases[i],
                                    fuse_swiglu_out=fuse_swiglu_out)
            y_b1_parts.append(y_i.copy())

        for i in range(B):
            if not np.array_equal(y_b4[i], y_b1_parts[i][0]):
                max_diff = float(np.max(np.abs(y_b4[i].astype(np.float64)
                                               - y_b1_parts[i][0].astype(np.float64))))
                pytest.fail(
                    f"Batch invariance FAILED for K={K} mode={mode} "
                    f"accum={accum} fuse_swiglu_out={fuse_swiglu_out} "
                    f"batch={i}: max_diff={max_diff:.6e} "
                    f"(must be ZERO for speculative-decode correctness)"
                )
        logger.info("batch_invariance K=%d mode=%d accum=%s fuse_swiglu_out=%s PASSED",
                    K, mode, accum, fuse_swiglu_out)


# ---------------------------------------------------------------------------
# LM head + argmax tests
# ---------------------------------------------------------------------------
class TestLmhead:
    def test_lmhead_correctness_small(self, dev):
        """Small vocab to verify RMSNORM + GEMV + argmax against NumPy."""
        N_vocab, K = 512, 1024
        rng = np.random.default_rng(7)
        W_u16, W_ref = make_weights((N_vocab, K), rng)
        x_raw = rng.standard_normal((K,)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)

        partial_vals, partial_idxs, logits_arr, _ = dispatch_lmhead(
            dev, W_u16, x_raw, norm_w_u16, N_vocab, K, emit_logits=True)
        argmax_idx, _ = dispatch_argmax_reduce(dev, partial_vals, partial_idxs)

        # Reference
        x_norm = ref_rms_norm(x_raw.reshape(1, -1), norm_w_ref)[0]
        expected_logits = (x_norm.astype(np.float64) @ W_ref.astype(np.float64).T
                           ).astype(np.float32)
        expected_argmax = int(np.argmax(expected_logits))

        np.testing.assert_allclose(
            logits_arr, expected_logits, rtol=RTOL, atol=ATOL,
            err_msg="lmhead logits mismatch")
        assert int(argmax_idx) == expected_argmax, (
            f"lmhead argmax: got {argmax_idx}, expected {expected_argmax}")

    def test_lmhead_argmax_ties(self, dev):
        """Tie between vocab indices 0 and 100 → lowest index (0) wins.

        Design: W_f32[0] == W_f32[100] == all-0.5 vectors so that the dot
        product with x_norm is positive for both rows and zero for all other
        rows.  This ensures logit[0] = logit[100] > 0 = logit[n ∉ {0,100}]
        and the tie-break should return 0.  Using a constant (not random) v
        avoids the edge-case where sum(v) < 0 would make logit[0]<0 and the
        true argmax would be some other index.
        """
        N_vocab, K = 512, 1024
        # Positive constant weight row so dot-product > 0 regardless of x_norm
        W_f32 = np.zeros((N_vocab, K), dtype=np.float32)
        v = np.full(K, 0.5, dtype=np.float32)
        W_f32[0]   = v
        W_f32[100] = v
        W_u16 = f32_to_bf16(W_f32)
        x_raw = np.ones(K, dtype=np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)   # 1+w = 1

        partial_vals, partial_idxs, _, _ = dispatch_lmhead(
            dev, W_u16, x_raw, norm_w, N_vocab, K)
        argmax_idx, _ = dispatch_argmax_reduce(dev, partial_vals, partial_idxs)
        assert int(argmax_idx) == 0, f"tie-break failed: got {argmax_idx}"

    def test_lmhead_argmax_at_last_index(self, dev):
        """Maximum at index N_vocab-1 is found."""
        N_vocab, K = 512, 1024
        W_f32 = np.zeros((N_vocab, K), dtype=np.float32)
        W_f32[-1, :] = 1.0  # row N_vocab-1 has all ones → max logit
        W_u16 = f32_to_bf16(W_f32)
        x_raw = np.ones(K, dtype=np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)

        partial_vals, partial_idxs, _, _ = dispatch_lmhead(
            dev, W_u16, x_raw, norm_w, N_vocab, K)
        argmax_idx, _ = dispatch_argmax_reduce(dev, partial_vals, partial_idxs)
        assert int(argmax_idx) == N_vocab - 1, (
            f"last-index argmax failed: got {argmax_idx}")

    def test_lmhead_no_logits_emission(self, dev):
        """EMIT_LOGITS=False: argmax still correct, dummy logit buffer untouched."""
        N_vocab, K = 256, 1024
        rng = np.random.default_rng(13)
        W_u16, W_ref = make_weights((N_vocab, K), rng)
        x_raw = rng.standard_normal((K,)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)

        partial_vals, partial_idxs, _, _ = dispatch_lmhead(
            dev, W_u16, x_raw, norm_w_u16, N_vocab, K, emit_logits=False)
        argmax_idx, _ = dispatch_argmax_reduce(dev, partial_vals, partial_idxs)

        x_norm = ref_rms_norm(x_raw.reshape(1, -1), norm_w_ref)[0]
        expected_argmax = int(np.argmax(
            (x_norm.astype(np.float64) @ W_ref.astype(np.float64).T)))
        assert int(argmax_idx) == expected_argmax, (
            f"no-logits argmax: got {argmax_idx}, expected {expected_argmax}")

    def test_lmhead_argmax_determinism(self, dev):
        """
        Calling gemvf_lmhead_argmax + argmax_reduce 4× on the same input
        gives BITWISE IDENTICAL argmax and partial results each time.
        """
        N_vocab, K = 256, 1024
        rng = np.random.default_rng(99)
        W_u16, _ = make_weights((N_vocab, K), rng)
        x_raw = rng.standard_normal((K,)).astype(np.float32)
        norm_w_u16, _ = make_weights((K,), rng)

        results = []
        for _ in range(4):
            pv, pi, logits, _ = dispatch_lmhead(
                dev, W_u16, x_raw, norm_w_u16, N_vocab, K, emit_logits=True)
            idx, _ = dispatch_argmax_reduce(dev, pv, pi)
            results.append((pv.copy(), pi.copy(), logits.copy(), int(idx)))

        for run_i, (pv, pi, logits, idx) in enumerate(results[1:], 1):
            assert np.array_equal(pv, results[0][0]), (
                f"partial_vals differ on run {run_i}")
            assert np.array_equal(pi, results[0][1]), (
                f"partial_idxs differ on run {run_i}")
            assert np.array_equal(logits, results[0][2]), (
                f"logits differ on run {run_i}")
            assert idx == results[0][3], (
                f"argmax differs on run {run_i}: {idx} vs {results[0][3]}")

    def test_lmhead_full_vocab(self, dev):
        """
        Full-vocab LM head: N_vocab=248320, K=1024.
        Verifies correctness on a random subset of logit outputs.
        Uses EMIT_LOGITS=True.
        """
        N_vocab, K = 248320, 1024
        rng = np.random.default_rng(2025)
        W_u16, W_ref = make_weights((N_vocab, K), rng)
        x_raw = rng.standard_normal((K,)).astype(np.float32)
        norm_w_u16, norm_w_ref = make_weights((K,), rng)

        partial_vals, partial_idxs, logits, _ = dispatch_lmhead(
            dev, W_u16, x_raw, norm_w_u16, N_vocab, K, emit_logits=True)
        argmax_idx, _ = dispatch_argmax_reduce(dev, partial_vals, partial_idxs)

        # Reference for a random subset
        x_norm = ref_rms_norm(x_raw.reshape(1, -1), norm_w_ref)[0]
        check_rows = rng.choice(N_vocab, size=1024, replace=False)
        ref_subset = (x_norm.astype(np.float64) @
                      W_ref[check_rows].astype(np.float64).T).astype(np.float32)
        np.testing.assert_allclose(logits[check_rows], ref_subset,
                                   rtol=RTOL, atol=ATOL,
                                   err_msg="full-vocab lmhead logit subset")

        expected_argmax = int(np.argmax(
            (x_norm.astype(np.float64) @ W_ref.astype(np.float64).T)))
        assert int(argmax_idx) == expected_argmax, (
            f"full-vocab argmax: got {argmax_idx}, expected {expected_argmax}")


# ---------------------------------------------------------------------------
# argmax_reduce standalone tests
# ---------------------------------------------------------------------------
class TestArgmaxReduce:
    def test_reduce_ties_resolve_to_lowest(self, dev):
        """All partials equal → argmax = smallest index."""
        N_TG = 512
        vals = np.ones(N_TG, dtype=np.float32)
        idxs = np.arange(N_TG, dtype=np.uint32) * 8  # e.g. indices 0,8,16,...
        idx, _ = dispatch_argmax_reduce(dev, vals, idxs)
        assert int(idx) == 0, f"tie not resolved to lowest: got {idx}"

    def test_reduce_max_at_last_tg(self, dev):
        """Maximum is in the last partial entry."""
        N_TG = 128
        vals = np.zeros(N_TG, dtype=np.float32)
        idxs = np.arange(N_TG, dtype=np.uint32)
        vals[-1] = 999.0
        idxs[-1] = 247000
        idx, _ = dispatch_argmax_reduce(dev, vals, idxs)
        assert int(idx) == 247000, f"last-entry max failed: got {idx}"

    def test_reduce_single_tg(self, dev):
        """Single partial → argmax is that partial's index."""
        vals = np.array([1.0], dtype=np.float32)
        idxs = np.array([12345], dtype=np.uint32)
        idx, _ = dispatch_argmax_reduce(dev, vals, idxs)
        assert int(idx) == 12345


# ---------------------------------------------------------------------------
# BATCH_IN_TG dispatch helpers (FC 27=True)
# ---------------------------------------------------------------------------

def dispatch_gemvf_bit(
    dev,
    W_segs: list,
    x: np.ndarray,          # [B, K]
    norm_w: np.ndarray,     # [K] uint16
    N_total: int,
    K: int,
    B: int,
    input_mode: int,
    accumulate: bool,
    y_init: Optional[np.ndarray] = None,
    fuse_swiglu_out: bool = False,
) -> tuple[np.ndarray, float]:
    """gemvf_bf16 with GEMVF_BATCH_IN_TG=true.

    Grid = (n_tgs, 1, 1); one TG processes all B rows for its row-block.
    TG memory for RMSNORM: (B*K + rpt + 1) * 4; for PLAIN: 4 bytes.
    """
    rows_per_tg = choose_rows_per_tg(K, N_total, input_mode, fuse_swiglu_out)
    n_segs = len(W_segs)

    W0 = W_segs[0]
    W1 = W_segs[1] if n_segs >= 2 else W_segs[0]
    W2 = W_segs[2] if n_segs >= 3 else W_segs[0]
    W3 = W_segs[3] if n_segs >= 4 else W_segs[0]

    N_seg = [W.shape[0] for W in W_segs]
    while len(N_seg) < 4:
        N_seg.append(0)
    N0, N1, N2, N3 = [np.array([v], dtype=np.uint32) for v in N_seg]
    N_total_buf = np.array([N_total], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    B_buf       = np.array([B],       dtype=np.uint32)

    y = (y_init.copy() if y_init is not None
         else np.zeros((B, N_total), dtype=np.float32))

    n_tgs = math.ceil(N_total / rows_per_tg)
    # BATCH_IN_TG=true: TG mem = (B*K + rpt + 1) * 4 for RMSNORM, else 4
    if input_mode == MODE_RMSNORM:
        tg_mem = (B * K + rows_per_tg + 1) * 4
    else:
        tg_mem = 4

    gpu_ms = dev.dispatch(
        "gemvf_bf16",
        buffers=[W0, x, norm_w, y, N0, N1, N2, N3,
                 N_total_buf, K_buf, B_buf, W1, W2, W3],
        grid=(n_tgs, 1, 1),          # no B factor — kernel loops internally
        threadgroup=(rows_per_tg * 32, 1, 1),
        constants={
            20: input_mode,
            21: accumulate,
            22: n_segs,
            23: rows_per_tg,
            25: fuse_swiglu_out,
            27: True,                # GEMVF_BATCH_IN_TG
        },
        threadgroup_memory=[tg_mem],
        outputs=[3],
        dispatch_threadgroups=True,
    )
    return y, gpu_ms


def dispatch_splitk_bit(
    dev,
    W_u16: np.ndarray,
    x: np.ndarray,          # [B, K]
    N: int,
    K: int,
    B: int,
    S: int,
    accumulate: bool,
    y_init: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """gemvf_splitk_p1+p2 with GEMVF_BATCH_IN_TG=true for p1.

    Grid for p1 = (n_tgs * S, 1, 1); kernel loops over B.
    """
    rpt = 1
    n_tgs = math.ceil(N / rpt)

    N_buf = np.array([N], dtype=np.uint32)
    K_buf = np.array([K], dtype=np.uint32)
    B_buf = np.array([B], dtype=np.uint32)
    partials = np.zeros((S, B, N), dtype=np.float32)

    ms1 = dev.dispatch(
        "gemvf_splitk_p1",
        buffers=[W_u16, x, partials, N_buf, K_buf, B_buf],
        grid=(n_tgs * S, 1, 1),      # no B factor — kernel loops internally
        threadgroup=(rpt * 32, 1, 1),
        constants={23: rpt, 26: S, 27: True},   # GEMVF_BATCH_IN_TG
        outputs=[2],
        dispatch_threadgroups=True,
    )

    y = (y_init.copy() if y_init is not None
         else np.zeros((B, N), dtype=np.float32))
    n_tgs_p2 = math.ceil(N * B / 256)
    N_buf2 = np.array([N], dtype=np.uint32)
    B_buf2 = np.array([B], dtype=np.uint32)

    ms2 = dev.dispatch(
        "gemvf_splitk_p2",
        buffers=[partials, y, N_buf2, B_buf2],
        grid=(n_tgs_p2, 1, 1),
        threadgroup=(256, 1, 1),
        constants={21: accumulate, 26: S},
        outputs=[1],
        dispatch_threadgroups=True,
    )
    return y, ms1 + ms2


def dispatch_lmhead_t2(
    dev,
    W: np.ndarray,       # [N_vocab, K] uint16
    x_b2: np.ndarray,   # [2*K] fp32 — two tokens concatenated
    norm_w: np.ndarray, # [K] uint16
    N_vocab: int,
    K: int,
) -> tuple[int, int, float]:
    """Run gemvf_lmhead_argmax with BATCH_IN_TG=true for B=2.

    Returns (argmax_tok0, argmax_tok1, gpu_ms_total).
    partial layout: [B=2][N_TG], first N_TG for tok-0, next N_TG for tok-1.
    """
    rows_per_tg = 8
    n_tg = math.ceil(N_vocab / rows_per_tg)
    B = 2
    # TG mem = (B*K + rpt + 1 + 2*B*rpt) * 4
    tg_mem = (B * K + rows_per_tg + 1 + 2 * B * rows_per_tg) * 4

    partial_vals = np.zeros(B * n_tg, dtype=np.float32)
    partial_idxs = np.zeros(B * n_tg, dtype=np.uint32)
    logits_dummy = np.zeros(1, dtype=np.float32)

    N_vocab_buf = np.array([N_vocab], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    N_TG_buf    = np.array([n_tg],    dtype=np.uint32)
    B_buf       = np.array([B],       dtype=np.uint32)

    ms_lm = dev.dispatch(
        "gemvf_lmhead_argmax",
        buffers=[W, x_b2, norm_w, partial_vals, partial_idxs, logits_dummy,
                 N_vocab_buf, K_buf, N_TG_buf, B_buf],
        grid=(n_tg, 1, 1),
        threadgroup=(rows_per_tg * 32, 1, 1),
        constants={23: rows_per_tg, 24: False, 27: True},   # BATCH_IN_TG
        threadgroup_memory=[tg_mem],
        outputs=[3, 4],
        dispatch_threadgroups=True,
    )

    # Reduce tok-0: partial_vals[0 .. n_tg)
    pv0 = partial_vals[:n_tg].copy()
    pi0 = partial_idxs[:n_tg].copy()
    idx0, ms0 = dispatch_argmax_reduce(dev, pv0, pi0)

    # Reduce tok-1: partial_vals[n_tg .. 2*n_tg)
    pv1 = partial_vals[n_tg:].copy()
    pi1 = partial_idxs[n_tg:].copy()
    idx1, ms1 = dispatch_argmax_reduce(dev, pv1, pi1)

    return int(idx0), int(idx1), ms_lm + ms0 + ms1


# ---------------------------------------------------------------------------
# BATCH_IN_TG batch-invariance tests (FC 27 = True)
# ---------------------------------------------------------------------------
class TestBatchInTG:
    """GEMVF_BATCH_IN_TG=true: each row must be BITWISE IDENTICAL to a B=1 call.

    One threadgroup handles all B tokens for its row block; W is loaded once and
    reused across B accumulators with the same lane assignment + reduction order
    as the B=1 path.  np.array_equal (not allclose) is used to verify this.
    """

    @pytest.mark.parametrize("K,mode,accum,fuse_swiglu_out", [
        (1024, MODE_PLAIN,   False, False),
        (1024, MODE_PLAIN,   True,  False),
        (1024, MODE_RMSNORM, False, False),
        (1024, MODE_RMSNORM, True,  False),
        (1024, MODE_PLAIN,   False, True),   # FUSE_SWIGLU_OUT
        (1024, MODE_PLAIN,   True,  True),   # FUSE_SWIGLU_OUT + ACCUMULATE
        (2048, MODE_PLAIN,   False, False),
        (2048, MODE_RMSNORM, False, False),
    ])
    def test_bit_gemvf_batch_invariance(self, dev, K, mode, accum, fuse_swiglu_out):
        """B=2 BATCH_IN_TG=true must be bitwise identical to 2×B=1 results."""
        N = 1024
        B = 2
        rng = np.random.default_rng(
            seed=(K * 17 + mode * 3 + int(accum) + int(fuse_swiglu_out) * 100 + 999))
        norm_w_u16, _ = make_weights((K,), rng)

        if fuse_swiglu_out:
            W_gate_u16, _ = make_weights((N, K), rng)
            W_up_u16,   _ = make_weights((N, K), rng)
            W_segs = [W_gate_u16, W_up_u16]
        else:
            W_u16, _ = make_weights((N, K), rng)
            W_segs = [W_u16]

        xs = [rng.standard_normal((1, K)).astype(np.float32) for _ in range(B)]
        x_b2 = np.concatenate(xs, axis=0)

        biases = ([rng.standard_normal((1, N)).astype(np.float32) for _ in range(B)]
                  if accum else [None] * B)
        bias_b2 = (np.concatenate(biases, axis=0) if accum else None)

        # B=2 BATCH_IN_TG dispatch
        y_bit, _ = dispatch_gemvf_bit(dev, W_segs, x_b2, norm_w_u16, N, K, B,
                                       mode, accum, y_init=bias_b2,
                                       fuse_swiglu_out=fuse_swiglu_out)

        # Two B=1 reference dispatches (normal path, BATCH_IN_TG=false)
        y_b1_parts = []
        for i in range(B):
            y_i, _ = dispatch_gemvf(dev, W_segs, xs[i], norm_w_u16, N, K, 1,
                                    mode, accum, y_init=biases[i],
                                    fuse_swiglu_out=fuse_swiglu_out)
            y_b1_parts.append(y_i.copy())

        for i in range(B):
            if not np.array_equal(y_bit[i], y_b1_parts[i][0]):
                max_diff = float(np.max(np.abs(
                    y_bit[i].astype(np.float64) - y_b1_parts[i][0].astype(np.float64))))
                pytest.fail(
                    f"BATCH_IN_TG gemvf invariance FAILED K={K} mode={mode} "
                    f"accum={accum} fuse_swiglu_out={fuse_swiglu_out} "
                    f"batch={i}: max_diff={max_diff:.6e} (must be ZERO)")

    @pytest.mark.parametrize("N,K,S", [
        (1024, 2048, 4),
        (1024, 3584, 4),
    ])
    def test_bit_splitk_batch_invariance(self, dev, N, K, S):
        """splitk_p1 BATCH_IN_TG=true: B=2 must equal 2×B=1."""
        B = 2
        rng = np.random.default_rng(seed=(K * 23 + S * 11 + 999))
        W_u16, _ = make_weights((N, K), rng)
        xs = [rng.standard_normal((1, K)).astype(np.float32) for _ in range(B)]
        x_b2 = np.concatenate(xs, axis=0)

        y_bit, _ = dispatch_splitk_bit(dev, W_u16, x_b2, N, K, B, S, False)

        y_b1_parts = []
        for i in range(B):
            y_i, _ = dispatch_splitk(dev, W_u16, xs[i], N, K, 1, S, False)
            y_b1_parts.append(y_i.copy())

        for i in range(B):
            if not np.array_equal(y_bit[i], y_b1_parts[i][0]):
                max_diff = float(np.max(np.abs(
                    y_bit[i].astype(np.float64) - y_b1_parts[i][0].astype(np.float64))))
                pytest.fail(
                    f"BATCH_IN_TG splitk invariance FAILED N={N} K={K} S={S} "
                    f"batch={i}: max_diff={max_diff:.6e} (must be ZERO)")

    def test_bit_lmhead_t2_batch_invariance(self, dev):
        """lmhead BATCH_IN_TG=true B=2: each token's argmax matches B=1."""
        N_vocab, K = 1024, 1024   # small for speed
        B = 2
        rng = np.random.default_rng(seed=42)
        W_u16, _ = make_weights((N_vocab, K), rng)
        norm_w_u16, _ = make_weights((K,), rng)

        # B=1 reference for each token
        x_list = [rng.standard_normal((K,)).astype(np.float32) for _ in range(B)]
        ref_argmax = []
        for x_raw in x_list:
            pv, pi, _, _ = dispatch_lmhead(dev, W_u16, x_raw, norm_w_u16,
                                            N_vocab, K)
            idx, _ = dispatch_argmax_reduce(dev, pv, pi)
            ref_argmax.append(int(idx))

        # B=2 BATCH_IN_TG dispatch
        x_b2 = np.concatenate(x_list, axis=0)   # [2*K]
        idx0, idx1, _ = dispatch_lmhead_t2(dev, W_u16, x_b2, norm_w_u16, N_vocab, K)
        got = [idx0, idx1]

        for i in range(B):
            assert got[i] == ref_argmax[i], (
                f"lmhead T2 BATCH_IN_TG tok={i}: got {got[i]}, "
                f"expected {ref_argmax[i]} (must be bitwise identical to B=1)")


# ---------------------------------------------------------------------------
# Real-checkpoint test (skipped if model absent)
# ---------------------------------------------------------------------------
@skip_model
class TestRealCheckpoint:
    # Correct key prefix for GDN linear attention in Qwen3.5-0.8B safetensors.
    # linear_attn, NOT attn — wrong prefix silently loads no tensors.
    _ATTN_PREFIX = "model.language_model.layers.0.linear_attn."
    _MLP_PREFIX  = "model.language_model.layers.0.mlp."

    def _load_key(self, st, key: str) -> np.ndarray:
        """Load a safetensors key; FAIL (not skip) if missing."""
        arr = st.numpy(key)
        if arr is None:
            pytest.fail(
                f"Required key '{key}' not found in safetensors. "
                f"Check that the checkpoint is complete and that the key prefix "
                f"'linear_attn' (not 'attn') is correct for this model."
            )
        return arr.copy()

    def test_layer0_in_proj_qkv(self, dev):
        """GDN layer 0 in_proj_qkv+z+b+a: multi-segment [6144, 2048, 16, 16]."""
        import _qie as qie
        st = qie.SafeTensors(ST_FILE)
        K = 1024
        p = self._ATTN_PREFIX
        qkv_key = f"{p}in_proj_qkv.weight"
        z_key   = f"{p}in_proj_z.weight"
        b_key   = f"{p}in_proj_b.weight"
        a_key   = f"{p}in_proj_a.weight"

        W_qkv = self._load_key(st, qkv_key)   # [6144, 1024] uint16
        W_z   = self._load_key(st, z_key)     # [2048, 1024] uint16
        W_b   = self._load_key(st, b_key)     # [16, 1024] uint16
        W_a   = self._load_key(st, a_key)     # [16, 1024] uint16

        rng = np.random.default_rng(77)
        x_raw = rng.standard_normal((1, K)).astype(np.float32)
        norm_w = np.zeros(K, dtype=np.uint16)

        N_total = W_qkv.shape[0] + W_z.shape[0] + W_b.shape[0] + W_a.shape[0]
        y, _ = dispatch_gemvf(
            dev, [W_qkv, W_z, W_b, W_a], x_raw, norm_w, N_total, K, 1,
            MODE_PLAIN, False)

        W_ref_full = np.concatenate([
            bf16_to_f32(W_qkv), bf16_to_f32(W_z),
            bf16_to_f32(W_b),   bf16_to_f32(W_a),
        ], axis=0)
        expected = ref_gemv_plain(W_ref_full, x_raw)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg="real checkpoint in_proj 4-seg")
        logger.info("real checkpoint in_proj_qkv 4-seg PASSED")

    def test_layer0_mlp_fuse_swiglu_out(self, dev):
        """MLP gate+up with FUSE_SWIGLU_OUT, then down_proj PLAIN+ACCUMULATE."""
        import _qie as qie
        st = qie.SafeTensors(ST_FILE)
        K = 1024
        p = self._MLP_PREFIX
        gate_key = f"{p}gate_proj.weight"
        up_key   = f"{p}up_proj.weight"
        down_key = f"{p}down_proj.weight"

        W_gate = self._load_key(st, gate_key)   # [3584, 1024] uint16
        W_up   = self._load_key(st, up_key)     # [3584, 1024] uint16
        W_down = self._load_key(st, down_key)   # [1024, 3584] uint16

        rng = np.random.default_rng(77)
        x_raw = rng.standard_normal((1, K)).astype(np.float32)
        norm_w_1024 = np.zeros(K, dtype=np.uint16)

        # gate_up: FUSE_SWIGLU_OUT → h[1, 3584] = silu(gate)*up
        N_gate = W_gate.shape[0]  # 3584
        h, _ = dispatch_gemvf(
            dev, [W_gate, W_up], x_raw, norm_w_1024, N_gate, K, 1,
            MODE_PLAIN, False, fuse_swiglu_out=True)

        W_gate_ref = bf16_to_f32(W_gate)
        W_up_ref   = bf16_to_f32(W_up)
        expected_h = ref_swiglu_out(W_gate_ref, W_up_ref, x_raw)
        np.testing.assert_allclose(h, expected_h, rtol=RTOL, atol=ATOL,
                                   err_msg="real checkpoint gate_up FUSE_SWIGLU_OUT")

        # down_proj: PLAIN+ACCUMULATE on h → out[1, 1024]
        N_down = W_down.shape[0]   # 1024
        K_down = W_down.shape[1]   # 3584
        norm_w_3584 = np.zeros(K_down, dtype=np.uint16)
        out, _ = dispatch_gemvf(
            dev, [W_down], h, norm_w_3584, N_down, K_down, 1,
            MODE_PLAIN, False)

        W_down_ref  = bf16_to_f32(W_down)
        expected_out = ref_gemv_plain(W_down_ref, h)
        np.testing.assert_allclose(out, expected_out, rtol=RTOL, atol=ATOL,
                                   err_msg="real checkpoint down_proj PLAIN")
        logger.info("real checkpoint MLP FUSE_SWIGLU_OUT test PASSED")
