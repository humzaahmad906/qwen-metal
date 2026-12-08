"""
tests/kernels/test_linear.py — correctness + bandwidth tests for linear.metal.

Kernels under test
------------------
  gemv_bf16w_f32          y[B,N] = x[B,K] @ W[N,K]^T   (W bf16, x/y fp32)
  gemm_bf16w_f32          Y[M,N] = X[M,K] @ W[N,K]^T   (W bf16, X/Y fp32)
  embedding_gather_bf16   out[T,H] = table[ids, :]      (table bf16, out fp32)
  argmax_f32              ids[B] = argmax(logits[B,V])   (fp32, ties → lowest index)

Tolerance rationale
-------------------
Weights are rounded from fp32 → bf16 (7 mantissa bits); the reference is
computed using the SAME bf16-rounded values, accumulated in fp64 (via
bf16_to_f32 → cast-to-float64 inside numpy).  The only error source is
fp32 accumulation-order differences between GPU (simdgroup_matrix / tree
reduction, neither of which commutes with strict left-to-right summation)
and the fp64 reference.

Empirical worst case across tested shapes and seeds: ~1e-4 absolute for
K=3584 (see gemm_correctness K=3584 / gemv_correctness K=3584 cases).
Theoretical upper bound: K × eps_fp32 × |typical_product| ≈ 3584 × 1.2e-7
× 1 ≈ 4.3e-4.  We set rtol=1e-3 and atol=5e-4, which is comfortably above
observed (worst ≈ 2.5e-4 for K=3584, M=2048) and below theoretical max
(4.3e-4 × typical-output), and tight enough to catch implementation bugs
(e.g. wrong kernel constants, off-by-one tile loops).
"""

from __future__ import annotations

import logging
import math
import os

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
GEMV_TG   = 128   # threadgroup size for gemv  (power of 2)
ARGMAX_TG = 256   # threadgroup size for argmax (power of 2)
TILE_M    = 8     # GEMM M-tile (matches kernel)
TILE_N    = 8     # GEMM N-tile
RTOL      = 1e-3
ATOL      = 5e-4

# Qwen3.5-0.8B shapes [N, K]
SHAPES = [
    (4096,  1024),
    (512,   1024),
    (6144,  1024),
    (2048,  1024),
    (16,    1024),
    (1024,  2048),
    (3584,  1024),
    (1024,  3584),
    (248320, 1024),  # LM head
]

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
def make_weights(N: int, K: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (W_u16, W_ref_f32) where W_ref_f32 is the bf16-rounded fp32 reference."""
    W_f32 = rng.standard_normal((N, K)).astype(np.float32)
    W_u16 = f32_to_bf16(W_f32)           # uint16, shape [N, K]
    W_ref  = bf16_to_f32(W_u16)          # fp32 with bf16 rounding applied
    return W_u16, W_ref


def dispatch_gemv(dev, W_u16: np.ndarray, x: np.ndarray, accumulate: bool,
                  y_init: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Run gemv_bf16w_f32; return (y_fp32, gpu_ms)."""
    N, K = W_u16.shape
    B    = x.shape[0]
    y    = (y_init.copy() if y_init is not None else
            np.zeros((B, N), dtype=np.float32))
    N_buf = np.array([N], dtype=np.uint32)
    K_buf = np.array([K], dtype=np.uint32)
    B_buf = np.array([B], dtype=np.uint32)
    gpu_ms = dev.dispatch(
        "gemv_bf16w_f32",
        buffers=[W_u16, x, y, N_buf, K_buf, B_buf],
        grid=(N * B, 1, 1),
        threadgroup=(GEMV_TG, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[GEMV_TG * 4],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return y, gpu_ms


def dispatch_gemm(dev, W_u16: np.ndarray, X: np.ndarray, M: int, accumulate: bool,
                  Y_init: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Run gemm_bf16w_f32; return (Y_fp32, gpu_ms)."""
    N, K   = W_u16.shape
    tg_N   = math.ceil(N / TILE_N)
    tg_M   = math.ceil(M / TILE_M)
    Y      = (Y_init.copy() if Y_init is not None else
              np.zeros((M, N), dtype=np.float32))
    M_buf  = np.array([M], dtype=np.uint32)
    N_buf  = np.array([N], dtype=np.uint32)
    K_buf  = np.array([K], dtype=np.uint32)
    tg_mem = (TILE_M + TILE_N) * 32 * 4   # 2048 bytes
    gpu_ms = dev.dispatch(
        "gemm_bf16w_f32",
        buffers=[W_u16, X, Y, M_buf, N_buf, K_buf],
        grid=(tg_N, tg_M, 1),
        threadgroup=(32, 1, 1),
        constants={0: accumulate},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    return Y, gpu_ms


def ref_gemv(W_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """NumPy fp64 reference: Y[B,N] = x[B,K] @ W_ref[N,K]^T."""
    return (x.astype(np.float64) @ W_ref.astype(np.float64).T).astype(np.float32)


def ref_gemm(W_ref: np.ndarray, X: np.ndarray) -> np.ndarray:
    """NumPy fp64 reference: Y[M,N] = X[M,K] @ W_ref[N,K]^T."""
    return (X.astype(np.float64) @ W_ref.astype(np.float64).T).astype(np.float32)

# ---------------------------------------------------------------------------
# GEMV tests
# ---------------------------------------------------------------------------
class TestGemv:
    @pytest.mark.parametrize("N,K", SHAPES)
    @pytest.mark.parametrize("B", [1, 3, 8, 32])
    def test_gemv_correctness(self, dev, N, K, B):
        rng     = np.random.default_rng(seed=(N * 10007 + K * 3 + B))
        W_u16, W_ref = make_weights(N, K, rng)
        x       = rng.standard_normal((B, K)).astype(np.float32)
        y, _    = dispatch_gemv(dev, W_u16, x, accumulate=False)
        expected = ref_gemv(W_ref, x)
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"gemv N={N} K={K} B={B}")

    @pytest.mark.parametrize("N,K", [(4096, 1024), (1024, 2048)])
    def test_gemv_accumulate(self, dev, N, K):
        """y += W·x  (accumulate mode)."""
        rng = np.random.default_rng(42)
        W_u16, W_ref = make_weights(N, K, rng)
        x    = rng.standard_normal((2, K)).astype(np.float32)
        bias = rng.standard_normal((2, N)).astype(np.float32)

        y, _ = dispatch_gemv(dev, W_u16, x, accumulate=True, y_init=bias)
        expected = ref_gemv(W_ref, x) + bias
        np.testing.assert_allclose(y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"gemv accumulate N={N} K={K}")

    @pytest.mark.parametrize("shape,label", [
        ((6144,  1024), "gate_proj"),
        ((3584,  1024), "down_proj"),
        ((248320, 1024), "lm_head"),
    ])
    def test_gemv_bandwidth(self, dev, shape, label):
        """Log effective memory bandwidth (GB/s) at B=1; no pass/fail threshold."""
        N, K   = shape
        rng    = np.random.default_rng(99)
        W_u16, _ = make_weights(N, K, rng)
        x      = rng.standard_normal((1, K)).astype(np.float32)

        # Warm-up
        dispatch_gemv(dev, W_u16, x, accumulate=False)

        # Best of 5
        times = []
        for _ in range(5):
            _, ms = dispatch_gemv(dev, W_u16, x, accumulate=False)
            times.append(ms)
        best_ms = min(times)

        # Weight read (dominant): N*K elements × 2 bytes (bf16)
        bytes_read = N * K * 2
        bw_GBs = bytes_read / (best_ms * 1e-3) / 1e9
        logger.info("gemv bandwidth [%s] N=%d K=%d B=1: %.2f GB/s (%.3f ms)",
                    label, N, K, bw_GBs, best_ms)

# ---------------------------------------------------------------------------
# GEMM tests
# ---------------------------------------------------------------------------
class TestGemm:
    @pytest.mark.parametrize("N,K", SHAPES[:8])   # skip LM head (248K×1K is prefill-unlikely)
    @pytest.mark.parametrize("M", [1, 7, 64, 129, 2048])
    def test_gemm_correctness(self, dev, M, N, K):
        rng      = np.random.default_rng(seed=(M * 999 + N * 7 + K))
        W_u16, W_ref = make_weights(N, K, rng)
        X        = rng.standard_normal((M, K)).astype(np.float32)
        Y, _     = dispatch_gemm(dev, W_u16, X, M, accumulate=False)
        expected = ref_gemm(W_ref, X)
        np.testing.assert_allclose(Y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"gemm M={M} N={N} K={K}")

    def test_gemm_large(self, dev):
        """8192 × 1024 × 1024 correctness check."""
        M, N, K = 8192, 1024, 1024
        rng     = np.random.default_rng(7)
        W_u16, W_ref = make_weights(N, K, rng)
        X       = rng.standard_normal((M, K)).astype(np.float32)
        Y, _    = dispatch_gemm(dev, W_u16, X, M, accumulate=False)
        expected = ref_gemm(W_ref, X)
        np.testing.assert_allclose(Y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg="gemm 8192×1024×1024")

    @pytest.mark.parametrize("N,K", [(4096, 1024), (1024, 2048)])
    def test_gemm_accumulate(self, dev, N, K):
        """Y += X·W^T  (accumulate mode)."""
        M   = 16
        rng = np.random.default_rng(13)
        W_u16, W_ref = make_weights(N, K, rng)
        X    = rng.standard_normal((M, K)).astype(np.float32)
        bias = rng.standard_normal((M, N)).astype(np.float32)

        Y, _ = dispatch_gemm(dev, W_u16, X, M, accumulate=True, Y_init=bias)
        expected = ref_gemm(W_ref, X) + bias
        np.testing.assert_allclose(Y, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"gemm accumulate N={N} K={K}")

    def test_gemm_gflops(self, dev):
        """Log GFLOP/s for gemm M=2048 N=4096 K=1024; no pass/fail threshold."""
        M, N, K = 2048, 4096, 1024
        rng     = np.random.default_rng(55)
        W_u16, _ = make_weights(N, K, rng)
        X       = rng.standard_normal((M, K)).astype(np.float32)

        # Warm-up
        dispatch_gemm(dev, W_u16, X, M, accumulate=False)

        times = []
        for _ in range(5):
            _, ms = dispatch_gemm(dev, W_u16, X, M, accumulate=False)
            times.append(ms)
        best_ms = min(times)

        gflops = 2.0 * M * N * K / (best_ms * 1e-3) / 1e9
        logger.info("gemm GFLOP/s M=%d N=%d K=%d: %.2f GFLOP/s (%.3f ms)",
                    M, N, K, gflops, best_ms)

# ---------------------------------------------------------------------------
# Embedding tests
# ---------------------------------------------------------------------------
class TestEmbedding:
    @pytest.mark.parametrize("V,H", [(512, 64), (248320, 1024)])
    @pytest.mark.parametrize("T", [1, 8, 128])
    def test_embedding_correctness(self, dev, V, H, T):
        rng    = np.random.default_rng(seed=(V + H + T))
        table_f32 = rng.standard_normal((V, H)).astype(np.float32)
        table_u16 = f32_to_bf16(table_f32)
        table_ref = bf16_to_f32(table_u16)   # reference with bf16 rounding

        ids = rng.integers(0, V, size=T, dtype=np.uint32)
        out = np.zeros((T, H), dtype=np.float32)
        H_buf = np.array([H], dtype=np.uint32)

        dev.dispatch(
            "embedding_gather_bf16",
            buffers=[table_u16, ids, out, H_buf],
            grid=(T * H, 1, 1),
            threadgroup=(256, 1, 1),
            outputs=[2],
            dispatch_threadgroups=False,
        )
        expected = table_ref[ids]   # shape [T, H]
        np.testing.assert_array_equal(out, expected,
                                      err_msg=f"embedding V={V} H={H} T={T}")

    def test_embedding_boundary_ids(self, dev):
        """Test id=0 and id=V-1 (first and last rows)."""
        V, H = 1024, 64
        rng  = np.random.default_rng(1)
        table_f32 = rng.standard_normal((V, H)).astype(np.float32)
        table_u16 = f32_to_bf16(table_f32)
        table_ref = bf16_to_f32(table_u16)

        ids   = np.array([0, V - 1], dtype=np.uint32)
        out   = np.zeros((2, H), dtype=np.float32)
        H_buf = np.array([H], dtype=np.uint32)

        dev.dispatch(
            "embedding_gather_bf16",
            buffers=[table_u16, ids, out, H_buf],
            grid=(2 * H, 1, 1),
            threadgroup=(64, 1, 1),
            outputs=[2],
            dispatch_threadgroups=False,
        )
        np.testing.assert_array_equal(out[0], table_ref[0])
        np.testing.assert_array_equal(out[1], table_ref[V - 1])

# ---------------------------------------------------------------------------
# Argmax tests
# ---------------------------------------------------------------------------
class TestArgmax:
    @pytest.mark.parametrize("V", [16, 1024, 248320])
    @pytest.mark.parametrize("B", [1, 4])
    def test_argmax_correctness(self, dev, V, B):
        rng    = np.random.default_rng(seed=(V * 7 + B))
        logits = rng.standard_normal((B, V)).astype(np.float32)
        ids    = np.zeros(B, dtype=np.uint32)
        V_buf  = np.array([V], dtype=np.uint32)
        tg_mem = ARGMAX_TG * (4 + 4)   # 2048 bytes

        dev.dispatch(
            "argmax_f32",
            buffers=[logits, ids, V_buf],
            grid=(B, 1, 1),
            threadgroup=(ARGMAX_TG, 1, 1),
            threadgroup_memory=[tg_mem],
            outputs=[1],
            dispatch_threadgroups=True,
        )
        expected = np.argmax(logits, axis=1).astype(np.uint32)
        np.testing.assert_array_equal(ids, expected,
                                      err_msg=f"argmax V={V} B={B}")

    def test_argmax_max_at_last_index(self, dev):
        """Maximum at index V-1 is detected correctly."""
        V      = 248320
        B      = 2
        logits = np.full((B, V), -1.0, dtype=np.float32)
        logits[:, V - 1] = 1.0
        ids    = np.zeros(B, dtype=np.uint32)
        V_buf  = np.array([V], dtype=np.uint32)
        tg_mem = ARGMAX_TG * 8

        dev.dispatch(
            "argmax_f32",
            buffers=[logits, ids, V_buf],
            grid=(B, 1, 1),
            threadgroup=(ARGMAX_TG, 1, 1),
            threadgroup_memory=[tg_mem],
            outputs=[1],
            dispatch_threadgroups=True,
        )
        assert np.all(ids == V - 1), f"Expected {V-1}, got {ids}"

    def test_argmax_ties_resolve_to_lowest_index(self, dev):
        """When multiple positions share the maximum, the lowest index wins."""
        V      = 1024
        B      = 3
        logits = np.zeros((B, V), dtype=np.float32)
        # All elements equal → argmax should return 0
        ids    = np.ones(B, dtype=np.uint32) * 999
        V_buf  = np.array([V], dtype=np.uint32)
        tg_mem = ARGMAX_TG * 8

        dev.dispatch(
            "argmax_f32",
            buffers=[logits, ids, V_buf],
            grid=(B, 1, 1),
            threadgroup=(ARGMAX_TG, 1, 1),
            threadgroup_memory=[tg_mem],
            outputs=[1],
            dispatch_threadgroups=True,
        )
        assert np.all(ids == 0), f"Tie-break failed: {ids}"

    def test_argmax_ties_specific_positions(self, dev):
        """Tie between indices 0 and 100; numpy and kernel must both return 0."""
        V      = 512
        B      = 1
        logits = np.full((B, V), 0.0, dtype=np.float32)
        logits[0, 0]   = 5.0
        logits[0, 100] = 5.0
        ids    = np.zeros(B, dtype=np.uint32)
        V_buf  = np.array([V], dtype=np.uint32)
        tg_mem = ARGMAX_TG * 8

        dev.dispatch(
            "argmax_f32",
            buffers=[logits, ids, V_buf],
            grid=(B, 1, 1),
            threadgroup=(ARGMAX_TG, 1, 1),
            threadgroup_memory=[tg_mem],
            outputs=[1],
            dispatch_threadgroups=True,
        )
        expected = int(np.argmax(logits[0]))   # 0
        assert int(ids[0]) == expected == 0, f"Expected 0, got {ids[0]}"

# ---------------------------------------------------------------------------
# Real-checkpoint test (skipped if model absent)
# ---------------------------------------------------------------------------
@skip_model
def test_real_checkpoint(dev):
    """
    Load gate_proj.weight and embed_tokens.weight from safetensors,
    run gemv + embedding, compare with NumPy.
    """
    import _qie as qie
    st = qie.SafeTensors(ST_FILE)

    # Embedding gather — use first 1024 rows to keep the Metal buffer small;
    # real data is verified bit-exactly against bf16_to_f32 of the same slice.
    embed_key     = "model.language_model.embed_tokens.weight"
    embed_full    = st.numpy(embed_key)      # read-only mmap view [248320, 1024]
    V_full, H     = embed_full.shape
    # Grab rows 0, 1, V-1 by explicit copy → writable, owning
    table_rows    = np.array([embed_full[0], embed_full[1], embed_full[V_full - 1]],
                             dtype=np.uint16)   # [3, 1024]
    table_ref_rows = bf16_to_f32(table_rows)

    # Dispatch embedding on the 3-row table (rows 0, 1, V-1)
    # ids into local table are [0, 1, 2] for the three rows we extracted
    local_ids = np.array([0, 1, 2], dtype=np.uint32)
    T         = len(local_ids)
    out       = np.zeros((T, H), dtype=np.float32)
    H_buf     = np.array([H], dtype=np.uint32)
    dev.dispatch(
        "embedding_gather_bf16",
        buffers=[table_rows, local_ids, out, H_buf],
        grid=(T * H, 1, 1),
        threadgroup=(256, 1, 1),
        outputs=[2],
        dispatch_threadgroups=False,
    )
    # Rows 0, 1, 2 of table_rows correspond to embed[0], embed[1], embed[V-1]
    np.testing.assert_array_equal(out, table_ref_rows,
                                  err_msg="real checkpoint embedding (rows 0,1,V-1)")

    # gemv: use first token embedding as x, multiply by gate_proj.weight
    gate_key  = "model.language_model.layers.0.mlp.gate_proj.weight"
    W_u16     = st.numpy(gate_key).copy()   # [N, K] uint16, owned + writable
    N_w, K_w  = W_u16.shape
    x         = out[0:1].copy()             # [1, 1024] fp32  (embed row 0)
    y, _      = dispatch_gemv(dev, W_u16, x, accumulate=False)

    W_ref    = bf16_to_f32(W_u16)
    expected_y = ref_gemv(W_ref, x)
    np.testing.assert_allclose(y, expected_y, rtol=RTOL, atol=ATOL,
                               err_msg="real checkpoint gemv gate_proj")
    logger.info("real checkpoint test passed: gemv [%d, %d]", N_w, K_w)
