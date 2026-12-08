"""
tests/kernels/test_attention.py — correctness + timing tests for attention.metal.

Kernels under test
------------------
  kv_append               — write k/v into KV cache at [pos0, pos0+T)
  attention_prefill       — causal flash-style prefill with online softmax + GQA
  attention_decode_partial — split-KV partial attention over one key chunk
  attention_decode_combine — reduce partial results into final output

Tolerance rationale
-------------------
All activations and cache entries are fp32.  The online-softmax (tiled flash
attention) implementation accumulates dot products of HEAD_DIM=256 terms and
runs the softmax denominator through up to T key-steps.  With -fno-fast-math,
reassociation is disallowed, so the dominant error source is order-of-operations
difference vs. the NumPy reference (which uses standard batched matmul).

For T=2048: estimated relative error ~ T * HEAD_DIM * eps_f32 / 2 ≈ few×10^-4.
In practice the error is much smaller (the softmax weights suppress large
contributions).  We use rtol=1e-4, atol=1e-5 for all prefill cases and
rtol=5e-5, atol=1e-5 for decode (single query, fewer accumulated errors).

HF reference check
------------------
Tests in TestHFReference look for layer-3 intermediates in
  tests/ref/data/fp32/intermediates/<prefix>_layer3_q_norm_out.npy  etc.
These provide q_norm_out, k_norm_out, v_proj_out BEFORE RoPE.  Because no
pre-gate attention output file is saved by scripts/dump_reference.py (the
dump saves o_proj_out which is post gate+proj), the full end-to-end HF
comparison is skipped and we note this explicitly.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pytest

try:
    import _qie
except ImportError as exc:
    pytest.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
from tests.ref.np_qwen35 import attention_prefill as ref_attention_prefill, _softmax

_REF_DIR = os.path.join(_REPO, "tests", "ref", "data", "fp32", "intermediates")
_hf_data_available = os.path.isdir(_REF_DIR) and len(os.listdir(_REF_DIR)) > 0

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants matching Qwen3.5-0.8B
# ---------------------------------------------------------------------------
KV_HEADS   = 2
NUM_HEADS  = 8
GQA_GROUP  = 4
HEAD_DIM   = 256
SCALE      = HEAD_DIM ** -0.5

# Split-KV decode constants (must match attention.metal #defines)
CHUNK_SIZE = 1024
MAX_SPLITS = 128
KTILE      = 16

# Function constants dict for all kernel dispatches
FC = {0: KV_HEADS, 1: NUM_HEADS, 2: GQA_GROUP, 3: HEAD_DIM}

# Tolerance
RTOL_PREFILL = 1e-4
ATOL_PREFILL = 1e-5
RTOL_DECODE  = 5e-5
ATOL_DECODE  = 1e-5


def _num_splits(L: int) -> int:
    """Split-KV rule: num_splits = max(1, min(ceil(L / CHUNK_SIZE), MAX_SPLITS))."""
    return max(1, min((L + CHUNK_SIZE - 1) // CHUNK_SIZE, MAX_SPLITS))


# ---------------------------------------------------------------------------
# Dispatch helpers
# ---------------------------------------------------------------------------

def _dispatch_kv_append(
    dev, k_in: np.ndarray, v_in: np.ndarray,
    k_cache: np.ndarray, v_cache: np.ndarray,
    pos0: int, T_new: int, capacity: int,
) -> float:
    """
    Call kv_append kernel.  k_in [T, KV_HEADS, HEAD_DIM], v_in [T, KV_HEADS*HEAD_DIM].
    k_cache and v_cache are modified in-place (flat float32 buffers of size
    KV_HEADS * capacity * HEAD_DIM).
    Returns GPU time in ms.
    """
    pos0_b = np.array([pos0],     dtype=np.uint32)
    Tnew_b = np.array([T_new],    dtype=np.uint32)
    cap_b  = np.array([capacity], dtype=np.uint32)
    ms = dev.dispatch(
        "kv_append",
        buffers=[k_in.ravel().astype(np.float32),
                 v_in.ravel().astype(np.float32),
                 k_cache, v_cache,
                 pos0_b, Tnew_b, cap_b],
        grid=(T_new * KV_HEADS, 1, 1),
        threadgroup=(HEAD_DIM, 1, 1),
        constants=FC,
        outputs=[2, 3],
        dispatch_threadgroups=True,
    )
    return ms


def _dispatch_prefill(
    dev, q: np.ndarray,
    k_cache: np.ndarray, v_cache: np.ndarray,
    o_out: np.ndarray,
    pos0: int, T_new: int, capacity: int,
) -> float:
    """
    Call attention_prefill.  q [T_new, NUM_HEADS, HEAD_DIM] fp32.
    o_out [T_new, NUM_HEADS * HEAD_DIM] fp32, written in-place.
    Returns GPU time in ms.
    """
    pos0_b = np.array([pos0],     dtype=np.uint32)
    Tnew_b = np.array([T_new],    dtype=np.uint32)
    cap_b  = np.array([capacity], dtype=np.uint32)
    tg_mem = KTILE * HEAD_DIM * 4   # 16 * 256 * 4 = 16384 bytes
    ms = dev.dispatch(
        "attention_prefill",
        buffers=[q.ravel().astype(np.float32),
                 k_cache, v_cache,
                 o_out,
                 pos0_b, Tnew_b, cap_b],
        grid=(NUM_HEADS, T_new, 1),
        threadgroup=(32, 1, 1),
        constants=FC,
        threadgroup_memory=[tg_mem],
        outputs=[3],
        dispatch_threadgroups=True,
    )
    return ms


def _dispatch_decode(
    dev, q: np.ndarray,
    k_cache: np.ndarray, v_cache: np.ndarray,
    L: int, capacity: int,
) -> tuple[np.ndarray, float, float]:
    """
    Run attention_decode_partial + attention_decode_combine for T=1 decode.
    q [1, NUM_HEADS, HEAD_DIM] fp32.
    Returns (o_out [NUM_HEADS, HEAD_DIM] fp32, ms_partial, ms_combine).
    """
    ns = _num_splits(L)

    partial_max = np.full(NUM_HEADS * MAX_SPLITS, -np.inf, dtype=np.float32)
    partial_lse = np.zeros(NUM_HEADS * MAX_SPLITS,          dtype=np.float32)
    partial_out = np.zeros(NUM_HEADS * MAX_SPLITS * HEAD_DIM, dtype=np.float32)
    o_out       = np.zeros(NUM_HEADS * HEAD_DIM,              dtype=np.float32)

    L_b   = np.array([L],  dtype=np.uint32)
    ns_b  = np.array([ns], dtype=np.uint32)
    cap_b = np.array([capacity], dtype=np.uint32)
    tg_mem = KTILE * HEAD_DIM * 4

    ms_p = dev.dispatch(
        "attention_decode_partial",
        buffers=[q.ravel().astype(np.float32),
                 k_cache, v_cache,
                 partial_max, partial_lse, partial_out,
                 L_b, ns_b, cap_b],
        grid=(NUM_HEADS * ns, 1, 1),
        threadgroup=(32, 1, 1),
        constants=FC,
        threadgroup_memory=[tg_mem],
        outputs=[3, 4, 5],
        dispatch_threadgroups=True,
    )

    ns_b2 = np.array([ns], dtype=np.uint32)
    ms_c = dev.dispatch(
        "attention_decode_combine",
        buffers=[partial_max, partial_lse, partial_out, o_out, ns_b2],
        grid=(NUM_HEADS, 1, 1),
        threadgroup=(32, 1, 1),
        constants=FC,
        outputs=[3],
        dispatch_threadgroups=True,
    )

    return o_out.reshape(NUM_HEADS, HEAD_DIM), ms_p, ms_c


def _make_cache(capacity: int) -> tuple[np.ndarray, np.ndarray]:
    """Return blank (zero) k_cache and v_cache buffers [KV_HEADS*capacity*HEAD_DIM]."""
    n = KV_HEADS * capacity * HEAD_DIM
    return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)


def _fill_cache_numpy(
    k_all: np.ndarray, v_all: np.ndarray, capacity: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert k_all [KV_HEADS, L, HEAD_DIM] and v_all [KV_HEADS, L, HEAD_DIM]
    into flat cache buffers [KV_HEADS * capacity * HEAD_DIM].
    """
    KH, L, HD = k_all.shape
    k_cache, v_cache = _make_cache(capacity)
    for kh in range(KH):
        base = kh * capacity * HD
        k_cache[base:base + L * HD] = k_all[kh].ravel()
        v_cache[base:base + L * HD] = v_all[kh].ravel()
    return k_cache, v_cache


def _ref_prefill_output(
    q: np.ndarray,
    k_full: np.ndarray,
    v_full: np.ndarray,
    pos0: int,
    T: int,
) -> np.ndarray:
    """
    NumPy reference attention output for a prefill of T queries at [pos0, pos0+T)
    against k_full [KV_HEADS, pos0+T, HEAD_DIM] and v_full same.

    Returns o [T, NUM_HEADS, HEAD_DIM] fp32.
    """
    # q: [T, NUM_HEADS, HEAD_DIM] → [1, NUM_HEADS, T, HEAD_DIM]
    q_ref = q[np.newaxis].transpose(0, 2, 1, 3)   # [1, Hq, T, hd]

    # GQA-repeat k and v to match NUM_HEADS
    k_ref = np.repeat(k_full[np.newaxis], GQA_GROUP, axis=1)   # [1, Hq, L, hd]
    v_ref = np.repeat(v_full[np.newaxis], GQA_GROUP, axis=1)   # [1, Hq, L, hd]

    # Only the keys from [0, pos0+T) are valid; we slice them
    L_full = pos0 + T
    k_ref = k_ref[:, :, :L_full, :]
    v_ref = v_ref[:, :, :L_full, :]

    # attn_weights: [1, Hq, T, L_full]
    # q_ref: [1, Hq, T, hd] @ k_ref^T: [1, Hq, hd, L_full]
    scores = np.matmul(
        q_ref.astype(np.float32),
        k_ref.astype(np.float32).transpose(0, 1, 3, 2),
    ) * SCALE   # [1, Hq, T, L_full]

    # Apply causal mask: query at position (pos0 + t) can attend to keys [0, pos0+t]
    # For the [1, Hq, T, L_full] scores matrix, scores[0, h, t, j] is masked if j > pos0+t
    for t_idx in range(T):
        future_start = pos0 + t_idx + 1
        if future_start < L_full:
            scores[:, :, t_idx, future_start:] = -np.inf

    weights = _softmax(scores, axis=-1)   # fp32
    o = np.matmul(weights, v_ref.astype(np.float32))   # [1, Hq, T, hd]
    return o[0].transpose(1, 0, 2)   # [T, Hq, hd]


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dev():
    return _qie.Device()


# ===========================================================================
# TestKvAppend
# ===========================================================================

class TestKvAppend:
    def test_kv_append_placement_simple(self, dev):
        """Write T=3 tokens at pos0=0; verify exact cache placement."""
        T, capacity = 3, 16
        rng = np.random.default_rng(1)
        k_in = rng.standard_normal((T, KV_HEADS, HEAD_DIM)).astype(np.float32)
        v_in = rng.standard_normal((T, KV_HEADS * HEAD_DIM)).astype(np.float32)
        k_cache, v_cache = _make_cache(capacity)

        _dispatch_kv_append(dev, k_in, v_in, k_cache, v_cache, pos0=0, T_new=T, capacity=capacity)

        # Verify: k_cache[kv_h, t, d] == k_in[t, kv_h, d]
        for kh in range(KV_HEADS):
            for t in range(T):
                offset = kh * capacity * HEAD_DIM + t * HEAD_DIM
                np.testing.assert_array_equal(
                    k_cache[offset:offset + HEAD_DIM],
                    k_in[t, kh, :],
                    err_msg=f"k_cache mismatch at kh={kh} t={t}",
                )
                v_expected = v_in[t, kh * HEAD_DIM:(kh + 1) * HEAD_DIM]
                np.testing.assert_array_equal(
                    v_cache[offset:offset + HEAD_DIM],
                    v_expected,
                    err_msg=f"v_cache mismatch at kh={kh} t={t}",
                )

    def test_kv_append_offset_pos0(self, dev):
        """Write T=2 tokens at pos0=5; positions 0-4 must remain zero."""
        T, capacity = 2, 16
        pos0 = 5
        rng = np.random.default_rng(2)
        k_in = rng.standard_normal((T, KV_HEADS, HEAD_DIM)).astype(np.float32)
        v_in = rng.standard_normal((T, KV_HEADS * HEAD_DIM)).astype(np.float32)
        k_cache, v_cache = _make_cache(capacity)

        _dispatch_kv_append(dev, k_in, v_in, k_cache, v_cache, pos0=pos0, T_new=T, capacity=capacity)

        # Positions 0-4 should still be zero
        for kh in range(KV_HEADS):
            for t in range(pos0):
                offset = kh * capacity * HEAD_DIM + t * HEAD_DIM
                np.testing.assert_array_equal(
                    k_cache[offset:offset + HEAD_DIM], 0.0,
                    err_msg=f"Position {t} < pos0 was written (k)",
                )
        # Positions pos0, pos0+1 should match k_in
        for kh in range(KV_HEADS):
            for t in range(T):
                offset = kh * capacity * HEAD_DIM + (pos0 + t) * HEAD_DIM
                np.testing.assert_array_equal(
                    k_cache[offset:offset + HEAD_DIM],
                    k_in[t, kh, :],
                    err_msg=f"k_cache mismatch at pos={pos0+t}",
                )

    def test_kv_append_does_not_overwrite_adjacent(self, dev):
        """
        Write at pos0=0, T=1; then write at pos0=1, T=1.
        First write must survive the second.
        """
        capacity = 8
        rng = np.random.default_rng(3)
        k0 = rng.standard_normal((1, KV_HEADS, HEAD_DIM)).astype(np.float32)
        v0 = rng.standard_normal((1, KV_HEADS * HEAD_DIM)).astype(np.float32)
        k1 = rng.standard_normal((1, KV_HEADS, HEAD_DIM)).astype(np.float32)
        v1 = rng.standard_normal((1, KV_HEADS * HEAD_DIM)).astype(np.float32)

        k_cache, v_cache = _make_cache(capacity)
        _dispatch_kv_append(dev, k0, v0, k_cache, v_cache, pos0=0, T_new=1, capacity=capacity)
        _dispatch_kv_append(dev, k1, v1, k_cache, v_cache, pos0=1, T_new=1, capacity=capacity)

        for kh in range(KV_HEADS):
            o0 = kh * capacity * HEAD_DIM
            o1 = kh * capacity * HEAD_DIM + HEAD_DIM
            np.testing.assert_array_equal(k_cache[o0:o0 + HEAD_DIM], k0[0, kh, :],
                                          err_msg="pos0 k was overwritten")
            np.testing.assert_array_equal(k_cache[o1:o1 + HEAD_DIM], k1[0, kh, :],
                                          err_msg="pos1 k is wrong")


# ===========================================================================
# TestAttentionPrefill
# ===========================================================================

class TestAttentionPrefill:
    @pytest.mark.parametrize("T,pos0", [
        (1,    0),
        (7,    0),
        (64,   0),
        (300,  0),
        (1,   37),
        (7,   37),
        (64,  37),
        (1, 1000),
        (64, 1000),
        (2048, 0),
    ])
    def test_prefill_correctness(self, dev, T, pos0):
        """
        attention_prefill vs NumPy reference.
        Strategy:
          1. Fill cache with pos0 "past" keys + T "current" keys.
          2. Run the kernel for T queries against the full cache.
          3. Compare with the NumPy reference on the same data.
        """
        L_full = pos0 + T
        capacity = max(L_full + 16, 32)
        rng = np.random.default_rng(seed=(T * 10007 + pos0 * 97 + 13))

        q  = rng.standard_normal((T, NUM_HEADS, HEAD_DIM)).astype(np.float32)
        # k_full [KV_HEADS, L_full, HEAD_DIM], v_full same
        k_full = rng.standard_normal((KV_HEADS, L_full, HEAD_DIM)).astype(np.float32)
        v_full = rng.standard_normal((KV_HEADS, L_full, HEAD_DIM)).astype(np.float32)

        # Build cache
        k_cache, v_cache = _fill_cache_numpy(k_full, v_full, capacity)

        # Run kernel
        o_out = np.zeros((T, NUM_HEADS * HEAD_DIM), dtype=np.float32)
        _dispatch_prefill(dev, q, k_cache, v_cache, o_out, pos0=pos0, T_new=T, capacity=capacity)

        # Reference
        o_ref = _ref_prefill_output(q, k_full, v_full, pos0, T)
        # o_ref: [T, NUM_HEADS, HEAD_DIM], o_out: [T, NUM_HEADS*HEAD_DIM]
        o_ref_flat = o_ref.reshape(T, NUM_HEADS * HEAD_DIM)

        np.testing.assert_allclose(
            o_out, o_ref_flat,
            rtol=RTOL_PREFILL, atol=ATOL_PREFILL,
            err_msg=f"prefill T={T} pos0={pos0}",
        )

    def test_prefill_T1_matches_decode(self, dev):
        """T=1 prefill and T=1 decode must produce the same output for the same query."""
        L = 64
        capacity = 128
        rng = np.random.default_rng(42)
        q       = rng.standard_normal((1, NUM_HEADS, HEAD_DIM)).astype(np.float32)
        k_full  = rng.standard_normal((KV_HEADS, L, HEAD_DIM)).astype(np.float32)
        v_full  = rng.standard_normal((KV_HEADS, L, HEAD_DIM)).astype(np.float32)

        k_cache, v_cache = _fill_cache_numpy(k_full, v_full, capacity)

        # Prefill (T=1, pos0 = L-1; query attends to all L keys)
        o_prefill = np.zeros((1, NUM_HEADS * HEAD_DIM), dtype=np.float32)
        _dispatch_prefill(dev, q, k_cache, v_cache, o_prefill, pos0=L - 1, T_new=1, capacity=capacity)

        # Decode (all L keys in cache, L keys total)
        o_decode, _, _ = _dispatch_decode(dev, q, k_cache, v_cache, L=L, capacity=capacity)

        np.testing.assert_allclose(
            o_prefill.reshape(NUM_HEADS, HEAD_DIM), o_decode,
            rtol=RTOL_PREFILL, atol=ATOL_PREFILL,
            err_msg="T=1 prefill vs decode mismatch",
        )


# ===========================================================================
# TestAttentionDecode
# ===========================================================================

class TestAttentionDecode:
    @pytest.mark.parametrize("L", [1, 17, 1024, 8191, 32768])
    def test_decode_correctness(self, dev, L):
        """
        attention_decode_partial + attention_decode_combine vs NumPy reference.
        The decode query attends to all L keys in the cache.
        """
        capacity = max(L + 16, 32)
        rng = np.random.default_rng(seed=(L * 7 + 99))

        q      = rng.standard_normal((1, NUM_HEADS, HEAD_DIM)).astype(np.float32)
        k_full = rng.standard_normal((KV_HEADS, L, HEAD_DIM)).astype(np.float32)
        v_full = rng.standard_normal((KV_HEADS, L, HEAD_DIM)).astype(np.float32)

        k_cache, v_cache = _fill_cache_numpy(k_full, v_full, capacity)
        o_gpu, _, _ = _dispatch_decode(dev, q, k_cache, v_cache, L=L, capacity=capacity)

        # Reference: single query against all L keys (no causal mask needed for decode)
        q_ref = q[np.newaxis].transpose(0, 2, 1, 3)   # [1, Hq, 1, hd]
        k_ref = np.repeat(k_full[np.newaxis], GQA_GROUP, axis=1)   # [1, Hq, L, hd]
        v_ref = np.repeat(v_full[np.newaxis], GQA_GROUP, axis=1)
        scores = np.matmul(
            q_ref.astype(np.float32),
            k_ref.astype(np.float32).transpose(0, 1, 3, 2),
        ) * SCALE   # [1, Hq, 1, L]
        weights = _softmax(scores, axis=-1)
        o_ref = np.matmul(weights, v_ref.astype(np.float32))  # [1, Hq, 1, hd]
        o_ref = o_ref[0, :, 0, :]   # [Hq, hd]

        np.testing.assert_allclose(
            o_gpu, o_ref,
            rtol=RTOL_DECODE, atol=ATOL_DECODE,
            err_msg=f"decode L={L}",
        )

    def test_decode_split_count(self):
        """Verify split count rule (no GPU needed — pure Python)."""
        assert _num_splits(1)      == 1
        assert _num_splits(17)     == 1
        assert _num_splits(1024)   == 1
        assert _num_splits(1025)   == 2
        assert _num_splits(4096)   == 4
        assert _num_splits(8191)   == 8
        assert _num_splits(32768)  == 32
        assert _num_splits(131072) == MAX_SPLITS   # capped

    def test_decode_L1(self, dev):
        """Degenerate case: exactly one key in the cache (L=1)."""
        capacity = 8
        rng = np.random.default_rng(7)
        q      = rng.standard_normal((1, NUM_HEADS, HEAD_DIM)).astype(np.float32)
        k_full = rng.standard_normal((KV_HEADS, 1, HEAD_DIM)).astype(np.float32)
        v_full = rng.standard_normal((KV_HEADS, 1, HEAD_DIM)).astype(np.float32)

        k_cache, v_cache = _fill_cache_numpy(k_full, v_full, capacity)
        o_gpu, _, _ = _dispatch_decode(dev, q, k_cache, v_cache, L=1, capacity=capacity)

        # With L=1 the softmax weight is 1.0 → output equals v[kv_h] for each head
        for h in range(NUM_HEADS):
            kh = h // GQA_GROUP
            np.testing.assert_allclose(
                o_gpu[h], v_full[kh, 0, :],
                rtol=1e-6, atol=1e-6,
                err_msg=f"L=1 decode: head {h} should equal v[kh={kh}, 0]",
            )


# ===========================================================================
# TestHFReference
# ===========================================================================

@pytest.mark.skipif(
    not _hf_data_available,
    reason="HF reference intermediates not found in tests/ref/data/fp32/intermediates/",
)
class TestHFReference:
    """
    Compare Metal kernels against HF-generated layer-3 (full-attention) data.

    Available files (from scripts/dump_reference.py):
      <prefix>_layer3_q_norm_out.npy    [B, T, NUM_HEADS, HEAD_DIM]
      <prefix>_layer3_k_norm_out.npy    [B, T, KV_HEADS, HEAD_DIM]
      <prefix>_layer3_v_proj_out.npy    [B, T, KV_HEADS * HEAD_DIM]

    These are BEFORE RoPE.  The dump does not save a pre-gate attention
    output tensor, so a full end-to-end comparison against HF is not
    possible from these files.  Instead we verify:
      - kv_append places the data in the cache exactly as expected.
      - attention_prefill (with pos0=0, no RoPE) matches a NumPy reference
        computed from the same q/k/v inputs.
    """

    _PREFIXES = ["short_chat", "code", "math", "chinese"]

    def _load(self, prefix, suffix):
        path = os.path.join(_REF_DIR, f"{prefix}_layer3_{suffix}.npy")
        if not os.path.exists(path):
            pytest.skip(f"File not found: {path}")
        return np.load(path)

    @pytest.mark.parametrize("prefix", _PREFIXES)
    def test_hf_kv_append_roundtrip(self, dev, prefix):
        """
        Write HF k_norm_out and v_proj_out into cache via kv_append, read back
        with numpy, and verify bit-exact roundtrip.
        """
        k_norm = self._load(prefix, "k_norm_out")   # [1, T, KV_HEADS, HEAD_DIM]
        v_proj = self._load(prefix, "v_proj_out")   # [1, T, KV_HEADS * HEAD_DIM]

        B, T, KH, HD = k_norm.shape
        assert B == 1 and KH == KV_HEADS and HD == HEAD_DIM

        k_in  = k_norm[0].astype(np.float32)   # [T, KV_HEADS, HEAD_DIM]
        v_in  = v_proj[0].astype(np.float32)   # [T, KV_HEADS * HEAD_DIM]

        capacity = T + 16
        k_cache, v_cache = _make_cache(capacity)
        _dispatch_kv_append(dev, k_in, v_in, k_cache, v_cache, pos0=0, T_new=T, capacity=capacity)

        # Read back and compare
        for kh in range(KV_HEADS):
            for t in range(T):
                offset = kh * capacity * HEAD_DIM + t * HEAD_DIM
                np.testing.assert_array_equal(
                    k_cache[offset:offset + HEAD_DIM],
                    k_in[t, kh, :],
                    err_msg=f"[{prefix}] k_cache mismatch at kh={kh} t={t}",
                )
                v_expected = v_in[t, kh * HEAD_DIM:(kh + 1) * HEAD_DIM]
                np.testing.assert_array_equal(
                    v_cache[offset:offset + HEAD_DIM],
                    v_expected,
                    err_msg=f"[{prefix}] v_cache mismatch at kh={kh} t={t}",
                )

    @pytest.mark.parametrize("prefix", _PREFIXES)
    def test_hf_prefill_vs_numpy(self, dev, prefix):
        """
        Run attention_prefill on HF q/k/v (pre-RoPE, pos0=0) and compare
        against NumPy reference on the same inputs.
        Note: results will NOT match HF output because RoPE has not been applied.
        This test only validates the kernel arithmetic, not end-to-end HF parity.
        """
        q_norm = self._load(prefix, "q_norm_out")   # [1, T, NUM_HEADS, HEAD_DIM]
        k_norm = self._load(prefix, "k_norm_out")   # [1, T, KV_HEADS, HEAD_DIM]
        v_proj = self._load(prefix, "v_proj_out")   # [1, T, KV_HEADS * HEAD_DIM]

        B, T, NH, HD = q_norm.shape
        assert B == 1 and NH == NUM_HEADS and HD == HEAD_DIM

        q_in = q_norm[0].astype(np.float32)   # [T, NUM_HEADS, HEAD_DIM]
        k_in = k_norm[0].astype(np.float32)   # [T, KV_HEADS, HEAD_DIM]
        v_in = v_proj[0].astype(np.float32)   # [T, KV_HEADS * HEAD_DIM]

        capacity = T + 16

        # Build cache
        k_full = k_in.transpose(1, 0, 2)   # [KV_HEADS, T, HEAD_DIM]
        v_flat = v_in.reshape(T, KV_HEADS, HEAD_DIM).transpose(1, 0, 2)  # [KV_HEADS, T, HEAD_DIM]

        k_cache, v_cache = _fill_cache_numpy(k_full, v_flat, capacity)

        # Kernel
        o_out = np.zeros((T, NUM_HEADS * HEAD_DIM), dtype=np.float32)
        _dispatch_prefill(dev, q_in, k_cache, v_cache, o_out, pos0=0, T_new=T, capacity=capacity)

        # NumPy reference
        o_ref = _ref_prefill_output(q_in, k_full, v_flat, pos0=0, T=T)
        o_ref_flat = o_ref.reshape(T, NUM_HEADS * HEAD_DIM)

        np.testing.assert_allclose(
            o_out, o_ref_flat,
            rtol=RTOL_PREFILL, atol=ATOL_PREFILL,
            err_msg=f"[{prefix}] HF prefill vs numpy mismatch (pre-RoPE)",
        )
        logger.info("[%s] HF prefill check passed: T=%d, max_abs_err=%.2e",
                    prefix, T, float(np.max(np.abs(o_out - o_ref_flat))))


# ===========================================================================
# Timing
# ===========================================================================

class TestTiming:
    """Log GPU milliseconds for prefill (T=2048) and decode (L={4096,32768}).
    No pass/fail threshold — these are informational."""

    def _best_of(self, fn, n=5):
        times = [fn() for _ in range(n)]
        return min(times)

    def test_prefill_T2048_timing(self, dev):
        T = 2048
        capacity = T + 16
        rng = np.random.default_rng(55)
        q      = rng.standard_normal((T, NUM_HEADS, HEAD_DIM)).astype(np.float32)
        k_full = rng.standard_normal((KV_HEADS, T, HEAD_DIM)).astype(np.float32)
        v_full = rng.standard_normal((KV_HEADS, T, HEAD_DIM)).astype(np.float32)
        k_cache, v_cache = _fill_cache_numpy(k_full, v_full, capacity)
        o_out = np.zeros((T, NUM_HEADS * HEAD_DIM), dtype=np.float32)

        # Warm-up
        _dispatch_prefill(dev, q, k_cache, v_cache, o_out, pos0=0, T_new=T, capacity=capacity)

        best_ms = self._best_of(
            lambda: _dispatch_prefill(dev, q, k_cache, v_cache, o_out, pos0=0, T_new=T, capacity=capacity)
        )
        logger.info("attention_prefill T=2048: %.3f ms (best of 5)", best_ms)

    @pytest.mark.parametrize("L", [4096, 32768])
    def test_decode_timing(self, dev, L):
        capacity = L + 16
        rng = np.random.default_rng(66)
        q      = rng.standard_normal((1, NUM_HEADS, HEAD_DIM)).astype(np.float32)
        k_full = rng.standard_normal((KV_HEADS, L, HEAD_DIM)).astype(np.float32)
        v_full = rng.standard_normal((KV_HEADS, L, HEAD_DIM)).astype(np.float32)
        k_cache, v_cache = _fill_cache_numpy(k_full, v_full, capacity)

        # Warm-up
        _dispatch_decode(dev, q, k_cache, v_cache, L=L, capacity=capacity)

        best_ms_total = self._best_of(
            lambda: sum(_dispatch_decode(dev, q, k_cache, v_cache, L=L, capacity=capacity)[1:])
        )
        logger.info("attention_decode L=%d: %.3f ms total (best of 5)", L, best_ms_total)
