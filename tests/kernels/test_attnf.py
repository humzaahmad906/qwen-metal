"""
tests/kernels/test_attnf.py — correctness + timing for attnf_* kernels.

Kernels under test
------------------
  attnf_qkv_prep        — fused q/k-norm + M-RoPE + KV-cache append (T>=1)
  attnf_decode          — GQA-aware split-KV partial attention
  attnf_decode_combine  — partial reduction + sigmoid gate
  attnf_prefill         — flash-attention prefill (attnf_prefill.metal)

Tolerance rationale
-------------------
fp32 KV: same error sources as v0 (online softmax, HEAD_DIM=256 dot products).
bf16 KV: q/k/v values are rounded once to bf16; reference rounds identically.
  rtol_prefill=1e-4, atol_prefill=1e-5
  rtol_decode =5e-5, atol_decode =1e-5
  rtol_bf16kv =2e-3, atol_bf16kv =1e-4  (one bf16 round-trip ≈ 1/256 error)

Multi-query decode
------------------
Bitwise equality against Q separate single-query runs (same kernel, same
split-rule, same reduction order).  Tested for Q in {2, 4} and both KV dtypes.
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
    pytest.exit(f"Cannot import _qie — build first: PYTHONPATH=build\n{exc}")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

from tests.ref.np_qwen35 import (
    build_inv_freq, mrope_frequencies, apply_mrope, rms_norm, _softmax,
    AttnConfig,
)
from python.qie.bf16 import f32_to_bf16, bf16_to_f32

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (Qwen3.5-0.8B full-attention layers)
# ---------------------------------------------------------------------------
HQ       = 8
HK       = 2
GQA      = 4
HD       = 256
ROT      = 64
SCALE    = HD ** -0.5
ROW_STRIDE = HQ * HD * 2 + HK * HD * 2   # = 5120
INV_FREQ = build_inv_freq(rope_theta=1e7, rotary_dim=ROT)   # [32] fp32

# attnf_* function constants (FC indices 20-26)
def _fc(kv_bf16: bool = False) -> dict:
    return {20: kv_bf16, 21: HQ, 22: HK, 23: GQA, 24: HD, 25: ROT, 26: 1e-6}

# Split-KV constants for attnf_decode
ATTNF_CHUNK     = 256
ATTNF_MAX_SPLITS = 128
ATTNF_KTILE     = 16

# Tolerances
RTOL_PREFILL = 1e-4;  ATOL_PREFILL = 1e-5
RTOL_DECODE  = 5e-5;  ATOL_DECODE  = 1e-5
RTOL_BF16KV  = 2e-3;  ATOL_BF16KV  = 1e-4


# ---------------------------------------------------------------------------
# KV cache helpers
# ---------------------------------------------------------------------------

def _kv_offset(kv_h: int, pos: int, d: int, capacity: int) -> int:
    return kv_h * capacity * HD + pos * HD + d

def _make_kv_cache(capacity: int, bf16: bool = False):
    """Return blank k_cache and v_cache buffers."""
    n = HK * capacity * HD
    if bf16:
        return np.zeros(n, dtype=np.uint16), np.zeros(n, dtype=np.uint16)
    return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

def _fill_kv_cache(k_hld: np.ndarray, v_hld: np.ndarray,
                   capacity: int, bf16: bool = False):
    """k_hld [HK, L, HD], v_hld same → flat cache buffers."""
    n = HK * capacity * HD
    k_buf = np.zeros(n, dtype=np.uint16 if bf16 else np.float32)
    v_buf = np.zeros(n, dtype=np.uint16 if bf16 else np.float32)
    for kh in range(HK):
        base = kh * capacity * HD
        kv = k_hld[kh].ravel()
        vv = v_hld[kh].ravel()
        L = k_hld.shape[1]
        if bf16:
            k_buf[base:base + L * HD] = f32_to_bf16(kv.astype(np.float32))
            v_buf[base:base + L * HD] = f32_to_bf16(vv.astype(np.float32))
        else:
            k_buf[base:base + L * HD] = kv.astype(np.float32)
            v_buf[base:base + L * HD] = vv.astype(np.float32)
    return k_buf, v_buf

def _read_kv_cache(buf: np.ndarray, capacity: int, L: int, bf16: bool) -> np.ndarray:
    """Read [HK, L, HD] from flat cache."""
    out = np.zeros((HK, L, HD), dtype=np.float32)
    for kh in range(HK):
        base = kh * capacity * HD
        raw = buf[base:base + L * HD]
        if bf16:
            out[kh] = bf16_to_f32(raw.view(np.uint16)).reshape(L, HD)
        else:
            out[kh] = raw.reshape(L, HD)
    return out

def _num_splits_f(L: int) -> int:
    return max(1, min((L + ATTNF_CHUNK - 1) // ATTNF_CHUNK, ATTNF_MAX_SPLITS))


# ---------------------------------------------------------------------------
# Reference: attnf_qkv_prep in numpy
# ---------------------------------------------------------------------------

def _build_qkv_proj(T: int, rng) -> tuple:
    """Build a random qkv_proj [T, 5120] and return it plus the extracted
    q[T,HQ,HD], gate[T,HQ*HD], k[T,HK,HD], v[T,HK,HD] components."""
    qkv = rng.standard_normal((T, ROW_STRIDE)).astype(np.float32)
    q_raw   = np.zeros((T, HQ, HD), dtype=np.float32)
    gate_raw = np.zeros((T, HQ * HD), dtype=np.float32)
    k_raw   = np.zeros((T, HK, HD), dtype=np.float32)
    v_raw   = np.zeros((T, HK, HD), dtype=np.float32)
    for t in range(T):
        for h in range(HQ):
            q_raw[t, h, :]         = qkv[t, h * HD * 2 : h * HD * 2 + HD]
            gate_raw[t, h * HD:(h+1)*HD] = qkv[t, h*HD*2+HD : h*HD*2+2*HD]
        for kh in range(HK):
            k_raw[t, kh, :] = qkv[t, HQ*HD*2 + kh*HD : HQ*HD*2 + (kh+1)*HD]
            v_raw[t, kh, :] = qkv[t, HQ*HD*2+HK*HD + kh*HD : HQ*HD*2+HK*HD+(kh+1)*HD]
    return qkv, q_raw, gate_raw, k_raw, v_raw


def _ref_qkv_prep(qkv: np.ndarray, q_norm_w: np.ndarray, k_norm_w: np.ndarray,
                  pos_ids: np.ndarray, pos0: int, capacity: int):
    """Numpy reference for attnf_qkv_prep.
    pos_ids: [3, T] int32
    Returns q_out [T,HQ,HD], gate_out [T,HQ*HD], k_cache_fp32, v_cache_fp32 flat.
    """
    T = qkv.shape[0]
    q_raw   = np.zeros((T, HQ, HD), dtype=np.float32)
    gate_raw = np.zeros((T, HQ * HD), dtype=np.float32)
    k_raw   = np.zeros((T, HK, HD), dtype=np.float32)
    v_raw   = np.zeros((T, HK, HD), dtype=np.float32)
    for t in range(T):
        for h in range(HQ):
            q_raw[t, h, :]               = qkv[t, h*HD*2 : h*HD*2+HD]
            gate_raw[t, h*HD:(h+1)*HD]   = qkv[t, h*HD*2+HD : h*HD*2+2*HD]
        for kh in range(HK):
            k_raw[t, kh, :] = qkv[t, HQ*HD*2+kh*HD : HQ*HD*2+(kh+1)*HD]
            v_raw[t, kh, :] = qkv[t, HQ*HD*2+HK*HD+kh*HD : HQ*HD*2+HK*HD+(kh+1)*HD]

    # q rms norm per head: flatten [T,HQ,HD] → [T*HQ, HD]
    q_flat = q_raw.reshape(T * HQ, HD)
    q_normed = rms_norm(q_flat, q_norm_w, eps=1e-6).reshape(T, HQ, HD)

    # k rms norm per kv-head: flatten [T,HK,HD] → [T*HK, HD]
    k_flat = k_raw.reshape(T * HK, HD)
    k_normed = rms_norm(k_flat, k_norm_w, eps=1e-6).reshape(T, HK, HD)

    # M-RoPE: apply_mrope needs [B,H,T,HD] → transpose
    # pos_ids [3,T] → [3, 1, T]
    pos_ids_3bT = pos_ids[:, np.newaxis, :]  # [3, 1, T]
    cos, sin = mrope_frequencies(pos_ids_3bT.astype(np.float32), INV_FREQ)
    # cos [1, T, 64]

    q_bt = q_normed.transpose(1, 0, 2)[np.newaxis]  # [1, HQ, T, HD]
    k_bt = k_normed.transpose(1, 0, 2)[np.newaxis]  # [1, HK, T, HD]
    q_rope, k_rope = apply_mrope(q_bt, k_bt, cos, sin, ROT)
    q_out   = q_rope[0].transpose(1, 0, 2)  # [T, HQ, HD]
    k_out   = k_rope[0].transpose(1, 0, 2)  # [T, HK, HD]

    # Build KV cache (fp32 flat)
    k_cache = np.zeros(HK * capacity * HD, dtype=np.float32)
    v_cache = np.zeros(HK * capacity * HD, dtype=np.float32)
    for t in range(T):
        for kh in range(HK):
            idx = kv_offset_np(kh, pos0 + t, capacity)
            k_cache[idx:idx+HD] = k_out[t, kh]
            v_cache[idx:idx+HD] = v_raw[t, kh]

    return q_out, gate_raw, k_cache, v_cache


def kv_offset_np(kv_h: int, pos: int, capacity: int) -> int:
    return kv_h * capacity * HD + pos * HD


# ---------------------------------------------------------------------------
# Dispatch helper: attnf_qkv_prep
# ---------------------------------------------------------------------------

def _dispatch_qkv_prep(dev, qkv: np.ndarray, q_norm_w_bf16: np.ndarray,
                        k_norm_w_bf16: np.ndarray, pos_ids: np.ndarray,
                        pos0: int, capacity: int, bf16: bool = False):
    """
    qkv [T, 5120] fp32
    q_norm_w_bf16 [HD] uint16, k_norm_w_bf16 [HD] uint16
    pos_ids [3, T] int32 (all channels)
    Returns q_out [T,HQ,HD], gate_out [T,HQ*HD], k_cache, v_cache (fp32 or uint16).
    """
    T = qkv.shape[0]
    q_out   = np.zeros((T, HQ, HD), dtype=np.float32)
    gate_out = np.zeros((T, HQ * HD), dtype=np.float32)
    cache_dtype = np.uint16 if bf16 else np.float32
    k_cache = np.zeros(HK * capacity * HD, dtype=cache_dtype)
    v_cache = np.zeros(HK * capacity * HD, dtype=cache_dtype)

    pos_ids_flat = pos_ids.ravel().astype(np.int32)   # [3*T]
    pos0_b   = np.array([pos0],     dtype=np.uint32)
    Tnew_b   = np.array([T],        dtype=np.uint32)
    cap_b    = np.array([capacity], dtype=np.uint32)

    dev.dispatch(
        "attnf_qkv_prep",
        buffers=[
            qkv.ravel().astype(np.float32),   # 0
            q_norm_w_bf16,                      # 1
            k_norm_w_bf16,                      # 2
            pos_ids_flat,                       # 3
            INV_FREQ,                           # 4
            q_out.ravel(),                      # 5
            gate_out.ravel(),                   # 6
            k_cache,                            # 7
            v_cache,                            # 8
            Tnew_b, pos0_b, cap_b,              # 9, 10, 11
        ],
        grid=(T, HQ + HK, 1),
        threadgroup=(32, 1, 1),
        constants=_fc(bf16),
        outputs=[5, 6, 7, 8],
        dispatch_threadgroups=True,
    )
    return q_out, gate_out, k_cache, v_cache


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dev():
    return _qie.Device()


# ===========================================================================
# TestAttnfQkvPrep
# ===========================================================================

class TestAttnfQkvPrep:
    """Correctness tests for attnf_qkv_prep."""

    @pytest.mark.parametrize("T,pos0", [
        (1, 0), (7, 0), (1, 37), (7, 100000), (13, 1000),
    ])
    def test_qkv_prep_fp32_kv(self, dev, T, pos0):
        """q/k-norm + rope + KV cache write match numpy ref (fp32 KV)."""
        rng = np.random.default_rng(T * 997 + pos0 * 13 + 7)
        qkv = rng.standard_normal((T, ROW_STRIDE)).astype(np.float32)
        # Norm weights as bf16 (zero-init → 0 → 1+w=1); use small random for variety
        q_norm_w_f32 = rng.standard_normal(HD).astype(np.float32) * 0.02
        k_norm_w_f32 = rng.standard_normal(HD).astype(np.float32) * 0.02
        q_norm_w_bf16 = f32_to_bf16(q_norm_w_f32)
        k_norm_w_bf16 = f32_to_bf16(k_norm_w_f32)
        # pos_ids [3, T]: all same for text-only
        pos_ids = np.tile(np.arange(pos0, pos0 + T, dtype=np.int32), (3, 1))
        capacity = max(T + pos0 + 16, 32)

        q_gpu, gate_gpu, k_cache_gpu, v_cache_gpu = _dispatch_qkv_prep(
            dev, qkv, q_norm_w_bf16, k_norm_w_bf16, pos_ids, pos0, capacity,
            bf16=False,
        )

        # Numpy reference — norm weights as fp32 (bf16 round-trip already in q_norm_w_f32)
        q_norm_w_ref = bf16_to_f32(q_norm_w_bf16)
        k_norm_w_ref = bf16_to_f32(k_norm_w_bf16)
        q_ref, gate_ref, k_cache_ref, v_cache_ref = _ref_qkv_prep(
            qkv, q_norm_w_ref, k_norm_w_ref, pos_ids, pos0, capacity,
        )

        np.testing.assert_allclose(q_gpu, q_ref,       rtol=1e-5, atol=1e-6,
                                   err_msg=f"q_out T={T} pos0={pos0}")
        np.testing.assert_allclose(gate_gpu, gate_ref, rtol=1e-6, atol=1e-7,
                                   err_msg=f"gate_out T={T} pos0={pos0}")
        np.testing.assert_allclose(k_cache_gpu, k_cache_ref, rtol=1e-5, atol=1e-6,
                                   err_msg=f"k_cache T={T} pos0={pos0}")
        np.testing.assert_allclose(v_cache_gpu, v_cache_ref, rtol=1e-6, atol=1e-7,
                                   err_msg=f"v_cache T={T} pos0={pos0}")

    @pytest.mark.parametrize("T,pos0", [(1, 0), (7, 100000)])
    def test_qkv_prep_bf16_kv(self, dev, T, pos0):
        """With KV_BF16=True, cache bytes equal bf16 round of reference values."""
        rng = np.random.default_rng(T * 1009 + pos0 + 42)
        qkv = rng.standard_normal((T, ROW_STRIDE)).astype(np.float32)
        q_norm_w_bf16 = f32_to_bf16(rng.standard_normal(HD).astype(np.float32) * 0.02)
        k_norm_w_bf16 = f32_to_bf16(rng.standard_normal(HD).astype(np.float32) * 0.02)
        pos_ids = np.tile(np.arange(pos0, pos0 + T, dtype=np.int32), (3, 1))
        capacity = max(T + pos0 + 16, 32)

        _, _, k_cache_gpu_bf16, v_cache_gpu_bf16 = _dispatch_qkv_prep(
            dev, qkv, q_norm_w_bf16, k_norm_w_bf16, pos_ids, pos0, capacity,
            bf16=True,
        )

        # Reference: same fp32 ref but round k to bf16
        q_norm_w_ref = bf16_to_f32(q_norm_w_bf16)
        k_norm_w_ref = bf16_to_f32(k_norm_w_bf16)
        _, _, k_ref_fp32, v_ref_fp32 = _ref_qkv_prep(
            qkv, q_norm_w_ref, k_norm_w_ref, pos_ids, pos0, capacity,
        )
        k_ref_bf16 = f32_to_bf16(k_ref_fp32)
        v_ref_bf16 = f32_to_bf16(v_ref_fp32)

        np.testing.assert_array_equal(
            k_cache_gpu_bf16.view(np.uint16), k_ref_bf16,
            err_msg=f"bf16 k_cache T={T} pos0={pos0}",
        )
        np.testing.assert_array_equal(
            v_cache_gpu_bf16.view(np.uint16), v_ref_bf16,
            err_msg=f"bf16 v_cache T={T} pos0={pos0}",
        )

    def test_qkv_prep_vision_pos(self, dev):
        """Vision-style: distinct T/H/W rows in pos_ids (pos0=0, T=3)."""
        T, pos0 = 3, 0
        rng = np.random.default_rng(555)
        qkv = rng.standard_normal((T, ROW_STRIDE)).astype(np.float32)
        q_norm_w_bf16 = f32_to_bf16(np.zeros(HD, dtype=np.float32))
        k_norm_w_bf16 = f32_to_bf16(np.zeros(HD, dtype=np.float32))
        # Vision pos_ids: T,H,W channels have different positions
        pos_ids = np.array([
            [10, 11, 12],   # T channel
            [5,  6,  7],    # H channel
            [0,  1,  2],    # W channel
        ], dtype=np.int32)  # [3, 3]
        capacity = 32

        q_gpu, _, k_cache_gpu, _ = _dispatch_qkv_prep(
            dev, qkv, q_norm_w_bf16, k_norm_w_bf16, pos_ids, pos0, capacity,
            bf16=False,
        )

        q_norm_w_ref = bf16_to_f32(q_norm_w_bf16)
        k_norm_w_ref = bf16_to_f32(k_norm_w_bf16)
        q_ref, _, k_cache_ref, _ = _ref_qkv_prep(
            qkv, q_norm_w_ref, k_norm_w_ref, pos_ids, pos0, capacity,
        )

        np.testing.assert_allclose(q_gpu, q_ref, rtol=1e-5, atol=1e-6,
                                   err_msg="vision pos q_out mismatch")
        np.testing.assert_allclose(k_cache_gpu, k_cache_ref, rtol=1e-5, atol=1e-6,
                                   err_msg="vision pos k_cache mismatch")


# ---------------------------------------------------------------------------
# Dispatch helpers: attnf_decode + attnf_decode_combine
# ---------------------------------------------------------------------------

def _max_splits_f(L_max: int) -> int:
    return max(1, min((L_max + ATTNF_CHUNK - 1) // ATTNF_CHUNK, ATTNF_MAX_SPLITS))


def _dispatch_decode_f(dev, q_in: np.ndarray,
                        k_cache, v_cache,
                        gate_in: np.ndarray,
                        pos0: int, Q_len: int, capacity: int,
                        bf16: bool = False) -> np.ndarray:
    """
    q_in     [Q, HQ, HD] fp32
    k_cache / v_cache: fp32 or uint16 flat buffers [HK*capacity*HD]
    gate_in  [Q, HQ*HD] fp32
    Returns o_out [Q, HQ*HD] fp32 (normalized + sigmoid-gated).
    """
    L_max = pos0 + Q_len
    max_splits = _max_splits_f(L_max)

    part_max = np.full(Q_len * HQ * ATTNF_MAX_SPLITS, -np.inf, dtype=np.float32)
    part_lse = np.zeros(Q_len * HQ * ATTNF_MAX_SPLITS, dtype=np.float32)
    part_out = np.zeros(Q_len * HQ * ATTNF_MAX_SPLITS * HD, dtype=np.float32)
    o_out    = np.zeros(Q_len * HQ * HD, dtype=np.float32)

    Qb   = np.array([Q_len],    dtype=np.uint32)
    p0b  = np.array([pos0],     dtype=np.uint32)
    capb = np.array([capacity], dtype=np.uint32)
    tg_mem = ATTNF_KTILE * HD * 4

    dev.dispatch(
        "attnf_decode",
        buffers=[
            q_in.ravel().astype(np.float32),
            k_cache, v_cache,
            part_max, part_lse, part_out,
            Qb, p0b, capb,
        ],
        grid=(max_splits, HK, Q_len),
        threadgroup=(32, 1, 1),
        constants=_fc(bf16),
        threadgroup_memory=[tg_mem],
        outputs=[3, 4, 5],
        dispatch_threadgroups=True,
    )

    dev.dispatch(
        "attnf_decode_combine",
        buffers=[part_max, part_lse, part_out,
                 gate_in.ravel().astype(np.float32),
                 o_out,
                 Qb, p0b],
        grid=(HQ, Q_len, 1),
        threadgroup=(32, 1, 1),
        constants=_fc(bf16),
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(Q_len, HQ, HD)


def _ref_decode_f(q: np.ndarray, k_hld: np.ndarray, v_hld: np.ndarray,
                   gate: np.ndarray, pos0: int, Q_len: int) -> np.ndarray:
    """
    q      [Q, HQ, HD] fp32
    k_hld  [HK, L, HD] fp32  (L = pos0 + Q_len for the last query)
    v_hld  [HK, L, HD] fp32
    gate   [Q, HQ*HD] fp32
    Returns o [Q, HQ, HD] fp32 after sigmoid gate.
    """
    out = np.zeros((Q_len, HQ, HD), dtype=np.float32)
    for qi in range(Q_len):
        L_q = pos0 + qi + 1   # query qi attends to keys [0, L_q)
        for h in range(HQ):
            kv_h = h // GQA
            kv = k_hld[kv_h, :L_q, :]  # [L_q, HD]
            vv = v_hld[kv_h, :L_q, :]  # [L_q, HD]
            q_h = q[qi, h, :]           # [HD]
            scores = (q_h @ kv.T) * SCALE  # [L_q]
            w = _softmax(scores[np.newaxis], axis=-1)[0]
            attn = w @ vv  # [HD]
            # sigmoid gate
            g = gate[qi, h * HD:(h+1) * HD]
            out[qi, h, :] = attn * (1.0 / (1.0 + np.exp(-g.astype(np.float32))))
    return out


# ===========================================================================
# TestAttnfDecode
# ===========================================================================

class TestAttnfDecode:
    """Correctness tests for attnf_decode + attnf_decode_combine."""

    @pytest.mark.parametrize("L,bf16", [
        (1, False), (17, False), (1024, False), (8191, False), (32768, False),
        (1, True),  (17, True),  (1024, True),
    ])
    def test_decode_correctness(self, dev, L, bf16):
        """Single-query decode (Q=1, pos0=L-1) vs numpy reference."""
        pos0 = L - 1
        capacity = max(L + 16, 32)
        rng = np.random.default_rng(L * 7 + 99 + (100 if bf16 else 0))

        q = rng.standard_normal((1, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L, HD)).astype(np.float32)
        gate = rng.standard_normal((1, HQ * HD)).astype(np.float32)

        # Build cache (possibly bf16)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=bf16)

        o_gpu = _dispatch_decode_f(dev, q, k_cache, v_cache, gate,
                                    pos0=pos0, Q_len=1, capacity=capacity,
                                    bf16=bf16)

        # Reference uses bf16-rounded k/v when bf16=True
        k_ref = k_hld
        v_ref = v_hld
        if bf16:
            k_ref = bf16_to_f32(f32_to_bf16(k_hld))
            v_ref = bf16_to_f32(f32_to_bf16(v_hld))

        o_ref = _ref_decode_f(q, k_ref, v_ref, gate, pos0=pos0, Q_len=1)

        rtol = RTOL_BF16KV if bf16 else RTOL_DECODE
        atol = ATOL_BF16KV if bf16 else ATOL_DECODE
        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=rtol, atol=atol,
            err_msg=f"decode L={L} bf16={bf16}",
        )

    @pytest.mark.parametrize("Q_len,pos0,bf16", [
        (2, 0, False), (4, 0, False), (2, 100, False), (4, 5000, False),
        (2, 0, True),  (4, 5000, True),
    ])
    def test_decode_multiquery_bitwise(self, dev, Q_len, pos0, bf16):
        """Multi-query decode must be BITWISE equal to Q separate single-query runs."""
        L_max = pos0 + Q_len
        capacity = max(L_max + 16, 32)
        rng = np.random.default_rng(Q_len * 1009 + pos0 * 13 + (200 if bf16 else 0))

        q = rng.standard_normal((Q_len, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_max, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_max, HD)).astype(np.float32)
        gate = rng.standard_normal((Q_len, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=bf16)

        # Multi-query run
        o_multi = _dispatch_decode_f(dev, q, k_cache, v_cache, gate,
                                      pos0=pos0, Q_len=Q_len, capacity=capacity,
                                      bf16=bf16)

        # Q separate single-query runs
        for qi in range(Q_len):
            L_qi = pos0 + qi + 1
            gate_qi = gate[qi:qi+1]  # [1, HQ*HD]
            o_single = _dispatch_decode_f(
                dev,
                q[qi:qi+1],          # [1, HQ, HD]
                k_cache, v_cache,
                gate_qi,
                pos0=pos0 + qi,      # single query at position pos0+qi
                Q_len=1,
                capacity=capacity,
                bf16=bf16,
            )
            # Must be bitwise identical
            np.testing.assert_array_equal(
                o_multi[qi].view(np.uint32),
                o_single[0].view(np.uint32),
                err_msg=f"Q={Q_len} pos0={pos0} qi={qi} bf16={bf16}: not bitwise equal",
            )


# ---------------------------------------------------------------------------
# Dispatch helper: attnf_prefill
# ---------------------------------------------------------------------------

ATTNF_BQ  = 4   # Q rows per TG
ATTNF_KTF = 8   # K tile size in prefill kernel

def _fc_prefill(kv_bf16: bool, fuse_gate: bool) -> dict:
    fc = _fc(kv_bf16)
    fc[27] = fuse_gate
    return fc


def _dispatch_prefill_f(dev, q_in: np.ndarray,
                         k_cache, v_cache,
                         gate_in: np.ndarray,
                         T_new: int, pos0: int, capacity: int,
                         bf16: bool = False,
                         fuse_gate: bool = True) -> np.ndarray:
    """
    q_in     [T, HQ, HD] fp32
    k_cache / v_cache: fp32 or uint16 flat, [HK*capacity*HD]
    gate_in  [T, HQ*HD] fp32  (ignored by kernel when fuse_gate=False)
    Returns o_out [T, HQ*HD] fp32.
    """
    o_out = np.zeros(T_new * HQ * HD, dtype=np.float32)

    Tb   = np.array([T_new],    dtype=np.uint32)
    p0b  = np.array([pos0],     dtype=np.uint32)
    capb = np.array([capacity], dtype=np.uint32)

    tg_x = (T_new + ATTNF_BQ - 1) // ATTNF_BQ

    dev.dispatch(
        "attnf_prefill",
        buffers=[
            q_in.ravel().astype(np.float32),          # 0
            k_cache,                                   # 1
            v_cache,                                   # 2
            gate_in.ravel().astype(np.float32),        # 3
            o_out,                                     # 4
            Tb, p0b, capb,                             # 5, 6, 7
        ],
        grid=(tg_x, HK, 1),
        threadgroup=(32, 1, 1),
        constants=_fc_prefill(bf16, fuse_gate),
        threadgroup_memory=[ATTNF_KTF * HD * 4],
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(T_new, HQ, HD)


def _ref_prefill_f(q: np.ndarray, k_hld: np.ndarray, v_hld: np.ndarray,
                    gate: np.ndarray, pos0: int, T_new: int,
                    fuse_gate: bool = True) -> np.ndarray:
    """
    q      [T, HQ, HD] fp32
    k_hld  [HK, L_total, HD] fp32   L_total = pos0 + T_new
    v_hld  [HK, L_total, HD] fp32
    gate   [T, HQ*HD] fp32
    Returns o [T, HQ, HD] fp32 (optionally sigmoid-gated).
    """
    L_total = pos0 + T_new
    out = np.zeros((T_new, HQ, HD), dtype=np.float32)
    for t in range(T_new):
        abs_t = pos0 + t
        L_q = abs_t + 1   # causal: attend to [0, abs_t]
        for h in range(HQ):
            kv_h = h // GQA
            kv = k_hld[kv_h, :L_q, :]  # [L_q, HD]
            vv = v_hld[kv_h, :L_q, :]
            q_h = q[t, h, :]
            scores = (q_h @ kv.T) * SCALE
            w = _softmax(scores[np.newaxis], axis=-1)[0]
            attn = w @ vv
            if fuse_gate:
                g = gate[t, h * HD:(h+1) * HD]
                attn = attn * (1.0 / (1.0 + np.exp(-g.astype(np.float32))))
            out[t, h, :] = attn
    return out


# ===========================================================================
# TestAttnfPrefill
# ===========================================================================

class TestAttnfPrefill:
    """Correctness tests for attnf_prefill (flash attention, BQ=4, GQA sharing)."""

    @pytest.mark.parametrize("T_new,pos0", [
        (1, 0), (7, 0), (64, 0), (300, 0), (2048, 0),
        (1, 37), (7, 37), (64, 1000),
    ])
    def test_prefill_fp32kv_with_gate(self, dev, T_new, pos0):
        """Flash-attention prefill matches numpy causal reference (fp32 KV, gate fused)."""
        L_total = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 97 + pos0 * 13 + 1)

        q = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_gpu = _dispatch_prefill_f(dev, q, k_cache, v_cache, gate,
                                    T_new=T_new, pos0=pos0, capacity=capacity,
                                    bf16=False, fuse_gate=True)
        o_ref = _ref_prefill_f(q, k_hld, v_hld, gate, pos0, T_new, fuse_gate=True)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_PREFILL, atol=ATOL_PREFILL,
            err_msg=f"prefill fp32kv T={T_new} pos0={pos0}",
        )

    @pytest.mark.parametrize("T_new,pos0", [
        (1, 0), (7, 37), (64, 0), (300, 1000),
    ])
    def test_prefill_bf16kv_with_gate(self, dev, T_new, pos0):
        """Flash-attention prefill matches numpy reference (bf16 KV, gate fused)."""
        L_total = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 991 + pos0 * 7 + 2)

        q = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        # Reference uses bf16-rounded values
        k_ref = bf16_to_f32(f32_to_bf16(k_hld))
        v_ref = bf16_to_f32(f32_to_bf16(v_hld))

        o_gpu = _dispatch_prefill_f(dev, q, k_cache, v_cache, gate,
                                    T_new=T_new, pos0=pos0, capacity=capacity,
                                    bf16=True, fuse_gate=True)
        o_ref = _ref_prefill_f(q, k_ref, v_ref, gate, pos0, T_new, fuse_gate=True)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_BF16KV, atol=ATOL_BF16KV,
            err_msg=f"prefill bf16kv T={T_new} pos0={pos0}",
        )

    @pytest.mark.parametrize("T_new,pos0", [
        (7, 0), (64, 37),
    ])
    def test_prefill_no_gate(self, dev, T_new, pos0):
        """With ATTNF_FUSE_GATE=False, output is raw attention (no sigmoid applied)."""
        L_total = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 503 + pos0 + 3)

        q = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate = np.zeros((T_new, HQ * HD), dtype=np.float32)  # irrelevant

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_gpu = _dispatch_prefill_f(dev, q, k_cache, v_cache, gate,
                                    T_new=T_new, pos0=pos0, capacity=capacity,
                                    bf16=False, fuse_gate=False)
        o_ref = _ref_prefill_f(q, k_hld, v_hld, gate, pos0, T_new, fuse_gate=False)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_PREFILL, atol=ATOL_PREFILL,
            err_msg=f"prefill no_gate T={T_new} pos0={pos0}",
        )


# ===========================================================================
# TestAttnfTiming
# ===========================================================================

class TestAttnfTiming:
    """Latency benchmarks (ms) and bandwidth / FLOP estimates."""

    DECODE_LENS  = [128, 2048, 8192, 32768]
    PREFILL_LENS = [128, 512, 2048, 8192]
    WARMUP = 3
    REPS   = 10

    def _time_ms(self, dev, fn, *args, **kwargs) -> float:
        for _ in range(self.WARMUP):
            fn(dev, *args, **kwargs)
        total = 0.0
        for _ in range(self.REPS):
            t0 = __import__("time").perf_counter()
            fn(dev, *args, **kwargs)
            total += (__import__("time").perf_counter() - t0) * 1e3
        return total / self.REPS

    def test_decode_timing(self, dev, capsys):
        """Decode latency at several context lengths (single-query, fp32 KV)."""
        import time
        rng = np.random.default_rng(42)
        lines = ["\n--- attnf_decode timing (single-query, fp32 KV) ---"]
        for L in self.DECODE_LENS:
            pos0     = L - 1
            capacity = L + 16
            q        = rng.standard_normal((1, HQ, HD)).astype(np.float32)
            k_hld    = rng.standard_normal((HK, L, HD)).astype(np.float32)
            v_hld    = rng.standard_normal((HK, L, HD)).astype(np.float32)
            gate     = rng.standard_normal((1, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

            # warmup
            for _ in range(self.WARMUP):
                _dispatch_decode_f(dev, q, k_cache, v_cache, gate,
                                   pos0=pos0, Q_len=1, capacity=capacity, bf16=False)
            t_start = time.perf_counter()
            for _ in range(self.REPS):
                _dispatch_decode_f(dev, q, k_cache, v_cache, gate,
                                   pos0=pos0, Q_len=1, capacity=capacity, bf16=False)
            ms = (time.perf_counter() - t_start) * 1e3 / self.REPS

            # Bandwidth: read K+V = 2 * HK * L * HD * 4 bytes
            bw_gb = (2 * HK * L * HD * 4) / (ms * 1e-3) / 1e9
            lines.append(f"  L={L:6d}  {ms:7.3f} ms   {bw_gb:6.1f} GB/s")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    def test_decode_multiquery_timing(self, dev, capsys):
        """Multi-query Q=2,4 vs Q single-query runs at L=2048."""
        import time
        L = 2048
        capacity = L + 16
        rng = np.random.default_rng(77)
        k_hld = rng.standard_normal((HK, L, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L, HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        lines = ["\n--- multi-query decode timing at L=2048 ---"]
        for Q_len in [1, 2, 4]:
            pos0 = L - Q_len
            q    = rng.standard_normal((Q_len, HQ, HD)).astype(np.float32)
            gate = rng.standard_normal((Q_len, HQ * HD)).astype(np.float32)

            for _ in range(self.WARMUP):
                _dispatch_decode_f(dev, q, k_cache, v_cache, gate,
                                   pos0=pos0, Q_len=Q_len, capacity=capacity, bf16=False)
            t_start = time.perf_counter()
            for _ in range(self.REPS):
                _dispatch_decode_f(dev, q, k_cache, v_cache, gate,
                                   pos0=pos0, Q_len=Q_len, capacity=capacity, bf16=False)
            ms = (time.perf_counter() - t_start) * 1e3 / self.REPS
            lines.append(f"  Q={Q_len}  {ms:7.3f} ms")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    def test_prefill_timing(self, dev, capsys):
        """Prefill latency at several T values (fp32 KV, gate fused)."""
        import time
        rng = np.random.default_rng(99)
        lines = ["\n--- attnf_prefill timing (fp32 KV, fuse_gate=True) ---"]
        for T_new in self.PREFILL_LENS:
            L_total  = T_new
            capacity = T_new + 16
            q        = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld    = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
            v_hld    = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
            gate     = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

            for _ in range(self.WARMUP):
                _dispatch_prefill_f(dev, q, k_cache, v_cache, gate,
                                    T_new=T_new, pos0=0, capacity=capacity,
                                    bf16=False, fuse_gate=True)
            t_start = time.perf_counter()
            for _ in range(self.REPS):
                _dispatch_prefill_f(dev, q, k_cache, v_cache, gate,
                                    T_new=T_new, pos0=0, capacity=capacity,
                                    bf16=False, fuse_gate=True)
            ms = (time.perf_counter() - t_start) * 1e3 / self.REPS

            # FLOPs: 2 * T * T/2 (causal) * HQ * HD * 2 ≈ T^2 * HQ * HD
            flops = T_new * T_new * HQ * HD * 2  # QK + AV
            tflops = flops / (ms * 1e-3) / 1e12
            lines.append(f"  T={T_new:5d}  {ms:8.3f} ms   {tflops:.4f} TFLOP/s")

        with capsys.disabled():
            for line in lines:
                logger.info(line)
