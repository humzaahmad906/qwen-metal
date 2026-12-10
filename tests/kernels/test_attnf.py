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

# Split-KV constants for attnf_decode (v2: smaller chunks → more parallelism)
ATTNF_CHUNK      = 64
ATTNF_MAX_SPLITS = 512
ATTNF_DECODE_NSG = 4    # simdgroups per decode TG
ATTNF_K_SG       = 16   # keys per simdgroup = CHUNK / NSG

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
    # TG memory: simdgroup merge buffer = (8 + 32*4*8) * 4 = 1032 * 4 = 4128 bytes
    tg_mem = (8 + 32 * 4 * 8) * 4

    dev.dispatch(
        "attnf_decode",
        buffers=[
            q_in.ravel().astype(np.float32),
            k_cache, v_cache,
            part_max, part_lse, part_out,
            Qb, p0b, capb,
        ],
        grid=(max_splits, HK, Q_len),
        threadgroup=(128, 1, 1),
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

ATTNF_BQ  = 4    # Q rows per TG (unchanged)
ATTNF_KTF = 16   # K tile rows in TG (v2: 16 KB, was 8)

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
        threadgroup=(128, 1, 1),
        constants=_fc_prefill(bf16, fuse_gate),
        threadgroup_memory=[ATTNF_KTF * HD * 4],   # 16*256*4 = 16384 bytes
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(T_new, HQ, HD)


# MMA kernel constants
ATTNF_MMA_BQ  = 32   # query rows per TG
ATTNF_MMA_BK  = 32   # key rows per tile
ATTNF_MMA_PTH = 128  # threads per TG


def _dispatch_prefill_mma(dev, q_in: np.ndarray,
                           k_cache, v_cache,
                           gate_in: np.ndarray,
                           T_new: int, pos0: int, capacity: int,
                           bf16: bool = False,
                           fuse_gate: bool = True) -> np.ndarray:
    """
    Dispatch attnf_prefill_mma (BQ=32, MMA, one TG per q_head).
    q_in [T, HQ, HD] fp32.  Returns o_out [T, HQ, HD] fp32.
    """
    o_out = np.zeros(T_new * HQ * HD, dtype=np.float32)
    tg_x  = (T_new + ATTNF_MMA_BQ - 1) // ATTNF_MMA_BQ
    # TG memory: Q tile (BQ*HD*2) + KV tile (BK*HD*2) = 32768 bytes
    tg_mem = (ATTNF_MMA_BQ + ATTNF_MMA_BK) * HD * 2
    dev.dispatch(
        "attnf_prefill_mma",
        buffers=[
            q_in.ravel().astype(np.float32),          # 0
            k_cache,                                   # 1
            v_cache,                                   # 2
            gate_in.ravel().astype(np.float32),        # 3
            o_out,                                     # 4
            np.array([T_new],    dtype=np.uint32),     # 5
            np.array([pos0],     dtype=np.uint32),     # 6
            np.array([capacity], dtype=np.uint32),     # 7
        ],
        grid=(tg_x, HQ, 1),
        threadgroup=(128, 1, 1),
        constants=_fc_prefill(bf16, fuse_gate),
        threadgroup_memory=[tg_mem],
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
# TestAttnfPrefillMma  — correctness tests for the MMA kernel
# ===========================================================================

class TestAttnfPrefillMma:
    """Correctness tests for attnf_prefill_mma (BQ=32, simdgroup_matrix)."""

    @pytest.mark.parametrize("T_new,pos0,fuse_gate", [
        (1,   0,  True),
        (32,  0,  True),
        (33,  0,  True),   # non-multiple of BQ=32
        (64,  0,  True),
        (300, 0,  True),
        (1,   37, True),
        (64,  100, True),
        (300, 0,  False),  # no gate
        (1,   0,  False),
    ])
    def test_mma_correctness(self, dev, T_new, pos0, fuse_gate):
        """MMA kernel vs numpy reference (fp32 KV)."""
        rng = np.random.default_rng(T_new * 7 + pos0 * 13 + 99)
        L_total = pos0 + T_new
        capacity = max(L_total + 16, 32)

        q = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_gpu = _dispatch_prefill_mma(dev, q, k_cache, v_cache, gate,
                                       T_new=T_new, pos0=pos0, capacity=capacity,
                                       bf16=False, fuse_gate=fuse_gate)
        o_ref = _ref_prefill_f(q, k_hld, v_hld, gate, pos0=pos0, T_new=T_new,
                                fuse_gate=fuse_gate)

        # MMA kernel uses bf16 internally (Q, K, V converted to bfloat16 in TG).
        # Worst-case error: sqrt(HD=256) × (1/128) ≈ 12%; typical ≈ 0.5-1%.
        # atol=1e-2 covers near-zero elements and rare worst-case bf16 rounding.
        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=1e-2, atol=1e-2,
            err_msg=f"mma T={T_new} pos0={pos0} fuse_gate={fuse_gate}",
        )

    def test_mma_vs_scalar_prefill(self, dev):
        """MMA and scalar attnf_prefill produce close results for T=128."""
        T_new, pos0 = 128, 0
        capacity = T_new + 16
        rng = np.random.default_rng(555)
        q = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
        gate = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_mma = _dispatch_prefill_mma(dev, q, k_cache, v_cache, gate,
                                       T_new=T_new, pos0=0, capacity=capacity,
                                       bf16=False, fuse_gate=True)
        o_scalar = _dispatch_prefill_f(dev, q, k_cache, v_cache, gate,
                                        T_new=T_new, pos0=0, capacity=capacity,
                                        bf16=False, fuse_gate=True)
        # MMA uses bf16 internally; bf16 ≈ 1/128 precision gives ~0.8% error.
        # atol=1e-2 handles near-zero elements where relative error is large.
        np.testing.assert_allclose(
            o_mma, o_scalar, rtol=1e-2, atol=1e-2,
            err_msg="mma vs scalar prefill disagree at T=128",
        )


# ===========================================================================
# TestAttnfTiming
# ===========================================================================

class TestAttnfTiming:
    """Latency benchmarks: attnf vs v0 (attention.metal), measured back-to-back."""

    DECODE_LENS  = [128, 2048, 8192, 32768]
    PREFILL_LENS = [128, 512, 2048, 8192]
    WARMUP = 3
    REPS   = 10

    # v0 constants (must match attention.metal #defines)
    V0_CHUNK     = 1024
    V0_MAXSPLITS = 128
    V0_KTILE     = 16
    V0_FC        = {0: HK, 1: HQ, 2: GQA, 3: HD}

    def _time_it(self, fn, *args, **kwargs) -> float:
        """Run fn WARMUP+REPS times; return mean ms of last REPS runs."""
        import time
        for _ in range(self.WARMUP):
            fn(*args, **kwargs)
        t0 = time.perf_counter()
        for _ in range(self.REPS):
            fn(*args, **kwargs)
        return (time.perf_counter() - t0) * 1e3 / self.REPS

    def _dispatch_v0_decode(self, dev, q, k_cache, v_cache, L, capacity):
        """Call v0 attention_decode_partial + attention_decode_combine."""
        ns = max(1, min((L + self.V0_CHUNK - 1) // self.V0_CHUNK, self.V0_MAXSPLITS))
        pmax = np.full(HQ * self.V0_MAXSPLITS, -np.inf, dtype=np.float32)
        plse = np.zeros(HQ * self.V0_MAXSPLITS, dtype=np.float32)
        pout = np.zeros(HQ * self.V0_MAXSPLITS * HD, dtype=np.float32)
        o    = np.zeros(HQ * HD, dtype=np.float32)
        L_b  = np.array([L],  dtype=np.uint32)
        ns_b = np.array([ns], dtype=np.uint32)
        cb   = np.array([capacity], dtype=np.uint32)
        tgm  = self.V0_KTILE * HD * 4
        dev.dispatch("attention_decode_partial",
                     buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                               pmax, plse, pout, L_b, ns_b, cb],
                     grid=(HQ * ns, 1, 1), threadgroup=(32, 1, 1),
                     constants=self.V0_FC, threadgroup_memory=[tgm],
                     outputs=[3, 4, 5], dispatch_threadgroups=True)
        dev.dispatch("attention_decode_combine",
                     buffers=[pmax, plse, pout, o, ns_b],
                     grid=(HQ, 1, 1), threadgroup=(32, 1, 1),
                     constants=self.V0_FC, outputs=[3], dispatch_threadgroups=True)

    def _dispatch_v0_prefill(self, dev, q, k_cache, v_cache, o, T_new, capacity):
        """Call v0 attention_prefill."""
        dev.dispatch("attention_prefill",
                     buffers=[q.ravel().astype(np.float32), k_cache, v_cache, o,
                               np.array([0], dtype=np.uint32),
                               np.array([T_new], dtype=np.uint32),
                               np.array([capacity], dtype=np.uint32)],
                     grid=(HQ, T_new, 1), threadgroup=(32, 1, 1),
                     constants=self.V0_FC, threadgroup_memory=[self.V0_KTILE * HD * 4],
                     outputs=[3], dispatch_threadgroups=True)

    def test_decode_timing(self, dev, capsys):
        """Decode latency: attnf vs v0, back-to-back, fp32 KV."""
        rng = np.random.default_rng(42)
        hdr = (f"\n{'L':>7}  {'attnf ms':>9}  {'v0 ms':>7}  "
               f"{'ratio':>6}  {'attnf GB/s':>11}")
        lines = ["\n--- decode timing (single-query, fp32 KV) ---", hdr]

        for L in self.DECODE_LENS:
            pos0     = L - 1
            capacity = L + 16
            q        = rng.standard_normal((1, HQ, HD)).astype(np.float32)
            k_hld    = rng.standard_normal((HK, L, HD)).astype(np.float32)
            v_hld    = rng.standard_normal((HK, L, HD)).astype(np.float32)
            gate     = rng.standard_normal((1, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

            ms_attnf = self._time_it(
                _dispatch_decode_f, dev, q, k_cache, v_cache, gate,
                pos0=pos0, Q_len=1, capacity=capacity, bf16=False)
            ms_v0 = self._time_it(
                self._dispatch_v0_decode, dev, q, k_cache, v_cache, L, capacity)

            bw = (2 * HK * L * HD * 4) / (ms_attnf * 1e-3) / 1e9
            ratio = ms_v0 / ms_attnf
            lines.append(f"  {L:6d}  {ms_attnf:9.3f}  {ms_v0:7.3f}  "
                         f"{ratio:6.2f}x  {bw:11.1f}")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    def test_decode_multiquery_timing(self, dev, capsys):
        """Multi-query Q=1,2,4 at L=2048, fp32 KV."""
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
            ms = self._time_it(
                _dispatch_decode_f, dev, q, k_cache, v_cache, gate,
                pos0=pos0, Q_len=Q_len, capacity=capacity, bf16=False)
            q_v0 = q[0:1]
            ms_v0 = self._time_it(
                self._dispatch_v0_decode, dev, q_v0, k_cache, v_cache, L, capacity)
            lines.append(f"  Q={Q_len}  attnf {ms:.3f} ms   "
                         f"v0×Q={Q_len*ms_v0:.3f} ms  ratio={Q_len*ms_v0/ms:.2f}x")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    # -----------------------------------------------------------------------
    # GPU-timestamp timing (sums dev.dispatch() return values directly)
    # -----------------------------------------------------------------------

    def _gpu_ms_attnf_decode(self, dev, q, k_cache, v_cache, gate,
                              pos0, Q_len, capacity):
        """Return (ms_partial + ms_combine) from GPU timestamps."""
        L_max = pos0 + Q_len
        ns = max(1, min((L_max + ATTNF_CHUNK - 1) // ATTNF_CHUNK, ATTNF_MAX_SPLITS))
        part_max = np.full(Q_len * HQ * ATTNF_MAX_SPLITS, -np.inf, dtype=np.float32)
        part_lse = np.zeros(Q_len * HQ * ATTNF_MAX_SPLITS, dtype=np.float32)
        part_out = np.zeros(Q_len * HQ * ATTNF_MAX_SPLITS * HD, dtype=np.float32)
        o_out    = np.zeros(Q_len * HQ * HD, dtype=np.float32)
        Qb   = np.array([Q_len],    dtype=np.uint32)
        p0b  = np.array([pos0],     dtype=np.uint32)
        capb = np.array([capacity], dtype=np.uint32)
        tg_mem = (8 + 32 * 4 * 8) * 4
        ms1 = dev.dispatch(
            "attnf_decode",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     part_max, part_lse, part_out, Qb, p0b, capb],
            grid=(ns, HK, Q_len), threadgroup=(128, 1, 1),
            constants=_fc(False), threadgroup_memory=[tg_mem],
            outputs=[3, 4, 5], dispatch_threadgroups=True)
        ms2 = dev.dispatch(
            "attnf_decode_combine",
            buffers=[part_max, part_lse, part_out,
                     gate.ravel().astype(np.float32), o_out, Qb, p0b],
            grid=(HQ, Q_len, 1), threadgroup=(32, 1, 1),
            constants=_fc(False), outputs=[4], dispatch_threadgroups=True)
        return (ms1 or 0.0) + (ms2 or 0.0)

    def _gpu_ms_v0_decode(self, dev, q, k_cache, v_cache, L, capacity):
        """Return (ms_partial + ms_combine) from GPU timestamps."""
        ns = max(1, min((L + self.V0_CHUNK - 1) // self.V0_CHUNK, self.V0_MAXSPLITS))
        pmax = np.full(HQ * self.V0_MAXSPLITS, -np.inf, dtype=np.float32)
        plse = np.zeros(HQ * self.V0_MAXSPLITS, dtype=np.float32)
        pout = np.zeros(HQ * self.V0_MAXSPLITS * HD, dtype=np.float32)
        o    = np.zeros(HQ * HD, dtype=np.float32)
        L_b  = np.array([L],  dtype=np.uint32)
        ns_b = np.array([ns], dtype=np.uint32)
        cb   = np.array([capacity], dtype=np.uint32)
        tgm  = self.V0_KTILE * HD * 4
        ms1 = dev.dispatch("attention_decode_partial",
                           buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                                     pmax, plse, pout, L_b, ns_b, cb],
                           grid=(HQ * ns, 1, 1), threadgroup=(32, 1, 1),
                           constants=self.V0_FC, threadgroup_memory=[tgm],
                           outputs=[3, 4, 5], dispatch_threadgroups=True)
        ms2 = dev.dispatch("attention_decode_combine",
                           buffers=[pmax, plse, pout, o, ns_b],
                           grid=(HQ, 1, 1), threadgroup=(32, 1, 1),
                           constants=self.V0_FC, outputs=[3], dispatch_threadgroups=True)
        return (ms1 or 0.0) + (ms2 or 0.0)

    def _gpu_ms_attnf_prefill(self, dev, q, k_cache, v_cache, gate,
                               T_new, capacity):
        """Return GPU ms for attnf_prefill."""
        o_out = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_x  = (T_new + ATTNF_BQ - 1) // ATTNF_BQ
        ms = dev.dispatch(
            "attnf_prefill",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     gate.ravel().astype(np.float32), o_out,
                     np.array([T_new], dtype=np.uint32),
                     np.array([0],     dtype=np.uint32),
                     np.array([T_new + 16], dtype=np.uint32)],
            grid=(tg_x, HK, 1), threadgroup=(128, 1, 1),
            constants=_fc_prefill(False, True),
            threadgroup_memory=[ATTNF_KTF * HD * 4],
            outputs=[4], dispatch_threadgroups=True)
        return ms or 0.0

    def _gpu_ms_v0_prefill(self, dev, q, k_cache, v_cache, o, T_new, capacity):
        """Return GPU ms for v0 attention_prefill."""
        ms = dev.dispatch("attention_prefill",
                          buffers=[q.ravel().astype(np.float32), k_cache, v_cache, o,
                                    np.array([0],       dtype=np.uint32),
                                    np.array([T_new],   dtype=np.uint32),
                                    np.array([capacity],dtype=np.uint32)],
                          grid=(HQ, T_new, 1), threadgroup=(32, 1, 1),
                          constants=self.V0_FC,
                          threadgroup_memory=[self.V0_KTILE * HD * 4],
                          outputs=[3], dispatch_threadgroups=True)
        return ms or 0.0

    def _gpu_time_it(self, fn, *args, **kwargs) -> float:
        """Warm up WARMUP times, return mean GPU ms over REPS runs."""
        for _ in range(self.WARMUP):
            fn(*args, **kwargs)
        return sum(fn(*args, **kwargs) for _ in range(self.REPS)) / self.REPS

    def test_decode_gpu_timing(self, dev, capsys):
        """GPU-timestamp decode latency: attnf vs v0, back-to-back, fp32 KV."""
        rng = np.random.default_rng(42)
        hdr = (f"\n{'L':>7}  {'attnf μs':>9}  {'v0 μs':>7}  "
               f"{'ratio':>6}  {'attnf GB/s':>11}")
        lines = ["\n--- decode GPU timing (single-query, fp32 KV) ---", hdr]

        for L in self.DECODE_LENS:
            pos0     = L - 1
            capacity = L + 16
            q        = rng.standard_normal((1, HQ, HD)).astype(np.float32)
            k_hld    = rng.standard_normal((HK, L, HD)).astype(np.float32)
            v_hld    = rng.standard_normal((HK, L, HD)).astype(np.float32)
            gate     = rng.standard_normal((1, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

            ms_attnf = self._gpu_time_it(
                self._gpu_ms_attnf_decode, dev, q, k_cache, v_cache, gate,
                pos0, 1, capacity)
            ms_v0 = self._gpu_time_it(
                self._gpu_ms_v0_decode, dev, q, k_cache, v_cache, L, capacity)

            bw = (2 * HK * L * HD * 4) / (ms_attnf * 1e-3) / 1e9
            ratio = ms_v0 / max(ms_attnf, 1e-9)
            us_a = ms_attnf * 1e3
            us_v = ms_v0 * 1e3
            lines.append(f"  {L:6d}  {us_a:9.1f}  {us_v:7.1f}  "
                         f"{ratio:6.2f}x  {bw:11.1f}")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    def test_prefill_gpu_timing(self, dev, capsys):
        """GPU-timestamp prefill latency: attnf vs v0, fp32 KV."""
        rng = np.random.default_rng(99)
        hdr = (f"\n{'T':>6}  {'attnf ms':>9}  {'v0 ms':>7}  "
               f"{'ratio':>6}  {'TFLOP/s':>8}")
        lines = ["\n--- prefill GPU timing (fp32 KV, fuse_gate=True) ---", hdr]

        for T_new in self.PREFILL_LENS:
            capacity = T_new + 16
            q      = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            v_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            gate   = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)
            o_v0   = np.zeros(T_new * HQ * HD, dtype=np.float32)

            ms_attnf = self._gpu_time_it(
                self._gpu_ms_attnf_prefill, dev, q, k_cache, v_cache, gate,
                T_new, capacity)
            ms_v0 = self._gpu_time_it(
                self._gpu_ms_v0_prefill, dev, q, k_cache, v_cache, o_v0,
                T_new, capacity)

            flops  = T_new * T_new * HQ * HD
            tflops = flops / max(ms_attnf * 1e-3, 1e-9) / 1e12
            ratio  = ms_v0 / max(ms_attnf, 1e-9)
            lines.append(f"  {T_new:5d}  {ms_attnf:9.3f}  {ms_v0:7.3f}  "
                         f"{ratio:6.2f}x  {tflops:8.4f}")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    def _gpu_ms_attnf_prefill_mma(self, dev, q, k_cache, v_cache, gate,
                                   T_new, capacity):
        """Return GPU ms for attnf_prefill_mma."""
        o_out = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_x  = (T_new + ATTNF_MMA_BQ - 1) // ATTNF_MMA_BQ
        tg_mem = (ATTNF_MMA_BQ + ATTNF_MMA_BK) * HD * 2
        ms = dev.dispatch(
            "attnf_prefill_mma",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     gate.ravel().astype(np.float32), o_out,
                     np.array([T_new], dtype=np.uint32),
                     np.array([0],     dtype=np.uint32),
                     np.array([T_new + 16], dtype=np.uint32)],
            grid=(tg_x, HQ, 1), threadgroup=(128, 1, 1),
            constants=_fc_prefill(False, True),
            threadgroup_memory=[tg_mem],
            outputs=[4], dispatch_threadgroups=True)
        return ms or 0.0

    def test_prefill_mma_gpu_timing(self, dev, capsys):
        """GPU-timestamp prefill: MMA vs scalar attnf vs v0, fp32 KV."""
        rng = np.random.default_rng(99)
        hdr = (f"\n{'T':>6}  {'mma ms':>8}  {'scalar ms':>10}  {'v0 ms':>7}  "
               f"{'mma/v0':>7}  {'TFLOP/s':>8}")
        lines = ["\n--- prefill GPU timing: mma vs scalar attnf vs v0 (fp32 KV) ---", hdr]

        for T_new in self.PREFILL_LENS:
            capacity = T_new + 16
            q      = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            v_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            gate   = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)
            o_v0   = np.zeros(T_new * HQ * HD, dtype=np.float32)

            ms_mma = self._gpu_time_it(
                self._gpu_ms_attnf_prefill_mma, dev, q, k_cache, v_cache, gate,
                T_new, capacity)
            ms_scalar = self._gpu_time_it(
                self._gpu_ms_attnf_prefill, dev, q, k_cache, v_cache, gate,
                T_new, capacity)
            ms_v0 = self._gpu_time_it(
                self._gpu_ms_v0_prefill, dev, q, k_cache, v_cache, o_v0,
                T_new, capacity)

            flops  = T_new * T_new * HQ * HD
            tflops = flops / max(ms_mma * 1e-3, 1e-9) / 1e12
            ratio  = ms_v0 / max(ms_mma, 1e-9)
            lines.append(f"  {T_new:5d}  {ms_mma:8.3f}  {ms_scalar:10.3f}  "
                         f"{ms_v0:7.3f}  {ratio:7.2f}x  {tflops:8.4f}")

        with capsys.disabled():
            for line in lines:
                logger.info(line)

    def test_prefill_timing(self, dev, capsys):
        """Prefill latency: attnf vs v0, fp32 KV."""
        rng = np.random.default_rng(99)
        hdr = (f"\n{'T':>6}  {'attnf ms':>9}  {'v0 ms':>7}  "
               f"{'ratio':>6}  {'TFLOP/s':>8}")
        lines = ["\n--- prefill timing (fp32 KV, fuse_gate=True) ---", hdr]

        for T_new in self.PREFILL_LENS:
            capacity = T_new + 16
            q      = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            v_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            gate   = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)
            o_v0   = np.zeros(T_new * HQ * HD, dtype=np.float32)

            ms_attnf = self._time_it(
                _dispatch_prefill_f, dev, q, k_cache, v_cache, gate,
                T_new=T_new, pos0=0, capacity=capacity, bf16=False, fuse_gate=True)
            ms_v0 = self._time_it(
                self._dispatch_v0_prefill, dev, q, k_cache, v_cache, o_v0,
                T_new, capacity)

            flops  = T_new * T_new * HQ * HD  # QK+AV causal ≈ T²*H*D
            tflops = flops / (ms_attnf * 1e-3) / 1e12
            ratio  = ms_v0 / ms_attnf
            lines.append(f"  {T_new:5d}  {ms_attnf:9.3f}  {ms_v0:7.3f}  "
                         f"{ratio:6.2f}x  {tflops:8.4f}")

        with capsys.disabled():
            for line in lines:
                logger.info(line)
