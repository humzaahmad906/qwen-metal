"""
tests/kernels/test_attns.py — correctness + timing for attns_prefill.

Kernel under test
-----------------
  attns_prefill  — flash-attention, bd=256, GQA-sharing, bf16 MMA, causal.
  Modes: plain-bf16 (FC28=False) and split-bf16 (FC28=True).

Tolerance rationale
-------------------
Plain bf16 MMA: Q and K values rounded to bfloat16 (eps_bf16 ~ 1/128).
  For HD=256 accumulation: max absolute error ~ O(sqrt(256) * eps_bf16²) ~
  empirically ~7e-3 element-wise.
  rtol_plain = 5e-3,  atol_plain = 1e-2

Split bf16: Q = Q_hi + Q_lo (two MMAs).  Second MMA captures the truncated
  bits ~ Q * 2^-7.  Max absolute error drops to ~ O(sqrt(256) * eps_bf16³)
  ~ empirically < 5e-4.
  rtol_split = 1e-3,  atol_split = 5e-4

bf16 KV adds one extra rounding on K/V values; tolerances widened by 2x.

All errors reported vs fp64 reference in the timing test.
"""

from __future__ import annotations
import logging
import os
import sys
import time

import numpy as np
import pytest

try:
    import _qie
except ImportError as exc:
    pytest.exit(f"Cannot import _qie — build first: PYTHONPATH=build\n{exc}")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

from tests.ref.np_qwen35 import _softmax
from python.qie.bf16 import f32_to_bf16, bf16_to_f32

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HQ    = 8
HK    = 2
GQA   = 4
HD    = 256
SCALE = HD ** -0.5

# attns_prefill tile params
ATTNS_BQ  =  8   # Q rows per TG
ATTNS_BK  = 32   # K rows per tile
ATTNS_HDP =  8   # row padding in TGSM

# Tolerances
RTOL_PLAIN    = 5e-3;  ATOL_PLAIN    = 1e-2   # plain bf16 MMA, fp32 KV
RTOL_SPLIT    = 1e-3;  ATOL_SPLIT    = 5e-4   # split bf16, fp32 KV (Q+K+V split)
RTOL_BF16KV   = 8e-3;  ATOL_BF16KV   = 2e-2   # plain + bf16 KV
RTOL_SPLITKV  = 2e-3;  ATOL_SPLITKV  = 1e-3   # split + bf16 KV (only Q+P split needed)


def _fc_attns(kv_bf16: bool, fuse_gate: bool, split: bool = False) -> dict:
    return {
        20: kv_bf16,
        21: HQ,
        22: HK,
        23: GQA,
        24: HD,
        27: fuse_gate,
        28: split,
    }

# ---------------------------------------------------------------------------
# KV cache helpers
# ---------------------------------------------------------------------------
def _fill_kv_cache(k_hld: np.ndarray, v_hld: np.ndarray,
                   capacity: int, bf16: bool = False):
    n = HK * capacity * HD
    dtype = np.uint16 if bf16 else np.float32
    k_buf = np.zeros(n, dtype=dtype)
    v_buf = np.zeros(n, dtype=dtype)
    for kh in range(HK):
        base = kh * capacity * HD
        kv = k_hld[kh].ravel().astype(np.float32)
        vv = v_hld[kh].ravel().astype(np.float32)
        L = k_hld.shape[1]
        if bf16:
            k_buf[base:base + L * HD] = f32_to_bf16(kv)
            v_buf[base:base + L * HD] = f32_to_bf16(vv)
        else:
            k_buf[base:base + L * HD] = kv
            v_buf[base:base + L * HD] = vv
    return k_buf, v_buf

# ---------------------------------------------------------------------------
# Dispatch helper
# ---------------------------------------------------------------------------
def _dispatch_attns_prefill(dev, q_in: np.ndarray,
                              k_cache, v_cache,
                              gate_in: np.ndarray,
                              T_new: int, pos0: int, capacity: int,
                              bf16: bool = False,
                              fuse_gate: bool = True,
                              split: bool = False) -> np.ndarray:
    o_out = np.zeros(T_new * HQ * HD, dtype=np.float32)
    tg_x  = (T_new + ATTNS_BQ - 1) // ATTNS_BQ
    # split fp32 KV needs 2x TGSM (K_hi+K_lo, V_hi+V_lo tiles)
    tg_mem = ATTNS_BK * (HD + ATTNS_HDP) * 2   # 16896 bytes
    if split and not bf16:
        tg_mem *= 2                              # 33792 bytes

    dev.dispatch(
        "attns_prefill",
        buffers=[
            q_in.ravel().astype(np.float32),
            k_cache,
            v_cache,
            gate_in.ravel().astype(np.float32),
            o_out,
            np.array([T_new],    dtype=np.uint32),
            np.array([pos0],     dtype=np.uint32),
            np.array([capacity], dtype=np.uint32),
        ],
        grid=(tg_x, HK, 1),
        threadgroup=(128, 1, 1),
        constants=_fc_attns(bf16, fuse_gate, split),
        threadgroup_memory=[tg_mem],
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(T_new, HQ, HD)


# ---------------------------------------------------------------------------
# NumPy reference (fp64 for precision testing)
# ---------------------------------------------------------------------------
def _ref_prefill_f64(q: np.ndarray, k_hld: np.ndarray, v_hld: np.ndarray,
                     gate: np.ndarray, pos0: int, T_new: int,
                     fuse_gate: bool = True) -> np.ndarray:
    """fp64 reference — used as ground truth in precision comparisons."""
    out = np.zeros((T_new, HQ, HD), dtype=np.float64)
    for t in range(T_new):
        abs_t = pos0 + t
        L_q = abs_t + 1
        for h in range(HQ):
            kv_h = h // GQA
            kv = k_hld[kv_h, :L_q, :].astype(np.float64)
            vv = v_hld[kv_h, :L_q, :].astype(np.float64)
            scores = (q[t, h, :].astype(np.float64) @ kv.T) * float(SCALE)
            w = _softmax(scores[np.newaxis].astype(np.float32), axis=-1)[0].astype(np.float64)
            attn = w @ vv
            if fuse_gate:
                g = gate[t, h * HD:(h+1) * HD].astype(np.float64)
                attn = attn * (1.0 / (1.0 + np.exp(-g)))
            out[t, h, :] = attn
    return out.astype(np.float32)   # return fp32 for comparison


def _ref_prefill(q: np.ndarray, k_hld: np.ndarray, v_hld: np.ndarray,
                 gate: np.ndarray, pos0: int, T_new: int,
                 fuse_gate: bool = True) -> np.ndarray:
    """fp32 reference."""
    out = np.zeros((T_new, HQ, HD), dtype=np.float32)
    for t in range(T_new):
        abs_t = pos0 + t
        L_q = abs_t + 1
        for h in range(HQ):
            kv_h = h // GQA
            kv = k_hld[kv_h, :L_q, :]
            vv = v_hld[kv_h, :L_q, :]
            scores = (q[t, h, :] @ kv.T) * SCALE
            w = _softmax(scores[np.newaxis], axis=-1)[0]
            attn = w @ vv
            if fuse_gate:
                g = gate[t, h * HD:(h+1) * HD].astype(np.float32)
                attn = attn * (1.0 / (1.0 + np.exp(-g)))
            out[t, h, :] = attn
    return out


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    return _qie.Device()


# ===========================================================================
# TestAttnsPrefill — correctness, plain bf16 mode
# ===========================================================================

class TestAttnsPrefill:

    @pytest.mark.parametrize("T_new,pos0", [
        (1, 0), (7, 0), (64, 0), (300, 0), (2048, 0),
        (1, 37), (7, 37), (64, 1000),
    ])
    def test_fp32kv_with_gate(self, dev, T_new, pos0):
        """attns_prefill fp32 KV, fused sigmoid gate, vs numpy reference."""
        L_total  = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 97 + pos0 * 13 + 1)

        q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate  = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_gpu = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                         T_new=T_new, pos0=pos0, capacity=capacity,
                                         bf16=False, fuse_gate=True, split=False)
        o_ref = _ref_prefill(q, k_hld, v_hld, gate, pos0, T_new, fuse_gate=True)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_PLAIN, atol=ATOL_PLAIN,
            err_msg=f"fp32kv T={T_new} pos0={pos0}",
        )

    @pytest.mark.parametrize("T_new,pos0", [
        (1, 0), (64, 0), (300, 1000),
    ])
    def test_bf16kv_with_gate(self, dev, T_new, pos0):
        """attns_prefill bf16 KV, fused gate, vs numpy reference with rounded KV."""
        L_total  = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 991 + pos0 * 7 + 2)

        q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate  = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        k_ref = bf16_to_f32(f32_to_bf16(k_hld))
        v_ref = bf16_to_f32(f32_to_bf16(v_hld))

        o_gpu = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                         T_new=T_new, pos0=pos0, capacity=capacity,
                                         bf16=True, fuse_gate=True, split=False)
        o_ref = _ref_prefill(q, k_ref, v_ref, gate, pos0, T_new, fuse_gate=True)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_BF16KV, atol=ATOL_BF16KV,
            err_msg=f"bf16kv T={T_new} pos0={pos0}",
        )

    @pytest.mark.parametrize("T_new,pos0", [(64, 37), (300, 0)])
    def test_no_gate(self, dev, T_new, pos0):
        """With ATTNS_FUSE_GATE=False, output is raw attention."""
        L_total  = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 503 + pos0 + 3)

        q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate  = np.zeros((T_new, HQ * HD), dtype=np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_gpu = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                         T_new=T_new, pos0=pos0, capacity=capacity,
                                         bf16=False, fuse_gate=False, split=False)
        o_ref = _ref_prefill(q, k_hld, v_hld, gate, pos0, T_new, fuse_gate=False)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_PLAIN, atol=ATOL_PLAIN,
            err_msg=f"no_gate T={T_new} pos0={pos0}",
        )


# ===========================================================================
# TestAttnsSplit — correctness, split-bf16 mode (FC28=True)
# ===========================================================================

class TestAttnsSplit:

    @pytest.mark.parametrize("T_new,pos0", [
        (1, 0), (64, 0), (300, 0), (512, 0),
        (1, 37), (64, 1000),
    ])
    def test_split_fp32kv(self, dev, T_new, pos0):
        """split-bf16, fp32 KV: should be significantly more accurate than plain."""
        L_total  = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 123 + pos0 * 17 + 5)

        q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate  = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

        o_gpu = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                         T_new=T_new, pos0=pos0, capacity=capacity,
                                         bf16=False, fuse_gate=True, split=True)
        # Reference: fp64 ground truth
        o_ref = _ref_prefill_f64(q, k_hld, v_hld, gate, pos0, T_new, fuse_gate=True)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_SPLIT, atol=ATOL_SPLIT,
            err_msg=f"split fp32kv T={T_new} pos0={pos0}",
        )

    @pytest.mark.parametrize("T_new,pos0", [
        (1, 0), (64, 0), (300, 1000),
    ])
    def test_split_bf16kv(self, dev, T_new, pos0):
        """split-bf16, bf16 KV cache."""
        L_total  = pos0 + T_new
        capacity = max(L_total + 16, 32)
        rng = np.random.default_rng(T_new * 777 + pos0 * 11 + 6)

        q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        v_hld = rng.standard_normal((HK, L_total, HD)).astype(np.float32)
        gate  = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)

        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        k_ref = bf16_to_f32(f32_to_bf16(k_hld))
        v_ref = bf16_to_f32(f32_to_bf16(v_hld))

        o_gpu = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                         T_new=T_new, pos0=pos0, capacity=capacity,
                                         bf16=True, fuse_gate=True, split=True)
        o_ref = _ref_prefill_f64(q, k_ref, v_ref, gate, pos0, T_new, fuse_gate=True)

        np.testing.assert_allclose(
            o_gpu, o_ref, rtol=RTOL_SPLITKV, atol=ATOL_SPLITKV,
            err_msg=f"split bf16kv T={T_new} pos0={pos0}",
        )


# ===========================================================================
# TestAttnsTiming — back-to-back GPU timestamps (original T sweep)
# ===========================================================================

class TestAttnsTiming:
    PREFILL_LENS = [128, 512, 2048]
    WARMUP = 5
    REPS   = 10

    ATTNF_BQ  = 4
    ATTNF_KTF = 16

    def _gpu_ms_attns(self, dev, q, k_cache, v_cache, gate, T_new, capacity,
                      split: bool = False, kv_bf16: bool = False):
        o = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_x = (T_new + ATTNS_BQ - 1) // ATTNS_BQ
        tg_mem = ATTNS_BK * (HD + ATTNS_HDP) * 2
        if split and not kv_bf16:
            tg_mem *= 2
        ms = dev.dispatch(
            "attns_prefill",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     gate.ravel().astype(np.float32), o,
                     np.array([T_new], dtype=np.uint32),
                     np.array([0],     dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32)],
            grid=(tg_x, HK, 1), threadgroup=(128, 1, 1),
            constants=_fc_attns(kv_bf16, True, split),
            threadgroup_memory=[tg_mem], outputs=[4],
            dispatch_threadgroups=True)
        return ms or 0.0

    def _gpu_ms_attnf(self, dev, q, k_cache, v_cache, gate, T_new, capacity):
        o = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_x = (T_new + self.ATTNF_BQ - 1) // self.ATTNF_BQ
        fc = {20: False, 21: HQ, 22: HK, 23: GQA, 24: HD, 25: 64, 26: 1e-6, 27: True}
        ms = dev.dispatch(
            "attnf_prefill",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     gate.ravel().astype(np.float32), o,
                     np.array([T_new], dtype=np.uint32),
                     np.array([0],     dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32)],
            grid=(tg_x, HK, 1), threadgroup=(128, 1, 1),
            constants=fc,
            threadgroup_memory=[self.ATTNF_KTF * HD * 4], outputs=[4],
            dispatch_threadgroups=True)
        return ms or 0.0

    def _gpu_time_it(self, fn, *args, **kwargs) -> float:
        for _ in range(self.WARMUP):
            fn(*args, **kwargs)
        return sum(fn(*args, **kwargs) for _ in range(self.REPS)) / self.REPS

    def test_prefill_timing(self, dev, capsys):
        """GPU-timestamp back-to-back: attnf / attns_plain / attns_split."""
        rng = np.random.default_rng(99)
        mlx_ref = {128: 1.0, 512: 2.5, 2048: 9.6}

        hdr = (f"\n{'T':>6}  {'attnf ms':>9}  {'plain ms':>9}  "
               f"{'split ms':>9}  {'plain/MLX':>10}  {'split/MLX':>10}  "
               f"{'plain|err|':>11}  {'split|err|':>11}")
        lines = ["\n--- prefill GPU timing (pos0=0, fp32 KV) ---", hdr]

        for T_new in self.PREFILL_LENS:
            capacity = T_new + 16
            q      = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            v_hld  = rng.standard_normal((HK, T_new, HD)).astype(np.float32)
            gate   = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

            ms_attnf = self._gpu_time_it(self._gpu_ms_attnf, dev, q, k_cache, v_cache, gate, T_new, capacity)
            ms_plain = self._gpu_time_it(self._gpu_ms_attns, dev, q, k_cache, v_cache, gate, T_new, capacity, split=False)
            ms_split = self._gpu_time_it(self._gpu_ms_attns, dev, q, k_cache, v_cache, gate, T_new, capacity, split=True)

            # Accuracy vs fp64 ref
            o_plain = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                               T_new=T_new, pos0=0, capacity=capacity,
                                               split=False)
            o_split = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                               T_new=T_new, pos0=0, capacity=capacity,
                                               split=True)
            o_ref64 = _ref_prefill_f64(q, k_hld, v_hld, gate, pos0=0, T_new=T_new)
            err_plain = float(np.max(np.abs(o_plain - o_ref64)))
            err_split = float(np.max(np.abs(o_split - o_ref64)))

            mx = mlx_ref.get(T_new, float('nan'))
            lines.append(
                f"  {T_new:5d}  {ms_attnf:9.3f}  {ms_plain:9.3f}  {ms_split:9.3f}"
                f"  {ms_plain/mx:9.2f}x  {ms_split/mx:9.2f}x"
                f"  {err_plain:11.2e}  {err_split:11.2e}"
            )

        with capsys.disabled():
            for line in lines:
                logger.info(line)


# ===========================================================================
# TestChunkedTiming — engine-realistic shapes: T_new=512, pos0 varies
# ===========================================================================

class TestChunkedTiming:
    """T_new=512 (auto-chunk size), pos0 ∈ {0, 512, 1536, 3584, 7680}."""

    WARMUP = 3
    REPS   = 5
    T_NEW  = 512
    POS0S  = [0, 512, 1536, 3584, 7680]
    ATTNF_BQ  = 4
    ATTNF_KTF = 16

    def _dispatch_ms_attns(self, dev, q, k_cache, v_cache, gate,
                            T_new, pos0, capacity, split, kv_bf16=False):
        o = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_x = (T_new + ATTNS_BQ - 1) // ATTNS_BQ
        tg_mem = ATTNS_BK * (HD + ATTNS_HDP) * 2
        if split and not kv_bf16:
            tg_mem *= 2
        ms = dev.dispatch(
            "attns_prefill",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     gate.ravel().astype(np.float32), o,
                     np.array([T_new], dtype=np.uint32),
                     np.array([pos0],  dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32)],
            grid=(tg_x, HK, 1), threadgroup=(128, 1, 1),
            constants=_fc_attns(kv_bf16, True, split),
            threadgroup_memory=[tg_mem], outputs=[4],
            dispatch_threadgroups=True)
        return ms or 0.0

    def _dispatch_ms_attnf(self, dev, q, k_cache, v_cache, gate,
                            T_new, pos0, capacity):
        o = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_x = (T_new + self.ATTNF_BQ - 1) // self.ATTNF_BQ
        fc = {20: False, 21: HQ, 22: HK, 23: GQA, 24: HD, 25: 64, 26: 1e-6, 27: True}
        ms = dev.dispatch(
            "attnf_prefill",
            buffers=[q.ravel().astype(np.float32), k_cache, v_cache,
                     gate.ravel().astype(np.float32), o,
                     np.array([T_new], dtype=np.uint32),
                     np.array([pos0],  dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32)],
            grid=(tg_x, HK, 1), threadgroup=(128, 1, 1),
            constants=fc,
            threadgroup_memory=[self.ATTNF_KTF * HD * 4], outputs=[4],
            dispatch_threadgroups=True)
        return ms or 0.0

    def _time_mlx_sdpa(self, q_np, k_hld_np, v_hld_np, pos0: int) -> float:
        """Wall-clock time for MLX scaled_dot_product_attention.

        q   : [T_new, HQ, HD]  (fp32 numpy)
        k/v : [HK, T_total, HD] (fp32 numpy)
        Uses an offset-causal boolean mask: row i attends to K rows 0..pos0+i.
        """
        import mlx.core as mx
        T_new   = q_np.shape[0]
        T_total = k_hld_np.shape[1]

        q_mx = mx.array(q_np.transpose(1, 0, 2)[np.newaxis])  # [1, HQ, T_new, HD]
        k_mx = mx.array(k_hld_np[np.newaxis])                  # [1, HK, T_total, HD]
        v_mx = mx.array(v_hld_np[np.newaxis])                  # [1, HK, T_total, HD]

        # Offset-causal mask [1, 1, T_new, T_total]: row i attends to 0..pos0+i
        rows = np.arange(T_new, dtype=np.int32)[:, np.newaxis]   # [T_new, 1]
        cols = np.arange(T_total, dtype=np.int32)[np.newaxis, :]  # [1, T_total]
        mask_np = (cols <= (pos0 + rows)).astype(np.bool_)
        mask_mx = mx.array(mask_np[np.newaxis, np.newaxis])  # [1, 1, T_new, T_total]

        scale = float(HD ** -0.5)

        # Warmup
        for _ in range(self.WARMUP):
            o = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx,
                                                      scale=scale, mask=mask_mx)
            mx.eval(o)

        t0 = time.perf_counter()
        for _ in range(self.REPS):
            o = mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx,
                                                      scale=scale, mask=mask_mx)
            mx.eval(o)
        t1 = time.perf_counter()

        # Free MLX tensors
        del q_mx, k_mx, v_mx, mask_mx, o
        try:
            import mlx.core as mx2
            mx2.clear_cache()
        except Exception:
            pass

        return (t1 - t0) * 1e3 / self.REPS

    def test_chunked_timing(self, dev, capsys):
        """T_new=512, pos0 ∈ {0,512,1536,3584,7680}.
        Reports: attnf / plain / split / MLX SDPA (ms) and plain+split errors vs fp64.
        """
        rng = np.random.default_rng(2026)
        hdr = (f"\n{'pos0':>6}  {'attnf':>7}  {'plain':>7}  "
               f"{'split':>7}  {'MLX':>7}  "
               f"{'p/MLX':>7}  {'s/MLX':>7}  "
               f"{'p|err|':>8}  {'s|err|':>8}")
        lines = ["\n--- chunked timing: T_new=512, fp32 KV, fuse_gate=True ---", hdr]

        for pos0 in self.POS0S:
            T_new   = self.T_NEW
            T_total = pos0 + T_new
            capacity = T_total + 16

            q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
            v_hld = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
            gate  = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=False)

            # Warmup + measure
            for _ in range(self.WARMUP):
                self._dispatch_ms_attns(dev, q, k_cache, v_cache, gate,
                                        T_new, pos0, capacity, split=False)
            ms_attnf = sum(
                self._dispatch_ms_attnf(dev, q, k_cache, v_cache, gate,
                                        T_new, pos0, capacity)
                for _ in range(self.REPS)
            ) / self.REPS
            ms_plain = sum(
                self._dispatch_ms_attns(dev, q, k_cache, v_cache, gate,
                                        T_new, pos0, capacity, split=False)
                for _ in range(self.REPS)
            ) / self.REPS
            ms_split = sum(
                self._dispatch_ms_attns(dev, q, k_cache, v_cache, gate,
                                        T_new, pos0, capacity, split=True)
                for _ in range(self.REPS)
            ) / self.REPS

            # MLX SDPA (wall clock, separate measure to avoid memory overlap)
            ms_mlx = self._time_mlx_sdpa(q, k_hld, v_hld, pos0)

            # Accuracy vs fp64 ground truth
            o_plain = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                               T_new=T_new, pos0=pos0,
                                               capacity=capacity, split=False)
            o_split = _dispatch_attns_prefill(dev, q, k_cache, v_cache, gate,
                                               T_new=T_new, pos0=pos0,
                                               capacity=capacity, split=True)
            # Only compute ref for first few rows for speed (T_new=512 is slow in Python)
            T_ref = min(T_new, 16)
            o_ref64 = _ref_prefill_f64(q[:T_ref], k_hld, v_hld, gate[:T_ref],
                                        pos0, T_ref, fuse_gate=True)
            err_plain = float(np.max(np.abs(o_plain[:T_ref] - o_ref64)))
            err_split = float(np.max(np.abs(o_split[:T_ref] - o_ref64)))

            lines.append(
                f"  {pos0:5d}  {ms_attnf:7.2f}  {ms_plain:7.2f}  "
                f"{ms_split:7.2f}  {ms_mlx:7.2f}  "
                f"{ms_plain/ms_mlx:6.2f}x  {ms_split/ms_mlx:6.2f}x  "
                f"{err_plain:8.2e}  {err_split:8.2e}"
            )

        with capsys.disabled():
            for line in lines:
                logger.info(line)


# ===========================================================================
# attns_steel helpers
# ===========================================================================
STEEL_BQ = 32   # Q rows per threadgroup
STEEL_BK = 16   # KV rows per tile


def _fc_steel(fuse_gate: bool, T_new: int, pos0: int, split: bool = False) -> dict:
    kL = pos0 + T_new
    return {
        27:  fuse_gate,
        28:  split,                      # STEEL_SPLIT_BF16
        200: (T_new % STEEL_BQ == 0),   # align_Q_steel
        201: (kL    % STEEL_BK == 0),   # align_K_steel
    }


def _q_to_bf16_hf(q: np.ndarray, T_new: int) -> np.ndarray:
    """Convert Q [T_new, HQ, HD] fp32 → bf16 raw uint16, head-first [HQ, T_new, HD]."""
    return f32_to_bf16(np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32))


def _dispatch_attns_steel(dev, q: np.ndarray, k_cache, v_cache,
                           gate: np.ndarray,
                           T_new: int, pos0: int, capacity: int,
                           fuse_gate: bool = True) -> np.ndarray:
    """Dispatch attns_steel_prefill; q is [T_new, HQ, HD] (converted to bf16 head-first)."""
    q_hf     = _q_to_bf16_hf(q, T_new)   # uint16 bf16 raw bits, [HQ, T_new, HD]
    gate_hf  = np.ascontiguousarray(
        gate.reshape(T_new, HQ, HD).transpose(1, 0, 2)).ravel().astype(np.float32)
    o_out    = np.zeros(HQ * T_new * HD, dtype=np.float32)
    tg_x    = (T_new + STEEL_BQ - 1) // STEEL_BQ
    dev.dispatch(
        "attns_steel_prefill",
        buffers=[
            q_hf,
            k_cache,
            v_cache,
            gate_hf,
            o_out,
            np.array([T_new],      dtype=np.uint32),
            np.array([pos0],       dtype=np.uint32),
            np.array([capacity],   dtype=np.uint32),
            np.array([GQA],        dtype=np.uint32),
        ],
        grid=(tg_x, HQ, 1),
        threadgroup=(128, 1, 1),
        constants=_fc_steel(fuse_gate, T_new, pos0, split=False),
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(HQ, T_new, HD).transpose(1, 0, 2).copy()


def _dispatch_attns_steel_split(dev, q: np.ndarray, k_cache, v_cache,
                                 gate: np.ndarray,
                                 T_new: int, pos0: int, capacity: int,
                                 fuse_gate: bool = True) -> np.ndarray:
    """Dispatch attns_steel_prefill split mode; q is [T_new, HQ, HD] fp32."""
    q_hf     = np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32)
    gate_hf  = np.ascontiguousarray(
        gate.reshape(T_new, HQ, HD).transpose(1, 0, 2)).ravel().astype(np.float32)
    o_out    = np.zeros(HQ * T_new * HD, dtype=np.float32)
    tg_x    = (T_new + STEEL_BQ - 1) // STEEL_BQ
    dev.dispatch(
        "attns_steel_prefill",
        buffers=[
            q_hf,
            k_cache,
            v_cache,
            gate_hf,
            o_out,
            np.array([T_new],      dtype=np.uint32),
            np.array([pos0],       dtype=np.uint32),
            np.array([capacity],   dtype=np.uint32),
            np.array([GQA],        dtype=np.uint32),
        ],
        grid=(tg_x, HQ, 1),
        threadgroup=(128, 1, 1),
        constants=_fc_steel(fuse_gate, T_new, pos0, split=True),
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(HQ, T_new, HD).transpose(1, 0, 2).copy()


# ===========================================================================
# TestAttnsSteelCorrectness
# ===========================================================================

class TestAttnsSteelCorrectness:
    """Correctness of attns_steel_prefill vs fp64 reference."""

    RTOL = RTOL_BF16KV
    ATOL = ATOL_BF16KV

    def _check(self, dev, T_new, pos0, fuse_gate=True):
        rng = np.random.default_rng(hash((T_new, pos0)) & 0xFFFFFFFF)
        T_total  = pos0 + T_new
        capacity = T_total + 16
        q        = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        v_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        gate     = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        k_ref    = bf16_to_f32(k_cache.reshape(HK, capacity, HD)[:, :T_total, :])
        v_ref    = bf16_to_f32(v_cache.reshape(HK, capacity, HD)[:, :T_total, :])
        o_gpu = _dispatch_attns_steel(dev, q, k_cache, v_cache, gate,
                                       T_new=T_new, pos0=pos0,
                                       capacity=capacity, fuse_gate=fuse_gate)
        q_bf16 = bf16_to_f32(f32_to_bf16(q.ravel().astype(np.float32))).reshape(q.shape)
        o_ref = _ref_prefill(q_bf16, k_ref, v_ref, gate, pos0, T_new, fuse_gate=fuse_gate)
        np.testing.assert_allclose(o_gpu, o_ref, rtol=self.RTOL, atol=self.ATOL,
                                   err_msg=f"T_new={T_new} pos0={pos0} fuse_gate={fuse_gate}")

    def test_aligned_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0)

    def test_aligned_T64_pos0(self, dev):
        self._check(dev, T_new=64, pos0=0)

    def test_aligned_T32_pos16(self, dev):
        self._check(dev, T_new=32, pos0=16)

    def test_unaligned_T37_pos0(self, dev):
        self._check(dev, T_new=37, pos0=0)

    def test_unaligned_T37_pos21(self, dev):
        self._check(dev, T_new=37, pos0=21)

    def test_T512_pos0(self, dev):
        self._check(dev, T_new=512, pos0=0)

    def test_T512_pos512(self, dev):
        self._check(dev, T_new=512, pos0=512)

    def test_no_gate_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0, fuse_gate=False)


# ===========================================================================
# TestAttnsSteelSplitCorrectness
# ===========================================================================

class TestAttnsSteelSplitCorrectness:
    """Correctness of attns_steel_prefill split-bf16 mode (FC28=True) vs fp64 reference.
    Q is fp32; KV is bf16.  Expected precision: max|err| ~ 1e-3 (vs ~6e-3 for plain)."""

    # Tighter tolerance since Q is no longer bf16-quantized
    RTOL = 2e-3
    ATOL = 2e-3

    def _check(self, dev, T_new, pos0, fuse_gate=True):
        rng = np.random.default_rng(hash((T_new, pos0, 99)) & 0xFFFFFFFF)
        T_total  = pos0 + T_new
        capacity = T_total + 16
        q        = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        v_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        gate     = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        k_ref    = bf16_to_f32(k_cache.reshape(HK, capacity, HD)[:, :T_total, :])
        v_ref    = bf16_to_f32(v_cache.reshape(HK, capacity, HD)[:, :T_total, :])
        o_gpu = _dispatch_attns_steel_split(dev, q, k_cache, v_cache, gate,
                                             T_new=T_new, pos0=pos0,
                                             capacity=capacity, fuse_gate=fuse_gate)
        # Reference: q is fp32 (no bf16 quantization), KV is bf16-rounded
        o_ref = _ref_prefill(q, k_ref, v_ref, gate, pos0, T_new, fuse_gate=fuse_gate)
        np.testing.assert_allclose(o_gpu, o_ref, rtol=self.RTOL, atol=self.ATOL,
                                   err_msg=f"T_new={T_new} pos0={pos0} fuse_gate={fuse_gate}")

    def test_aligned_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0)

    def test_aligned_T64_pos0(self, dev):
        self._check(dev, T_new=64, pos0=0)

    def test_aligned_T32_pos16(self, dev):
        self._check(dev, T_new=32, pos0=16)

    def test_unaligned_T37_pos0(self, dev):
        self._check(dev, T_new=37, pos0=0)

    def test_unaligned_T37_pos21(self, dev):
        self._check(dev, T_new=37, pos0=21)

    def test_T512_pos0(self, dev):
        self._check(dev, T_new=512, pos0=0)

    def test_T512_pos512(self, dev):
        self._check(dev, T_new=512, pos0=512)

    def test_no_gate_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0, fuse_gate=False)


# ===========================================================================
# TestChunkedTimingSteel
# ===========================================================================

class TestChunkedTimingSteel:
    """T_new=512, pos0 ∈ {0,512,1536,3584,7680}: attns_steel vs attns_prefill vs MLX."""

    WARMUP = 3
    REPS   = 5
    T_NEW  = 512
    POS0S  = [0, 512, 1536, 3584, 7680]

    def _ms_attns(self, dev, q, k_cache_fp32, v_cache_fp32, gate, T_new, pos0, capacity):
        o = np.zeros(T_new * HQ * HD, dtype=np.float32)
        tg_mem = ATTNS_BK * (HD + ATTNS_HDP) * 2
        dev.dispatch(
            "attns_prefill",
            buffers=[q.ravel().astype(np.float32), k_cache_fp32, v_cache_fp32,
                     gate.ravel().astype(np.float32), o,
                     np.array([T_new], dtype=np.uint32), np.array([pos0], dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32)],
            grid=((T_new + ATTNS_BQ - 1) // ATTNS_BQ, HK, 1),
            threadgroup=(128, 1, 1),
            constants=_fc_attns(False, True, False),
            threadgroup_memory=[tg_mem], outputs=[4],
            dispatch_threadgroups=True)

    def _ms_steel(self, dev, q, k_cache_bf16, v_cache_bf16, gate, T_new, pos0, capacity,
                  q_bf16_hf=None):
        q_hf   = (q_bf16_hf if q_bf16_hf is not None
                  else _q_to_bf16_hf(q, T_new))
        gate_hf = np.ascontiguousarray(
            gate.reshape(T_new, HQ, HD).transpose(1, 0, 2)).ravel().astype(np.float32)
        o = np.zeros(HQ * T_new * HD, dtype=np.float32)
        dev.dispatch(
            "attns_steel_prefill",
            buffers=[q_hf, k_cache_bf16, v_cache_bf16, gate_hf, o,
                     np.array([T_new], dtype=np.uint32), np.array([pos0], dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32), np.array([GQA], dtype=np.uint32)],
            grid=((T_new + STEEL_BQ - 1) // STEEL_BQ, HQ, 1),
            threadgroup=(128, 1, 1),
            constants=_fc_steel(True, T_new, pos0, split=False),
            outputs=[4], dispatch_threadgroups=True)

    def _ms_steel_split(self, dev, q, k_cache_bf16, v_cache_bf16, gate,
                        T_new, pos0, capacity, q_fp32_hf=None):
        q_hf    = (q_fp32_hf if q_fp32_hf is not None
                   else np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32))
        gate_hf = np.ascontiguousarray(
            gate.reshape(T_new, HQ, HD).transpose(1, 0, 2)).ravel().astype(np.float32)
        o = np.zeros(HQ * T_new * HD, dtype=np.float32)
        dev.dispatch(
            "attns_steel_prefill",
            buffers=[q_hf, k_cache_bf16, v_cache_bf16, gate_hf, o,
                     np.array([T_new], dtype=np.uint32), np.array([pos0], dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32), np.array([GQA], dtype=np.uint32)],
            grid=((T_new + STEEL_BQ - 1) // STEEL_BQ, HQ, 1),
            threadgroup=(128, 1, 1),
            constants=_fc_steel(True, T_new, pos0, split=True),
            outputs=[4], dispatch_threadgroups=True)

    def _time_mlx_sdpa(self, q_np, k_hld_np, v_hld_np, pos0, causal=False):
        """Time MLX SDPA. causal=False uses explicit offset-causal mask; causal=True uses builtin."""
        import mlx.core as mx
        T_new = q_np.shape[0]; T_total = k_hld_np.shape[1]
        q_mx = mx.array(q_np.transpose(1, 0, 2)[np.newaxis])
        k_mx = mx.array(k_hld_np[np.newaxis]); v_mx = mx.array(v_hld_np[np.newaxis])
        scale = float(HD**-0.5)
        if causal:
            # Pad K/V to q_len on the right so causal=True aligns correctly for prefill with pos0>0
            # MLX causal=True masks col > row; for offset-causal we need an explicit mask anyway.
            # Use causal=True only when pos0==0 (q_len==k_len); otherwise fall back to explicit mask.
            if pos0 == 0:
                call = lambda: mx.fast.scaled_dot_product_attention(
                    q_mx, k_mx, v_mx, scale=scale, mask=None)
            else:
                rows = np.arange(T_new, dtype=np.int32)[:, np.newaxis]
                cols = np.arange(T_total, dtype=np.int32)[np.newaxis, :]
                mask_mx = mx.array((cols <= (pos0 + rows)).astype(np.bool_)[np.newaxis, np.newaxis])
                call = lambda: mx.fast.scaled_dot_product_attention(
                    q_mx, k_mx, v_mx, scale=scale, mask=mask_mx)
        else:
            rows = np.arange(T_new, dtype=np.int32)[:, np.newaxis]
            cols = np.arange(T_total, dtype=np.int32)[np.newaxis, :]
            mask_mx = mx.array((cols <= (pos0 + rows)).astype(np.bool_)[np.newaxis, np.newaxis])
            call = lambda: mx.fast.scaled_dot_product_attention(
                q_mx, k_mx, v_mx, scale=scale, mask=mask_mx)
        for _ in range(3):
            mx.eval(call())
        t0 = time.perf_counter()
        for _ in range(self.REPS):
            mx.eval(call())
        t1 = time.perf_counter()
        try: mx.clear_cache()
        except Exception: pass
        return (t1 - t0) * 1e3 / self.REPS

    def test_chunked_timing_steel(self, dev, capsys):
        """T_new=512, pos0 ∈ {0,1536,7680}: plain / split / MLX timing + error vs fp64."""
        POS0S = [0, 1536, 7680]
        hdr = (f"\n{'pos0':>6}  {'plain ms':>9}  {'split ms':>9}  "
               f"{'MLX(best)':>10}  "
               f"{'p/MLX':>6}  {'s/MLX':>6}  "
               f"{'plain|err|':>11}  {'split|err|':>11}")
        lines = ["\n--- chunked timing steel: T_new=512, bf16 KV, fuse_gate=True ---", hdr]

        for pos0 in POS0S:
            T_new = self.T_NEW; T_total = pos0 + T_new; capacity = T_total + 16
            rng2  = np.random.default_rng(hash(pos0) & 0xFFFFFFFF)
            q     = rng2.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld = rng2.standard_normal((HK, T_total, HD)).astype(np.float32)
            v_hld = rng2.standard_normal((HK, T_total, HD)).astype(np.float32)
            gate  = rng2.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_bf16, v_bf16 = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)

            # Pre-compute both Q forms outside timed loop
            q_bf16_hf = _q_to_bf16_hf(q, T_new)
            q_fp32_hf = np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32)

            for _ in range(self.WARMUP):
                self._ms_steel(dev, q, k_bf16, v_bf16, gate, T_new, pos0, capacity,
                                q_bf16_hf=q_bf16_hf)
                self._ms_steel_split(dev, q, k_bf16, v_bf16, gate, T_new, pos0, capacity,
                                     q_fp32_hf=q_fp32_hf)
            t0 = time.perf_counter()
            for _ in range(self.REPS):
                self._ms_steel(dev, q, k_bf16, v_bf16, gate, T_new, pos0, capacity,
                                q_bf16_hf=q_bf16_hf)
            ms_plain = (time.perf_counter() - t0) * 1e3 / self.REPS
            t0 = time.perf_counter()
            for _ in range(self.REPS):
                self._ms_steel_split(dev, q, k_bf16, v_bf16, gate, T_new, pos0, capacity,
                                     q_fp32_hf=q_fp32_hf)
            ms_split = (time.perf_counter() - t0) * 1e3 / self.REPS

            ms_mlx_m = self._time_mlx_sdpa(q, k_hld, v_hld, pos0, causal=False)
            ms_mlx_c = self._time_mlx_sdpa(q, k_hld, v_hld, pos0, causal=True)
            ms_mlx   = min(ms_mlx_m, ms_mlx_c)

            # Error vs fp64 reference (first T_ref rows, bf16 KV rounded to match GPU)
            T_ref = min(T_new, 16)
            k_ref = bf16_to_f32(k_bf16.reshape(HK, capacity, HD)[:, :T_total, :])
            v_ref = bf16_to_f32(v_bf16.reshape(HK, capacity, HD)[:, :T_total, :])
            o_plain  = _dispatch_attns_steel(dev, q, k_bf16, v_bf16, gate,
                                              T_new=T_new, pos0=pos0, capacity=capacity)
            o_split  = _dispatch_attns_steel_split(dev, q, k_bf16, v_bf16, gate,
                                                    T_new=T_new, pos0=pos0, capacity=capacity)
            # Plain: Q is bf16-rounded (matches what plain kernel sees)
            q_ref_plain = bf16_to_f32(f32_to_bf16(q.ravel())).reshape(q.shape)
            o_ref64 = _ref_prefill_f64(q_ref_plain[:T_ref], k_ref, v_ref,
                                        gate[:T_ref], pos0, T_ref)
            err_plain = float(np.max(np.abs(o_plain[:T_ref] - o_ref64)))
            # Split: Q is full fp32 (matches what split kernel sees)
            o_ref64_sp = _ref_prefill_f64(q[:T_ref], k_ref, v_ref,
                                           gate[:T_ref], pos0, T_ref)
            err_split = float(np.max(np.abs(o_split[:T_ref] - o_ref64_sp)))

            lines.append(
                f"  {pos0:5d}  {ms_plain:9.3f}  {ms_split:9.3f}  "
                f"  {ms_mlx:9.3f}  "
                f"  {ms_plain/ms_mlx:5.2f}x  {ms_split/ms_mlx:5.2f}x  "
                f"  {err_plain:10.2e}  {err_split:10.2e}"
            )

        with capsys.disabled():
            for line in lines:
                logger.info(line)


# ===========================================================================
# attns_mfa helpers
# ===========================================================================
MFA_BQ = 16    # Q rows per threadgroup
MFA_BK = 128   # KV rows per traversal step
MFA_DBLK = 32  # D-block size
MFA_LDKV_PAD = 8  # padding for bank-conflict avoidance

# TGSM: KV_smem [128x40] bfloat only = 10240 bytes (Q_smem removed; Q loaded device-direct)
MFA_KV_SMEM = MFA_BK  * (MFA_DBLK + MFA_LDKV_PAD) * 2  # 10240 bytes
MFA_TGSM    = MFA_KV_SMEM                                 # 10240 bytes


def _fc_mfa(fuse_gate: bool, T_new: int, pos0: int, split: bool = False) -> dict:
    kL = pos0 + T_new
    return {
        27:  fuse_gate,
        28:  split,
        200: (T_new % MFA_BQ == 0),
        201: (kL    % MFA_BK == 0),
    }


def _dispatch_attns_mfa(dev, q: np.ndarray, k_cache, v_cache,
                         gate: np.ndarray,
                         T_new: int, pos0: int, capacity: int,
                         fuse_gate: bool = True,
                         split: bool = False) -> np.ndarray:
    """Dispatch attns_mfa_prefill.
    q  : [T_new, HQ, HD] fp32 — converted to bf16 head-first (plain) or fp32 head-first (split)
    Returns [T_new, HQ, HD] fp32.
    """
    if not split:
        q_hf = f32_to_bf16(np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32))
    else:
        q_hf = np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32)

    gate_hf = np.ascontiguousarray(
        gate.reshape(T_new, HQ, HD).transpose(1, 0, 2)).ravel().astype(np.float32)
    o_out   = np.zeros(HQ * T_new * HD, dtype=np.float32)
    tg_x    = (T_new + MFA_BQ - 1) // MFA_BQ

    dev.dispatch(
        "attns_mfa_prefill",
        buffers=[
            q_hf,
            k_cache,
            v_cache,
            gate_hf,
            o_out,
            np.array([T_new],      dtype=np.uint32),
            np.array([pos0],       dtype=np.uint32),
            np.array([capacity],   dtype=np.uint32),
            np.array([GQA],        dtype=np.uint32),
        ],
        grid=(tg_x, HQ, 1),
        threadgroup=(64, 1, 1),
        constants=_fc_mfa(fuse_gate, T_new, pos0, split),
        threadgroup_memory=[MFA_TGSM],
        outputs=[4],
        dispatch_threadgroups=True,
    )
    return o_out.reshape(HQ, T_new, HD).transpose(1, 0, 2).copy()


# ===========================================================================
# TestAttnsMfaCorrectness — plain bf16 mode
# ===========================================================================

class TestAttnsMfaCorrectness:
    """Correctness of attns_mfa_prefill vs fp64 reference (plain mode, bf16 KV)."""

    RTOL = RTOL_BF16KV
    ATOL = ATOL_BF16KV

    def _check(self, dev, T_new, pos0, fuse_gate=True):
        rng      = np.random.default_rng(hash((T_new, pos0, 42)) & 0xFFFFFFFF)
        T_total  = pos0 + T_new
        capacity = T_total + 16
        q        = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        v_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        gate     = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        k_ref    = bf16_to_f32(k_cache.reshape(HK, capacity, HD)[:, :T_total, :])
        v_ref    = bf16_to_f32(v_cache.reshape(HK, capacity, HD)[:, :T_total, :])

        o_gpu = _dispatch_attns_mfa(dev, q, k_cache, v_cache, gate,
                                     T_new=T_new, pos0=pos0,
                                     capacity=capacity, fuse_gate=fuse_gate, split=False)
        q_bf16 = bf16_to_f32(f32_to_bf16(q.ravel())).reshape(q.shape)
        o_ref  = _ref_prefill(q_bf16, k_ref, v_ref, gate, pos0, T_new, fuse_gate=fuse_gate)
        np.testing.assert_allclose(o_gpu, o_ref, rtol=self.RTOL, atol=self.ATOL,
                                   err_msg=f"T_new={T_new} pos0={pos0} fuse_gate={fuse_gate}")

    def test_aligned_T16_pos0(self, dev):
        self._check(dev, T_new=16, pos0=0)

    def test_aligned_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0)

    def test_aligned_T128_pos0(self, dev):
        self._check(dev, T_new=128, pos0=0)

    def test_aligned_T16_pos16(self, dev):
        self._check(dev, T_new=16, pos0=16)

    def test_unaligned_T37_pos0(self, dev):
        self._check(dev, T_new=37, pos0=0)

    def test_unaligned_T37_pos21(self, dev):
        self._check(dev, T_new=37, pos0=21)

    def test_T512_pos0(self, dev):
        self._check(dev, T_new=512, pos0=0)

    def test_T512_pos512(self, dev):
        self._check(dev, T_new=512, pos0=512)

    def test_T512_pos1536(self, dev):
        self._check(dev, T_new=512, pos0=1536)

    def test_T512_pos3584(self, dev):
        self._check(dev, T_new=512, pos0=3584)

    def test_no_gate_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0, fuse_gate=False)

    def test_no_gate_T37_pos21(self, dev):
        self._check(dev, T_new=37, pos0=21, fuse_gate=False)


# ===========================================================================
# TestAttnsMfaSplitCorrectness — split bf16 mode (FC28=True)
# ===========================================================================

class TestAttnsMfaSplitCorrectness:
    """Correctness of attns_mfa_prefill split-bf16 mode.
    Q is fp32; KV is bf16.  Expected precision tighter than plain (~1e-3)."""

    RTOL = 2e-3
    ATOL = 2e-3

    def _check(self, dev, T_new, pos0, fuse_gate=True):
        rng      = np.random.default_rng(hash((T_new, pos0, 77)) & 0xFFFFFFFF)
        T_total  = pos0 + T_new
        capacity = T_total + 16
        q        = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
        k_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        v_hld    = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
        gate     = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
        k_cache, v_cache = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)
        k_ref    = bf16_to_f32(k_cache.reshape(HK, capacity, HD)[:, :T_total, :])
        v_ref    = bf16_to_f32(v_cache.reshape(HK, capacity, HD)[:, :T_total, :])

        o_gpu = _dispatch_attns_mfa(dev, q, k_cache, v_cache, gate,
                                     T_new=T_new, pos0=pos0,
                                     capacity=capacity, fuse_gate=fuse_gate, split=True)
        # Reference uses full fp32 Q (not bf16-rounded)
        o_ref = _ref_prefill(q, k_ref, v_ref, gate, pos0, T_new, fuse_gate=fuse_gate)
        np.testing.assert_allclose(o_gpu, o_ref, rtol=self.RTOL, atol=self.ATOL,
                                   err_msg=f"split T_new={T_new} pos0={pos0}")

    def test_aligned_T16_pos0(self, dev):
        self._check(dev, T_new=16, pos0=0)

    def test_aligned_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0)

    def test_unaligned_T37_pos0(self, dev):
        self._check(dev, T_new=37, pos0=0)

    def test_unaligned_T37_pos21(self, dev):
        self._check(dev, T_new=37, pos0=21)

    def test_T512_pos0(self, dev):
        self._check(dev, T_new=512, pos0=0)

    def test_T512_pos512(self, dev):
        self._check(dev, T_new=512, pos0=512)

    def test_no_gate_T32_pos0(self, dev):
        self._check(dev, T_new=32, pos0=0, fuse_gate=False)


# ===========================================================================
# TestChunkedTimingMfa — T_new=512, pos0 ∈ {0,512,1536,3584,7680}
# Back-to-back vs attns_steel and MLX SDPA
# ===========================================================================

class TestChunkedTimingMfa:
    """T_new=512 at engine-realistic pos0 values: MFA vs steel vs MLX SDPA (bf16 KV).
    Target: attns_mfa_prefill ≤ 1.1× MLX at every pos0 in plain mode."""

    WARMUP = 3
    REPS   = 5
    T_NEW  = 512
    POS0S  = [0, 512, 1536, 3584, 7680]

    def _ms_mfa(self, dev, q_bf16_hf, k_cache_bf16, v_cache_bf16, gate_hf,
                T_new, pos0, capacity, split=False, q_fp32_hf=None):
        q_buf = q_fp32_hf if split else q_bf16_hf
        o = np.zeros(HQ * T_new * HD, dtype=np.float32)
        tg_x = (T_new + MFA_BQ - 1) // MFA_BQ
        return dev.dispatch(
            "attns_mfa_prefill",
            buffers=[q_buf, k_cache_bf16, v_cache_bf16, gate_hf, o,
                     np.array([T_new], dtype=np.uint32), np.array([pos0], dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32), np.array([GQA], dtype=np.uint32)],
            grid=(tg_x, HQ, 1), threadgroup=(64, 1, 1),
            constants=_fc_mfa(True, T_new, pos0, split),
            threadgroup_memory=[MFA_TGSM], outputs=[4],
            dispatch_threadgroups=True) or 0.0

    def _ms_steel(self, dev, q_bf16_hf, k_cache_bf16, v_cache_bf16, gate_hf,
                  T_new, pos0, capacity):
        o = np.zeros(HQ * T_new * HD, dtype=np.float32)
        tg_x = (T_new + STEEL_BQ - 1) // STEEL_BQ
        return dev.dispatch(
            "attns_steel_prefill",
            buffers=[q_bf16_hf, k_cache_bf16, v_cache_bf16, gate_hf, o,
                     np.array([T_new], dtype=np.uint32), np.array([pos0], dtype=np.uint32),
                     np.array([capacity], dtype=np.uint32), np.array([GQA], dtype=np.uint32)],
            grid=(tg_x, HQ, 1), threadgroup=(128, 1, 1),
            constants=_fc_steel(True, T_new, pos0, split=False),
            outputs=[4], dispatch_threadgroups=True) or 0.0

    def _time_mlx(self, q_np, k_hld_np, v_hld_np, pos0):
        import mlx.core as mx
        T_new   = q_np.shape[0]
        T_total = k_hld_np.shape[1]
        q_mx = mx.array(q_np.transpose(1, 0, 2)[np.newaxis])
        k_mx = mx.array(k_hld_np[np.newaxis])
        v_mx = mx.array(v_hld_np[np.newaxis])
        rows  = np.arange(T_new)[:, np.newaxis]
        cols  = np.arange(T_total)[np.newaxis, :]
        mask  = mx.array((cols <= (pos0 + rows)).astype(np.bool_)[np.newaxis, np.newaxis])
        scale = float(HD ** -0.5)
        for _ in range(self.WARMUP):
            mx.eval(mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale, mask=mask))
        import time
        t0 = time.perf_counter()
        for _ in range(self.REPS):
            mx.eval(mx.fast.scaled_dot_product_attention(q_mx, k_mx, v_mx, scale=scale, mask=mask))
        ms = (time.perf_counter() - t0) * 1e3 / self.REPS
        try: mx.clear_cache()
        except Exception: pass
        return ms

    def test_chunked_timing_mfa(self, dev, capsys):
        """T_new=512, pos0 ∈ {0,512,1536,3584,7680}.
        Reports: mfa_plain / mfa_split / steel_plain / MLX (ms) and ratio.
        Target: mfa_plain/MLX ≤ 1.1 at every pos0."""
        import mlx.core as mx
        mx.set_memory_limit(1_500_000_000)

        rng = np.random.default_rng(2026)
        hdr = (f"\n{'pos0':>6}  {'mfa_p':>7}  {'mfa_s':>7}  {'steel':>7}  "
               f"{'MLX':>7}  {'p/MLX':>7}  {'s/MLX':>7}  "
               f"{'p|err|':>8}  {'s|err|':>8}")
        lines = ["\n--- MFA timing: T_new=512, bf16 KV, fuse_gate=True ---", hdr]

        for pos0 in self.POS0S:
            T_new   = self.T_NEW
            T_total = pos0 + T_new
            capacity = T_total + 16

            q     = rng.standard_normal((T_new, HQ, HD)).astype(np.float32)
            k_hld = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
            v_hld = rng.standard_normal((HK, T_total, HD)).astype(np.float32)
            gate  = rng.standard_normal((T_new, HQ * HD)).astype(np.float32)
            k_bf16, v_bf16 = _fill_kv_cache(k_hld, v_hld, capacity, bf16=True)

            q_bf16_hf = f32_to_bf16(np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32))
            q_fp32_hf = np.ascontiguousarray(q.transpose(1, 0, 2)).ravel().astype(np.float32)
            gate_hf   = np.ascontiguousarray(
                gate.reshape(T_new, HQ, HD).transpose(1, 0, 2)).ravel().astype(np.float32)

            # Warmup
            for _ in range(self.WARMUP):
                self._ms_mfa(dev, q_bf16_hf, k_bf16, v_bf16, gate_hf, T_new, pos0, capacity)

            ms_mfa_p = sum(self._ms_mfa(dev, q_bf16_hf, k_bf16, v_bf16, gate_hf,
                                         T_new, pos0, capacity, split=False)
                           for _ in range(self.REPS)) / self.REPS
            ms_mfa_s = sum(self._ms_mfa(dev, q_bf16_hf, k_bf16, v_bf16, gate_hf,
                                         T_new, pos0, capacity, split=True,
                                         q_fp32_hf=q_fp32_hf)
                           for _ in range(self.REPS)) / self.REPS
            ms_steel = sum(self._ms_steel(dev, q_bf16_hf, k_bf16, v_bf16, gate_hf,
                                          T_new, pos0, capacity)
                           for _ in range(self.REPS)) / self.REPS

            mx.clear_cache()
            ms_mlx = self._time_mlx(q, k_hld, v_hld, pos0)

            # Accuracy vs fp64 ground truth (first T_ref rows for speed)
            T_ref   = min(T_new, 16)
            k_ref   = bf16_to_f32(k_bf16.reshape(HK, capacity, HD)[:, :T_total, :])
            v_ref   = bf16_to_f32(v_bf16.reshape(HK, capacity, HD)[:, :T_total, :])
            o_mfa_p = _dispatch_attns_mfa(dev, q, k_bf16, v_bf16, gate,
                                           T_new=T_new, pos0=pos0, capacity=capacity,
                                           fuse_gate=True, split=False)
            o_mfa_s = _dispatch_attns_mfa(dev, q, k_bf16, v_bf16, gate,
                                           T_new=T_new, pos0=pos0, capacity=capacity,
                                           fuse_gate=True, split=True)
            q_bf16_ref = bf16_to_f32(f32_to_bf16(q.ravel())).reshape(q.shape)
            o_ref64_p  = _ref_prefill_f64(q_bf16_ref[:T_ref], k_ref, v_ref,
                                           gate[:T_ref], pos0, T_ref)
            o_ref64_s  = _ref_prefill_f64(q[:T_ref], k_ref, v_ref,
                                           gate[:T_ref], pos0, T_ref)
            err_p = float(np.max(np.abs(o_mfa_p[:T_ref] - o_ref64_p)))
            err_s = float(np.max(np.abs(o_mfa_s[:T_ref] - o_ref64_s)))

            lines.append(
                f"  {pos0:5d}  {ms_mfa_p:7.2f}  {ms_mfa_s:7.2f}  {ms_steel:7.2f}  "
                f"{ms_mlx:7.2f}  {ms_mfa_p/ms_mlx:6.2f}x  {ms_mfa_s/ms_mlx:6.2f}x  "
                f"{err_p:8.2e}  {err_s:8.2e}"
            )

        with capsys.disabled():
            for line in lines:
                logger.info(line)
