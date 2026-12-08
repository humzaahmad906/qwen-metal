"""
tests/kernels/test_pointwise.py — correctness tests for pointwise.metal.

Kernels under test
------------------
  rms_norm          Qwen3_5RMSNorm (1+w form); plain and fused-residual variants
  qk_norm_rope      Per-head RMS norm + M-RoPE for full-attention layers
  swiglu            SwiGLU: silu(gate) * up  (fp32)
  sigmoid_gate_mul  x * sigmoid(gate)  (fp32 attention output gate)
  add_f32           Residual add  (fp32)

Tolerance rationale
-------------------
rms_norm / qk_norm_rope:
  Norm weights are bf16-rounded (7 mantissa bits).  Both kernel and NumPy
  reference use the SAME bf16-rounded weight values, so their arithmetic
  differs only by fp32 addition ordering (variance accumulation).
  Expected: atol=1e-5, rtol=1e-4.

qk_norm_rope with large position offset (100000):
  Low-frequency RoPE components produce angles up to ~100000 radians.
  fp32 trig range-reduction on GPU vs CPU may differ by O(eps_f32 * |angle|)
  ≈ 6e-3 ULP on the angle.  Conservative: atol=5e-3, rtol=5e-3.

swiglu / sigmoid_gate_mul / add_f32:
  Pure fp32, no weight quantization, single-pass.  atol=1e-6, rtol=1e-6.

HF real-data check (qk_norm_rope):
  Feeds HF fp32 intermediate q_proj/k_proj outputs into the kernel with real
  bf16 checkpoint weights, then compares against HF q_norm_out + reference RoPE.
  Norm fp32 rounding order differs from HF — allow atol=5e-4, rtol=1e-3.
  Skipped if fp32 intermediates or model safetensors are absent.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
try:
    import _qie
    from python.qie.bf16 import f32_to_bf16, bf16_to_f32
except ImportError as exc:
    pytest.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

# Reference implementations from the read-only np_qwen35.py
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "tests", "ref"))
from np_qwen35 import (
    rms_norm as np_rms_norm,
    build_inv_freq,
    mrope_frequencies,
    apply_mrope,
    swiglu as np_swiglu,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths / availability guards
# ---------------------------------------------------------------------------
_DATA_DIR = os.path.join(_REPO, "tests", "ref", "data")
_FP32_DIR = os.path.join(_DATA_DIR, "fp32", "intermediates")
_ST_FILE  = os.path.join(
    _REPO, "models", "Qwen3.5-0.8B",
    "model.safetensors-00001-of-00001.safetensors",
)
_hf_data_available = (
    os.path.isdir(_FP32_DIR)
    and os.path.isfile(os.path.join(_FP32_DIR, "chinese_layer3_q_proj_out.npy"))
    and os.path.isfile(os.path.join(_FP32_DIR, "chinese_layer3_k_proj_out.npy"))
    and os.path.isfile(os.path.join(_FP32_DIR, "chinese_layer3_q_norm_out.npy"))
    and os.path.isfile(os.path.join(_FP32_DIR, "chinese_layer3_k_norm_out.npy"))
    and os.path.isfile(_ST_FILE)
)

skip_hf = pytest.mark.skipif(
    not _hf_data_available,
    reason="HF fp32 layer-3 intermediates or model safetensors absent",
)

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    return _qie.Device()


# ---------------------------------------------------------------------------
# Helpers — dispatch wrappers
# ---------------------------------------------------------------------------

def dispatch_rms_norm(
    dev,
    x: np.ndarray,       # [T, H] fp32
    w_u16: np.ndarray,   # [H]    uint16 (bf16 bits)
    T: int,
    H: int,
    eps: float = 1e-6,
    fused: bool = False,
    r: np.ndarray | None = None,  # [T, H] fp32, only used when fused=True
) -> tuple[np.ndarray, np.ndarray]:
    """Run rms_norm kernel; returns (out, r_updated)."""
    out   = np.zeros_like(x)
    r_buf = r.copy() if (fused and r is not None) else np.zeros_like(x)
    T_buf = np.array([T], dtype=np.uint32)

    outputs = [2, 3] if fused else [2]
    dev.dispatch(
        "rms_norm",
        buffers=[x, w_u16, out, r_buf, T_buf],
        grid=(T, 1, 1),
        threadgroup=(32, 1, 1),
        constants={0: H, 1: fused, 2: eps},
        outputs=outputs,
        dispatch_threadgroups=True,
    )
    return out, r_buf


def dispatch_qk_norm_rope(
    dev,
    q_proj: np.ndarray,   # [T, Hq*hd*2]  fp32
    k_proj: np.ndarray,   # [T, Hk*hd]    fp32
    q_norm_w: np.ndarray, # [hd]           uint16
    k_norm_w: np.ndarray, # [hd]           uint16
    pos_ids: np.ndarray,  # [3, T]         int32
    T: int,
    Hq: int = 8,
    Hk: int = 2,
    hd: int = 256,
    rot: int = 64,
    theta: float = 1e7,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run qk_norm_rope; returns (q_out [T,Hq,hd], k_out [T,Hk,hd], gate_out [T,Hq*hd])."""
    q_out    = np.zeros((T, Hq, hd), dtype=np.float32)
    k_out    = np.zeros((T, Hk, hd), dtype=np.float32)
    gate_out = np.zeros((T, Hq * hd), dtype=np.float32)
    T_buf    = np.array([T], dtype=np.uint32)
    pos_flat = pos_ids.astype(np.int32).flatten()   # [3*T]

    # inv_freq[i] = 1 / (theta ** (i / (rot/2)))  for i in 0..rot/2-1
    inv_freq = (1.0 / (theta ** (np.arange(0, rot, 2, dtype=np.float32) / rot))).astype(np.float32)

    # FC(14)=theta removed: inv_freq is now buffer(9) per pointwise.metal ABI
    dev.dispatch(
        "qk_norm_rope",
        buffers=[q_proj, k_proj, q_norm_w, k_norm_w, pos_flat,
                 q_out, k_out, gate_out, T_buf, inv_freq],
        grid=(T, Hq + Hk, 1),
        threadgroup=(32, 1, 1),
        constants={10: Hq, 11: Hk, 12: hd, 13: rot, 15: eps},
        outputs=[5, 6, 7],
        dispatch_threadgroups=True,
    )
    return q_out, k_out, gate_out


def dispatch_swiglu(
    dev,
    gate: np.ndarray,   # [T*I] fp32
    up: np.ndarray,     # [T*I] fp32
) -> np.ndarray:
    """Run swiglu kernel; returns out [T*I] fp32."""
    n     = int(np.prod(gate.shape))
    out   = np.zeros(n, dtype=np.float32)
    n_buf = np.array([n], dtype=np.uint32)
    dev.dispatch(
        "swiglu",
        buffers=[gate.ravel(), up.ravel(), out, n_buf],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        outputs=[2],
        dispatch_threadgroups=False,
    )
    return out.reshape(gate.shape)


def dispatch_sigmoid_gate_mul(
    dev,
    x: np.ndarray,      # [T*N] fp32
    gate: np.ndarray,   # [T*N] fp32
) -> np.ndarray:
    """Run sigmoid_gate_mul; returns out same shape as x."""
    n     = int(np.prod(x.shape))
    out   = np.zeros(n, dtype=np.float32)
    n_buf = np.array([n], dtype=np.uint32)
    dev.dispatch(
        "sigmoid_gate_mul",
        buffers=[x.ravel(), gate.ravel(), out, n_buf],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        outputs=[2],
        dispatch_threadgroups=False,
    )
    return out.reshape(x.shape)


def dispatch_add_f32(
    dev,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Run add_f32; returns out same shape."""
    n     = int(np.prod(a.shape))
    out   = np.zeros(n, dtype=np.float32)
    n_buf = np.array([n], dtype=np.uint32)
    dev.dispatch(
        "add_f32",
        buffers=[a.ravel(), b.ravel(), out, n_buf],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        outputs=[2],
        dispatch_threadgroups=False,
    )
    return out.reshape(a.shape)


# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------

def _ref_rms_norm(x_f32: np.ndarray, w_u16: np.ndarray, eps: float) -> np.ndarray:
    """NumPy RMSNorm using bf16-rounded weight (matches kernel's weight path)."""
    w_f32 = bf16_to_f32(w_u16)
    return np_rms_norm(x_f32, w_f32, eps)


def _build_q_proj(q_hd: np.ndarray, gate_hd: np.ndarray) -> np.ndarray:
    """Interleave q and gate into q_proj layout [T, Hq, hd] → [T, Hq*hd*2]."""
    T, Hq, hd = q_hd.shape
    q_proj = np.zeros((T, Hq * hd * 2), dtype=np.float32)
    for h in range(Hq):
        q_proj[:, h * hd * 2 : h * hd * 2 + hd]        = q_hd[:, h, :]
        q_proj[:, h * hd * 2 + hd : h * hd * 2 + 2 * hd] = gate_hd[:, h, :]
    return q_proj


def _ref_qk_norm_rope(
    q_hd: np.ndarray,    # [T, Hq, hd]  fp32
    k_hd: np.ndarray,    # [T, Hk, hd]  fp32
    q_norm_w: np.ndarray, # [hd] uint16
    k_norm_w: np.ndarray, # [hd] uint16
    pos_ids: np.ndarray,  # [3, T] int32
    hd: int = 256,
    rot: int = 64,
    theta: float = 1e7,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference: rms_norm per head then M-RoPE."""
    T, Hq, _ = q_hd.shape
    Hk = k_hd.shape[1]

    q_norm_w_f32 = bf16_to_f32(q_norm_w)
    k_norm_w_f32 = bf16_to_f32(k_norm_w)

    # norm per head: reshape [T, H, hd] → [T*H, hd], norm, reshape back
    q_normed = np_rms_norm(q_hd.reshape(T * Hq, hd), q_norm_w_f32, eps).reshape(T, Hq, hd)
    k_normed = np_rms_norm(k_hd.reshape(T * Hk, hd), k_norm_w_f32, eps).reshape(T, Hk, hd)

    # M-RoPE
    inv_freq = build_inv_freq(theta, rot)
    pos_3bt  = pos_ids[:, np.newaxis, :].astype(np.float32)   # [3, 1, T]
    cos, sin = mrope_frequencies(pos_3bt, inv_freq, (11, 11, 10))
    # cos, sin: [B=1, T, rot=64]

    # apply_mrope expects [B, H, T, hd]
    q_4d = q_normed[np.newaxis].transpose(0, 2, 1, 3)   # [1, Hq, T, hd]
    k_4d = k_normed[np.newaxis].transpose(0, 2, 1, 3)   # [1, Hk, T, hd]
    q_roped, k_roped = apply_mrope(q_4d, k_4d, cos, sin, rot)
    # Back to [T, H, hd]
    q_out = q_roped[0].transpose(1, 0, 2)  # [T, Hq, hd]
    k_out = k_roped[0].transpose(1, 0, 2)  # [T, Hk, hd]
    return q_out.astype(np.float32), k_out.astype(np.float32)


def _text_pos_ids(T: int, offset: int = 0) -> np.ndarray:
    """Return [3, T] int32 position ids for text mode (all channels equal)."""
    pos = np.arange(offset, offset + T, dtype=np.int32)
    return np.stack([pos, pos, pos], axis=0)   # [3, T]


# ---------------------------------------------------------------------------
# Tests — rms_norm
# ---------------------------------------------------------------------------

class TestRmsNorm:
    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    @pytest.mark.parametrize("H", [128, 256, 1024])
    def test_rms_norm_plain(self, dev, T, H):
        rng   = np.random.default_rng(seed=(T * 7919 + H))
        x     = rng.standard_normal((T, H)).astype(np.float32)
        w_u16 = f32_to_bf16(rng.standard_normal(H).astype(np.float32))

        out, _ = dispatch_rms_norm(dev, x, w_u16, T, H)
        expected = _ref_rms_norm(x, w_u16, 1e-6)

        np.testing.assert_allclose(
            out, expected, atol=1e-5, rtol=1e-4,
            err_msg=f"rms_norm plain T={T} H={H}",
        )

    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    @pytest.mark.parametrize("H", [128, 256, 1024])
    def test_rms_norm_fused_residual_output(self, dev, T, H):
        """Fused variant: out == rms_norm(x + r)."""
        rng   = np.random.default_rng(seed=(T * 6271 + H + 1))
        x     = rng.standard_normal((T, H)).astype(np.float32)
        r     = rng.standard_normal((T, H)).astype(np.float32)
        w_u16 = f32_to_bf16(rng.standard_normal(H).astype(np.float32))

        out, r_updated = dispatch_rms_norm(dev, x, w_u16, T, H, fused=True, r=r)
        s_ref  = x + r
        expected_out = _ref_rms_norm(s_ref, w_u16, 1e-6)

        np.testing.assert_allclose(
            out, expected_out, atol=1e-5, rtol=1e-4,
            err_msg=f"rms_norm fused out T={T} H={H}",
        )

    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    @pytest.mark.parametrize("H", [128, 256, 1024])
    def test_rms_norm_fused_residual_buffer(self, dev, T, H):
        """Fused variant: residual buffer updated to x + r."""
        rng   = np.random.default_rng(seed=(T * 4111 + H + 2))
        x     = rng.standard_normal((T, H)).astype(np.float32)
        r     = rng.standard_normal((T, H)).astype(np.float32)
        w_u16 = f32_to_bf16(rng.standard_normal(H).astype(np.float32))

        _, r_updated = dispatch_rms_norm(dev, x, w_u16, T, H, fused=True, r=r)

        np.testing.assert_allclose(
            r_updated, x + r, atol=1e-6, rtol=1e-6,
            err_msg=f"rms_norm fused residual update T={T} H={H}",
        )

    def test_rms_norm_eps_effect(self, dev):
        """Epsilon: very small x with large eps rounds toward zero (not NaN)."""
        T, H  = 4, 256
        x     = np.full((T, H), 1e-20, dtype=np.float32)
        w_u16 = f32_to_bf16(np.zeros(H, dtype=np.float32))  # w=0 → (1+w)=1
        out, _ = dispatch_rms_norm(dev, x, w_u16, T, H, eps=1.0)
        # With eps=1.0 >> mean(x^2) ≈ 0: out ≈ x/sqrt(eps) = 1e-20
        assert np.all(np.isfinite(out)), "rms_norm with large eps produced non-finite output"


# ---------------------------------------------------------------------------
# Tests — qk_norm_rope
# ---------------------------------------------------------------------------

Hq_DEFAULT = 8
Hk_DEFAULT = 2
HD_DEFAULT = 256
ROT_DEFAULT = 64
THETA_DEFAULT = 1e7
EPS_DEFAULT = 1e-6

class TestQkNormRope:

    def _random_inputs(self, T: int, rng: np.random.Generator):
        """Generate synthetic q_proj, k_proj, norm weights, pos_ids."""
        Hq, Hk, hd = Hq_DEFAULT, Hk_DEFAULT, HD_DEFAULT

        q_hd   = rng.standard_normal((T, Hq, hd)).astype(np.float32)
        gate_hd = rng.standard_normal((T, Hq, hd)).astype(np.float32)
        k_hd   = rng.standard_normal((T, Hk, hd)).astype(np.float32)

        q_proj = _build_q_proj(q_hd, gate_hd)   # [T, Hq*hd*2]
        k_proj = k_hd.reshape(T, Hk * hd)       # [T, Hk*hd]

        q_norm_w = f32_to_bf16(rng.standard_normal(hd).astype(np.float32) * 0.1)
        k_norm_w = f32_to_bf16(rng.standard_normal(hd).astype(np.float32) * 0.1)

        return q_proj, k_proj, q_hd, gate_hd, k_hd, q_norm_w, k_norm_w

    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    def test_qk_norm_rope_text_positions(self, dev, T):
        """Text positions (all T/H/W channels equal).

        Tolerance scales with T: for position p, the low-frequency RoPE
        component (inv_freq[0]=1) produces angle=p.  fp32 trig range-reduction
        error is O(p * eps_f32) ≈ p * 1.2e-7.  For T=2048, max p=2047 gives
        error ≈ 2.5e-4; for T=128, max error ≈ 1.5e-5.
        """
        rng = np.random.default_rng(seed=(T * 3571 + 1))
        q_proj, k_proj, q_hd, gate_hd, k_hd, q_norm_w, k_norm_w = \
            self._random_inputs(T, rng)
        pos_ids = _text_pos_ids(T, offset=0)

        q_out, k_out, gate_out = dispatch_qk_norm_rope(
            dev, q_proj, k_proj, q_norm_w, k_norm_w, pos_ids, T)

        q_ref, k_ref = _ref_qk_norm_rope(
            q_hd, k_hd, q_norm_w, k_norm_w, pos_ids)
        gate_ref = gate_hd.reshape(T, Hq_DEFAULT * HD_DEFAULT)

        # atol = max(2e-5, T * 3e-7): covers fp32 trig error that scales with T
        tol = max(2e-5, T * 3e-7)
        np.testing.assert_allclose(q_out, q_ref, atol=tol, rtol=tol,
                                   err_msg=f"qk_norm_rope q T={T}")
        np.testing.assert_allclose(k_out, k_ref, atol=tol, rtol=tol,
                                   err_msg=f"qk_norm_rope k T={T}")
        np.testing.assert_allclose(gate_out, gate_ref, atol=1e-6, rtol=1e-6,
                                   err_msg=f"qk_norm_rope gate T={T}")

    @pytest.mark.parametrize("T", [1, 5, 128])
    def test_qk_norm_rope_large_position_offset(self, dev, T):
        """Position offset 100000: verifies correct inv_freq and channel interleaving.

        fp32 trig range-reduction for large angles (up to 100000) may lose
        significant digits: error ≈ pos * eps_f32 ≈ 100000 * 1.2e-7 ≈ 1.2e-2.
        GPU and CPU fp32 trig may differ by this amount for the same input.
        We use atol=0.05 to verify the interleaving logic without being
        sensitive to fp32 trig implementation details.
        """
        rng = np.random.default_rng(seed=(T * 2003 + 2))
        q_proj, k_proj, q_hd, gate_hd, k_hd, q_norm_w, k_norm_w = \
            self._random_inputs(T, rng)
        pos_ids = _text_pos_ids(T, offset=100000)

        q_out, k_out, _ = dispatch_qk_norm_rope(
            dev, q_proj, k_proj, q_norm_w, k_norm_w, pos_ids, T)

        q_ref, k_ref = _ref_qk_norm_rope(
            q_hd, k_hd, q_norm_w, k_norm_w, pos_ids)

        # Verify norm portion (dims >= rotary_dim=64 are pass-through, unaffected by trig)
        np.testing.assert_allclose(
            q_out[:, :, ROT_DEFAULT:], q_ref[:, :, ROT_DEFAULT:],
            atol=2e-5, rtol=1e-4,
            err_msg=f"qk_norm_rope large pos q passthrough T={T}")
        np.testing.assert_allclose(
            k_out[:, :, ROT_DEFAULT:], k_ref[:, :, ROT_DEFAULT:],
            atol=2e-5, rtol=1e-4,
            err_msg=f"qk_norm_rope large pos k passthrough T={T}")
        # Rotary slice: generous tolerance for large-angle trig
        np.testing.assert_allclose(
            q_out[:, :, :ROT_DEFAULT], q_ref[:, :, :ROT_DEFAULT],
            atol=0.05, rtol=0.05,
            err_msg=f"qk_norm_rope large pos q rotary T={T}")
        np.testing.assert_allclose(
            k_out[:, :, :ROT_DEFAULT], k_ref[:, :, :ROT_DEFAULT],
            atol=0.05, rtol=0.05,
            err_msg=f"qk_norm_rope large pos k rotary T={T}")

    @pytest.mark.parametrize("T", [5, 128])
    def test_qk_norm_rope_vision_positions(self, dev, T):
        """Vision-like positions: distinct T/H/W per token."""
        rng = np.random.default_rng(seed=(T * 1009 + 3))
        q_proj, k_proj, q_hd, gate_hd, k_hd, q_norm_w, k_norm_w = \
            self._random_inputs(T, rng)

        # Simulate vision: T increases by frame, H and W are grid indices
        t_pos = np.arange(T, dtype=np.int32)
        h_pos = (np.arange(T, dtype=np.int32) % 7)
        w_pos = (np.arange(T, dtype=np.int32) // 7)
        pos_ids = np.stack([t_pos, h_pos, w_pos], axis=0)   # [3, T]

        q_out, k_out, _ = dispatch_qk_norm_rope(
            dev, q_proj, k_proj, q_norm_w, k_norm_w, pos_ids, T)

        q_ref, k_ref = _ref_qk_norm_rope(
            q_hd, k_hd, q_norm_w, k_norm_w, pos_ids)

        np.testing.assert_allclose(q_out, q_ref, atol=2e-5, rtol=1e-4,
                                   err_msg=f"qk_norm_rope vision q T={T}")
        np.testing.assert_allclose(k_out, k_ref, atol=2e-5, rtol=1e-4,
                                   err_msg=f"qk_norm_rope vision k T={T}")

    def test_qk_norm_rope_gate_passthrough(self, dev):
        """Gate output is an exact copy of q_proj gate slice, unmodified."""
        T = 8
        rng = np.random.default_rng(42)
        Hq, Hk, hd = Hq_DEFAULT, Hk_DEFAULT, HD_DEFAULT
        q_hd    = rng.standard_normal((T, Hq, hd)).astype(np.float32)
        gate_hd = rng.standard_normal((T, Hq, hd)).astype(np.float32)
        k_hd    = rng.standard_normal((T, Hk, hd)).astype(np.float32)
        q_proj  = _build_q_proj(q_hd, gate_hd)
        k_proj  = k_hd.reshape(T, Hk * hd)
        q_norm_w = f32_to_bf16(np.zeros(hd, np.float32))
        k_norm_w = f32_to_bf16(np.zeros(hd, np.float32))
        pos_ids  = _text_pos_ids(T)

        _, _, gate_out = dispatch_qk_norm_rope(
            dev, q_proj, k_proj, q_norm_w, k_norm_w, pos_ids, T)

        gate_ref = gate_hd.reshape(T, Hq * hd)
        np.testing.assert_allclose(gate_out, gate_ref, atol=1e-6, rtol=1e-6,
                                   err_msg="gate passthrough mismatch")

    @skip_hf
    def test_qk_norm_rope_hf_checkpoint(self, dev):
        """
        Feed HF fp32 layer-3 intermediates into the kernel with real bf16 weights;
        compare q/k output against HF q_norm_out + reference RoPE.

        Tolerance rationale: fp32 rounding order in norm body (kernel vs HF)
        and trig of moderate angles (positions 0..T-1 for Chinese prompt).
        atol=5e-4, rtol=1e-3.
        """
        st = _qie.SafeTensors(_ST_FILE)

        # Layer 3 norm weights (bf16 raw bits).
        # .copy() is required because st.numpy() returns a read-only view
        # and _qie dispatch requires writable buffers.
        q_key   = "model.language_model.layers.3.self_attn.q_norm.weight"
        k_key   = "model.language_model.layers.3.self_attn.k_norm.weight"
        q_norm_w = st.numpy(q_key).copy()   # [256] uint16, writable
        k_norm_w = st.numpy(k_key).copy()   # [256] uint16, writable

        # HF fp32 intermediates
        q_proj_hf = np.load(
            os.path.join(_FP32_DIR, "chinese_layer3_q_proj_out.npy")).squeeze(0)   # [T, 4096]
        k_proj_hf = np.load(
            os.path.join(_FP32_DIR, "chinese_layer3_k_proj_out.npy")).squeeze(0)   # [T, 512]
        q_norm_hf = np.load(
            os.path.join(_FP32_DIR, "chinese_layer3_q_norm_out.npy")).squeeze(0)   # [T, 8, 256]
        k_norm_hf = np.load(
            os.path.join(_FP32_DIR, "chinese_layer3_k_norm_out.npy")).squeeze(0)   # [T, 2, 256]

        T = q_proj_hf.shape[0]
        logger.info("HF checkpoint check: T=%d tokens (Chinese prompt)", T)

        # Text-mode positions (0..T-1, all channels equal)
        pos_ids = _text_pos_ids(T, offset=0)

        # Run kernel
        q_out, k_out, _ = dispatch_qk_norm_rope(
            dev, q_proj_hf.astype(np.float32), k_proj_hf.astype(np.float32),
            q_norm_w, k_norm_w, pos_ids, T)

        # Reference: apply M-RoPE to HF q_norm_out (after HF's norm, before rope)
        inv_freq = build_inv_freq(THETA_DEFAULT, ROT_DEFAULT)
        pos_3bt  = pos_ids[:, np.newaxis, :].astype(np.float32)   # [3, 1, T]
        cos, sin = mrope_frequencies(pos_3bt, inv_freq, (11, 11, 10))
        # cos, sin: [1, T, 64]

        # q_norm_hf: [T, Hq, hd] → [1, Hq, T, hd] for apply_mrope
        q_hf_4d = q_norm_hf[np.newaxis].transpose(0, 2, 1, 3)
        k_hf_4d = k_norm_hf[np.newaxis].transpose(0, 2, 1, 3)
        q_roped, k_roped = apply_mrope(
            q_hf_4d.astype(np.float32), k_hf_4d.astype(np.float32),
            cos.astype(np.float32), sin.astype(np.float32), ROT_DEFAULT)
        q_expected = q_roped[0].transpose(1, 0, 2).astype(np.float32)  # [T, Hq, hd]
        k_expected = k_roped[0].transpose(1, 0, 2).astype(np.float32)  # [T, Hk, hd]

        np.testing.assert_allclose(
            q_out, q_expected, atol=5e-4, rtol=1e-3,
            err_msg="HF checkpoint check: q mismatch",
        )
        np.testing.assert_allclose(
            k_out, k_expected, atol=5e-4, rtol=1e-3,
            err_msg="HF checkpoint check: k mismatch",
        )
        logger.info("HF checkpoint qk_norm_rope check passed (T=%d)", T)


# ---------------------------------------------------------------------------
# Tests — swiglu
# ---------------------------------------------------------------------------

class TestSwiglu:
    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    def test_swiglu_correctness(self, dev, T):
        """out = silu(gate) * up; Qwen3.5 intermediate_size=3584."""
        I   = 3584
        rng = np.random.default_rng(seed=(T * 1301 + 10))
        gate = rng.standard_normal((T, I)).astype(np.float32)
        up   = rng.standard_normal((T, I)).astype(np.float32)

        out = dispatch_swiglu(dev, gate, up)

        # silu(x) = x * sigmoid(x)
        ref  = gate * (1.0 / (1.0 + np.exp(-gate.astype(np.float64)))).astype(np.float32)
        ref  = (ref * up).astype(np.float32)

        np.testing.assert_allclose(out, ref, atol=1e-6, rtol=1e-6,
                                   err_msg=f"swiglu T={T} I={I}")

    def test_swiglu_zero_gate(self, dev):
        """silu(0) == 0  → out == 0 regardless of up."""
        T, I = 4, 256
        gate = np.zeros((T, I), dtype=np.float32)
        up   = np.ones((T, I), dtype=np.float32)
        out  = dispatch_swiglu(dev, gate, up)
        np.testing.assert_array_equal(out, np.zeros((T, I), dtype=np.float32),
                                      err_msg="swiglu zero gate")

    def test_swiglu_large_negative_gate(self, dev):
        """silu(-large) ≈ 0 → out ≈ 0."""
        T, I = 2, 256
        gate = np.full((T, I), -20.0, dtype=np.float32)
        up   = np.ones((T, I), dtype=np.float32)
        out  = dispatch_swiglu(dev, gate, up)
        np.testing.assert_allclose(out, 0.0, atol=1e-5,
                                   err_msg="swiglu large negative gate")


# ---------------------------------------------------------------------------
# Tests — sigmoid_gate_mul
# ---------------------------------------------------------------------------

class TestSigmoidGateMul:
    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    def test_sigmoid_gate_mul_correctness(self, dev, T):
        """out = x * sigmoid(gate); N = 2048 (Qwen3.5 attention output gate)."""
        N   = 2048
        rng = np.random.default_rng(seed=(T * 2017 + 20))
        x    = rng.standard_normal((T, N)).astype(np.float32)
        gate = rng.standard_normal((T, N)).astype(np.float32)

        out = dispatch_sigmoid_gate_mul(dev, x, gate)

        ref = (x * (1.0 / (1.0 + np.exp(-gate.astype(np.float64))))).astype(np.float32)

        np.testing.assert_allclose(out, ref, atol=1e-6, rtol=1e-6,
                                   err_msg=f"sigmoid_gate_mul T={T} N={N}")

    def test_sigmoid_gate_mul_zero_gate(self, dev):
        """sigmoid(0) == 0.5 → out = x * 0.5."""
        T, N = 4, 256
        x    = np.ones((T, N), dtype=np.float32)
        gate = np.zeros((T, N), dtype=np.float32)
        out  = dispatch_sigmoid_gate_mul(dev, x, gate)
        np.testing.assert_allclose(out, 0.5, atol=1e-6,
                                   err_msg="sigmoid_gate_mul zero gate")

    def test_sigmoid_gate_mul_large_positive_gate(self, dev):
        """sigmoid(+large) ≈ 1 → out ≈ x."""
        T, N = 2, 256
        x    = np.ones((T, N), dtype=np.float32) * 3.0
        gate = np.full((T, N), 20.0, dtype=np.float32)
        out  = dispatch_sigmoid_gate_mul(dev, x, gate)
        np.testing.assert_allclose(out, 3.0, atol=1e-5,
                                   err_msg="sigmoid_gate_mul large pos gate")


# ---------------------------------------------------------------------------
# Tests — add_f32
# ---------------------------------------------------------------------------

class TestAddF32:
    @pytest.mark.parametrize("n", [1, 256, 1024, 1048576])
    def test_add_correctness(self, dev, n):
        rng = np.random.default_rng(seed=(n * 509 + 30))
        a   = rng.standard_normal(n).astype(np.float32)
        b   = rng.standard_normal(n).astype(np.float32)
        out = dispatch_add_f32(dev, a, b)
        np.testing.assert_allclose(out, a + b, atol=1e-6, rtol=1e-6,
                                   err_msg=f"add_f32 n={n}")

    def test_add_identity(self, dev):
        """a + 0 == a."""
        n   = 1024
        rng = np.random.default_rng(42)
        a   = rng.standard_normal(n).astype(np.float32)
        b   = np.zeros(n, dtype=np.float32)
        out = dispatch_add_f32(dev, a, b)
        np.testing.assert_array_equal(out, a, err_msg="add_f32 identity")

    @pytest.mark.parametrize("T", [1, 5, 128, 2048])
    def test_add_model_dim(self, dev, T):
        """Residual add at model hidden size 1024."""
        H   = 1024
        rng = np.random.default_rng(seed=T)
        a   = rng.standard_normal((T, H)).astype(np.float32)
        b   = rng.standard_normal((T, H)).astype(np.float32)
        out = dispatch_add_f32(dev, a, b)
        np.testing.assert_allclose(out, a + b, atol=1e-6, rtol=1e-6,
                                   err_msg=f"add_f32 model_dim T={T}")
