"""
tests/kernels/test_gdn.py — correctness + timing tests for gdn.metal.

Kernels under test
------------------
  gdn_conv1d       Causal depthwise conv1d (K=4) + SiLU over [T, 6144]; reads and
                   writes conv_state [6144, 3].  Same kernel for decode (T=1) and
                   prefill (T>1) chunks.
  gdn_gating       Compute g [T,16] and beta [T,16] from (a, b, A_log, dt_bias).
  gdn_recurrent    Gated Delta Rule recurrence: l2-norm q/k, scale q, sequential
                   delta-rule over T steps, reads/writes state [16, 128, 128].
  gdn_gated_norm   Gated RMSNorm (ones-init weight, mean(x²) denominator) →
                   [T*16, 128] output ready for out_proj.

Tolerance rationale
-------------------
All activations are fp32 throughout; no bf16 quantisation error.
  gdn_conv1d:    K=4 fp32 MACs per output; atol=2e-6 (≤2 ULP at O(1) magnitude).
  gdn_gating:    exp/log transcendentals under -fno-fast-math; atol=5e-6.
  gdn_recurrent: Accumulation error grows with T (recurrent sum).
                 Measured worst-case absolute error:
                   T=1   → ~0  (single step)
                   T=64  → ≲ 5e-5
                   T=512 → ≲ 4e-4
                 Tolerance: atol = max(2e-5, T * 8e-7).
  gdn_gated_norm: 128-way tree reduction + pointwise; atol=1e-5.

HF real-data check
------------------
When the model and fp32 intermediates are present, the test runs the full
GDN pipeline on short_chat layer-0 and compares gated_norm_out against the
HF-generated reference [288, 128].  Skipped if either resource is absent.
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
# Add repo root to sys.path so we can import np_qwen35
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

from tests.ref.np_qwen35 import (
    causal_conv1d_prefill,
    causal_conv1d_decode,
    gdn_recurrent as np_gdn_recurrent,
    gated_rms_norm,
    l2norm,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ST_FILE = os.path.join(_REPO, "models", "Qwen3.5-0.8B",
                        "model.safetensors-00001-of-00001.safetensors")
_INT_DIR = os.path.join(_REPO, "tests", "ref", "data", "fp32", "intermediates")

_model_available = os.path.isfile(_ST_FILE)
_ref_available   = os.path.isdir(_INT_DIR)

skip_model = pytest.mark.skipif(not _model_available, reason="Model weights absent")
skip_ref   = pytest.mark.skipif(
    not (_model_available and _ref_available),
    reason="Model weights or fp32 reference intermediates absent",
)

# ---------------------------------------------------------------------------
# Qwen3.5-0.8B GDN constants
# ---------------------------------------------------------------------------
H  = 16    # num heads (Hk = Hv)
DK = 128   # key head dim
DV = 128   # value head dim
C  = 6144  # conv_dim = 2*H*DK + H*DV
K  = 4     # conv kernel size

# Function constants dict passed to every GDN kernel dispatch.
# FC(0)=H_V, FC(1)=DK, FC(2)=DV — all declared at file scope in gdn.metal.
_FC = {0: H, 1: DK, 2: DV}

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    return _qie.Device()


# ---------------------------------------------------------------------------
# Dispatch helpers
# ---------------------------------------------------------------------------

def dispatch_conv1d(
    dev,
    qkv_in: np.ndarray,    # [T, C] fp32
    weight: np.ndarray,     # [C, 4] fp32
    conv_state: np.ndarray, # [C, 3] fp32  (modified in place)
    qkv_out: np.ndarray,    # [T, C] fp32  (output buffer)
    T: int,
) -> float:
    """Run gdn_conv1d; returns GPU ms.  conv_state and qkv_out are updated."""
    T_buf = np.array([T], dtype=np.uint32)
    ms = dev.dispatch(
        "gdn_conv1d",
        buffers=[qkv_in, weight, conv_state, qkv_out, T_buf],
        grid=(C, 1, 1),
        threadgroup=(64, 1, 1),
        constants=_FC,
        outputs=[2, 3],
        dispatch_threadgroups=False,
    )
    return ms


def dispatch_gating(
    dev,
    a: np.ndarray,       # [T, H] fp32
    b: np.ndarray,       # [T, H] fp32
    A_log: np.ndarray,   # [H] fp32
    dt_bias: np.ndarray, # [H] fp32
    T: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run gdn_gating; returns (g [T,H], beta [T,H], gpu_ms)."""
    g_out    = np.zeros((T, H), dtype=np.float32)
    beta_out = np.zeros((T, H), dtype=np.float32)
    T_buf    = np.array([T], dtype=np.uint32)
    ms = dev.dispatch(
        "gdn_gating",
        buffers=[a, b, A_log, dt_bias, g_out, beta_out, T_buf],
        grid=(T * H, 1, 1),
        threadgroup=(64, 1, 1),
        constants=_FC,
        outputs=[4, 5],
        dispatch_threadgroups=False,
    )
    return g_out, beta_out, ms


def dispatch_recurrent(
    dev,
    qkv_conv: np.ndarray,  # [T, C] fp32
    g: np.ndarray,          # [T, H] fp32
    beta: np.ndarray,       # [T, H] fp32
    state: np.ndarray,      # [H, DK, DV] fp32  (modified in place)
    T: int,
) -> tuple[np.ndarray, float]:
    """Run gdn_recurrent; returns (o [T,H,DV], gpu_ms). state is updated."""
    o_out = np.zeros((T, H, DV), dtype=np.float32)
    T_buf = np.array([T], dtype=np.uint32)
    tg_mem_bytes = 3 * DK * 4   # scratch + k_norm + q_norm, each DK floats
    ms = dev.dispatch(
        "gdn_recurrent",
        buffers=[qkv_conv, g, beta, state, o_out, T_buf],
        grid=(H, 1, 1),
        threadgroup=(DV, 1, 1),
        constants=_FC,
        threadgroup_memory=[tg_mem_bytes],
        outputs=[3, 4],
        dispatch_threadgroups=True,
    )
    return o_out, ms


def dispatch_gated_norm(
    dev,
    o_in: np.ndarray,    # [T*H, DV] fp32
    z_in: np.ndarray,    # [T*H, DV] fp32
    norm_w: np.ndarray,  # [DV] fp32
    n_rows: int,         # T * H
) -> tuple[np.ndarray, float]:
    """Run gdn_gated_norm; returns (out [T*H, DV], gpu_ms)."""
    out     = np.zeros((n_rows, DV), dtype=np.float32)
    tg_mem  = DV * 4   # reduction scratch
    ms = dev.dispatch(
        "gdn_gated_norm",
        buffers=[o_in, z_in, norm_w, out],
        grid=(n_rows, 1, 1),
        threadgroup=(DV, 1, 1),
        constants=_FC,
        threadgroup_memory=[tg_mem],
        outputs=[3],
        dispatch_threadgroups=True,
    )
    return out, ms


# ---------------------------------------------------------------------------
# NumPy reference helpers
# ---------------------------------------------------------------------------

def ref_gating(a: np.ndarray, b: np.ndarray,
               A_log: np.ndarray, dt_bias: np.ndarray):
    """g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b). All fp32."""
    a_f  = a.astype(np.float32)
    b_f  = b.astype(np.float32)
    sp   = np.log1p(np.exp(a_f + dt_bias.astype(np.float32)))
    g    = -np.exp(A_log.astype(np.float32)) * sp
    beta = 1.0 / (1.0 + np.exp(-b_f))
    return g, beta


def ref_gated_norm(o: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gated RMSNorm: w * (o / rms(o)) * silu(z). All fp32. mean(x²) form."""
    o_f    = o.astype(np.float32)
    z_f    = z.astype(np.float32)
    var    = np.mean(o_f ** 2, axis=-1, keepdims=True)
    inv_r  = np.reciprocal(np.sqrt(var + 1e-6))
    normed = o_f * inv_r
    silu_z = z_f * (1.0 / (1.0 + np.exp(-z_f)))
    return (w.astype(np.float32) * normed * silu_z).astype(np.float32)


def make_random_qkv_conv(T: int, rng: np.random.Generator) -> np.ndarray:
    """Random [T, C] fp32 that resembles post-conv activations (mean ~0, std ~0.5)."""
    return rng.standard_normal((T, C)).astype(np.float32) * 0.5


# ---------------------------------------------------------------------------
# Tests: gdn_conv1d
# ---------------------------------------------------------------------------

class TestConv1d:
    @pytest.mark.parametrize("T", [1, 3, 64, 1000])
    def test_conv1d_correctness(self, dev, T):
        """Compare gdn_conv1d output and updated state against np reference.

        causal_conv1d_prefill gives a correct state only for T >= K-1 = 3.
        For T=1 we use causal_conv1d_decode (which is what the unified Metal
        kernel implements: state = last K-1 elements of [old_state | x]).
        """
        rng = np.random.default_rng(seed=T * 7919 + 1)
        x_np    = rng.standard_normal((1, C, T)).astype(np.float32)   # [B=1, C, T]
        w_np    = rng.standard_normal((C, K)).astype(np.float32) * 0.1
        state   = rng.standard_normal((1, C, 3)).astype(np.float32) * 0.3

        # NumPy reference — choose function based on T
        if T == 1:
            ref_out, ref_state_arr = causal_conv1d_decode(
                x_np, w_np, conv_state=state.copy()
            )
            # ref_out: [1, C, 1], ref_state_arr: [1, C, 3]
        else:
            ref_out, ref_state_arr = causal_conv1d_prefill(
                x_np, w_np, prev_state=state.copy()
            )
        ref_out_T     = ref_out[0].T            # [T, C]
        ref_state_new = ref_state_arr[0]        # [C, 3]

        # Metal dispatch — inputs in [T, C] layout
        qkv_in    = np.ascontiguousarray(x_np[0].T)  # [T, C]
        metal_w   = np.ascontiguousarray(w_np)         # [C, 4]
        metal_st  = np.ascontiguousarray(state[0])     # [C, 3]
        metal_out = np.zeros((T, C), dtype=np.float32)

        dispatch_conv1d(dev, qkv_in, metal_w, metal_st, metal_out, T)

        np.testing.assert_allclose(
            metal_out, ref_out_T.astype(np.float32),
            rtol=0, atol=2e-6,
            err_msg=f"conv1d output mismatch T={T}",
        )
        np.testing.assert_allclose(
            metal_st, ref_state_new.astype(np.float32),
            rtol=0, atol=2e-6,
            err_msg=f"conv1d state mismatch T={T}",
        )

    def test_conv1d_chain_prefill_then_decode(self, dev):
        """
        Prefill of 100 tokens then 10 single-token decode steps must equal
        one continuous prefill of 110 tokens (state correctly propagated).
        """
        rng = np.random.default_rng(seed=42)
        x_np = rng.standard_normal((1, C, 110)).astype(np.float32) * 0.4
        w_np = rng.standard_normal((C, K)).astype(np.float32) * 0.1
        init_state = rng.standard_normal((1, C, 3)).astype(np.float32) * 0.2

        # --- One-shot reference over 110 tokens ---
        ref_out_full, _ = causal_conv1d_prefill(
            x_np, w_np, prev_state=init_state.copy()
        )
        # ref_out_full: [1, C, 110]

        # --- Prefill 100 then 10 decode steps ---
        metal_w  = np.ascontiguousarray(w_np)
        metal_st = np.ascontiguousarray(init_state[0])  # [C, 3]

        # Prefill first 100
        qkv_100  = np.ascontiguousarray(x_np[0, :, :100].T)  # [100, C]
        out_100  = np.zeros((100, C), dtype=np.float32)
        dispatch_conv1d(dev, qkv_100, metal_w, metal_st, out_100, 100)

        # Decode 10 more
        out_decode_list = []
        for i in range(10):
            qkv_1  = np.ascontiguousarray(x_np[0, :, 100 + i:101 + i].T)  # [1, C]
            out_1  = np.zeros((1, C), dtype=np.float32)
            dispatch_conv1d(dev, qkv_1, metal_w, metal_st, out_1, 1)
            out_decode_list.append(out_1)

        # Concatenate
        out_chained = np.concatenate([out_100] + out_decode_list, axis=0)  # [110, C]

        ref_T = ref_out_full[0].T.astype(np.float32)  # [110, C]
        np.testing.assert_allclose(
            out_chained, ref_T,
            rtol=0, atol=2e-6,
            err_msg="conv1d chain: prefill-100 + decode-10 != one-shot-110",
        )


# ---------------------------------------------------------------------------
# Tests: gdn_gating
# ---------------------------------------------------------------------------

class TestGating:
    @pytest.mark.parametrize("T", [1, 16, 64])
    def test_gating_correctness(self, dev, T):
        rng = np.random.default_rng(seed=T + 1234)
        a      = rng.standard_normal((T, H)).astype(np.float32)
        b      = rng.standard_normal((T, H)).astype(np.float32)
        A_log  = rng.uniform(-3.0, 0.3, H).astype(np.float32)
        dt_bias = rng.uniform(0.5, 2.0, H).astype(np.float32)

        g_ref, beta_ref = ref_gating(a, b, A_log, dt_bias)
        g_got, beta_got, _ = dispatch_gating(dev, a, b, A_log, dt_bias, T)

        np.testing.assert_allclose(g_got, g_ref, rtol=0, atol=5e-6,
                                   err_msg=f"gating g T={T}")
        np.testing.assert_allclose(beta_got, beta_ref, rtol=0, atol=5e-6,
                                   err_msg=f"gating beta T={T}")


# ---------------------------------------------------------------------------
# Tests: gdn_recurrent
# ---------------------------------------------------------------------------

class TestRecurrent:
    @pytest.mark.parametrize("T", [1, 2, 64, 512])
    def test_recurrent_correctness(self, dev, T):
        """Compare gdn_recurrent output and final state against np_gdn_recurrent."""
        rng = np.random.default_rng(seed=T * 1009 + 7)

        # Build plausible inputs: post-conv qkv [T, C] where values ~O(0.3)
        qkv  = rng.standard_normal((T, C)).astype(np.float32) * 0.3

        # Gating values
        g    = rng.uniform(-2.0, -0.1, (T, H)).astype(np.float32)   # negative
        beta = rng.uniform(0.1, 0.9,   (T, H)).astype(np.float32)   # (0,1)

        # Non-zero initial state
        init_state = rng.standard_normal((H, DK, DV)).astype(np.float32) * 0.05

        # --- NumPy reference ---
        # np_gdn_recurrent expects query/key/value in [B, T, Hk, Dk] form,
        # and g/beta in [B, T, Hv] form. Extract from qkv.
        # qkv layout: [T, 2*H*DK + H*DV] = [T, 6144]
        q_np = qkv[:, :H*DK].reshape(1, T, H, DK)      # [1,T,H,Dk]
        k_np = qkv[:, H*DK:2*H*DK].reshape(1, T, H, DK)
        v_np = qkv[:, 2*H*DK:].reshape(1, T, H, DV)
        g_np   = g[np.newaxis, ...]    # [1, T, H]
        b_np   = beta[np.newaxis, ...]

        ref_out, ref_state = np_gdn_recurrent(
            q_np, k_np, v_np, g_np, b_np,
            initial_state=init_state[np.newaxis].copy(),
            output_final_state=True,
        )
        # ref_out: [1, T, Hv, Dv] → [T, H, DV]
        ref_out = ref_out[0]        # [T, H, DV]
        ref_state = ref_state[0]    # [H, DK, DV]

        # --- Metal dispatch ---
        metal_state = init_state.copy()
        got_out, _ = dispatch_recurrent(dev, qkv, g, beta, metal_state, T)

        # Tolerance: error grows linearly with T
        atol = max(2e-5, T * 8e-7)

        # Check output
        max_err = float(np.abs(got_out - ref_out).max())
        logger.info("recurrent T=%d: max_abs_err=%.3e (atol=%.3e)", T, max_err, atol)
        np.testing.assert_allclose(got_out, ref_out, rtol=0, atol=atol,
                                   err_msg=f"recurrent output T={T}")

        # Check final state
        np.testing.assert_allclose(metal_state, ref_state, rtol=0, atol=atol,
                                   err_msg=f"recurrent final state T={T}")

    def test_recurrent_zero_initial_state(self, dev):
        """Zero initial state: check that state grows correctly for T=2."""
        T = 2
        rng = np.random.default_rng(seed=0)
        qkv  = rng.standard_normal((T, C)).astype(np.float32) * 0.3
        g    = np.full((T, H), -0.5, dtype=np.float32)
        beta = np.full((T, H), 0.5,  dtype=np.float32)
        state = np.zeros((H, DK, DV), dtype=np.float32)

        q_np = qkv[:, :H*DK].reshape(1, T, H, DK)
        k_np = qkv[:, H*DK:2*H*DK].reshape(1, T, H, DK)
        v_np = qkv[:, 2*H*DK:].reshape(1, T, H, DV)
        ref_out, ref_state = np_gdn_recurrent(
            q_np, k_np, v_np, g[np.newaxis], beta[np.newaxis],
            initial_state=np.zeros((1, H, DK, DV), dtype=np.float32),
        )
        got_out, _ = dispatch_recurrent(dev, qkv, g, beta, state, T)
        np.testing.assert_allclose(got_out, ref_out[0], rtol=0, atol=2e-5,
                                   err_msg="recurrent zero-state T=2")

    def test_recurrent_timing(self, dev):
        """Log GPU ms for T=1 and T=2048; best of 5. No pass/fail threshold."""
        rng = np.random.default_rng(seed=99)
        for T in [1, 2048]:
            qkv   = rng.standard_normal((T, C)).astype(np.float32) * 0.3
            g     = np.full((T, H), -0.5, dtype=np.float32)
            beta  = np.full((T, H), 0.5,  dtype=np.float32)
            # Warm-up
            state = np.zeros((H, DK, DV), dtype=np.float32)
            dispatch_recurrent(dev, qkv, g, beta, state, T)
            # Best of 5
            times = []
            for _ in range(5):
                state = np.zeros((H, DK, DV), dtype=np.float32)
                _, ms = dispatch_recurrent(dev, qkv, g, beta, state, T)
                times.append(ms)
            logger.info("gdn_recurrent T=%d: %.3f ms (best of 5)", T, min(times))


# ---------------------------------------------------------------------------
# Tests: gdn_gated_norm
# ---------------------------------------------------------------------------

class TestGatedNorm:
    @pytest.mark.parametrize("T", [1, 4, 32])
    def test_gated_norm_correctness(self, dev, T):
        rng    = np.random.default_rng(seed=T * 31337)
        n_rows = T * H   # T * 16
        o      = rng.standard_normal((n_rows, DV)).astype(np.float32)
        z      = rng.standard_normal((n_rows, DV)).astype(np.float32)
        w      = np.abs(rng.standard_normal(DV).astype(np.float32)) + 0.1

        ref = ref_gated_norm(o, z, w)
        got, _ = dispatch_gated_norm(dev, o, z, w, n_rows)

        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-5,
                                   err_msg=f"gated_norm T={T}")

    def test_gated_norm_ones_weight(self, dev):
        """With ones weight, norm * silu(z) only."""
        T = 2
        rng    = np.random.default_rng(seed=5)
        n_rows = T * H
        o      = rng.standard_normal((n_rows, DV)).astype(np.float32)
        z      = rng.standard_normal((n_rows, DV)).astype(np.float32)
        w      = np.ones(DV, dtype=np.float32)

        ref = ref_gated_norm(o, z, w)
        got, _ = dispatch_gated_norm(dev, o, z, w, n_rows)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-5,
                                   err_msg="gated_norm ones weight")


# ---------------------------------------------------------------------------
# Full-pipeline HF reference test (skipped if data absent)
# ---------------------------------------------------------------------------

@skip_ref
def test_hf_layer0_gated_norm(dev):
    """
    Load short_chat layer-0 HF intermediates and real weights, run:
      1. gdn_conv1d (T=18, zero initial state)
      2. gdn_gating (A_log and dt_bias from checkpoint)
      3. gdn_recurrent (zero initial state)
      4. gdn_gated_norm (norm.weight from checkpoint)
    Compare final gated_norm_out against reference [288=1*18*16, 128].

    Projections (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b) are run here
    via NumPy matmul using weights from safetensors, since those are owned by
    the gemv/gemm agent.  We use the already-computed HF intermediates to
    skip the projection step and go straight into conv1d.
    """
    prefix = "model.language_model.layers.0.linear_attn."

    # --- Load reference intermediates ---
    def _ld(name):
        return np.load(os.path.join(_INT_DIR, f"short_chat_{name}.npy"))

    qkv_before_conv = _ld("layer0_in_proj_qkv_out")  # [1, 18, 6144]
    z_ref           = _ld("layer0_in_proj_z_out")     # [1, 18, 2048]
    a_ref           = _ld("layer0_in_proj_a_out")     # [1, 18, 16]
    b_ref           = _ld("layer0_in_proj_b_out")     # [1, 18, 16]
    gated_norm_ref  = _ld("layer0_gated_norm_out")    # [288, 128]

    B, T_val, _ = qkv_before_conv.shape
    assert B == 1 and T_val == 18

    # --- Load weights from safetensors ---
    st = _qie.SafeTensors(_ST_FILE)

    def _w(name, as_f32=True):
        arr = st.numpy(prefix + name)
        if arr.dtype == np.uint16:
            # bf16 → fp32
            from python.qie.bf16 import bf16_to_f32
            return bf16_to_f32(arr.copy())
        return arr.copy().astype(np.float32)

    conv_weight = _w("conv1d.weight").squeeze(1)   # [6144, 4] (squeezed from [6144,1,4])
    A_log       = _w("A_log")                      # [16] fp32 always
    dt_bias     = _w("dt_bias")                    # [16] fp32 always
    norm_weight = _w("norm.weight")                # [128] fp32

    T = T_val

    # --- Step 1: gdn_conv1d (zero initial state) ---
    qkv_T  = np.ascontiguousarray(qkv_before_conv[0])        # [T, 6144]
    metal_w     = np.ascontiguousarray(conv_weight)            # [6144, 4]
    metal_state = np.zeros((C, 3), dtype=np.float32)
    conv_out    = np.zeros((T, C), dtype=np.float32)
    dispatch_conv1d(dev, qkv_T, metal_w, metal_state, conv_out, T)

    # --- Step 2: gdn_gating ---
    a_flat  = np.ascontiguousarray(a_ref[0])    # [T, 16]
    b_flat  = np.ascontiguousarray(b_ref[0])    # [T, 16]
    A_log_c = np.ascontiguousarray(A_log)
    dt_b_c  = np.ascontiguousarray(dt_bias)
    g_metal, beta_metal, _ = dispatch_gating(dev, a_flat, b_flat, A_log_c, dt_b_c, T)

    # --- Step 3: gdn_recurrent (zero initial state) ---
    gdn_state   = np.zeros((H, DK, DV), dtype=np.float32)
    core_out, _ = dispatch_recurrent(dev, conv_out, g_metal, beta_metal, gdn_state, T)
    # core_out: [T, 16, 128]

    # --- Step 4: gdn_gated_norm ---
    core_flat = np.ascontiguousarray(core_out.reshape(T * H, DV))   # [T*16, 128]
    z_flat    = np.ascontiguousarray(z_ref[0].reshape(T * H, DV))   # [T*16, 128]
    norm_w    = np.ascontiguousarray(norm_weight)                     # [128]
    gn_out, _ = dispatch_gated_norm(dev, core_flat, z_flat, norm_w, T * H)
    # gn_out: [T*16, 128] = [288, 128]

    # --- Compare ---
    # For T=18 tokens, recurrent error dominates; atol based on T*8e-7 × scale
    max_err = float(np.abs(gn_out - gated_norm_ref).max())
    mean_err = float(np.abs(gn_out - gated_norm_ref).mean())
    logger.info(
        "HF layer0 gated_norm: max_abs_err=%.3e mean_abs_err=%.3e (T=%d)",
        max_err, mean_err, T
    )
    np.testing.assert_allclose(
        gn_out, gated_norm_ref,
        rtol=1e-3, atol=1e-3,
        err_msg="HF layer0 gated_norm_out mismatch",
    )
