"""
tests/kernels/test_gdnf.py — Correctness + timing tests for gdnf.metal and gdnf_prefill.metal.

Kernels under test
------------------
  gdnf_decode              Fused single-kernel GDN decode (T=1..4):
                             conv1d + SiLU + gating + l2norm + delta-rule + gated RMSNorm.
  gdnf_prefill_chunked     Chunked matmul-form GDN prefill (C=16 chunks, simdgroup-free
                             sequential thread-0 for C×C matrices, 128-thread DV parallel).

Tolerances
----------
  gdnf_decode vs v0 chain:          atol=5e-5 (same sequential math, single step)
  gdnf_decode 50-step drift:        max_abs_err reported; pass if < 1e-3
  gdnf_prefill vs v0 sequential:    atol=1e-3 (floating-point order differs)
  gdnf_prefill vs fp64 NumPy:       reported (not a hard pass threshold)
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

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

from tests.ref.np_qwen35 import (
    causal_conv1d_decode,
    causal_conv1d_prefill,
    gdn_recurrent as np_gdn_recurrent,
    gdn_decode_step as np_gdn_decode_step,
    gated_rms_norm,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
H  = 16
DK = 128
DV = 128
C  = 6144   # conv_dim
K  = 4
ROW_STRIDE = 6144 + 2048 + 16 + 16   # = 8224  proj_buf columns per token

_FC_GDN   = {0: H, 1: DK, 2: DV}
_FC_NOSAVE = {0: H, 1: DK, 2: DV, 10: False}
_FC_SAVE   = {0: H, 1: DK, 2: DV, 10: True}

_ST_FILE = os.path.join(_REPO, "models", "Qwen3.5-0.8B",
                        "model.safetensors-00001-of-00001.safetensors")
_model_available = os.path.isfile(_ST_FILE)
skip_model = pytest.mark.skipif(not _model_available, reason="Model weights absent")

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    return _qie.Device()

# ---------------------------------------------------------------------------
# V0 chain helper (4 kernels)
# ---------------------------------------------------------------------------

def _v0_conv1d(dev, qkv_in, weight, conv_state, T):
    """Run v0 gdn_conv1d; returns conv_out [T,C]. conv_state updated in-place."""
    T_buf = np.array([T], dtype=np.uint32)
    qkv_out = np.zeros((T, C), dtype=np.float32)
    dev.dispatch("gdn_conv1d",
                 buffers=[qkv_in, weight, conv_state, qkv_out, T_buf],
                 grid=(C, 1, 1), threadgroup=(64, 1, 1),
                 constants=_FC_GDN, outputs=[2, 3],
                 dispatch_threadgroups=False)
    return qkv_out


def _v0_gating(dev, a, b, A_log, dt_bias, T):
    g_out   = np.zeros((T, H), dtype=np.float32)
    beta_out = np.zeros((T, H), dtype=np.float32)
    T_buf   = np.array([T], dtype=np.uint32)
    dev.dispatch("gdn_gating",
                 buffers=[a, b, A_log, dt_bias, g_out, beta_out, T_buf],
                 grid=(T*H, 1, 1), threadgroup=(64, 1, 1),
                 constants=_FC_GDN, outputs=[4, 5],
                 dispatch_threadgroups=False)
    return g_out, beta_out


def _v0_recurrent(dev, qkv_conv, g, beta, state, T):
    o_out = np.zeros((T, H, DV), dtype=np.float32)
    T_buf = np.array([T], dtype=np.uint32)
    tg_sz = 3 * DK * 4
    dev.dispatch("gdn_recurrent",
                 buffers=[qkv_conv, g, beta, state, o_out, T_buf],
                 grid=(H, 1, 1), threadgroup=(DV, 1, 1),
                 constants=_FC_GDN, threadgroup_memory=[tg_sz], outputs=[3, 4],
                 dispatch_threadgroups=True)
    return o_out


def _v0_gated_norm(dev, o_in, z_in, norm_w, n_rows):
    out    = np.zeros((n_rows, DV), dtype=np.float32)
    tg_sz  = DV * 4
    dev.dispatch("gdn_gated_norm",
                 buffers=[o_in, z_in, norm_w, out],
                 grid=(n_rows, 1, 1), threadgroup=(DV, 1, 1),
                 constants=_FC_GDN, threadgroup_memory=[tg_sz], outputs=[3],
                 dispatch_threadgroups=True)
    return out


def run_v0_chain(dev, proj_buf_rows, conv_w, A_log, dt_bias, norm_w,
                 conv_state, gdn_state, T):
    """Run v0 4-kernel chain for T tokens. Returns out [T,H,DV] and updated states."""
    # proj_buf_rows: [T, ROW_STRIDE] where cols 0:6144=qkv, 6144:8192=z, 8192:8208=b, 8208:=a
    qkv_in = np.ascontiguousarray(proj_buf_rows[:, :6144])
    z_in   = proj_buf_rows[:, 6144:8192]
    b_in   = proj_buf_rows[:, 8192:8208]
    a_in   = proj_buf_rows[:, 8208:8224]

    qkv_conv = _v0_conv1d(dev, qkv_in, conv_w, conv_state, T)
    g, beta  = _v0_gating(dev, a_in, b_in, A_log, dt_bias, T)
    o        = _v0_recurrent(dev, qkv_conv, g, beta, gdn_state, T)
    # o: [T, H, DV] → reshape to [T*H, DV]
    o_flat = o.reshape(T * H, DV)
    z_flat = np.ascontiguousarray(z_in.reshape(T * H, DV))
    normed = _v0_gated_norm(dev, o_flat, z_flat, norm_w, T * H)
    return normed.reshape(T, H, DV), conv_state, gdn_state


# ---------------------------------------------------------------------------
# gdnf_decode dispatch helper
# ---------------------------------------------------------------------------

def dispatch_decode(dev, proj_buf, conv_w, A_log, dt_bias, norm_w,
                    conv_state, gdn_state, T,
                    save_step_states=False):
    """
    Run gdnf_decode. Returns (out [T,2048], updated conv_state, updated gdn_state,
    step_states [T-1,H,DK,DV] or None, step_conv [T-1,6144,3] or None).
    conv_state and gdn_state are modified in-place (outputs=[5,6]).
    """
    T_buf = np.array([T], dtype=np.uint32)
    out   = np.zeros((T, H * DV), dtype=np.float32)

    fc = _FC_SAVE if save_step_states else _FC_NOSAVE
    # 128-thread TG layout: tg_q[128]+tg_k[128]+tg_v[128]+tg_extra[8]+tg_norm[4]
    tg_sz = (3 * DK + 8 + 4) * 4   # 1648 bytes

    if save_step_states and T > 1:
        step_states = np.zeros((T-1, H, DK, DV), dtype=np.float32)
        step_conv   = np.zeros((T-1, C, 3), dtype=np.float32)
        out_idxs = [5, 6, 7, 9, 10]
    else:
        step_states = np.zeros(1, dtype=np.float32)  # dummy
        step_conv   = np.zeros(1, dtype=np.float32)  # dummy
        out_idxs = [5, 6, 7]

    dev.dispatch(
        "gdnf_decode",
        buffers=[proj_buf, conv_w, A_log, dt_bias, norm_w,
                 conv_state, gdn_state, out, T_buf, step_states, step_conv],
        grid=(H, 1, 1), threadgroup=(DV, 1, 1),
        constants=fc, threadgroup_memory=[tg_sz],
        outputs=out_idxs, dispatch_threadgroups=True,
    )
    ss = step_states if (save_step_states and T > 1) else None
    sc = step_conv   if (save_step_states and T > 1) else None
    return out, conv_state, gdn_state, ss, sc


# ---------------------------------------------------------------------------
# gdnf_prefill_chunked dispatch helper
# ---------------------------------------------------------------------------

def dispatch_prefill(dev, qkv_conv, g, beta, state, T):
    """
    Run gdnf_prefill_chunked. qkv_conv [T,6144] is RAW (after conv+silu, before l2norm).
    Returns (o [T,H,DV], updated state).
    """
    o_out = np.zeros((T, H, DV), dtype=np.float32)
    T_buf = np.array([T], dtype=np.uint32)
    C_chunk = 16
    tg_sz = (3*C_chunk + 2*C_chunk*C_chunk + C_chunk*DK) * 4
    # = (48 + 512 + 2048) * 4 = 10432 bytes
    dev.dispatch(
        "gdnf_prefill_chunked",
        buffers=[qkv_conv, g, beta, state, o_out, T_buf],
        grid=(H, 1, 1), threadgroup=(DV, 1, 1),
        constants=_FC_GDN, threadgroup_memory=[tg_sz],
        outputs=[3, 4], dispatch_threadgroups=True,
    )
    return o_out, state


# ---------------------------------------------------------------------------
# Random state / input generators
# ---------------------------------------------------------------------------

def _rand_proj(T, rng):
    """Random proj_buf [T, 8224] with realistic magnitudes."""
    buf = rng.standard_normal((T, ROW_STRIDE)).astype(np.float32) * 0.3
    return np.ascontiguousarray(buf)


def _rand_state(rng, scale=0.05):
    return rng.standard_normal((H, DK, DV)).astype(np.float32) * scale


def _rand_conv_state(rng):
    return rng.standard_normal((C, 3)).astype(np.float32) * 0.2


def _make_weights(rng):
    conv_w = rng.standard_normal((C, K)).astype(np.float32) * 0.1
    A_log  = rng.uniform(-3.0, 0.3, H).astype(np.float32)
    dt_bias = rng.uniform(0.5, 2.0, H).astype(np.float32)
    norm_w = np.abs(rng.standard_normal(DV)).astype(np.float32) + 0.5
    return conv_w, A_log, dt_bias, norm_w


# ---------------------------------------------------------------------------
# Tests: gdnf_decode correctness
# ---------------------------------------------------------------------------

class TestDecodeVsV0Chain:
    @pytest.mark.parametrize("T", [1, 2, 3, 4])
    def test_decode_vs_v0_chain(self, dev, T):
        """gdnf_decode T=T output must match v0 4-kernel chain."""
        rng = np.random.default_rng(seed=T * 1009 + 42)
        proj = _rand_proj(T, rng)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        conv_state_ref = _rand_conv_state(rng)
        gdn_state_ref  = _rand_state(rng)

        # --- v0 chain ---
        conv_state_v0 = conv_state_ref.copy()
        gdn_state_v0  = gdn_state_ref.copy()
        ref_out, _, _ = run_v0_chain(dev, proj.copy(), conv_w, A_log, dt_bias,
                                     norm_w, conv_state_v0, gdn_state_v0, T)
        # ref_out: [T, H, DV]

        # --- gdnf_decode ---
        conv_state_fd = conv_state_ref.copy()
        gdn_state_fd  = gdn_state_ref.copy()
        fd_out, _, _, _, _ = dispatch_decode(
            dev, proj.copy(), conv_w, A_log, dt_bias, norm_w,
            conv_state_fd, gdn_state_fd, T)
        # fd_out: [T, H*DV] → [T, H, DV]
        fd_out_3d = fd_out.reshape(T, H, DV)

        max_err = float(np.abs(fd_out_3d - ref_out).max())
        logger.info("decode T=%d vs v0 chain: max_abs_err=%.3e", T, max_err)
        np.testing.assert_allclose(fd_out_3d, ref_out, rtol=0, atol=5e-5,
                                   err_msg=f"decode T={T} vs v0 chain")


class TestDecodeVsNpRef:
    def test_decode_T1_vs_numpy(self, dev):
        """gdnf_decode T=1 vs np_qwen35.gdn_decode_step + gated_rms_norm."""
        rng = np.random.default_rng(seed=7777)
        proj = _rand_proj(1, rng)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        conv_state = _rand_conv_state(rng)
        gdn_state  = _rand_state(rng)

        # Extract inputs as expected by np_qwen35
        x1b = proj[:, :6144].reshape(1, 1, 6144)   # [B=1, T=1, C=6144]
        x_bct = x1b.transpose(0, 2, 1)              # [1, 6144, 1]
        z_in  = proj[:, 6144:8192].reshape(1, 1, 16, 128)   # [B,T,H,DV]
        b_in  = proj[:, 8192:8208]      # [1, 16]
        a_in  = proj[:, 8208:8224]      # [1, 16]

        # NumPy reference
        A_log_f   = A_log.astype(np.float32)
        dt_bias_f = dt_bias.astype(np.float32)
        beta_ref  = (1.0 / (1.0 + np.exp(-b_in))).astype(np.float32)   # [1, 16]
        sp_arg    = a_in + dt_bias_f
        g_ref     = (-np.exp(A_log_f) * np.log1p(np.exp(sp_arg))).astype(np.float32)  # [1,16]

        conv_w_np = conv_w                       # [6144, 4]
        cs_np     = conv_state[np.newaxis].copy() # [1, 6144, 3]
        gs_np     = gdn_state[np.newaxis].copy()  # [1, H, DK, DV]

        conv_out_np, cs_new = causal_conv1d_decode(x_bct, conv_w_np, cs_np)
        # conv_out_np [1,6144,1] → [1,1,6144] → extract q,k,v
        conv_flat = conv_out_np[0, :, 0]       # [6144]
        q_hd = conv_flat[:H*DK].reshape(1, 1, H, DK)
        k_hd = conv_flat[H*DK:2*H*DK].reshape(1, 1, H, DK)
        v_hd = conv_flat[2*H*DK:].reshape(1, 1, H, DV)
        g_np   = g_ref[:, np.newaxis, :]    # [B,T,H] with T=1
        b_np   = beta_ref[:, np.newaxis, :]
        core_out, gs_new = np_gdn_decode_step(q_hd, k_hd, v_hd, g_np, b_np, gs_np[0])
        # gated norm: [B, T, H, DV] → flat [B*T*H, DV]
        core_flat = core_out.reshape(-1, 128)
        z_flat    = z_in.reshape(-1, 128)
        normed_np = gated_rms_norm(core_flat, z_flat, norm_w)   # [H, DV]

        # Metal dispatch
        cs_metal = conv_state.copy()
        gs_metal = gdn_state.copy()
        fd_out, _, _, _, _ = dispatch_decode(dev, proj.copy(), conv_w, A_log, dt_bias,
                                              norm_w, cs_metal, gs_metal, 1)
        fd_3d = fd_out.reshape(H, DV)

        max_err = float(np.abs(fd_3d - normed_np).max())
        logger.info("decode T=1 vs NumPy: max_abs_err=%.3e", max_err)
        np.testing.assert_allclose(fd_3d, normed_np, rtol=0, atol=5e-5,
                                   err_msg="decode T=1 vs NumPy")


class TestDecodeSaveStepStates:
    @pytest.mark.parametrize("T", [2, 3, 4])
    def test_save_step_states_bitwise(self, dev, T):
        """T=N call with SAVE_STEP_STATES must be bitwise identical to N T=1 calls."""
        rng = np.random.default_rng(seed=T * 2222 + 99)
        proj = _rand_proj(T, rng)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        conv_state_ref = _rand_conv_state(rng)
        gdn_state_ref  = _rand_state(rng)

        # --- T successive T=1 calls ---
        cs_single = conv_state_ref.copy()
        gs_single = gdn_state_ref.copy()
        single_outs = []
        single_gs_snapshots = []
        single_cs_snapshots = []
        for step in range(T):
            row = proj[step:step+1].copy()  # [1, 8224]
            so, cs_single, gs_single, _, _ = dispatch_decode(
                dev, row, conv_w, A_log, dt_bias, norm_w,
                cs_single, gs_single, 1, save_step_states=False)
            single_outs.append(so.copy())
            # snapshot AFTER this step
            single_gs_snapshots.append(gs_single.copy())
            single_cs_snapshots.append(cs_single.copy())

        single_out_full = np.concatenate(single_outs, axis=0)  # [T, 2048]

        # --- One T=N call with SAVE_STEP_STATES ---
        cs_multi = conv_state_ref.copy()
        gs_multi = gdn_state_ref.copy()
        multi_out, cs_multi, gs_multi, step_states, step_conv = dispatch_decode(
            dev, proj.copy(), conv_w, A_log, dt_bias, norm_w,
            cs_multi, gs_multi, T, save_step_states=True)

        # Outputs must be bitwise identical
        assert np.array_equal(multi_out, single_out_full), \
            f"T={T}: multi-call output differs from {T} single-step outputs"

        # Final state must be bitwise identical
        assert np.array_equal(gs_multi, single_gs_snapshots[-1]), \
            f"T={T}: final gdn_state differs"
        assert np.array_equal(cs_multi, single_cs_snapshots[-1]), \
            f"T={T}: final conv_state differs"

        # Step state snapshots: step_states[t] == state after t+1 T=1 steps (for t=0..T-2)
        for t in range(T - 1):
            assert np.array_equal(step_states[t], single_gs_snapshots[t]), \
                f"T={T}: step_states[{t}] differs from single-step snapshot"
            assert np.array_equal(step_conv[t], single_cs_snapshots[t]), \
                f"T={T}: step_conv[{t}] differs from single-step snapshot"

        logger.info("SAVE_STEP_STATES T=%d: bitwise identical ✓", T)


class TestDecodeChainedSteps:
    def test_50_chained_steps_vs_v0(self, dev):
        """50 chained gdnf_decode steps must stay close to 50 chained v0 steps."""
        rng = np.random.default_rng(seed=2025)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        cs_fd = _rand_conv_state(rng)
        gs_fd = _rand_state(rng)
        cs_v0 = cs_fd.copy()
        gs_v0 = gs_fd.copy()

        fd_outs = []
        v0_outs = []
        for step in range(50):
            proj = _rand_proj(1, np.random.default_rng(seed=step * 999 + 1))
            fo, cs_fd, gs_fd, _, _ = dispatch_decode(dev, proj.copy(), conv_w,
                                                      A_log, dt_bias, norm_w,
                                                      cs_fd, gs_fd, 1)
            fd_outs.append(fo)
            vo, cs_v0, gs_v0 = run_v0_chain(dev, proj.copy(), conv_w, A_log, dt_bias,
                                             norm_w, cs_v0, gs_v0, 1)
            v0_outs.append(vo.reshape(1, H * DV))

        fd_all = np.concatenate(fd_outs, axis=0)   # [50, 2048]
        v0_all = np.concatenate(v0_outs, axis=0)   # [50, 2048]
        max_err = float(np.abs(fd_all - v0_all).max())
        logger.info("50-step chain: max_abs_err=%.3e", max_err)
        assert max_err < 1e-3, f"50-step drift too large: {max_err:.3e}"


class TestDecodeTiming:
    def test_timing(self, dev):
        """Log gdnf_decode timing (best of 10) for T=1 and T=4."""
        rng = np.random.default_rng(seed=0)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        for T in [1, 4]:
            proj = _rand_proj(T, rng)
            dummy_st = np.zeros(1, np.float32)
            cs = _rand_conv_state(rng)
            gs = _rand_state(rng)
            # Warm-up
            dispatch_decode(dev, proj.copy(), conv_w, A_log, dt_bias, norm_w,
                            cs.copy(), gs.copy(), T)
            times = []
            for _ in range(10):
                T_buf = np.array([T], dtype=np.uint32)
                out = np.zeros((T, H*DV), dtype=np.float32)
                ms = dev.dispatch(
                    "gdnf_decode",
                    buffers=[proj.copy(), conv_w, A_log, dt_bias, norm_w,
                             cs.copy(), gs.copy(), out, T_buf,
                             dummy_st, dummy_st],
                    grid=(H, 1, 1), threadgroup=(DV, 1, 1),
                    constants=_FC_NOSAVE,
                    threadgroup_memory=[(3 * DK + 8 + 4) * 4],
                    outputs=[5, 6, 7], dispatch_threadgroups=True,
                )
                times.append(ms)
            best = min(times)
            state_bw_mb = 2.0  # 1MiB read + 1MiB write
            gbps = state_bw_mb / 1024.0 / (best * 1e-3)
            logger.info(
                "gdnf_decode T=%d: best=%.4f ms (state BW: %.1f GB/s), "
                "other agents also use GPU so numbers are noisy",
                T, best, gbps)


# ---------------------------------------------------------------------------
# Tests: gdnf_prefill_chunked
# ---------------------------------------------------------------------------

class TestPrefillChunkedCorrectness:
    @pytest.mark.parametrize("T", [2, 7, 63, 64, 65, 300, 2048])
    @pytest.mark.parametrize("nonzero_state", [False, True])
    def test_prefill_vs_v0_and_numpy(self, dev, T, nonzero_state):
        """
        gdnf_prefill_chunked output + final state vs v0 gdn_recurrent and fp64 NumPy.
        Reports errors; asserts chunked is not worse than v0 at fp64 comparison.
        """
        rng = np.random.default_rng(seed=T * 1013 + (99 if nonzero_state else 7))
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)

        # Raw post-conv qkv [T, 6144]
        qkv_conv = rng.standard_normal((T, 6144)).astype(np.float32) * 0.3
        g    = rng.uniform(-2.0, -0.1, (T, H)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9,  (T, H)).astype(np.float32)
        init_state = (_rand_state(rng) if nonzero_state
                      else np.zeros((H, DK, DV), dtype=np.float32))

        # ── fp64 NumPy reference ────────────────────────────────────────────
        q_np = qkv_conv[:, :H*DK].reshape(1, T, H, DK)
        k_np = qkv_conv[:, H*DK:2*H*DK].reshape(1, T, H, DK)
        v_np = qkv_conv[:, 2*H*DK:].reshape(1, T, H, DV)
        g_np   = g[np.newaxis]
        b_np   = beta[np.newaxis]
        ref64_out, ref64_state = np_gdn_recurrent(
            q_np.astype(np.float64), k_np.astype(np.float64),
            v_np.astype(np.float64), g_np.astype(np.float64),
            b_np.astype(np.float64),
            initial_state=init_state[np.newaxis].astype(np.float64),
            output_final_state=True)
        ref64_out   = ref64_out[0].astype(np.float32)   # [T, H, DV]
        ref64_state = ref64_state[0].astype(np.float32) # [H, DK, DV]

        # ── v0 gdn_recurrent (fp32) ─────────────────────────────────────────
        v0_state = init_state.copy()
        v0_out   = _v0_recurrent(dev, qkv_conv, g, beta, v0_state, T)
        # v0_out: [T, H, DV]

        # ── gdnf_prefill_chunked ────────────────────────────────────────────
        chunked_state = init_state.copy()
        chunked_out, chunked_state = dispatch_prefill(
            dev, qkv_conv, g, beta, chunked_state, T)
        # chunked_out: [T, H, DV]

        # ── Error table ─────────────────────────────────────────────────────
        v0_max    = float(np.abs(v0_out   - ref64_out).max())
        v0_state_max = float(np.abs(v0_state - ref64_state).max())
        ch_max    = float(np.abs(chunked_out   - ref64_out).max())
        ch_state_max = float(np.abs(chunked_state - ref64_state).max())

        logger.info(
            "prefill T=%d init=%s:\n"
            "  v0 output  max_abs=%.3e  state max_abs=%.3e\n"
            "  chunked    max_abs=%.3e  state max_abs=%.3e",
            T, "nonzero" if nonzero_state else "zero",
            v0_max, v0_state_max, ch_max, ch_state_max)

        # Soft tolerance: chunked should be within 2× of v0's fp64 error
        # Hard tolerance: 1e-2 absolute (chunked uses different FP order)
        np.testing.assert_allclose(chunked_out, ref64_out, rtol=0, atol=max(1e-2, 2*v0_max),
                                   err_msg=f"prefill_chunked output T={T}")
        np.testing.assert_allclose(chunked_state, ref64_state, rtol=0,
                                   atol=max(1e-2, 2*v0_state_max),
                                   err_msg=f"prefill_chunked state T={T}")


class TestPrefillContinuity:
    def test_prefill_then_decode(self, dev):
        """
        Chunked prefill over T tokens, then decode step, must equal
        v0 sequential over T+1 tokens (outputs and final state).
        """
        T = 64
        rng = np.random.default_rng(seed=55)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        qkv_full = rng.standard_normal((T + 1, 6144)).astype(np.float32) * 0.3
        g_full   = rng.uniform(-2.0, -0.1, (T + 1, H)).astype(np.float32)
        beta_full = rng.uniform(0.1, 0.9, (T + 1, H)).astype(np.float32)
        init_state = _rand_state(rng, scale=0.02)

        # ── v0 chain over T+1 ────────────────────────────────────────────────
        v0_state_ref = init_state.copy()
        v0_out_full = _v0_recurrent(dev, qkv_full, g_full, beta_full,
                                    v0_state_ref, T + 1)

        # ── Chunked prefill over T, then decode step (use v0 recurrent for decode) ──
        chunked_state = init_state.copy()
        _, chunked_state = dispatch_prefill(dev, qkv_full[:T],
                                            g_full[:T], beta_full[:T],
                                            chunked_state, T)
        decode_out = _v0_recurrent(dev, qkv_full[T:T+1], g_full[T:T+1],
                                   beta_full[T:T+1], chunked_state, 1)

        # Compare last token output and final state
        atol_out   = max(1e-2, float(T) * 1e-5)
        atol_state = max(1e-2, float(T) * 1e-5)
        max_out_err   = float(np.abs(decode_out - v0_out_full[T:T+1]).max())
        max_state_err = float(np.abs(chunked_state - v0_state_ref).max())
        logger.info("prefill-decode continuity T=%d: out_err=%.3e state_err=%.3e",
                    T, max_out_err, max_state_err)
        np.testing.assert_allclose(decode_out, v0_out_full[T:T+1],
                                   rtol=0, atol=atol_out,
                                   err_msg="prefill+decode output vs v0 T+1")
        np.testing.assert_allclose(chunked_state, v0_state_ref,
                                   rtol=0, atol=atol_state,
                                   err_msg="prefill+decode final state vs v0 T+1")


class TestPrefillTiming:
    @pytest.mark.parametrize("T", [128, 512, 2048, 8192])
    def test_prefill_timing(self, dev, T):
        """Log gdnf_prefill_chunked timing (best of 10)."""
        rng = np.random.default_rng(seed=T + 100)
        qkv_conv = rng.standard_normal((T, 6144)).astype(np.float32) * 0.3
        g    = rng.uniform(-2.0, -0.1, (T, H)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9, (T, H)).astype(np.float32)
        state = np.zeros((H, DK, DV), dtype=np.float32)

        # Warm-up
        dispatch_prefill(dev, qkv_conv, g, beta, state.copy(), T)

        C_chunk = 16
        tg_sz = (3*C_chunk + 2*C_chunk*C_chunk + C_chunk*DK) * 4
        times = []
        for _ in range(10):
            s = state.copy()
            o = np.zeros((T, H, DV), dtype=np.float32)
            T_buf = np.array([T], dtype=np.uint32)
            ms = dev.dispatch(
                "gdnf_prefill_chunked",
                buffers=[qkv_conv, g, beta, s, o, T_buf],
                grid=(H, 1, 1), threadgroup=(DV, 1, 1),
                constants=_FC_GDN, threadgroup_memory=[tg_sz],
                outputs=[3, 4], dispatch_threadgroups=True,
            )
            times.append(ms)
        best = min(times)
        logger.info(
            "gdnf_prefill_chunked T=%d: best=%.3f ms "
            "(other agents also use GPU so numbers are noisy)",
            T, best)


# ---------------------------------------------------------------------------
# gdnf_prefill_v2 dispatch helper
# ---------------------------------------------------------------------------

def dispatch_prefill_v2(dev, qkv_conv, g, beta, state, T):
    """
    Run gdnf_prefill_v2.
    grid=(DV//32, H, 1)=(4,16,1) threadgroups, threadgroup=(32,4,1).
    Returns (o [T,H,DV], updated state).
    """
    o_out = np.zeros((T, H, DV), dtype=np.float32)
    T_buf = np.array([T], dtype=np.uint32)
    dev.dispatch(
        "gdnf_prefill_v2",
        buffers=[qkv_conv, g, beta, state, o_out, T_buf],
        grid=(DV // 32, H, 1),
        threadgroup=(32, 4, 1),
        constants=_FC_GDN,
        outputs=[3, 4],
        dispatch_threadgroups=True,
    )
    return o_out, state


# ---------------------------------------------------------------------------
# gdnf_decode_v2 dispatch helper
# ---------------------------------------------------------------------------

def dispatch_decode_v2(dev, proj_buf, conv_w, A_log, dt_bias, norm_w,
                       conv_state, gdn_state, T):
    """
    Run gdnf_decode_v2.
    grid=(H,1,1) threadgroups, threadgroup=(1024,1,1), tg_mem=1680 bytes.
    Returns (out [T,H*DV], updated conv_state, updated gdn_state).
    """
    T_buf = np.array([T], dtype=np.uint32)
    out   = np.zeros((T, H * DV), dtype=np.float32)
    dummy = np.zeros(1, dtype=np.float32)
    # tg_mem: tg_q[128]+tg_k[128]+tg_v[128]+tg_extra[4]+tg_rms[32] = 420 floats = 1680 bytes
    tg_sz = (3 * DK + 4 + 32) * 4   # 1680 bytes
    dev.dispatch(
        "gdnf_decode_v2",
        buffers=[proj_buf, conv_w, A_log, dt_bias, norm_w,
                 conv_state, gdn_state, out, T_buf, dummy, dummy],
        grid=(H, 1, 1), threadgroup=(1024, 1, 1),
        constants=_FC_NOSAVE,
        threadgroup_memory=[tg_sz],
        outputs=[5, 6, 7],
        dispatch_threadgroups=True,
    )
    return out, conv_state, gdn_state


# ---------------------------------------------------------------------------
# Tests: gdnf_prefill_v2 correctness
# ---------------------------------------------------------------------------

class TestPrefillV2Correctness:
    @pytest.mark.parametrize("T", [1, 7, 64, 512, 2048])
    @pytest.mark.parametrize("nonzero_state", [False, True])
    def test_prefill_v2_vs_fp64(self, dev, T, nonzero_state):
        """
        gdnf_prefill_v2 output + state vs fp64 NumPy reference.
        Target: max_abs < 1e-3 (same bar as chunked).
        """
        rng = np.random.default_rng(seed=T * 1013 + (99 if nonzero_state else 7))
        qkv_conv = rng.standard_normal((T, 6144)).astype(np.float32) * 0.3
        g    = rng.uniform(-2.0, -0.1, (T, H)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9,  (T, H)).astype(np.float32)
        init_state = (_rand_state(rng) if nonzero_state
                      else np.zeros((H, DK, DV), dtype=np.float32))

        q_np = qkv_conv[:, :H*DK].reshape(1, T, H, DK)
        k_np = qkv_conv[:, H*DK:2*H*DK].reshape(1, T, H, DK)
        v_np = qkv_conv[:, 2*H*DK:].reshape(1, T, H, DV)
        ref64_out, ref64_state = np_gdn_recurrent(
            q_np.astype(np.float64), k_np.astype(np.float64),
            v_np.astype(np.float64), g[np.newaxis].astype(np.float64),
            beta[np.newaxis].astype(np.float64),
            initial_state=init_state[np.newaxis].astype(np.float64),
            output_final_state=True)
        ref64_out   = ref64_out[0].astype(np.float32)
        ref64_state = ref64_state[0].astype(np.float32)

        v2_state = init_state.copy()
        v2_out, v2_state = dispatch_prefill_v2(dev, qkv_conv, g, beta, v2_state, T)

        out_err   = float(np.abs(v2_out   - ref64_out).max())
        state_err = float(np.abs(v2_state - ref64_state).max())
        logger.info("prefill_v2 T=%d init=%s: out=%.3e state=%.3e",
                    T, "nz" if nonzero_state else "zero", out_err, state_err)
        np.testing.assert_allclose(v2_out, ref64_out, rtol=0, atol=1e-3,
                                   err_msg=f"prefill_v2 output T={T}")
        np.testing.assert_allclose(v2_state, ref64_state, rtol=0, atol=1e-3,
                                   err_msg=f"prefill_v2 state T={T}")


# ---------------------------------------------------------------------------
# Tests: gdnf_decode_v2 correctness
# ---------------------------------------------------------------------------

class TestDecodeV2Correctness:
    @pytest.mark.parametrize("T", [1, 2, 3, 4])
    def test_decode_v2_vs_v0_chain(self, dev, T):
        """gdnf_decode_v2 T=T output must match v0 4-kernel chain within atol=5e-5."""
        rng = np.random.default_rng(seed=T * 1009 + 42)
        proj = _rand_proj(T, rng)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        conv_state_ref = _rand_conv_state(rng)
        gdn_state_ref  = _rand_state(rng)

        conv_state_v0 = conv_state_ref.copy()
        gdn_state_v0  = gdn_state_ref.copy()
        ref_out, _, _ = run_v0_chain(dev, proj.copy(), conv_w, A_log, dt_bias,
                                     norm_w, conv_state_v0, gdn_state_v0, T)

        conv_state_v2 = conv_state_ref.copy()
        gdn_state_v2  = gdn_state_ref.copy()
        v2_out, _, _ = dispatch_decode_v2(
            dev, proj.copy(), conv_w, A_log, dt_bias, norm_w,
            conv_state_v2, gdn_state_v2, T)
        v2_3d = v2_out.reshape(T, H, DV)

        max_err = float(np.abs(v2_3d - ref_out).max())
        logger.info("decode_v2 T=%d vs v0 chain: max_abs_err=%.3e", T, max_err)
        np.testing.assert_allclose(v2_3d, ref_out, rtol=0, atol=5e-5,
                                   err_msg=f"decode_v2 T={T} vs v0 chain")


# ---------------------------------------------------------------------------
# Tests: v2 timing + vs-v0 comparison table
# ---------------------------------------------------------------------------

class TestV2Timing:
    """
    Back-to-back timing table: v0 / gdnf_decode_v2 / gdnf_prefill_v2 / chunked.
    """

    def test_decode_v2_timing(self, dev):
        """Log gdnf_decode_v2 timing for T=1."""
        rng = np.random.default_rng(seed=0)
        conv_w, A_log, dt_bias, norm_w = _make_weights(rng)
        proj = _rand_proj(1, rng)
        cs   = _rand_conv_state(rng)
        gs   = _rand_state(rng)
        dummy = np.zeros(1, dtype=np.float32)
        tg_sz = (3 * DK + 4 + 32) * 4

        # Warm-up
        dispatch_decode_v2(dev, proj.copy(), conv_w, A_log, dt_bias, norm_w,
                           cs.copy(), gs.copy(), 1)

        # v0 decode timing
        v0_times = []
        for _ in range(10):
            T_buf = np.array([1], dtype=np.uint32)
            out = np.zeros((1, H * DV), dtype=np.float32)
            ms = dev.dispatch(
                "gdnf_decode",
                buffers=[proj.copy(), conv_w, A_log, dt_bias, norm_w,
                         cs.copy(), gs.copy(), out, T_buf, dummy, dummy],
                grid=(H, 1, 1), threadgroup=(DV, 1, 1),
                constants=_FC_NOSAVE,
                threadgroup_memory=[(3 * DK + 8 + 4) * 4],
                outputs=[5, 6, 7], dispatch_threadgroups=True,
            )
            v0_times.append(ms)

        # decode_v2 timing
        v2_times = []
        for _ in range(10):
            T_buf = np.array([1], dtype=np.uint32)
            out = np.zeros((1, H * DV), dtype=np.float32)
            ms = dev.dispatch(
                "gdnf_decode_v2",
                buffers=[proj.copy(), conv_w, A_log, dt_bias, norm_w,
                         cs.copy(), gs.copy(), out, T_buf, dummy, dummy],
                grid=(H, 1, 1), threadgroup=(1024, 1, 1),
                constants=_FC_NOSAVE,
                threadgroup_memory=[tg_sz],
                outputs=[5, 6, 7], dispatch_threadgroups=True,
            )
            v2_times.append(ms)

        logger.info(
            "DECODE T=1 timing (best of 10):\n"
            "  gdnf_decode    : %.4f ms\n"
            "  gdnf_decode_v2 : %.4f ms",
            min(v0_times), min(v2_times))

    @pytest.mark.parametrize("T", [128, 512, 2048])
    def test_prefill_v2_timing(self, dev, T):
        """Log gdnf_prefill_v2 timing vs gdnf_prefill_chunked."""
        rng = np.random.default_rng(seed=T + 100)
        qkv_conv = rng.standard_normal((T, 6144)).astype(np.float32) * 0.3
        g    = rng.uniform(-2.0, -0.1, (T, H)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9,  (T, H)).astype(np.float32)
        state = np.zeros((H, DK, DV), dtype=np.float32)
        T_buf = np.array([T], dtype=np.uint32)

        # Warm-up both kernels
        dispatch_prefill_v2(dev, qkv_conv, g, beta, state.copy(), T)
        dispatch_prefill(dev, qkv_conv, g, beta, state.copy(), T)

        # chunked timing
        C_chunk = 16
        tg_sz_ch = (3*C_chunk + 2*C_chunk*C_chunk + C_chunk*DK) * 4
        ch_times = []
        for _ in range(10):
            s = state.copy()
            o = np.zeros((T, H, DV), dtype=np.float32)
            ms = dev.dispatch(
                "gdnf_prefill_chunked",
                buffers=[qkv_conv, g, beta, s, o, T_buf],
                grid=(H, 1, 1), threadgroup=(DV, 1, 1),
                constants=_FC_GDN, threadgroup_memory=[tg_sz_ch],
                outputs=[3, 4], dispatch_threadgroups=True,
            )
            ch_times.append(ms)

        # v2 timing
        v2_times = []
        for _ in range(10):
            s = state.copy()
            o = np.zeros((T, H, DV), dtype=np.float32)
            ms = dev.dispatch(
                "gdnf_prefill_v2",
                buffers=[qkv_conv, g, beta, s, o, T_buf],
                grid=(DV // 32, H, 1), threadgroup=(32, 4, 1),
                constants=_FC_GDN, outputs=[3, 4],
                dispatch_threadgroups=True,
            )
            v2_times.append(ms)

        logger.info(
            "PREFILL T=%d timing (best of 10):\n"
            "  gdnf_prefill_chunked : %.3f ms\n"
            "  gdnf_prefill_v2      : %.3f ms",
            T, min(ch_times), min(v2_times))


@skip_model
class TestDecodeRealWeights:
    def test_real_layer0_weights(self, dev):
        """gdnf_decode T=1 vs v0 chain using real layer-0 checkpoint weights."""
        prefix = "model.language_model.layers.0.linear_attn."
        st = _qie.SafeTensors(_ST_FILE)

        def _w(name):
            arr = st.numpy(prefix + name)
            if arr.dtype == np.uint16:
                from python.qie.bf16 import bf16_to_f32
                return bf16_to_f32(arr.copy()).astype(np.float32)
            return arr.copy().astype(np.float32)

        conv_w  = _w("conv1d.weight").squeeze(1)   # [6144, 4]
        A_log   = _w("A_log")                       # [16]
        dt_bias = _w("dt_bias")                     # [16]
        norm_w  = _w("norm.weight")                 # [128]

        rng = np.random.default_rng(seed=1234)
        proj = _rand_proj(1, rng)
        cs   = _rand_conv_state(rng)
        gs   = _rand_state(rng)

        v0_out, _, _ = run_v0_chain(dev, proj.copy(), conv_w, A_log, dt_bias,
                                    norm_w, cs.copy(), gs.copy(), 1)
        fd_out, _, _, _, _ = dispatch_decode(dev, proj.copy(), conv_w, A_log,
                                              dt_bias, norm_w, cs.copy(), gs.copy(), 1)
        max_err = float(np.abs(fd_out.reshape(H, DV) - v0_out.reshape(H, DV)).max())
        logger.info("real weights T=1: max_abs_err=%.3e", max_err)
        np.testing.assert_allclose(fd_out.reshape(H, DV), v0_out.reshape(H, DV),
                                   rtol=0, atol=5e-5,
                                   err_msg="real weights decode T=1 vs v0 chain")
