"""
bench/compare_ops.py — Per-op timing: QIE Metal vs MLX for Qwen3.5-0.8B.

Timing protocol
---------------
QIE  : dev.dispatch() returns GPU ms (command-buffer GPU start→end), best of
        QIE_REPS=20 calls. Each includes ~1 CB-launch overhead (~15–30 µs on
        M3 Pro). Multi-dispatch ops (splitk p1+p2, decode+combine) are timed
        as the SUM of two separate calls; both CB overheads are included.

MLX  : Build MLX_INNER=100 lazy ops in a list, mx.eval(list) once. Time the
        eval+synchronize wall-clock block; divide by MLX_INNER. Best of
        MLX_OUTER=5 such epochs. Launch overhead amortises over 100 ops.

Weights are random (same shapes as model weights). Timing is bandwidth/compute
bound, not value-dependent.

Usage:
    PYTHONPATH=build .venv/bin/python bench/compare_ops.py
"""

import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "build"))
sys.path.insert(0, _REPO)

import _qie
import mlx.core as mx
import mlx.nn as nn
from python.qie.bf16 import f32_to_bf16
from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_kernel

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

# ---------------------------------------------------------------------------
# Model constants (Qwen3.5-0.8B)
# ---------------------------------------------------------------------------
D    = 1024;  Im = 3584;  V = 248320
Hq   = 8;     Hk = 2;     hd = 256;   rot = 64
GH   = 16;    DK = 128;   DV = 128;   CC = 6144
GDNF_ROW     = 8224    # CC + GH*DV + GH + GH = 6144+2048+16+16
ATTN_QKV_ROW = 5120    # Hq*hd*2 + Hk*hd*2
CHUNK        = 64;  MAX_SPLITS = 512
EPS          = 1e-6

# Layer counts — for "step contribution" column
N_GDN  = 18;  N_ATTN = 6;  N_MLP = 24

# Timing parameters
QIE_REPS  = 20
MLX_INNER = 100
MLX_OUTER = 5

# ---------------------------------------------------------------------------
# RNG helpers
# ---------------------------------------------------------------------------
_rng = np.random.default_rng(42)

def r32(*shape):    return _rng.standard_normal(shape).astype(np.float32)
def rbf16(*shape):  return f32_to_bf16(r32(*shape))
def u32(v):         return np.array([v], dtype=np.uint32)

# ---------------------------------------------------------------------------
# Timing harnesses
# ---------------------------------------------------------------------------

def bench_q(fn):
    """Return best GPU ms over QIE_REPS calls."""
    return min(fn() for _ in range(QIE_REPS))


def bench_m(fn, inner=MLX_INNER, outer=MLX_OUTER):
    """
    fn() returns a lazy mx.array.
    Build `inner` copies in a list, mx.eval once, time the eval.
    Best of `outer` epochs, divided by inner → ms per op.
    """
    for _ in range(3):   # warmup
        mx.eval(fn())
    mx.synchronize()
    best = float("inf")
    for _ in range(outer):
        outs = [fn() for _ in range(inner)]
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(outs)
        mx.synchronize()
        elapsed = (time.perf_counter() - t0) / inner * 1e3
        if elapsed < best:
            best = elapsed
    return best


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

class Row:
    __slots__ = ("name", "q_raw_ms", "m_ms", "n_step", "note",
                 "n_dispatches", "cb_ms", "bytes_w")

    def __init__(self, name, q_raw_ms, m_ms, n_step=1, note="",
                 n_dispatches=1, cb_ms=0.0, bytes_w=0):
        self.name         = name
        self.q_raw_ms     = q_raw_ms   # raw measured GPU ms (includes CB overhead)
        self.m_ms         = m_ms
        self.n_step       = n_step     # times this op appears per decode/prefill step
        self.note         = note
        self.n_dispatches = n_dispatches  # number of CB dispatches in this op
        self.cb_ms        = cb_ms         # per-dispatch CB overhead (ms)
        self.bytes_w      = bytes_w       # bf16 weight bytes for GB/s check (0 = skip)

    @property
    def q_ms(self):
        """Net GPU time: raw minus per-dispatch CB launch overhead."""
        return max(self.q_raw_ms - self.n_dispatches * self.cb_ms, 1e-6)

    @property
    def ratio(self):   return self.q_ms / self.m_ms if self.m_ms else float("inf")

    @property
    def delta_ms(self):
        """Extra time per step vs MLX using net times (positive = we are slower)."""
        return (self.q_ms - self.m_ms) * self.n_step

    @property
    def pick(self):
        r = self.ratio
        if r < 0.95:  return "OURS"
        if r > 1.05:  return "MLX-DESIGN"
        return "CLOSE"


# ---------------------------------------------------------------------------
# QIE dispatch helpers
# ---------------------------------------------------------------------------

def _qie_gemvf_rmsnorm(dev, W0, x, norm_w, y, N0, N1, N2, N3, N_total, K,
                        W1=None, W2=None, W3=None, fuse_swiglu=False):
    """gemvf_bf16 with RMSNORM mode; multi-segment if N1/N2/N3 > 0."""
    n_segs = 1 + (N1 > 0) + (N2 > 0) + (N3 > 0)
    rpt    = 8 if N_total >= 2048 else 4 if N_total >= 512 else 1
    n_tgs  = (N_total + rpt - 1) // rpt
    dummy  = W0
    return dev.dispatch(
        "gemvf_bf16",
        buffers=[
            W0, x, norm_w, y,
            u32(N0), u32(N1), u32(N2), u32(N3),
            u32(N_total), u32(K), u32(1),
            W1 if W1 is not None else dummy,
            W2 if W2 is not None else dummy,
            W3 if W3 is not None else dummy,
        ],
        grid=(n_tgs, 1, 1),
        threadgroup=(rpt * 32, 1, 1),
        constants={20: 1, 21: False, 22: n_segs, 23: rpt,
                   24: False, 25: fuse_swiglu, 26: 1},
        threadgroup_memory=[(K + rpt + 1) * 4],
        outputs=[3],
        dispatch_threadgroups=True,
    )


def _qie_splitk(dev, W, x, parts, y, N, K, S=4, rpt=4, accumulate=True):
    """Split-K two-pass GEMV. Returns sum of both dispatch GPU times."""
    n_tgs = (N + rpt - 1) // rpt
    t1 = dev.dispatch(
        "gemvf_splitk_p1",
        buffers=[W, x, parts, u32(N), u32(K), u32(1)],
        grid=(n_tgs * S, 1, 1),
        threadgroup=(rpt * 32, 1, 1),
        constants={23: rpt, 26: S},
        outputs=[2],
        dispatch_threadgroups=True,
    )
    t2 = dev.dispatch(
        "gemvf_splitk_p2",
        buffers=[parts, y, u32(N), u32(1)],
        grid=((N + 255) // 256, 1, 1),
        threadgroup=(256, 1, 1),
        constants={21: accumulate, 26: S},
        outputs=[1],
        dispatch_threadgroups=True,
    )
    return t1 + t2


def _qie_gemm(dev, W, X, Y, M, N, K):
    gx = (N + 7) // 8;  gy = (M + 7) // 8
    return dev.dispatch(
        "gemm_bf16w_f32",
        buffers=[W, X, Y, u32(M), u32(N), u32(K)],
        grid=(gx, gy, 1),
        threadgroup=(32, 1, 1),
        constants={0: False},
        threadgroup_memory=[2048],
        outputs=[2],
        dispatch_threadgroups=True,
    )


def _fc_attn(kv_bf16=False):
    return {20: kv_bf16, 21: Hq, 22: Hk, 23: Hq // Hk, 24: hd, 25: rot, 26: EPS}


# ---------------------------------------------------------------------------
# CB-overhead measurement
# ---------------------------------------------------------------------------

def measure_cb_overhead(dev):
    """
    Dispatch a trivial rms_norm (K=32, 1 row) best-of-50 to isolate CB launch cost.
    Returns overhead in ms. GPU work is ~32 elements / 1 warp — negligible.
    """
    _x = np.zeros(32, np.float32)
    _w = np.zeros(32, np.uint16)   # bf16 zeros
    _o = np.zeros(32, np.float32)
    _r = np.zeros(32, np.float32)
    def _trivial():
        return dev.dispatch(
            "rms_norm",
            buffers=[_x, _w, _o, _r, u32(1)],
            grid=(1, 1, 1), threadgroup=(32, 1, 1),
            constants={0: 32, 1: False, 2: EPS},
            outputs=[2], dispatch_threadgroups=True,
        )
    return min(_trivial() for _ in range(50))


# ---------------------------------------------------------------------------
# DECODE benchmarks
# ---------------------------------------------------------------------------

def bench_decode(dev, cb_ms):
    rows = []

    # ── 1. GDN input projections (gemvf_rmsnorm 4-seg: qkv+z+b+a) ──────────
    log.info("decode: GDN input projections ...")
    N0, N1, N2, N3 = CC, GH * DV, GH, GH
    N_gdn_all = GDNF_ROW
    W_qkv = rbf16(N0, D);  W_z = rbf16(N1, D)
    W_b   = rbf16(N2, D);  W_a  = rbf16(N3, D)
    x_d   = r32(D);  nw_in = rbf16(D)
    y_gdn = np.zeros(N_gdn_all, np.float32)
    q_gdn_proj = lambda: _qie_gemvf_rmsnorm(
        dev, W_qkv, x_d, nw_in, y_gdn,
        N0, N1, N2, N3, N_gdn_all, D, W_z, W_b, W_a)
    q_ms = bench_q(q_gdn_proj)

    xm = mx.array(r32(1, D), dtype=mx.bfloat16)
    wm = mx.ones(D);  W_qkv_m = mx.array(r32(N0,D), dtype=mx.bfloat16)
    W_z_m = mx.array(r32(N1,D), dtype=mx.bfloat16)
    W_b_m = mx.array(r32(N2,D), dtype=mx.bfloat16)
    W_a_m = mx.array(r32(N3,D), dtype=mx.bfloat16)
    mx.eval(xm, wm, W_qkv_m, W_z_m, W_b_m, W_a_m);  mx.synchronize()
    def m_gdn_proj():
        xn = mx.fast.rms_norm(xm, wm, EPS)
        return mx.concatenate([xn @ W_qkv_m.T, xn @ W_z_m.T,
                                xn @ W_b_m.T,  xn @ W_a_m.T], axis=-1)
    m_ms = bench_m(m_gdn_proj)
    rows.append(Row("GDN in-proj (norm+4×GEMV)", q_ms, m_ms, N_GDN,
                    "fast: 1 dispatch; MLX: rms_norm+4 matmuls",
                    n_dispatches=1, cb_ms=cb_ms, bytes_w=N_gdn_all * D * 2))

    # ── 2. GDN fused decode (gdnf_decode) ───────────────────────────────────
    log.info("decode: gdnf_decode ...")
    proj_buf   = r32(GDNF_ROW)   # [8224] T=1 row
    conv_w_gdn = r32(CC * 4)     # [6144*4]
    A_log_gdn  = r32(GH);  dt_b = r32(GH)
    nw_gdn     = r32(DV)         # [128] fp32 gated-norm weight
    cs_gdn     = np.zeros(CC * 3, np.float32)   # conv state
    gs_gdn     = np.zeros(GH * DK * DV, np.float32)  # GDN state
    out_gdn    = np.zeros(GH * DV, np.float32)
    dummy_1f   = np.zeros(1, np.float32)
    T1         = u32(1)
    tg_gdnf    = (3 * DV + 8 + 4) * 4   # 1584 bytes

    def q_gdnf():
        return dev.dispatch(
            "gdnf_decode",
            buffers=[proj_buf, conv_w_gdn, A_log_gdn, dt_b, nw_gdn,
                     cs_gdn, gs_gdn, out_gdn, T1, dummy_1f, dummy_1f],
            grid=(GH, 1, 1), threadgroup=(DV, 1, 1),
            constants={0: GH, 1: DK, 2: DV, 10: False},
            threadgroup_memory=[tg_gdnf],
            outputs=[5, 6, 7],
            dispatch_threadgroups=True,
        )
    q_ms = bench_q(q_gdnf)

    # MLX equivalent: gated_delta_kernel (recurrence only, T=1)
    q_gdn_m = mx.array(r32(1, 1, GH, DK), dtype=mx.bfloat16)
    k_gdn_m = mx.array(r32(1, 1, GH, DK), dtype=mx.bfloat16)
    v_gdn_m = mx.array(r32(1, 1, GH, DV), dtype=mx.bfloat16)
    g_gdn_m = mx.array(r32(1, 1, GH),     dtype=mx.float32)
    b_gdn_m = mx.array(r32(1, 1, GH),     dtype=mx.bfloat16)
    s_gdn_m = mx.zeros((1, GH, DV, DK),   dtype=mx.float32)
    nw_gdn_m = mx.ones(DV)   # per-head norm weight [128]
    z_gdn_m  = mx.array(r32(1, 1, GH, DV), dtype=mx.bfloat16)
    mx.eval(q_gdn_m, k_gdn_m, v_gdn_m, g_gdn_m, b_gdn_m, s_gdn_m,
            nw_gdn_m, z_gdn_m);  mx.synchronize()
    def m_gdnf():
        y, _ = gated_delta_kernel(q_gdn_m, k_gdn_m, v_gdn_m, g_gdn_m, b_gdn_m, s_gdn_m)
        # y: [1, 1, GH, DV] → norm per head → silu(z)
        yn = mx.fast.rms_norm(y.reshape(GH, DV), nw_gdn_m, EPS)
        return yn * nn.silu(z_gdn_m.reshape(GH, DV))
    m_ms = bench_m(m_gdnf)
    rows.append(Row("GDN core (gdnf_decode vs gated_delta+rms_norm)", q_ms, m_ms, N_GDN,
                    "QIE fuses conv+l2norm+recurrence+gated_norm; MLX times recurrence+norm only",
                    n_dispatches=1, cb_ms=cb_ms))

    # ── 3. GDN out_proj (splitk K=2048, N=1024) ─────────────────────────────
    log.info("decode: GDN out_proj splitk ...")
    W_op = rbf16(D, GH * DV)
    x_op = r32(GH * DV)
    pts_op = np.zeros(4 * D, np.float32)
    y_op = np.zeros(D, np.float32)
    q_ms = bench_q(lambda: _qie_splitk(dev, W_op, x_op, pts_op, y_op, D, GH*DV))

    W_op_m = mx.array(r32(D, GH*DV), dtype=mx.bfloat16)
    x_op_m = mx.array(r32(1, GH*DV), dtype=mx.bfloat16)
    mx.eval(W_op_m, x_op_m);  mx.synchronize()
    m_ms = bench_m(lambda: x_op_m @ W_op_m.T)
    rows.append(Row("GDN out_proj (splitk K=2048→N=1024)", q_ms, m_ms, N_GDN,
                    "2 dispatches (p1+p2); MLX: 1 matmul bf16",
                    n_dispatches=2, cb_ms=cb_ms, bytes_w=D * GH * DV * 2))

    # ── 4. MLP gate+up fused (gemvf_rmsnorm FUSE_SWIGLU) ───────────────────
    log.info("decode: MLP gate+up swiglu ...")
    W_gate = rbf16(Im, D);  W_up = rbf16(Im, D)
    nw_mlp = rbf16(D);  y_mlp = np.zeros(Im, np.float32)
    q_ms = bench_q(lambda: _qie_gemvf_rmsnorm(
        dev, W_gate, x_d, nw_mlp, y_mlp, Im, 0, 0, 0, Im, D, W_up, fuse_swiglu=True))

    W_g_m = mx.array(r32(Im, D), dtype=mx.bfloat16)
    W_u_m = mx.array(r32(Im, D), dtype=mx.bfloat16)
    xm_mlp = mx.array(r32(1, D), dtype=mx.bfloat16)
    wm_mlp = mx.ones(D)
    mx.eval(W_g_m, W_u_m, xm_mlp, wm_mlp);  mx.synchronize()
    def m_mlp_gateup():
        xn = mx.fast.rms_norm(xm_mlp, wm_mlp, EPS)
        g  = xn @ W_g_m.T;  u = xn @ W_u_m.T
        return nn.silu(g) * u
    m_ms = bench_m(m_mlp_gateup)
    rows.append(Row("MLP gate+up (norm+SwiGLU fused)", q_ms, m_ms, N_MLP,
                    "1 dispatch; MLX: norm+2 matmuls+silu+mul",
                    n_dispatches=1, cb_ms=cb_ms, bytes_w=2 * Im * D * 2))

    # ── 5. MLP down (splitk K=3584, N=1024) ─────────────────────────────────
    log.info("decode: MLP down splitk ...")
    W_dn = rbf16(D, Im)
    x_dn = r32(Im);  pts_dn = np.zeros(4 * D, np.float32)
    y_dn = np.zeros(D, np.float32)
    q_ms = bench_q(lambda: _qie_splitk(dev, W_dn, x_dn, pts_dn, y_dn, D, Im, S=4, rpt=4))

    W_dn_m = mx.array(r32(D, Im), dtype=mx.bfloat16)
    x_dn_m = mx.array(r32(1, Im), dtype=mx.bfloat16)
    mx.eval(W_dn_m, x_dn_m);  mx.synchronize()
    m_ms = bench_m(lambda: x_dn_m @ W_dn_m.T)
    rows.append(Row("MLP down (splitk K=3584→N=1024)", q_ms, m_ms, N_MLP,
                    "2 dispatches; MLX: 1 matmul bf16",
                    n_dispatches=2, cb_ms=cb_ms, bytes_w=D * Im * 2))

    # ── 6. Attn input projections (gemvf_rmsnorm 3-seg: q+k+v) ─────────────
    log.info("decode: Attn input projections ...")
    N_q = Hq * hd * 2;  N_k = Hk * hd;  N_v = Hk * hd
    N_attn_all = ATTN_QKV_ROW
    W_qa = rbf16(N_q, D);  W_ka = rbf16(N_k, D);  W_va = rbf16(N_v, D)
    nw_attn = rbf16(D);  y_attn = np.zeros(N_attn_all, np.float32)
    q_ms = bench_q(lambda: _qie_gemvf_rmsnorm(
        dev, W_qa, x_d, nw_attn, y_attn,
        N_q, N_k, N_v, 0, N_attn_all, D, W_ka, W_va))

    W_qa_m = mx.array(r32(N_q,D), dtype=mx.bfloat16)
    W_ka_m = mx.array(r32(N_k,D), dtype=mx.bfloat16)
    W_va_m = mx.array(r32(N_v,D), dtype=mx.bfloat16)
    wm_a   = mx.ones(D);  xm_a = mx.array(r32(1, D), dtype=mx.bfloat16)
    mx.eval(W_qa_m, W_ka_m, W_va_m, wm_a, xm_a);  mx.synchronize()
    def m_attn_proj():
        xn = mx.fast.rms_norm(xm_a, wm_a, EPS)
        return mx.concatenate([xn @ W_qa_m.T, xn @ W_ka_m.T, xn @ W_va_m.T], axis=-1)
    m_ms = bench_m(m_attn_proj)
    rows.append(Row("Attn in-proj (norm+q/k/v GEMV)", q_ms, m_ms, N_ATTN,
                    "1 dispatch (3-seg); MLX: norm+3 matmuls",
                    n_dispatches=1, cb_ms=cb_ms, bytes_w=N_attn_all * D * 2))

    # ── 7. attnf_qkv_prep (T=1) ─────────────────────────────────────────────
    log.info("decode: attnf_qkv_prep ...")
    capacity = 128
    qkv_in   = r32(ATTN_QKV_ROW)
    q_nw_b   = rbf16(hd);  k_nw_b = rbf16(hd)
    inv_freq = np.array([1.0 / (1e7 ** (2*i/rot)) for i in range(rot//2)],
                        dtype=np.float32)
    pos_ids  = np.zeros(3, dtype=np.int32)   # T=1, all channels = pos 0
    q_out_a  = np.zeros(Hq * hd, np.float32)
    gate_a   = np.zeros(Hq * hd, np.float32)
    k_cache  = np.zeros(Hk * capacity * hd, np.float32)
    v_cache  = np.zeros(Hk * capacity * hd, np.float32)
    fc_a     = _fc_attn()

    def q_qkvprep():
        return dev.dispatch(
            "attnf_qkv_prep",
            buffers=[qkv_in, q_nw_b, k_nw_b, pos_ids, inv_freq,
                     q_out_a, gate_a, k_cache, v_cache,
                     u32(1), u32(0), u32(capacity)],
            grid=(1, Hq + Hk, 1), threadgroup=(32, 1, 1),
            constants=fc_a,
            outputs=[5, 6, 7, 8],
            dispatch_threadgroups=True,
        )
    q_ms = bench_q(q_qkvprep)

    q_in_m  = mx.array(r32(1, Hq, hd), dtype=mx.bfloat16)
    k_in_m  = mx.array(r32(1, Hk, hd), dtype=mx.bfloat16)
    q_nw_m  = mx.ones(hd);  k_nw_m = mx.ones(hd)
    mx.eval(q_in_m, k_in_m, q_nw_m, k_nw_m);  mx.synchronize()
    def m_qkvprep():
        qn = mx.fast.rms_norm(q_in_m, q_nw_m, EPS)
        kn = mx.fast.rms_norm(k_in_m, k_nw_m, EPS)
        # traditional=False → split-half RoPE; dims=rot (partial)
        qr = mx.fast.rope(qn.reshape(1, Hq, 1, hd), rot, traditional=False,
                          base=1e7, scale=1.0, offset=0)
        kr = mx.fast.rope(kn.reshape(1, Hk, 1, hd), rot, traditional=False,
                          base=1e7, scale=1.0, offset=0)
        return mx.concatenate([qr.reshape(1, -1), kr.reshape(1, -1)], axis=-1)
    m_ms = bench_m(m_qkvprep)
    rows.append(Row("Attn qkv_prep (norm+rope+KV write, T=1)", q_ms, m_ms, N_ATTN,
                    "1 dispatch; MLX: 2×rms_norm+rope (no KV write)",
                    n_dispatches=1, cb_ms=cb_ms))

    # ── 8. Attention decode at various KV lengths (fp32-KV and bf16-KV) ───────
    for L in [128, 2048, 8192]:
        log.info(f"decode: attention decode L={L} (fp32-KV + bf16-KV) ...")
        cap_L    = L + 64
        pos0_L   = L - 1
        n_splits = max(1, min((L + CHUNK - 1) // CHUNK, MAX_SPLITS))
        q_in_d   = r32(1, Hq, hd)
        # fp32 KV cache
        k_cL     = r32(Hk * cap_L * hd)
        v_cL     = r32(Hk * cap_L * hd)
        # bf16 KV cache (same values, different dtype)
        k_cL_bf16 = f32_to_bf16(r32(Hk * cap_L * hd))
        v_cL_bf16 = f32_to_bf16(r32(Hk * cap_L * hd))
        gate_d   = r32(1, Hq * hd)
        p_max    = np.full(Hq * MAX_SPLITS, -np.inf, np.float32)
        p_lse    = np.zeros(Hq * MAX_SPLITS, np.float32)
        p_out    = np.zeros(Hq * MAX_SPLITS * hd, np.float32)
        o_out_d  = np.zeros(Hq * hd, np.float32)
        tg_dec   = (8 + 32 * 4 * 8) * 4   # 4128 bytes

        def _make_q_attn(kc, vc, fc):
            def q_fn(ns=n_splits, pos=pos0_L, cap=cap_L,
                     qd=q_in_d, pm=p_max, pl=p_lse, po=p_out, oo=o_out_d):
                t1 = dev.dispatch(
                    "attnf_decode",
                    buffers=[qd.ravel(), kc, vc, pm, pl, po,
                             u32(1), u32(pos), u32(cap)],
                    grid=(ns, Hk, 1), threadgroup=(128, 1, 1),
                    constants=fc, threadgroup_memory=[tg_dec],
                    outputs=[3, 4, 5], dispatch_threadgroups=True,
                )
                t2 = dev.dispatch(
                    "attnf_decode_combine",
                    buffers=[pm, pl, po, gate_d.ravel(), oo, u32(1), u32(pos)],
                    grid=(Hq, 1, 1), threadgroup=(32, 1, 1),
                    constants=fc, outputs=[4], dispatch_threadgroups=True,
                )
                return t1 + t2
            return q_fn

        q_ms_fp32 = bench_q(_make_q_attn(k_cL, v_cL, _fc_attn(kv_bf16=False)))
        q_ms_bf16 = bench_q(_make_q_attn(k_cL_bf16, v_cL_bf16, _fc_attn(kv_bf16=True)))

        # MLX SDPA always uses bf16 KV — one measurement, used for both rows
        q_m = mx.array(r32(1, Hq, 1, hd), dtype=mx.bfloat16)
        k_m = mx.array(r32(1, Hk, L, hd), dtype=mx.bfloat16)
        v_m = mx.array(r32(1, Hk, L, hd), dtype=mx.bfloat16)
        mx.eval(q_m, k_m, v_m);  mx.synchronize()
        sc  = hd ** -0.5
        m_ms = bench_m(lambda q=q_m, k=k_m, v=v_m:
                       mx.fast.scaled_dot_product_attention(q, k, v, scale=sc))
        rows.append(Row(f"Attn decode L={L} fp32-KV", q_ms_fp32, m_ms, N_ATTN,
                        f"QIE: 2 dispatches (n_splits={n_splits}); MLX: flash-SDPA bf16-KV",
                        n_dispatches=2, cb_ms=cb_ms))
        rows.append(Row(f"Attn decode L={L} bf16-KV", q_ms_bf16, m_ms, N_ATTN,
                        f"QIE: 2 dispatches kv_bf16=True; MLX: flash-SDPA",
                        n_dispatches=2, cb_ms=cb_ms))

    # ── 9. Attn out_proj (splitk K=2048, N=1024) ────────────────────────────
    log.info("decode: Attn out_proj splitk ...")
    W_oa = rbf16(D, Hq * hd)
    x_oa = r32(Hq * hd);  pts_oa = np.zeros(4 * D, np.float32)
    y_oa = np.zeros(D, np.float32)
    q_ms = bench_q(lambda: _qie_splitk(dev, W_oa, x_oa, pts_oa, y_oa, D, Hq*hd))

    W_oa_m = mx.array(r32(D, Hq*hd), dtype=mx.bfloat16)
    x_oa_m = mx.array(r32(1, Hq*hd), dtype=mx.bfloat16)
    mx.eval(W_oa_m, x_oa_m);  mx.synchronize()
    m_ms = bench_m(lambda: x_oa_m @ W_oa_m.T)
    rows.append(Row("Attn out_proj (splitk K=2048→N=1024)", q_ms, m_ms, N_ATTN,
                    "2 dispatches; MLX: 1 matmul bf16",
                    n_dispatches=2, cb_ms=cb_ms, bytes_w=D * Hq * hd * 2))

    # ── 10. LM head + argmax ─────────────────────────────────────────────────
    log.info("decode: LM head ...")
    rpt_lm = 8;  N_TG = (V + rpt_lm - 1) // rpt_lm   # 31040
    W_lm   = rbf16(V, D);  x_lm = r32(D);  nw_lm = rbf16(D)
    pv     = np.zeros(N_TG, np.float32)
    pi     = np.zeros(N_TG, np.uint32)
    logits = np.zeros(V, np.float32)
    res    = np.zeros(1, np.uint32)
    tg_lm  = (D + 3 * rpt_lm + 1) * 4

    def q_lmhead():
        t1 = dev.dispatch(
            "gemvf_lmhead_argmax",
            buffers=[W_lm, x_lm, nw_lm, pv, pi, logits,
                     u32(V), u32(D), u32(N_TG)],
            grid=(N_TG, 1, 1), threadgroup=(rpt_lm * 32, 1, 1),
            constants={23: rpt_lm, 24: False},
            threadgroup_memory=[tg_lm],
            outputs=[3, 4],
            dispatch_threadgroups=True,
        )
        t2 = dev.dispatch(
            "gemvf_argmax_reduce",
            buffers=[pv, pi, res, u32(N_TG)],
            grid=(1, 1, 1), threadgroup=(1024, 1, 1),
            threadgroup_memory=[1024 * 8],
            outputs=[2],
            dispatch_threadgroups=True,
        )
        return t1 + t2

    q_ms = bench_q(q_lmhead)

    # LM head: W is 248320×1024 bf16 = 480 MB; MUST eval before timing or
    # each mx.eval will re-upload 960 MB fp32 from CPU → GPU (~19 ms/call).
    W_lm_m = mx.array(r32(V, D), dtype=mx.bfloat16)
    x_lm_m = mx.array(r32(1, D), dtype=mx.bfloat16)
    wm_lm  = mx.ones(D)
    mx.eval(W_lm_m, x_lm_m, wm_lm);  mx.synchronize()
    def m_lmhead():
        logits_m = mx.fast.rms_norm(x_lm_m, wm_lm, EPS) @ W_lm_m.T
        return mx.argmax(logits_m, axis=-1)
    m_ms = bench_m(m_lmhead, inner=5, outer=5)   # 5 inner: 248320×1024 matmul is heavy
    rows.append(Row("LM head (norm+GEMV+argmax)", q_ms, m_ms, 1,
                    "2 dispatches (lmhead_argmax+reduce); MLX: matmul+argmax",
                    n_dispatches=2, cb_ms=cb_ms, bytes_w=V * D * 2))

    # NOTE: standalone RMSNorm not benchmarked separately — fast path fuses every
    # norm into the GEMV. The CB-overhead column already captures the overhead
    # cost for small ops.

    return rows


# ---------------------------------------------------------------------------
# PREFILL benchmarks
# ---------------------------------------------------------------------------

def bench_prefill(dev, cb_ms):
    rows = []
    for T in [128, 512, 2048]:
        log.info(f"prefill T={T}: GDN all-proj GEMM ...")

        # -- GDN all-proj: 4 GEMMs (T×1024 → T×{6144,2048,16,16}) -----------
        W_qkv_p = rbf16(CC, D);    X_p  = r32(T, D)
        W_z_p   = rbf16(GH*DV, D); W_b_p = rbf16(GH, D); W_a_p = rbf16(GH, D)
        Y_qkv = np.zeros((T, CC), np.float32)
        Y_z   = np.zeros((T, GH*DV), np.float32)
        Y_b   = np.zeros((T, GH), np.float32)
        Y_a   = np.zeros((T, GH), np.float32)
        def q_gdn_gemm():
            t  = _qie_gemm(dev, W_qkv_p, X_p, Y_qkv, T, CC, D)
            t += _qie_gemm(dev, W_z_p,   X_p, Y_z,   T, GH*DV, D)
            t += _qie_gemm(dev, W_b_p,   X_p, Y_b,   T, GH, D)
            t += _qie_gemm(dev, W_a_p,   X_p, Y_a,   T, GH, D)
            return t
        q_ms = bench_q(q_gdn_gemm)

        Xm_p     = mx.array(r32(T, D),     dtype=mx.bfloat16)
        W_qkv_pm = mx.array(r32(CC,D),     dtype=mx.bfloat16)
        W_z_pm   = mx.array(r32(GH*DV,D),  dtype=mx.bfloat16)
        W_b_pm   = mx.array(r32(GH,D),     dtype=mx.bfloat16)
        W_a_pm   = mx.array(r32(GH,D),     dtype=mx.bfloat16)
        mx.eval(Xm_p, W_qkv_pm, W_z_pm, W_b_pm, W_a_pm);  mx.synchronize()
        def m_gdn_gemm():
            return mx.concatenate([Xm_p @ W_qkv_pm.T, Xm_p @ W_z_pm.T,
                                   Xm_p @ W_b_pm.T, Xm_p @ W_a_pm.T], axis=-1)
        m_ms = bench_m(m_gdn_gemm)
        rows.append(Row(f"GDN in-proj GEMM T={T}", q_ms, m_ms, N_GDN,
                        "4 dispatches; MLX: 4 matmuls bf16",
                        n_dispatches=4, cb_ms=cb_ms))

        # -- GDN recurrent (gdn_recurrent, v0 path) ---------------------------
        log.info(f"prefill T={T}: GDN recurrent ...")
        qkv_pf = r32(T, CC);  g_pf = r32(T, GH);  beta_pf = r32(T, GH)
        st_pf  = np.zeros(GH * DK * DV, np.float32)
        o_pf   = np.zeros((T, GH, DV), np.float32)
        tg_rec = 3 * DK * 4
        def q_gdn_rec():
            return dev.dispatch(
                "gdn_recurrent",
                buffers=[qkv_pf, g_pf, beta_pf, st_pf, o_pf, u32(T)],
                grid=(GH, 1, 1), threadgroup=(DV, 1, 1),
                constants={0: GH, 1: DK, 2: DV},
                threadgroup_memory=[tg_rec],
                outputs=[3, 4], dispatch_threadgroups=True,
            )
        q_ms = bench_q(q_gdn_rec)

        q_m2 = mx.array(r32(1, T, GH, DK), dtype=mx.bfloat16)
        k_m2 = mx.array(r32(1, T, GH, DK), dtype=mx.bfloat16)
        v_m2 = mx.array(r32(1, T, GH, DV), dtype=mx.bfloat16)
        g_m2 = mx.array(r32(1, T, GH),     dtype=mx.float32)
        b_m2 = mx.array(r32(1, T, GH),     dtype=mx.bfloat16)
        s_m2 = mx.zeros((1, GH, DV, DK),   dtype=mx.float32)
        mx.eval(q_m2, k_m2, v_m2, g_m2, b_m2, s_m2);  mx.synchronize()
        def m_gdn_rec():
            y, _ = gated_delta_kernel(q_m2, k_m2, v_m2, g_m2, b_m2, s_m2)
            return y
        inner_gdn = 20 if T <= 512 else 5
        m_ms = bench_m(m_gdn_rec, inner=inner_gdn)
        rows.append(Row(f"GDN recurrent T={T}", q_ms, m_ms, N_GDN,
                        "QIE v0 sequential; MLX packed kernel",
                        n_dispatches=1, cb_ms=cb_ms))

        # -- Attn prefill (attnf_prefill causal) ------------------------------
        log.info(f"prefill T={T}: attnf_prefill ...")
        cap_pf = T + 64;  q_tile = 4;  k_tile = 16
        q_pf   = r32(T, Hq, hd)
        kc_pf  = r32(Hk * cap_pf * hd)
        vc_pf  = r32(Hk * cap_pf * hd)
        gate_pf = r32(T, Hq * hd)
        o_pf2  = np.zeros(T * Hq * hd, np.float32)
        tg_pf  = k_tile * hd * 4   # 16384 bytes
        n_qtgs = (T + q_tile - 1) // q_tile
        fc_pf  = {20: False, 21: Hq, 22: Hk, 23: Hq//Hk, 24: hd, 26: EPS, 27: True}

        def q_attn_pf():
            return dev.dispatch(
                "attnf_prefill",
                buffers=[q_pf.ravel(), kc_pf, vc_pf, gate_pf.ravel(), o_pf2,
                         u32(T), u32(0), u32(cap_pf)],
                grid=(n_qtgs, Hk, 1), threadgroup=(128, 1, 1),
                constants=fc_pf, threadgroup_memory=[tg_pf],
                outputs=[4], dispatch_threadgroups=True,
            )
        q_ms = bench_q(q_attn_pf)

        q_ap = mx.array(r32(1, Hq, T, hd), dtype=mx.bfloat16)
        k_ap = mx.array(r32(1, Hk, T, hd), dtype=mx.bfloat16)
        v_ap = mx.array(r32(1, Hk, T, hd), dtype=mx.bfloat16)
        mx.eval(q_ap, k_ap, v_ap);  mx.synchronize()
        sc_p = hd ** -0.5
        mask_p = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)),
                          mx.array(0, dtype=mx.bfloat16),
                          mx.array(-1e4, dtype=mx.bfloat16))
        m_ms = bench_m(lambda q=q_ap, k=k_ap, v=v_ap:
                       mx.fast.scaled_dot_product_attention(q, k, v, scale=sc_p, mask=mask_p))
        rows.append(Row(f"Attn prefill T={T} (causal flash-attn)", q_ms, m_ms, N_ATTN,
                        "QIE: 1 dispatch 128-thread; MLX: fast.sdpa causal",
                        n_dispatches=1, cb_ms=cb_ms))

        # -- MLP GEMM (gate+up+down) ------------------------------------------
        log.info(f"prefill T={T}: MLP GEMMs ...")
        W_gp = rbf16(Im, D);  W_up2 = rbf16(Im, D);  W_dp = rbf16(D, Im)
        X_mlp = r32(T, D);  Y_gu = np.zeros((T, Im), np.float32)
        Y_dp  = np.zeros((T, D), np.float32)
        def q_mlp_gemm():
            t  = _qie_gemm(dev, W_gp,  X_mlp, Y_gu, T, Im, D)
            t += _qie_gemm(dev, W_up2, X_mlp, Y_gu, T, Im, D)
            t += _qie_gemm(dev, W_dp,  Y_gu,  Y_dp, T, D,  Im)
            return t
        q_ms = bench_q(q_mlp_gemm)

        Xm_ml  = mx.array(r32(T, D),  dtype=mx.bfloat16)
        W_gp_m = mx.array(r32(Im,D),  dtype=mx.bfloat16)
        W_up_m = mx.array(r32(Im,D),  dtype=mx.bfloat16)
        W_dp_m = mx.array(r32(D,Im),  dtype=mx.bfloat16)
        mx.eval(Xm_ml, W_gp_m, W_up_m, W_dp_m);  mx.synchronize()
        def m_mlp_gemm():
            g = Xm_ml @ W_gp_m.T;  u = Xm_ml @ W_up_m.T
            return (nn.silu(g) * u) @ W_dp_m.T
        m_ms = bench_m(m_mlp_gemm)
        rows.append(Row(f"MLP GEMMs T={T} (gate+up+down)", q_ms, m_ms, N_MLP,
                        "3 dispatches; MLX: 3 matmuls+silu+mul",
                        n_dispatches=3, cb_ms=cb_ms))

    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(v):
    if v < 10:    return f"{v:6.3f}"
    if v < 100:   return f"{v:6.2f}"
    return f"{v:6.1f}"


def print_table(title, rows, sort_by_delta=True):
    if sort_by_delta:
        rows = sorted(rows, key=lambda r: -r.delta_ms)
    # QIE-raw = measured; QIE-net = raw minus n_dispatches × cb overhead
    HDR = (f"{'Op':<48} {'QIE-raw':>8} {'QIE-net':>8} {'MLX ms':>7} {'ratio':>6} "
           f"{'×/step':>6} {'Δ ms/step':>10} {'pick':<11} note")
    W = 134
    print(f"\n{'='*W}")
    print(f"  {title}")
    print('='*W)
    print(HDR)
    print('-'*W)
    for r in rows:
        ratio_s = f"{r.ratio:5.2f}×" if r.ratio < 100 else " >>  "
        print(
            f"{r.name:<48} {_fmt(r.q_raw_ms):>8} {_fmt(r.q_ms):>8} {_fmt(r.m_ms):>7} "
            f"{ratio_s:>6} {r.n_step:>6} {r.delta_ms:>10.3f}  "
            f"{r.pick:<11} {r.note}"
        )
    print('='*W)


def top5_losers(decode_rows, prefill_rows):
    all_rows = [(r, "DECODE") for r in decode_rows] + \
               [(r, "PREFILL") for r in prefill_rows]
    all_rows.sort(key=lambda x: -x[0].delta_ms)
    print("\n── TOP 5: biggest time losses vs MLX per step (QIE-net) ──────────────────────────")
    for i, (r, ctx) in enumerate(all_rows[:5], 1):
        print(f"  {i}. [{ctx}] {r.name}")
        print(f"      QIE-net {_fmt(r.q_ms)} ms  MLX {_fmt(r.m_ms)} ms  "
              f"ratio {r.ratio:.2f}×  ×{r.n_step}/step → "
              f"{r.delta_ms:.3f} ms extra/step")
    print()


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

BW_MAX_GBPS   = 150.0   # M3 Pro upper limit for a single sustained kernel
OUR_STEP_MS   = 1000.0 / 74.5   # ~13.42 ms (measured at depth 128)
MLX_STEP_MS   = 1000.0 / 74.2   # ~13.47 ms (MLX measured at depth 128)
STEP_TOL      = 0.25


def sanity_checks(cb_ms, dec_rows):
    print("\n=== SANITY CHECKS ===")
    print(f"CB overhead per dispatch: {cb_ms:.4f} ms  ({cb_ms*1e3:.1f} µs)")

    # --- GB/s bandwidth for weight-read-bound ops ----------------------------
    bw_rows = [r for r in dec_rows if r.bytes_w > 0]
    if bw_rows:
        print(f"\nBandwidth (weight bytes only; flag if > {BW_MAX_GBPS:.0f} GB/s on M3 Pro):")
        for r in bw_rows:
            q_gbps = r.bytes_w / (r.q_ms   * 1e-3) / 1e9
            m_gbps = r.bytes_w / (r.m_ms   * 1e-3) / 1e9
            q_flag = "  [FLAG: impossible bandwidth]" if q_gbps > BW_MAX_GBPS else ""
            m_flag = ("  [FLAG: re-uploading weights each eval? check mx.eval pre-call]"
                      if m_gbps > BW_MAX_GBPS else "")
            mb = r.bytes_w / 1e6
            print(f"  {r.name}")
            print(f"    {mb:.1f} MB weights  |  "
                  f"QIE-net {q_gbps:.1f} GB/s{q_flag}  |  MLX {m_gbps:.1f} GB/s{m_flag}")

    # --- Step-time Σ cross-check (decode only) --------------------------------
    q_sum = sum(r.q_ms * r.n_step for r in dec_rows)
    m_sum = sum(r.m_ms * r.n_step for r in dec_rows)
    print(f"\nDECODE step-time Σ(op_net × n_step) — covers major ops only:")
    q_pct = q_sum / OUR_STEP_MS
    m_pct = m_sum / MLX_STEP_MS
    q_flag = "  [FLAG: >125% — double-counting?]" if q_pct > 1 + STEP_TOL else ""
    m_flag = "  [FLAG: >125% — MLX numbers inflated?]" if m_pct > 1 + STEP_TOL else ""
    print(f"  QIE-net Σ = {q_sum:.2f} ms  vs  our measured {OUR_STEP_MS:.2f} ms"
          f"  ({q_pct:.0%}){q_flag}")
    print(f"  MLX     Σ = {m_sum:.2f} ms  vs  MLX measured {MLX_STEP_MS:.2f} ms"
          f"  ({m_pct:.0%}){m_flag}")
    if q_pct < 0.5:
        print("  (Note: Σ < 50% of step — some ops not benchmarked, e.g. layernorms, residuals.)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log.info(f"compare_ops.py  |  {ts}  |  mlx {mx.__version__}")

    dev = _qie.Device()

    log.info("measuring CB launch overhead ...")
    cb_ms = measure_cb_overhead(dev)
    log.info(f"  CB overhead: {cb_ms*1e3:.1f} µs")

    log.info("=== DECODE benchmarks ===")
    dec_rows = bench_decode(dev, cb_ms)

    log.info("=== PREFILL benchmarks ===")
    prf_rows = bench_prefill(dev, cb_ms)

    print_table("DECODE  (T=1, best-of-20 QIE gpu ms / best-of-5×100 MLX)", dec_rows)
    print_table("PREFILL (T∈{128,512,2048}, same protocol)", prf_rows)
    top5_losers(dec_rows, prf_rows)
    sanity_checks(cb_ms, dec_rows)

    print(
        "\nTIMING NOTES:\n"
        "  QIE-raw: best-of-20 dev.dispatch() GPU ms. Includes ~1 CB-launch overhead per dispatch.\n"
        "  QIE-net: raw minus n_dispatches × cb_overhead (pipelined cost inside one engine CB).\n"
        "  MLX    : best-of-5 × [100 lazy ops → mx.eval once → wall-clock / 100].\n"
        "           Weights mx.eval'd before timing; each op reads GPU-resident bf16 weights.\n"
        "  PICK based on QIE-net / MLX ratio (OURS < 0.95, MLX-DESIGN > 1.05, else CLOSE).\n"
        "  GPU shared with other build agents; re-run on idle GPU for final numbers."
    )


if __name__ == "__main__":
    main()
