"""
tests/kernels/test_gemvq.py — correctness tests for gemvq2_int8 and gemvq2_lmhead_argmax.

Kernels under test
------------------
  gemvq2_int8           int8 GEMV: PLAIN / RMSNORM input, WRITE / ACCUMULATE output,
                        up to 4 weight segments, FUSE_SWIGLU_OUT, BATCH_IN_TG.
  gemvq2_lmhead_argmax  final RMSNorm + q8 LM-head GEMV + per-TG argmax.

Reference
---------
NumPy dequant: w_f = float32(w_uint8) * scale + bias, y = x_norm @ W.T
For RMSNORM: x_norm[i] = x[i] / rms(x) * (1 + norm_w[i])
For FUSE_SWIGLU_OUT: out[j] = silu(gate[j]) * up[j]

Tolerance
---------
int8 quantisation error: max |w_f - w_quant| ≈ scale/2.
Accumulation: K FMAs in fp32 → worst-case ≈ K × ε_fp32 × max|w||x|.
Empirical: rtol=5e-3, atol=1e-3 covers all shapes tested.

Batch-invariance
----------------
BATCH_IN_TG (FC45=True): B=4 dispatch must be BITWISE IDENTICAL to 4× B=1 dispatches.
Tested for MODE_PLAIN and MODE_RMSNORM on all decode shapes.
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
except ImportError as exc:
    pytest.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
RTOL = 5e-3
ATOL = 1e-3
RN_EPS = 1e-6
MODE_PLAIN   = 0
MODE_RMSNORM = 1
ROWS_PER_TG  = 8
REDUCE_TG    = 1024

REPO     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
Q8_DIR   = os.path.join(REPO, "models", "Qwen3.5-0.8B-q8")
_q8_avail = os.path.isdir(Q8_DIR)
skip_q8 = pytest.mark.skipif(not _q8_avail, reason="q8 checkpoint not available")

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    return _qie.Device()

@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)

# ---------------------------------------------------------------------------
# Quantisation helpers
# ---------------------------------------------------------------------------

def quantize_g64(w: np.ndarray):
    """Affine int8 group-64 quantisation. Returns (wq uint8, sc f32, bi f32)."""
    N, K = w.shape
    G = K // 64
    wg = w.reshape(N, G, 64).astype(np.float64)
    wmin = wg.min(-1, keepdims=True)
    wmax = wg.max(-1, keepdims=True)
    sc = np.maximum((wmax - wmin) / 255.0, 1e-10).astype(np.float32)
    bi = wmin.reshape(N, G).astype(np.float32)
    wq = np.round((wg - wmin) / sc.reshape(N, G, 1)).clip(0, 255).astype(np.uint8)
    return wq.reshape(N, K), sc.reshape(N, G), bi


def pack_q8(wq: np.ndarray) -> np.ndarray:
    """uint8 [N, K] → uint32 [N, K//4] little-endian."""
    N, K = wq.shape
    return (wq[:, 0::4].astype(np.uint32)
            | (wq[:, 1::4].astype(np.uint32) << 8)
            | (wq[:, 2::4].astype(np.uint32) << 16)
            | (wq[:, 3::4].astype(np.uint32) << 24))


def dequant_ref(wq: np.ndarray, sc: np.ndarray, bi: np.ndarray) -> np.ndarray:
    """Dequantise int8 → fp32: w = float(wq)*sc + bi."""
    N, K = wq.shape
    G = K // 64
    return (wq.astype(np.float32) * np.repeat(sc, 64, axis=1)
            + np.repeat(bi, 64, axis=1))


def rms_norm(x: np.ndarray, norm_w_f32: np.ndarray) -> np.ndarray:
    """RMSNorm(x) * (1 + w). x: [B, K] → [B, K]."""
    rms = np.sqrt((x ** 2).mean(-1, keepdims=True) + RN_EPS)
    return x / rms * (1.0 + norm_w_f32)


def ref_gemvq(x: np.ndarray, wq: np.ndarray, sc: np.ndarray, bi: np.ndarray,
              norm_w_f32: Optional[np.ndarray] = None,
              gate_wq: Optional[np.ndarray] = None,
              gate_sc: Optional[np.ndarray] = None,
              gate_bi: Optional[np.ndarray] = None) -> np.ndarray:
    """NumPy reference. x [B,K]; returns [B,N].
    sc/bi must already be fp16-rounded (kernel stores them as half).
    """
    W_f = dequant_ref(wq, sc, bi).astype(np.float64)
    x_in = x.astype(np.float64)
    if norm_w_f32 is not None:
        x_in = rms_norm(x_in, norm_w_f32.astype(np.float64))
    if gate_wq is not None:
        G_f = dequant_ref(gate_wq, gate_sc, gate_bi).astype(np.float64)
        gate = x_in @ G_f.T
        up   = x_in @ W_f.T
        g_f32 = gate.astype(np.float32)
        return (g_f32 / (1.0 + np.exp(-g_f32)) * up.astype(np.float32)).astype(np.float32)
    return (x_in @ W_f.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Dispatch helper
# ---------------------------------------------------------------------------

def _build_buffers(Wq_segs, Wsc_segs, Wbi_segs, x, norm_w, N_segs_list,
                   N_total, K, B):
    """Build the 22-buffer list expected by gemvq2_int8."""
    ns = [s.shape[0] for s in Wq_segs]
    while len(ns) < 4:
        ns.append(0)
    while len(Wq_segs) < 4:
        Wq_segs  = list(Wq_segs)  + [Wq_segs[0]]
        Wsc_segs = list(Wsc_segs) + [Wsc_segs[0]]
        Wbi_segs = list(Wbi_segs) + [Wbi_segs[0]]
    return (Wq_segs[0], x, norm_w,
            np.zeros((B, N_total), dtype=np.float32),
            *[np.array([v], dtype=np.uint32) for v in ns],
            np.array([N_total], dtype=np.uint32),
            np.array([K],       dtype=np.uint32),
            np.array([B],       dtype=np.uint32),
            Wsc_segs[0].astype(np.float16), Wbi_segs[0].astype(np.float16),
            Wq_segs[1], Wsc_segs[1].astype(np.float16), Wbi_segs[1].astype(np.float16),
            Wq_segs[2], Wsc_segs[2].astype(np.float16), Wbi_segs[2].astype(np.float16),
            Wq_segs[3], Wsc_segs[3].astype(np.float16), Wbi_segs[3].astype(np.float16))


def dispatch_gemvq2(dev, Wq_segs, Wsc_segs, Wbi_segs, x, norm_w,
                    N_total, K, B, input_mode, accumulate,
                    fuse_swiglu_out=False, batch_in_tg=False,
                    y_init=None,
                    gate_Wq=None, gate_Wsc=None, gate_Wbi=None) -> np.ndarray:
    """Dispatch gemvq2_int8; return float32 output [B, N_total]."""
    n_segs = len(Wq_segs)

    if fuse_swiglu_out:
        # gate segs in W0, up segs in W1; both N×K, single segment each
        Wq_all  = [gate_Wq,  Wq_segs[0],  Wq_segs[0],  Wq_segs[0]]
        Wsc_all = [gate_Wsc, Wsc_segs[0], Wsc_segs[0], Wsc_segs[0]]
        Wbi_all = [gate_Wbi, Wbi_segs[0], Wbi_segs[0], Wbi_segs[0]]
        ns = [gate_Wq.shape[0], Wq_segs[0].shape[0], 0, 0]
    else:
        ns = [s.shape[0] for s in Wq_segs] + [0] * (4 - len(Wq_segs))
        pad = Wq_segs[0]
        Wq_all  = list(Wq_segs)  + [pad] * (4 - len(Wq_segs))
        Wsc_all = list(Wsc_segs) + [Wsc_segs[0].astype(np.float16)] * (4 - len(Wsc_segs))
        Wbi_all = list(Wbi_segs) + [Wbi_segs[0].astype(np.float16)] * (4 - len(Wbi_segs))

    tg_mem = (K + ROWS_PER_TG + 1) * 4 if input_mode == MODE_RMSNORM else 4
    n_tgs = math.ceil(N_total / ROWS_PER_TG) * (1 if batch_in_tg else B)

    y = y_init.copy() if y_init is not None else np.zeros((B, N_total), np.float32)
    consts = {40: input_mode, 41: accumulate, 42: n_segs,
              43: ROWS_PER_TG, 44: fuse_swiglu_out}
    if batch_in_tg:
        consts[45] = True

    bufs = [Wq_all[0], x, norm_w, y,
            np.array([ns[0]], np.uint32), np.array([ns[1]], np.uint32),
            np.array([ns[2]], np.uint32), np.array([ns[3]], np.uint32),
            np.array([N_total], np.uint32), np.array([K], np.uint32),
            np.array([B], np.uint32),
            Wsc_all[0].astype(np.float16), Wbi_all[0].astype(np.float16),
            Wq_all[1], Wsc_all[1].astype(np.float16), Wbi_all[1].astype(np.float16),
            Wq_all[2], Wsc_all[2].astype(np.float16), Wbi_all[2].astype(np.float16),
            Wq_all[3], Wsc_all[3].astype(np.float16), Wbi_all[3].astype(np.float16)]

    dev.dispatch("gemvq2_int8", buffers=bufs,
                 grid=(n_tgs, 1, 1),
                 threadgroup=(ROWS_PER_TG * 32, 1, 1),
                 constants=consts,
                 threadgroup_memory=[tg_mem],
                 outputs=[3],
                 dispatch_threadgroups=True)
    return y


def dispatch_lmhead(dev, Wq, Wsc, Wbi, x, norm_w, N_vocab, K) -> int:
    """Run gemvq2_lmhead_argmax + reduce; return argmax token index."""
    n_tg = math.ceil(N_vocab / 8)
    tg_mem = (K + 7) * 4
    reduce_mem = REDUCE_TG * 8
    pv  = np.zeros(n_tg, np.float32)
    pi  = np.zeros(n_tg, np.uint32)
    logits = np.zeros(1, np.float32)
    result = np.zeros(1, np.uint32)
    dev.dispatch("gemvq2_lmhead_argmax",
                 buffers=[Wq, x, norm_w, pv, pi, logits,
                          np.array([N_vocab], np.uint32),
                          np.array([K],       np.uint32),
                          np.array([n_tg],    np.uint32),
                          Wsc.astype(np.float16), Wbi.astype(np.float16)],
                 grid=(n_tg, 1, 1), threadgroup=(64, 1, 1),
                 constants={46: False},
                 threadgroup_memory=[tg_mem],
                 outputs=[3, 4],
                 dispatch_threadgroups=True)
    dev.dispatch("gemvf_argmax_reduce",
                 buffers=[pv, pi, result, np.array([n_tg], np.uint32)],
                 grid=(1, 1, 1), threadgroup=(REDUCE_TG, 1, 1),
                 threadgroup_memory=[reduce_mem],
                 outputs=[2],
                 dispatch_threadgroups=True)
    return int(result[0])


# ---------------------------------------------------------------------------
# Parametrise over Qwen3.5-0.8B decode shapes
# ---------------------------------------------------------------------------
DECODE_SHAPES = [
    # (label, N_total, K, seg_sizes)
    ("qkvzab",   8224, 1024, [6144, 2048, 16, 16]),
    ("gate|up",  7168, 1024, [3584, 3584]),
    ("down",     1024, 3584, [1024]),
    ("out_proj", 1024, 2048, [1024]),
    ("q|k|v",    5120, 1024, [4096, 512, 512]),
]

# ---------------------------------------------------------------------------
# Tests — PLAIN mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,N_total,K,seg_sizes", DECODE_SHAPES)
def test_plain_write(dev, rng, label, N_total, K, seg_sizes):
    """PLAIN+WRITE: output matches NumPy dequant reference."""
    B = 2
    w_f32 = rng.standard_normal((N_total, K)).astype(np.float32)
    wq, sc, bi = quantize_g64(w_f32)
    Wq = pack_q8(wq)
    x  = rng.standard_normal((B, K)).astype(np.float32)

    boundaries = []
    cum = 0
    for s in seg_sizes:
        boundaries.append((cum, cum + s))
        cum += s
    Wq_segs  = [Wq [a:b]  for a, b in boundaries]
    Wsc_segs = [sc [a:b]  for a, b in boundaries]
    Wbi_segs = [bi [a:b]  for a, b in boundaries]
    n_segs   = len(seg_sizes)

    norm_w = np.zeros(K, np.uint16)
    # Round-trip sc/bi through fp16 to match kernel storage
    sc16 = sc.astype(np.float16).astype(np.float32)
    bi16 = bi.astype(np.float16).astype(np.float32)
    gpu_y  = dispatch_gemvq2(dev, Wq_segs, Wsc_segs, Wbi_segs, x, norm_w,
                              N_total, K, B, MODE_PLAIN, False)
    ref_y  = ref_gemvq(x, wq, sc16, bi16)
    np.testing.assert_allclose(gpu_y, ref_y, rtol=RTOL, atol=ATOL,
                               err_msg=f"{label} PLAIN WRITE failed")


@pytest.mark.parametrize("label,N_total,K,seg_sizes", DECODE_SHAPES)
def test_plain_accumulate(dev, rng, label, N_total, K, seg_sizes):
    """PLAIN+ACCUMULATE: adds to existing y."""
    B = 1
    w_f32 = rng.standard_normal((N_total, K)).astype(np.float32)
    wq, sc, bi = quantize_g64(w_f32)
    Wq = pack_q8(wq)
    x  = rng.standard_normal((B, K)).astype(np.float32)
    Wq_segs  = [Wq]
    Wsc_segs = [sc]
    Wbi_segs = [bi]

    y0    = rng.standard_normal((B, N_total)).astype(np.float32)
    norm_w = np.zeros(K, np.uint16)
    sc16 = sc.astype(np.float16).astype(np.float32)
    bi16 = bi.astype(np.float16).astype(np.float32)
    gpu_y  = dispatch_gemvq2(dev, Wq_segs, Wsc_segs, Wbi_segs, x, norm_w,
                              N_total, K, B, MODE_PLAIN, True, y_init=y0)
    ref_y  = y0 + ref_gemvq(x, wq, sc16, bi16)
    np.testing.assert_allclose(gpu_y, ref_y, rtol=RTOL, atol=ATOL,
                               err_msg=f"{label} PLAIN ACCUMULATE failed")


# ---------------------------------------------------------------------------
# Tests — RMSNORM mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,N_total,K,seg_sizes", DECODE_SHAPES)
def test_rmsnorm_write(dev, rng, label, N_total, K, seg_sizes):
    """RMSNORM+WRITE: output matches NumPy dequant+rmsnorm reference."""
    B = 2
    w_f32 = rng.standard_normal((N_total, K)).astype(np.float32)
    wq, sc, bi = quantize_g64(w_f32)
    Wq = pack_q8(wq)
    x  = rng.standard_normal((B, K)).astype(np.float32)
    norm_w_f32 = rng.standard_normal(K).astype(np.float32)
    # Encode norm_w as bf16 uint16
    norm_w = (norm_w_f32.view(np.uint32) >> 16).astype(np.uint16)
    norm_w_f32_decoded = norm_w.astype(np.uint32).astype(np.uint32)
    # Simple float32→bf16→float32 round trip via bit manipulation
    norm_w_f32d = np.frombuffer(
        (norm_w.astype(np.uint32) << 16).tobytes(), dtype=np.float32)

    boundaries = []
    cum = 0
    for s in seg_sizes:
        boundaries.append((cum, cum + s))
        cum += s
    Wq_segs  = [Wq [a:b]  for a, b in boundaries]
    Wsc_segs = [sc [a:b]  for a, b in boundaries]
    Wbi_segs = [bi [a:b]  for a, b in boundaries]

    sc16 = sc.astype(np.float16).astype(np.float32)
    bi16 = bi.astype(np.float16).astype(np.float32)
    gpu_y = dispatch_gemvq2(dev, Wq_segs, Wsc_segs, Wbi_segs, x, norm_w,
                             N_total, K, B, MODE_RMSNORM, False)
    ref_y = ref_gemvq(x, wq, sc16, bi16, norm_w_f32d)
    np.testing.assert_allclose(gpu_y, ref_y, rtol=RTOL, atol=ATOL,
                               err_msg=f"{label} RMSNORM WRITE failed")


# ---------------------------------------------------------------------------
# FUSE_SWIGLU_OUT
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("input_mode", [MODE_PLAIN, MODE_RMSNORM])
def test_fuse_swiglu(dev, rng, input_mode):
    """FUSE_SWIGLU_OUT: out = silu(gate@x) * up@x."""
    N, K = 512, 1024   # small shape for speed
    B = 2
    gate_f32 = rng.standard_normal((N, K)).astype(np.float32)
    up_f32   = rng.standard_normal((N, K)).astype(np.float32)
    gate_wq, gate_sc, gate_bi = quantize_g64(gate_f32)
    up_wq,   up_sc,   up_bi   = quantize_g64(up_f32)
    gate_Wq = pack_q8(gate_wq)
    up_Wq   = pack_q8(up_wq)
    x       = rng.standard_normal((B, K)).astype(np.float32)
    norm_w  = np.zeros(K, np.uint16)
    # fp16 round-trip for reference
    gate_sc16, gate_bi16 = gate_sc.astype(np.float16).astype(np.float32), \
                           gate_bi.astype(np.float16).astype(np.float32)
    up_sc16,   up_bi16   = up_sc.astype(np.float16).astype(np.float32), \
                           up_bi.astype(np.float16).astype(np.float32)

    gpu_y = dispatch_gemvq2(
        dev,
        Wq_segs=[up_Wq], Wsc_segs=[up_sc], Wbi_segs=[up_bi],
        x=x, norm_w=norm_w, N_total=N, K=K, B=B,
        input_mode=input_mode, accumulate=False,
        fuse_swiglu_out=True,
        gate_Wq=gate_Wq, gate_Wsc=gate_sc, gate_Wbi=gate_bi,
    )
    norm_w_f32 = None
    if input_mode == MODE_RMSNORM:
        norm_w_f32 = np.zeros(K, np.float32)  # all-zero norm_w → scale=1
    ref_y = ref_gemvq(x, up_wq, up_sc16, up_bi16,
                      norm_w_f32=norm_w_f32,
                      gate_wq=gate_wq, gate_sc=gate_sc16, gate_bi=gate_bi16)
    np.testing.assert_allclose(gpu_y, ref_y, rtol=RTOL, atol=ATOL,
                               err_msg=f"FUSE_SWIGLU_OUT mode={input_mode} failed")


# ---------------------------------------------------------------------------
# BATCH_IN_TG bitwise invariance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,N_total,K,seg_sizes", DECODE_SHAPES)
@pytest.mark.parametrize("input_mode", [MODE_PLAIN, MODE_RMSNORM],
                         ids=["PLAIN", "RMSNORM"])
def test_batch_in_tg_bitwise(dev, rng, label, N_total, K, seg_sizes, input_mode):
    """BATCH_IN_TG: B=4 dispatch is BITWISE IDENTICAL to 4× B=1 dispatches."""
    B = 4
    w_f32 = rng.standard_normal((N_total, K)).astype(np.float32)
    wq, sc, bi = quantize_g64(w_f32)
    Wq = pack_q8(wq)
    x  = rng.standard_normal((B, K)).astype(np.float32)
    norm_w = np.zeros(K, np.uint16)

    boundaries = []
    cum = 0
    for s in seg_sizes:
        boundaries.append((cum, cum + s))
        cum += s
    Wq_segs  = [Wq [a:b]  for a, b in boundaries]
    Wsc_segs = [sc [a:b]  for a, b in boundaries]
    Wbi_segs = [bi [a:b]  for a, b in boundaries]

    # B=4 single dispatch (BATCH_IN_TG=True)
    y_batched = dispatch_gemvq2(dev, Wq_segs, Wsc_segs, Wbi_segs, x, norm_w,
                                 N_total, K, B, input_mode, False,
                                 batch_in_tg=True)

    # 4× separate B=1 dispatches (BATCH_IN_TG=False)
    y_sep = np.zeros((B, N_total), np.float32)
    for b in range(B):
        y_b = dispatch_gemvq2(dev, Wq_segs, Wsc_segs, Wbi_segs,
                               x[b:b+1], norm_w,
                               N_total, K, 1, input_mode, False,
                               batch_in_tg=False)
        y_sep[b] = y_b[0]

    assert np.array_equal(y_batched, y_sep), (
        f"{label} mode={input_mode}: BATCH_IN_TG result not bitwise identical to serial B=1 dispatches\n"
        f"max_diff={np.abs(y_batched - y_sep).max():.6e}"
    )


# ---------------------------------------------------------------------------
# LM-head argmax
# ---------------------------------------------------------------------------

def test_lmhead_argmax(dev, rng):
    """gemvq2_lmhead_argmax: argmax matches NumPy reference."""
    N_vocab, K = 2048, 1024   # small for speed; full 248320 tested separately
    w_f32 = rng.standard_normal((N_vocab, K)).astype(np.float32)
    wq, sc, bi = quantize_g64(w_f32)
    Wq = pack_q8(wq)
    x  = rng.standard_normal(K).astype(np.float32)
    norm_w = np.zeros(K, np.uint16)

    # Reference: RMSNorm then argmax of W @ x_norm
    sc16 = sc.astype(np.float16).astype(np.float32)
    bi16 = bi.astype(np.float16).astype(np.float32)
    rms = np.sqrt((x ** 2).mean() + RN_EPS)
    x_norm = x / rms  # norm_w=0 → scale factor = 1
    W_f = dequant_ref(wq, sc16, bi16)
    ref_tok = int(np.argmax(W_f @ x_norm))

    gpu_tok = dispatch_lmhead(dev, Wq, sc, bi, x, norm_w, N_vocab, K)
    assert gpu_tok == ref_tok, (
        f"lmhead argmax mismatch: gpu={gpu_tok} ref={ref_tok}"
    )


def test_lmhead_argmax_full(dev, rng):
    """gemvq2_lmhead_argmax with full Qwen3.5 vocab size 248320."""
    N_vocab, K = 248320, 1024
    w_f32 = rng.standard_normal((N_vocab, K)).astype(np.float32)
    wq, sc, bi = quantize_g64(w_f32)
    Wq = pack_q8(wq)
    x  = rng.standard_normal(K).astype(np.float32)
    norm_w = np.zeros(K, np.uint16)

    sc16 = sc.astype(np.float16).astype(np.float32)
    bi16 = bi.astype(np.float16).astype(np.float32)
    rms = np.sqrt((x ** 2).mean() + RN_EPS)
    x_norm = x / rms
    W_f = dequant_ref(wq, sc16, bi16)
    ref_tok = int(np.argmax(W_f @ x_norm))

    gpu_tok = dispatch_lmhead(dev, Wq, sc, bi, x, norm_w, N_vocab, K)
    assert gpu_tok == ref_tok, (
        f"lmhead_full argmax mismatch: gpu={gpu_tok} ref={ref_tok}"
    )


# ---------------------------------------------------------------------------
# Real checkpoint rows (optional — requires models/Qwen3.5-0.8B-q8)
# ---------------------------------------------------------------------------

@skip_q8
def test_real_checkpoint_down_proj(dev):
    """Spot-check down_proj layer 0 from q8 checkpoint vs NumPy dequant."""
    try:
        from safetensors import safe_open
    except ImportError:
        pytest.skip("safetensors not available")

    ST_PATH = os.path.join(Q8_DIR, "model.safetensors-00001-of-00001.safetensors")
    key_w  = "model.language_model.layers.0.mlp.down_proj.weight"
    key_sc = "model.language_model.layers.0.mlp.down_proj.scales"
    key_bi = "model.language_model.layers.0.mlp.down_proj.biases"

    with safe_open(ST_PATH, framework="pt") as f:
        keys = f.keys()
        if key_w not in keys:
            pytest.skip("Key not found in checkpoint")
        import torch
        Wq_packed = f.get_tensor(key_w).numpy().astype(np.int32).view(np.uint32)
        sc = f.get_tensor(key_sc).float().numpy()
        bi = f.get_tensor(key_bi).float().numpy()

    N, Kd4 = Wq_packed.shape
    K = Kd4 * 4
    wq_flat = np.stack([
        Wq_packed & 0xFF,
        (Wq_packed >> 8) & 0xFF,
        (Wq_packed >> 16) & 0xFF,
        (Wq_packed >> 24) & 0xFF,
    ], axis=-1).reshape(N, K).astype(np.uint8)

    rng = np.random.default_rng(42)
    B = 1
    x = rng.standard_normal((B, K)).astype(np.float32)
    norm_w = np.zeros(K, np.uint16)

    # Round-trip sc/bi through fp16 to match kernel storage
    sc16 = sc.astype(np.float16).astype(np.float32)
    bi16 = bi.astype(np.float16).astype(np.float32)
    gpu_y = dispatch_gemvq2(dev, [Wq_packed], [sc], [bi], x, norm_w,
                             N, K, B, MODE_PLAIN, False)
    ref_y = ref_gemvq(x, wq_flat, sc16, bi16)
    np.testing.assert_allclose(gpu_y, ref_y, rtol=RTOL, atol=ATOL,
                               err_msg="down_proj real checkpoint mismatch")
