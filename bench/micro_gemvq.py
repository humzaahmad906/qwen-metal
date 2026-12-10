"""
bench/micro_gemvq.py — Microbenchmark: gemvq_int8 vs gemvq2_int8 vs MLX quantized_matmul.

Usage:
    PYTHONPATH=build .venv/bin/python bench/micro_gemvq.py

Measures:
  1. Memory bandwidth probe (ceiling).
  2. Per-decode-shape GB/s and % of probe BW:
       v1  — gemvq_int8   (original kernel)
       v2  — gemvq2_int8  (optimised, MLX qmv_fast structure)
       mlx — mx.quantized_matmul with same int8 g64 weights (amortised N ops/graph)
  3. Integer8+scale bytes are the bandwidth denominator (1 byte/weight + 2 bytes/64 weights
     for each of scales and biases = 1 + 4/64 = 1.0625 bytes/weight; reported as plain int8
     bytes for simple comparison with bf16 at 2 bytes/weight).

Shapes (decode, B=1, context 128):
  qkvzab   8224×1024, gate|up 7168×1024, down 1024×3584,
  out_proj 1024×2048, q|k|v   5120×1024, lmhead 248320×1024

Memory budget: mx.set_memory_limit(3<<30); mx.clear_cache() before MLX section.
"""
from __future__ import annotations

import logging
import math
import os
import sys

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "build"))
sys.path.insert(0, REPO)

try:
    import _qie
    from python.qie.bf16 import f32_to_bf16
except ImportError as exc:
    sys.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

# ---------------------------------------------------------------------------
N_RUNS     = 10
PROBE_MB   = 384
PROBE_NTHR = 65536
PROBE_TG   = 256
REDUCE_TG  = 1024
MODE_PLAIN = 0

# ---------------------------------------------------------------------------
# Quantisation helpers
# ---------------------------------------------------------------------------

def quantize_g64(w: np.ndarray):
    """Return (w_packed uint32[N,K//4], scales f16[N,K//64], biases f16[N,K//64])."""
    N, K = w.shape
    G = K // 64
    wg = w.reshape(N, G, 64).astype(np.float32)
    wmin = wg.min(-1, keepdims=True)
    wmax = wg.max(-1, keepdims=True)
    sc = np.maximum((wmax - wmin) / 255.0, 1e-10)
    wq = np.round((wg - wmin) / sc).clip(0, 255).astype(np.uint8).reshape(N, K)
    packed = (wq[:, 0::4].astype(np.uint32)
              | (wq[:, 1::4].astype(np.uint32) << 8)
              | (wq[:, 2::4].astype(np.uint32) << 16)
              | (wq[:, 3::4].astype(np.uint32) << 24))
    return packed, sc.reshape(N, G).astype(np.float16), wmin.reshape(N, G).astype(np.float16)

# ---------------------------------------------------------------------------
# Probe bandwidth
# ---------------------------------------------------------------------------

def probe_bw(dev, n_runs=N_RUNS):
    n = PROBE_MB * 1024 * 1024 // 4
    buf = np.ones(n, dtype=np.float32)
    n4 = np.array([n // 4], dtype=np.uint32)
    times = []
    for _ in range(n_runs):
        cs = np.zeros(1, dtype=np.float32)
        ms = dev.dispatch("probe_read_bw", buffers=[buf, cs, n4],
                          grid=(PROBE_NTHR,1,1), threadgroup=(PROBE_TG,1,1),
                          outputs=[1], dispatch_threadgroups=False)
        times.append(ms)
    return (PROBE_MB * 1024 * 1024 * 4) / (min(times) * 1e-3) / 1e9

# ---------------------------------------------------------------------------
# gemvq_int8 dispatch (v1, original kernel)
# ---------------------------------------------------------------------------

def _q8_buffers(dev, Wq, Wsc, Wbi, x, norm_w, N_segs, N_total, K, B):
    """Build the 22-buffer list for gemvq* kernels."""
    def pad(arr, n):
        return arr if n > 0 else np.zeros((1, arr.shape[1] if arr.ndim>1 else 1),
                                           dtype=arr.dtype)
    ns = [s.shape[0] if s is not None else 0 for s in Wq]
    while len(ns) < 4: ns.append(0)
    Wq  = [w if w is not None else Wq[0]  for w in Wq]
    Wsc = [s if s is not None else Wsc[0] for s in Wsc]
    Wbi = [b if b is not None else Wbi[0] for b in Wbi]
    while len(Wq) < 4: Wq.append(Wq[0]); Wsc.append(Wsc[0]); Wbi.append(Wbi[0])
    nbufs = [np.array([v], dtype=np.uint32) for v in ns]
    return (Wq[0], x, norm_w, np.zeros((B,N_total),dtype=np.float32),
            nbufs[0], nbufs[1], nbufs[2], nbufs[3],
            np.array([N_total],dtype=np.uint32),
            np.array([K],dtype=np.uint32),
            np.array([B],dtype=np.uint32),
            Wsc[0], Wbi[0], Wq[1], Wsc[1], Wbi[1],
            Wq[2], Wsc[2], Wbi[2], Wq[3], Wsc[3], Wbi[3])


def dispatch_v1(dev, Wq_segs, Wsc_segs, Wbi_segs, x, N_total, K, B, n_segs, n_runs=N_RUNS):
    """gemvq_int8: 1 row/simdgroup, 128-element blocks."""
    rows_per_tg = 8
    norm_w = np.zeros(K, dtype=np.uint16)
    tg_mem = 4  # PLAIN mode
    n_tgs = math.ceil(N_total / rows_per_tg) * B
    times = []
    for _ in range(n_runs):
        bufs = list(_q8_buffers(dev, Wq_segs, Wsc_segs, Wbi_segs,
                                x, norm_w, n_segs, N_total, K, B))
        bufs[3] = np.zeros((B, N_total), dtype=np.float32)
        ms = dev.dispatch("gemvq_int8", buffers=bufs,
                          grid=(n_tgs,1,1), threadgroup=(rows_per_tg*32,1,1),
                          constants={40:MODE_PLAIN,41:False,42:n_segs,
                                     43:rows_per_tg,44:False},
                          threadgroup_memory=[tg_mem], outputs=[3],
                          dispatch_threadgroups=True)
        times.append(ms)
    return min(times)


def dispatch_v2(dev, Wq_segs, Wsc_segs, Wbi_segs, x, N_total, K, B, n_segs, n_runs=N_RUNS):
    """gemvq2_int8 PLAIN: same ABI as v1; improvements are scale/bias-factoring + 256-elem blocks."""
    rows_per_tg = 8
    norm_w = np.zeros(K, dtype=np.uint16)
    tg_mem = 4  # PLAIN mode: TG memory unused (same as gemvq_int8 PLAIN)
    n_tgs = math.ceil(N_total / rows_per_tg) * B
    times = []
    for _ in range(n_runs):
        bufs = list(_q8_buffers(dev, Wq_segs, Wsc_segs, Wbi_segs,
                                x, norm_w, n_segs, N_total, K, B))
        bufs[3] = np.zeros((B, N_total), dtype=np.float32)
        ms = dev.dispatch("gemvq2_int8", buffers=bufs,
                          grid=(n_tgs,1,1), threadgroup=(rows_per_tg*32,1,1),
                          constants={40:MODE_PLAIN,41:False,42:n_segs,
                                     43:rows_per_tg,44:False},
                          threadgroup_memory=[tg_mem], outputs=[3],
                          dispatch_threadgroups=True)
        times.append(ms)
    return min(times)


def dispatch_v2_lmhead(dev, Wq, Wsc, Wbi, x_norm, N_vocab, K, n_runs=N_RUNS):
    """gemvq2_lmhead_argmax: fused norm+GEMV+argmax with v2 structure."""
    n_tg = math.ceil(N_vocab / 8)
    tg_mem = (K + 7) * 4
    N_vocab_buf = np.array([N_vocab], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    N_TG_buf    = np.array([n_tg],    dtype=np.uint32)
    reduce_tg_mem = REDUCE_TG * 8
    norm_w = np.zeros(K, dtype=np.uint16)
    times = []
    for _ in range(n_runs):
        pv = np.zeros(n_tg, dtype=np.float32)
        pi = np.zeros(n_tg, dtype=np.uint32)
        logits = np.zeros(1, dtype=np.float32)
        result = np.zeros(1, dtype=np.uint32)
        ms1 = dev.dispatch("gemvq2_lmhead_argmax",
                           buffers=[Wq,x_norm,norm_w,pv,pi,logits,
                                    N_vocab_buf,K_buf,N_TG_buf,Wsc,Wbi],
                           grid=(n_tg,1,1), threadgroup=(64,1,1),
                           constants={46:False},
                           threadgroup_memory=[tg_mem], outputs=[3,4],
                           dispatch_threadgroups=True)
        ms2 = dev.dispatch("gemvf_argmax_reduce",
                           buffers=[pv, pi, result,
                                    np.array([n_tg], dtype=np.uint32)],
                           grid=(1,1,1), threadgroup=(REDUCE_TG,1,1),
                           threadgroup_memory=[reduce_tg_mem], outputs=[2],
                           dispatch_threadgroups=True)
        times.append(ms1 + ms2)
    return min(times)


def mlx_time_qmv(W_uint32, scales_f16, biases_f16, x_f32, N, K, n_runs=10):
    """
    Time MLX quantized_matmul synchronously (one mx.eval per call).
    Returns best-of-n_runs ms.
    """
    try:
        import mlx.core as mx
        mx.set_memory_limit(3 << 30)
        mx.clear_cache()
    except ImportError:
        return None

    import time

    # Convert to MLX arrays; bfloat16 input (MLX native)
    w_mx = mx.array(W_uint32.view(np.int32), dtype=mx.uint32)
    s_mx = mx.array(scales_f16.view(np.uint16), dtype=mx.bfloat16)
    b_mx = mx.array(biases_f16.view(np.uint16), dtype=mx.bfloat16)
    x_mx = mx.array(x_f32[0].astype(np.float32)).astype(mx.bfloat16)  # [K]

    # Warm-up
    for _ in range(3):
        y = mx.quantized_matmul(x_mx, w_mx, s_mx, b_mx,
                                transpose=True, group_size=64, bits=8)
        mx.eval(y)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        y = mx.quantized_matmul(x_mx, w_mx, s_mx, b_mx,
                                transpose=True, group_size=64, bits=8)
        mx.eval(y)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)

    mx.clear_cache()
    return min(times)


def bw(w_bytes, ms):
    return w_bytes / (ms * 1e-3) / 1e9


def pct(gb, probe):
    return 100.0 * gb / probe


# ---------------------------------------------------------------------------
def main():
    dev = _qie.Device()
    rng = np.random.default_rng(42)

    logger.info("Measuring probe bandwidth...")
    # warm-up
    probe_bw(dev, n_runs=3)
    pbw = probe_bw(dev)
    logger.info("Probe BW: %.1f GB/s", pbw)

    # Shapes: (label, N_total, K, seg_sizes)
    shapes = [
        ("qkvzab",   8224, 1024, [6144, 2048, 16, 16]),
        ("gate|up",  7168, 1024, [3584, 3584]),
        ("down",     1024, 3584, [1024]),
        ("out_proj", 1024, 2048, [1024]),
        ("q|k|v",    5120, 1024, [4096, 512, 512]),
    ]

    hdr = (f"{'Shape':<12} {'N':>7} {'K':>5}  {'v1 GB/s':>8} {'v1%':>6}  "
           f"{'v2 GB/s':>8} {'v2%':>6}  {'mlx GB/s':>9} {'mlx%':>6}  {'v2/v1':>6} {'v2/mlx':>7}")
    logger.info("\n%s\n%s", hdr, "-"*len(hdr))

    B = 1
    rows = []
    for label, N_total, K, seg_sizes in shapes:
        w_f32 = rng.standard_normal((N_total, K)).astype(np.float32)
        Wq, Wsc, Wbi = quantize_g64(w_f32)
        # Split into segments
        boundaries = []
        cum = 0
        for s in seg_sizes:
            boundaries.append((cum, cum+s))
            cum += s
        Wq_segs  = [Wq [a:b]  for a,b in boundaries]
        Wsc_segs = [Wsc[a:b]  for a,b in boundaries]
        Wbi_segs = [Wbi[a:b]  for a,b in boundaries]
        x = rng.standard_normal((B, K)).astype(np.float32)
        n_segs = len(seg_sizes)

        # Warm-up
        dispatch_v1(dev, Wq_segs,Wsc_segs,Wbi_segs, x, N_total, K, B, n_segs, n_runs=3)
        dispatch_v2(dev, Wq_segs,Wsc_segs,Wbi_segs, x, N_total, K, B, n_segs, n_runs=3)

        ms_v1 = dispatch_v1(dev, Wq_segs,Wsc_segs,Wbi_segs, x, N_total, K, B, n_segs)
        ms_v2 = dispatch_v2(dev, Wq_segs,Wsc_segs,Wbi_segs, x, N_total, K, B, n_segs)

        w_bytes = N_total * K  # int8 bytes (excluding scales/biases for fair comparison)
        bw1 = bw(w_bytes, ms_v1)
        bw2 = bw(w_bytes, ms_v2)

        ms_mlx = mlx_time_qmv(Wq, Wsc, Wbi, x, N_total, K)
        bw_mlx = bw(w_bytes, ms_mlx) if ms_mlx else 0.0

        p1  = pct(bw1,  pbw)
        p2  = pct(bw2,  pbw)
        pm  = pct(bw_mlx, pbw) if ms_mlx else 0.0
        r21 = bw2/bw1 if bw1 > 0 else 0.0
        r2m = bw2/bw_mlx if bw_mlx > 0 else float("nan")

        mlx_str = f"{bw_mlx:9.1f} {pm:6.1f}%" if ms_mlx else f"{'N/A':>9} {'':>6}"
        line = (f"{label:<12} {N_total:>7} {K:>5}  "
                f"{bw1:8.1f} {p1:6.1f}%  "
                f"{bw2:8.1f} {p2:6.1f}%  "
                f"{mlx_str}  {r21:6.2f}× {r2m:7.2f}×")
        logger.info(line)
        rows.append((label, bw1, bw2, bw_mlx, p1, p2, pm, r21, r2m))

    # LM head
    N_vocab, K = 248320, 1024
    w_lm = rng.standard_normal((N_vocab, K)).astype(np.float32)
    Wq_lm, Wsc_lm, Wbi_lm = quantize_g64(w_lm)
    x_lm = rng.standard_normal((K,)).astype(np.float32)

    dispatch_v2_lmhead(dev, Wq_lm,Wsc_lm,Wbi_lm, x_lm, N_vocab, K, n_runs=3)
    ms_lm2 = dispatch_v2_lmhead(dev, Wq_lm,Wsc_lm,Wbi_lm, x_lm, N_vocab, K)
    bw_lm2 = bw(N_vocab*K, ms_lm2)
    p_lm2  = pct(bw_lm2, pbw)
    logger.info("lmhead+argmax  %7d %5d  %8.1f %6.1f%%  (v2 lmhead; v1 lmhead in micro_gemv.py)",
                N_vocab, K, bw_lm2, p_lm2)

    # Summary
    logger.info("\n=== SUMMARY (v2/v1 speedup, v2/mlx ratio) ===")
    for label, bw1, bw2, bw_mlx, p1, p2, pm, r21, r2m in rows:
        status = "OK" if p2 >= 100.0 * min(1.0, bw_mlx/pbw if bw_mlx > 0 else 0) else ""
        logger.info("  %-12s  v1=%5.1f%%  v2=%5.1f%%  mlx=%5.1f%%  v2/v1=%.2f×  v2/mlx=%.2f× %s",
                    label, p1, p2, pm, r21, r2m, status)
    logger.info("  Probe: %.1f GB/s", pbw)


if __name__ == "__main__":
    main()
