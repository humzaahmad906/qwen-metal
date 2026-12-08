"""
bench/micro_gemv.py — Micro-benchmark for gemvf_bf16 / gemvf_lmhead_argmax
                      vs the v0 gemv_bf16w_f32 baseline.

Usage:
    PYTHONPATH=build python bench/micro_gemv.py

Output:
    1. Measured read-only memory bandwidth (probe_read_bw, best-of-10).
    2. Per-decode-shape bandwidth table (GB/s, % of probe ceiling) for:
         - v0: gemv_bf16w_f32 (original scalar kernel)
         - v1: gemvf_bf16 (vectorised, fused, multi-seg)
         - lmhead: gemvf_lmhead_argmax (special fused path)
    3. All timing values are best-of-10 to reduce noise from concurrent GPU use
       (other processes may be using the GPU; re-run on an idle machine for final
       results).

NOTE: Timings collected on a shared machine are noisy; treat as directional
      until re-measured on an idle machine.
"""

from __future__ import annotations

import logging
import math
import os
import sys

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Import QIE
# ---------------------------------------------------------------------------
try:
    import _qie
    from python.qie.bf16 import f32_to_bf16, bf16_to_f32
except ImportError as exc:
    sys.exit(f"Cannot import _qie — build first and set PYTHONPATH=build\n{exc}")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_RUNS      = 10          # best-of-N for all timings
PROBE_MB    = 384         # probe buffer size (MiB) — ≥256 per spec
PROBE_NTHR  = 65536       # total threads for probe dispatch
PROBE_TG    = 256         # threadgroup size for probe

# Input mode codes matching gemvf.metal
MODE_PLAIN   = 0
MODE_RMSNORM = 1

REDUCE_TG = 1024

# ---------------------------------------------------------------------------
# Helpers shared with test file
# ---------------------------------------------------------------------------
def choose_rows_per_tg(K: int, N_total: int = 0,
                       input_mode: int = MODE_PLAIN,
                       fuse_swiglu_out: bool = False) -> int:
    """ROWS_PER_TG=1 for PLAIN+N≤1024 (small-N shapes); else 8 or 4."""
    if input_mode == MODE_PLAIN and not fuse_swiglu_out and 0 < N_total <= 1024:
        return 1
    return 8 if K <= 1024 else 4


def tg_mem_bytes_gemvf(K: int, rows_per_tg: int) -> int:
    return (K + rows_per_tg + 1) * 4


def make_rand_bf16(shape, rng):
    W = rng.standard_normal(shape).astype(np.float32)
    return f32_to_bf16(W)


def dispatch_probe_read(dev, buf, n_runs=N_RUNS):
    n = len(buf)
    n4 = n // 4
    n4_buf = np.array([n4], dtype=np.uint32)
    times = []
    for _ in range(n_runs):
        checksum = np.zeros(1, dtype=np.float32)
        ms = dev.dispatch(
            "probe_read_bw",
            buffers=[buf, checksum, n4_buf],
            grid=(PROBE_NTHR, 1, 1),
            threadgroup=(PROBE_TG, 1, 1),
            outputs=[1],
            dispatch_threadgroups=False,
        )
        times.append(ms)
    best_ms = min(times)
    buf_mb = n * 4 / (1024 * 1024)
    return buf_mb / (best_ms * 1e-3) / 1e3   # GB/s


def dispatch_v0(dev, W_u16, x, N, K, B, accumulate, n_runs=N_RUNS):
    """v0 baseline: gemv_bf16w_f32."""
    TG = 128
    y = np.zeros((B, N), dtype=np.float32)
    N_buf = np.array([N], dtype=np.uint32)
    K_buf = np.array([K], dtype=np.uint32)
    B_buf = np.array([B], dtype=np.uint32)
    times = []
    for _ in range(n_runs):
        y_tmp = np.zeros((B, N), dtype=np.float32)
        ms = dev.dispatch(
            "gemv_bf16w_f32",
            buffers=[W_u16, x, y_tmp, N_buf, K_buf, B_buf],
            grid=(N * B, 1, 1),
            threadgroup=(TG, 1, 1),
            constants={0: accumulate},
            threadgroup_memory=[TG * 4],
            outputs=[2],
            dispatch_threadgroups=True,
        )
        times.append(ms)
    return min(times)


def dispatch_gemvf(dev, W_segs, x, norm_w, N_total, K, B,
                   input_mode, accumulate, n_runs=N_RUNS,
                   fuse_swiglu_out=False):
    """gemvf_bf16 — vectorised fused GEMV.

    When fuse_swiglu_out=True: W_segs=[W_gate[N,K], W_up[N,K]], N_total=N,
    x=[B,K].  Output h[b,n] = silu(dot(W_gate[n],x[b])) * dot(W_up[n],x[b]).
    """
    rows_per_tg = choose_rows_per_tg(K, N_total, input_mode, fuse_swiglu_out)
    n_segs = len(W_segs)
    W0 = W_segs[0]
    W1 = W_segs[1] if n_segs >= 2 else W_segs[0]
    W2 = W_segs[2] if n_segs >= 3 else W_segs[0]
    W3 = W_segs[3] if n_segs >= 4 else W_segs[0]

    N_seg = [W.shape[0] for W in W_segs]
    while len(N_seg) < 4:
        N_seg.append(0)
    N0, N1, N2, N3 = [np.array([v], dtype=np.uint32) for v in N_seg]
    N_total_buf = np.array([N_total], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    B_buf       = np.array([B],       dtype=np.uint32)

    n_tgs = math.ceil(N_total / rows_per_tg) * B
    tg_mem = tg_mem_bytes_gemvf(K, rows_per_tg) if input_mode == MODE_RMSNORM else 4

    times = []
    for _ in range(n_runs):
        y = np.zeros((B, N_total), dtype=np.float32)
        ms = dev.dispatch(
            "gemvf_bf16",
            buffers=[W0, x, norm_w, y, N0, N1, N2, N3,
                     N_total_buf, K_buf, B_buf, W1, W2, W3],
            grid=(n_tgs, 1, 1),
            threadgroup=(rows_per_tg * 32, 1, 1),
            constants={
                20: input_mode,
                21: accumulate,
                22: n_segs,
                23: rows_per_tg,
                25: fuse_swiglu_out,
            },
            threadgroup_memory=[tg_mem],
            outputs=[3],
            dispatch_threadgroups=True,
        )
        times.append(ms)
    return min(times)


def dispatch_splitk(dev, W_u16, x, N, K, B, S, accumulate, n_runs=N_RUNS):
    """Two-pass deterministic split-K GEMV (gemvf_splitk_p1 + gemvf_splitk_p2)."""
    rpt = 1
    n_tgs = math.ceil(N / rpt)
    N_buf = np.array([N], dtype=np.uint32)
    K_buf = np.array([K], dtype=np.uint32)
    B_buf = np.array([B], dtype=np.uint32)
    N_buf2 = np.array([N], dtype=np.uint32)
    B_buf2 = np.array([B], dtype=np.uint32)
    n_tgs_p2 = math.ceil(N * B / 256)

    times = []
    for _ in range(n_runs):
        partials = np.zeros((S, B, N), dtype=np.float32)
        y = np.zeros((B, N), dtype=np.float32)
        ms1 = dev.dispatch(
            "gemvf_splitk_p1",
            buffers=[W_u16, x, partials, N_buf, K_buf, B_buf],
            grid=(n_tgs * B * S, 1, 1),
            threadgroup=(rpt * 32, 1, 1),
            constants={23: rpt, 26: S},
            outputs=[2],
            dispatch_threadgroups=True,
        )
        ms2 = dev.dispatch(
            "gemvf_splitk_p2",
            buffers=[partials, y, N_buf2, B_buf2],
            grid=(n_tgs_p2, 1, 1),
            threadgroup=(256, 1, 1),
            constants={21: accumulate, 26: S},
            outputs=[1],
            dispatch_threadgroups=True,
        )
        times.append(ms1 + ms2)
    return min(times)


def dispatch_lmhead(dev, W, x, norm_w, N_vocab, K, n_runs=N_RUNS):
    """gemvf_lmhead_argmax + gemvf_argmax_reduce."""
    rows_per_tg = 8
    n_tg = math.ceil(N_vocab / rows_per_tg)
    tg_mem = (K + 3 * rows_per_tg + 1) * 4

    N_vocab_buf = np.array([N_vocab], dtype=np.uint32)
    K_buf       = np.array([K],       dtype=np.uint32)
    N_TG_buf    = np.array([n_tg],    dtype=np.uint32)
    N_TG_reduce = np.array([n_tg],    dtype=np.uint32)
    reduce_tg_mem = REDUCE_TG * 8

    times = []
    for _ in range(n_runs):
        pv  = np.zeros(n_tg, dtype=np.float32)
        pi  = np.zeros(n_tg, dtype=np.uint32)
        logits = np.zeros(1, dtype=np.float32)   # no logit emission
        result = np.zeros(1, dtype=np.uint32)

        ms1 = dev.dispatch(
            "gemvf_lmhead_argmax",
            buffers=[W, x, norm_w, pv, pi, logits,
                     N_vocab_buf, K_buf, N_TG_buf],
            grid=(n_tg, 1, 1),
            threadgroup=(rows_per_tg * 32, 1, 1),
            constants={23: rows_per_tg, 24: False},
            threadgroup_memory=[tg_mem],
            outputs=[3, 4],
            dispatch_threadgroups=True,
        )
        ms2 = dev.dispatch(
            "gemvf_argmax_reduce",
            buffers=[pv, pi, result, N_TG_reduce],
            grid=(1, 1, 1),
            threadgroup=(REDUCE_TG, 1, 1),
            threadgroup_memory=[reduce_tg_mem],
            outputs=[2],
            dispatch_threadgroups=True,
        )
        times.append(ms1 + ms2)
    return min(times)


def bw_gbps(weight_bytes: int, ms: float) -> float:
    return weight_bytes / (ms * 1e-3) / 1e9


def pct(bw: float, probe: float) -> float:
    return 100.0 * bw / probe


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    dev = _qie.Device()
    rng = np.random.default_rng(2025)

    # ── Step 1: Measure probe bandwidth (the ceiling) ─────────────────────
    print("\n" + "="*72)
    print("MEMORY BANDWIDTH PROBE")
    print("="*72)
    probe_n = PROBE_MB * 1024 * 1024 // 4   # floats
    probe_buf = np.ones(probe_n, dtype=np.float32)

    # Warm-up
    dispatch_probe_read(dev, probe_buf, n_runs=3)

    probe_bw = dispatch_probe_read(dev, probe_buf, n_runs=N_RUNS)
    print(f"  probe_read_bw  (best-of-{N_RUNS}, {PROBE_MB} MiB): "
          f"{probe_bw:.1f} GB/s")
    print(f"  (Note: GPU shared with other processes — re-run on idle machine "
          f"for final numbers)")

    # ── Step 2: Benchmark all decode shapes ───────────────────────────────
    print("\n" + "="*72)
    print("DECODE GEMV SHAPES  (B=1, best-of-{})".format(N_RUNS))
    print("="*72)

    hdr = (f"{'Shape':<24} {'Segs':<10} {'K':>5} {'W bytes':>10} "
           f"{'v0 GB/s':>9} {'v1 GB/s':>9} {'v0 %':>7} {'v1 %':>7}")
    print(hdr)
    print("-" * len(hdr))

    B = 1
    norm_w_1024 = np.zeros(1024, dtype=np.uint16)
    norm_w_2048 = np.zeros(2048, dtype=np.uint16)
    # For RMSNORM benchmarks, use random norm weights (matches real workload)
    rn_w_1024 = make_rand_bf16((1024,), rng)

    # Shapes: (label, N_total, K, mode, accumulate, seg_sizes, fuse_swiglu_out, splitk_s)
    # splitk_s > 0 → dispatch_splitk instead of dispatch_gemvf.
    # gate_up_swiglu: W_bytes = 2*N*K*2 (gate+up both read).
    # down / out_proj: shown twice — single-pass rpt=1 and split-K S=4.
    shapes = [
        ("qkvzab",         8224,  1024, MODE_PLAIN, False, [6144,2048,16,16], False, 0),
        ("gate_up",        7168,  1024, MODE_PLAIN, False, [3584, 3584],       False, 0),
        ("gate_up_swiglu", 3584,  1024, MODE_PLAIN, False, [3584, 3584],       True,  0),
        ("down_1pass",     1024,  3584, MODE_PLAIN, True,  [1024],             False, 0),
        ("down_sk4",       1024,  3584, MODE_PLAIN, True,  [1024],             False, 4),
        ("out_proj_1pass", 1024,  2048, MODE_PLAIN, True,  [1024],             False, 0),
        ("out_proj_sk4",   1024,  2048, MODE_PLAIN, True,  [1024],             False, 4),
        ("q|k|v",          5120,  1024, MODE_PLAIN, False, [4096, 512, 512],   False, 0),
    ]

    rows = []
    for label, N_total, K, mode, accum, seg_sizes, fuse_swiglu_out, splitk_s in shapes:
        W_segs = [make_rand_bf16((n, K), rng) for n in seg_sizes]
        v0_N = N_total * (2 if fuse_swiglu_out else 1)
        W_all = make_rand_bf16((v0_N, K), rng)
        x = rng.standard_normal((B, K)).astype(np.float32)
        norm_w = norm_w_1024 if K == 1024 else (
            norm_w_2048 if K == 2048 else np.zeros(K, dtype=np.uint16))
        W_bytes = (2 * N_total * K * 2) if fuse_swiglu_out else (N_total * K * 2)

        # Warm-up
        dispatch_v0(dev, W_all, x, v0_N, K, B, False, n_runs=2)
        if splitk_s > 0:
            dispatch_splitk(dev, W_segs[0], x, N_total, K, B, splitk_s, accum, n_runs=2)
        else:
            dispatch_gemvf(dev, W_segs, x, norm_w, N_total, K, B,
                           mode, accum, n_runs=2, fuse_swiglu_out=fuse_swiglu_out)

        ms_v0 = dispatch_v0(dev, W_all, x, v0_N, K, B, False)
        if splitk_s > 0:
            ms_v1 = dispatch_splitk(dev, W_segs[0], x, N_total, K, B, splitk_s, accum)
        else:
            ms_v1 = dispatch_gemvf(dev, W_segs, x, norm_w, N_total, K, B,
                                    mode, accum, fuse_swiglu_out=fuse_swiglu_out)

        bw_v0 = bw_gbps(W_bytes, ms_v0)
        bw_v1 = bw_gbps(W_bytes, ms_v1)
        p_v0  = pct(bw_v0, probe_bw)
        p_v1  = pct(bw_v1, probe_bw)

        seg_str = "+".join(str(s) for s in seg_sizes)
        suffix = f"(sk{splitk_s})" if splitk_s > 0 else ""
        print(f"{label:<24} {seg_str:<10} {K:>5} {W_bytes:>10,} "
              f"{bw_v0:>9.1f} {bw_v1:>9.1f} {p_v0:>7.1f}% {p_v1:>7.1f}% {suffix}")
        rows.append((label, bw_v0, bw_v1, p_v0, p_v1))

    # ── Step 3: LM head (special kernel) ─────────────────────────────────
    print()
    N_vocab, K = 248320, 1024
    W_lm = make_rand_bf16((N_vocab, K), rng)
    x_lm = rng.standard_normal((K,)).astype(np.float32)

    # Warm-up
    dispatch_v0(dev, W_lm, x_lm.reshape(1, -1), N_vocab, K, 1, False, n_runs=2)
    dispatch_lmhead(dev, W_lm, x_lm, rn_w_1024, N_vocab, K, n_runs=2)

    ms_v0_lm = dispatch_v0(dev, W_lm, x_lm.reshape(1, -1),
                            N_vocab, K, 1, False)
    ms_lm    = dispatch_lmhead(dev, W_lm, x_lm, rn_w_1024, N_vocab, K)

    W_bytes_lm = N_vocab * K * 2
    bw_v0_lm = bw_gbps(W_bytes_lm, ms_v0_lm)
    bw_lm    = bw_gbps(W_bytes_lm, ms_lm)
    p_v0_lm  = pct(bw_v0_lm, probe_bw)
    p_lm     = pct(bw_lm, probe_bw)
    seg_str = str(N_vocab)
    label_lm = "lmhead+argmax"
    print(f"{label_lm:<24} {seg_str:<10} {K:>5} {W_bytes_lm:>10,} "
          f"{bw_v0_lm:>9.1f} {bw_lm:>9.1f} {p_v0_lm:>7.1f}% {p_lm:>7.1f}%")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*72)
    print("SUMMARY")
    print("="*72)
    print(f"  Probe read bandwidth (ceiling): {probe_bw:.1f} GB/s")
    print(f"  Targets: ≥90% for large shapes (lmhead, gate_up, gate_up_swiglu, qkvzab, q|k|v)")
    print(f"           ≥80% for 1024-row shapes (down_*/out_proj_*: single-pass and split-K)")
    print()

    all_rows = rows + [(label_lm, bw_v0_lm, bw_lm, p_v0_lm, p_lm)]
    large_shapes = {"qkvzab", "gate_up", "gate_up_swiglu", "q|k|v", "lmhead+argmax"}
    small_shapes = {"down_1pass", "down_sk4", "out_proj_1pass", "out_proj_sk4"}

    any_miss = False
    for label, bw_v0, bw_v1, p_v0, p_v1 in all_rows:
        tgt = 90.0 if label in large_shapes else 80.0
        status = "OK" if p_v1 >= tgt else "MISS"
        if status == "MISS":
            any_miss = True
        speedup = bw_v1 / bw_v0 if bw_v0 > 0 else float("nan")
        print(f"  {label:<20} v0={p_v0:5.1f}%  v1={p_v1:5.1f}%  "
              f"target={tgt:.0f}%  speedup={speedup:.2f}×  [{status}]")

    if any_miss:
        print("\n  NOTE: Some shapes missed target (expected on shared GPU).")
        print("  Re-measure on an idle machine for authoritative numbers.")
    else:
        print("\n  All shapes met bandwidth targets.")
    print()


if __name__ == "__main__":
    main()
