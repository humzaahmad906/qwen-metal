"""
bench/micro_gemm.py — GEMM micro-benchmark for Qwen3.5-0.8B prefill shapes.

Covers every kernel variant (v0, gemmf_bf16, gemmf_bf16_sb, gemmf_bf16_bfmma,
gemmf_swiglu) at M in {128, 512, 2048} across the five MLP/attention projections.
Prints GFLOP/s, speedup vs v0, and measured FMA/MMA hardware peaks.

Usage:
    PYTHONPATH=build python bench/micro_gemm.py
"""

from __future__ import annotations

import logging
import math
import sys

import numpy as np

sys.path.insert(0, ".")
import _qie
from python.qie.bf16 import f32_to_bf16

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

N_WARMUP = 8
N_RUNS   = 15   # best-of-15 for stability

# ---------------------------------------------------------------------------
# Threadgroup-memory sizes (match kernel ABIs exactly)
# ---------------------------------------------------------------------------
TG_BF16   = 2 * (64 + 64) * 16 * 4    # 16384 B — gemmf_bf16 double-buf fp32
TG_SB     = (64 + 64) * 16 * 4        # 8192 B  — gemmf_bf16_sb single-buf fp32
TG_BFMMA  = 2 * (64 + 64) * 16 * 2   # 8192 B  — gemmf_bf16_bfmma double-buf bf16
TG_M32    = 2 * (32 + 32) * 16 * 4   # 8192 B  — gemmf_bf16_m32 (BM=BN=32)
TG_SWIGLU = 2 * (64 + 2 * 64) * 16 * 4  # 24576 B — gemmf_swiglu
TG_V0     = (8 + 8) * 32 * 4            # 2048 B  — gemm_bf16w_f32 (v0)


def _best_ms(dev, kernel, **kw) -> float:
    """Return minimum GPU time (ms) over N_RUNS dispatches."""
    for _ in range(N_WARMUP):
        dev.dispatch(kernel, **kw)
    return min(dev.dispatch(kernel, **kw) for _ in range(N_RUNS))


def bench_gemm(dev, kernel, W_u16, X, M, N, K, tg_mem, tile, tg_sz) -> float:
    """Return GFLOP/s for a standard Y=X@W^T kernel."""
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32),
                 np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / tile), math.ceil(M / tile), 1),
        threadgroup=(tg_sz, 1, 1),
        constants={0: False},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    ms = _best_ms(dev, kernel, **kw)
    # ms is GPU time in milliseconds; GFLOP/s = FLOPs / (ms*1e-3) / 1e9 = FLOPs / ms / 1e6
    return 2.0 * M * N * K / ms / 1e6


def bench_v0(dev, W_u16, X, M, N, K) -> float:
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32),
                 np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 8), math.ceil(M / 8), 1),
        threadgroup=(32, 1, 1),
        constants={0: False},
        threadgroup_memory=[TG_V0],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    try:
        ms = _best_ms(dev, "gemm_bf16w_f32", **kw)
        return 2.0 * M * N * K / ms / 1e6
    except Exception:
        return float("nan")


def bench_swiglu(dev, W_gate_u16, W_up_u16, X, M, N, K) -> float:
    """TFLOP/s for gemmf_swiglu; FLOPs = 2 * M*N*K*2 (two GEMMs)."""
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_gate_u16, X, Y,
                 np.array([M], np.uint32),
                 np.array([N], np.uint32),
                 np.array([K], np.uint32),
                 W_up_u16],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[TG_SWIGLU],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    ms = _best_ms(dev, "gemmf_swiglu", **kw)
    # Two GEMMs fused: 2 × (2*M*N*K) FLOPs
    return 2.0 * 2.0 * M * N * K / ms / 1e6


# ---------------------------------------------------------------------------
# Hardware-peak probes
# ---------------------------------------------------------------------------
def measure_peaks(dev) -> tuple[float, float]:
    N_ITER     = 1024
    NT_FMA     = 256 * 256
    seeds_fma  = np.ones(NT_FMA, dtype=np.float32)
    out_fma    = np.zeros(NT_FMA, dtype=np.float32)
    for _ in range(4):
        dev.dispatch("gemmf_probe_fma",
                     buffers=[seeds_fma, out_fma, np.array([N_ITER], np.uint32)],
                     grid=(NT_FMA, 1, 1), threadgroup=(256, 1, 1), outputs=[1])
    ms_fma = min(
        dev.dispatch("gemmf_probe_fma",
                     buffers=[seeds_fma, out_fma, np.array([N_ITER], np.uint32)],
                     grid=(NT_FMA, 1, 1), threadgroup=(256, 1, 1), outputs=[1])
        for _ in range(8)
    )
    fma_gflops = NT_FMA * N_ITER * 8 * 2 / ms_fma / 1e6

    NT_MMA     = 128 * 256
    seeds_mma  = np.ones(NT_MMA, dtype=np.float32)
    out_mma    = np.zeros(NT_MMA, dtype=np.float32)
    for _ in range(4):
        dev.dispatch("gemmf_probe_mma",
                     buffers=[seeds_mma, out_mma, np.array([N_ITER], np.uint32)],
                     grid=(NT_MMA, 1, 1), threadgroup=(128, 1, 1),
                     threadgroup_memory=[512], outputs=[1])
    ms_mma = min(
        dev.dispatch("gemmf_probe_mma",
                     buffers=[seeds_mma, out_mma, np.array([N_ITER], np.uint32)],
                     grid=(NT_MMA, 1, 1), threadgroup=(128, 1, 1),
                     threadgroup_memory=[512], outputs=[1])
        for _ in range(8)
    )
    n_sg = NT_MMA // 32
    mma_gflops = n_sg * N_ITER * 4 * (8 * 8 * 8 * 2) / ms_mma / 1e6

    return fma_gflops / 1e3, mma_gflops / 1e3  # GFLOP/s → TFLOP/s


# ---------------------------------------------------------------------------
# Benchmark table shapes (coordinator spec)
# ---------------------------------------------------------------------------
#  (name, N, K, is_swiglu)
#  For is_swiglu=True: bench both individual (gate=N×K) and fused swiglu.
LAYER_SHAPES = [
    # M×N×K;  shape name
    ("qkvzab",   8224, 1024, False),
    ("gate|up",  7168, 1024, True),
    ("down",     1024, 3584, False),
    ("out_proj", 1024, 2048, False),
    ("q|k|v",    5120, 1024, False),
]
M_VALUES = [128, 512, 2048, 8192]

# ---------------------------------------------------------------------------
# Threadgroup-memory sizes for gemms_* kernels
# ---------------------------------------------------------------------------
TG_GEMMS_A    = 128 * 40 * 2       # 10240 B — gemms_bf16a
TG_GEMMS_B    = 128 * 20 * 4       # 10240 B — gemms_bf16b
TG_GEMMS_SWGL = 192 * 40 * 2       # 15360 B — gemms_swiglu

# Double-buffer TG sizes
TG_DB32_A   = 2 * 128 * 40 * 2    # 20480 B — gemms_bf16a_db / gemms_bf16x2_db  (BK=32)
TG_DB16_A   = 2 * 128 * 20 * 2    # 10240 B — gemms_bf16a_db16 / gemms_bf16x2_db16 (BK=16)
TG_DBN32_A  = 2 *  96 * 40 * 2    # 15360 B — *_n32_db  (BK=32, BN=32)

# gemms_f32w16 family (W bf16 TG, X fp32 TG, exact fp32 MMA)
TG_F32W16      = 64*20*2 + 64*20*4   #  7680 B — gemms_f32w16  (BK=16, BM=BN=64, 4 TGs/core)
TG_F32W16_N32  = 32*20*2 + 64*20*4   #  6400 B — gemms_f32w16_n32 (BK=16, BN=32, 5 TGs/core)
TG_F32W16_BK32 = 64*40*2 + 64*36*4   # 14336 B — gemms_f32w16_bk32 (BK=32, 2 TGs/core)


def bench_gemms(dev, kernel, W_u16, X, M, N, K, tg_mem) -> float:
    """Return GFLOP/s for a gemms_* kernel (tile=64, threadgroup=128)."""
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    ms = _best_ms(dev, kernel, **kw)
    return 2.0 * M * N * K / ms / 1e6


def bench_gemms_swiglu(dev, W_gate_u16, W_up_u16, X, M, N, K) -> float:
    """Return GFLOP/s for gemms_swiglu (counts both GEMMs)."""
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_gate_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32), W_up_u16],
        grid=(math.ceil(N / 64), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[TG_GEMMS_SWGL],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    ms = _best_ms(dev, "gemms_swiglu", **kw)
    return 2.0 * 2.0 * M * N * K / ms / 1e6


def bench_gemms_f32w16(dev, kernel, W_u16, X, M, N, K, tg_mem, tile_n=64) -> float:
    """Return GFLOP/s for a gemms_f32w16* kernel."""
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / tile_n), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    ms = _best_ms(dev, kernel, **kw)
    return 2.0 * M * N * K / ms / 1e6


def bench_gemms_db(dev, kernel, W_u16, X, M, N, K, tg_mem, tile_n=64) -> float:
    """Return GFLOP/s for a double-buffered gemms_* kernel."""
    Y = np.zeros((M, N), dtype=np.float32)
    kw = dict(
        buffers=[W_u16, X, Y,
                 np.array([M], np.uint32), np.array([N], np.uint32),
                 np.array([K], np.uint32)],
        grid=(math.ceil(N / tile_n), math.ceil(M / 64), 1),
        threadgroup=(128, 1, 1),
        constants={0: False},
        threadgroup_memory=[tg_mem],
        outputs=[2],
        dispatch_threadgroups=True,
    )
    ms = _best_ms(dev, kernel, **kw)
    return 2.0 * M * N * K / ms / 1e6


def bench_mlx(W_u16, X_np, M, N, K) -> float:
    """Return GFLOP/s for mx.matmul(X_bf16, W_bf16.T) — bf16 inputs.

    Uses mlx (in .venv) so we share the same GPU without inter-process noise.
    Returns nan if mlx is unavailable.
    """
    try:
        import mlx.core as mx
        W_f32 = X_np.astype(np.float64)  # dummy reuse — actually convert W
        # W_u16 is bf16 as uint16; convert via float32 then to mlx bfloat16
        from python.qie.bf16 import bf16_to_f32
        W_f = bf16_to_f32(W_u16)                   # [N, K] float32
        X_f = X_np                                   # [M, K] float32

        W_mlx = mx.array(W_f, dtype=mx.bfloat16)    # [N, K]
        X_mlx = mx.array(X_f, dtype=mx.bfloat16)    # [M, K]

        # Warmup
        for _ in range(N_WARMUP):
            out = mx.matmul(X_mlx, W_mlx.T)
            mx.eval(out)

        import time
        times = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            out = mx.matmul(X_mlx, W_mlx.T)
            mx.eval(out)
            times.append(time.perf_counter() - t0)
        ms = min(times) * 1e3
        return 2.0 * M * N * K / ms / 1e6
    except Exception:
        return float("nan")


def main() -> None:
    dev = _qie.Device()
    rng = np.random.default_rng(42)

    print("Measuring hardware peaks …")
    fma_tflops, mma_tflops = measure_peaks(dev)
    print(f"  FMA peak : {fma_tflops:.2f} TFLOP/s")
    print(f"  MMA peak : {mma_tflops:.2f} TFLOP/s")
    print()

    # ── Original gemmf table ─────────────────────────────────────────────────
    hdr = (f"{'Layer':>10} {'M':>5} {'N':>5} {'K':>5} "
           f"{'v0':>7} {'bf16':>7} {'sb':>7} {'bfmma':>7} {'swiglu':>8} "
           f"{'spd_sb':>8} {'%mma_sb':>9}")
    print("── gemmf variants ──")
    print(hdr)
    print("-" * len(hdr))

    for name, N, K, has_swiglu in LAYER_SHAPES:
        W      = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32))
        W_up   = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32)) \
                 if has_swiglu else None

        for M in [128, 512, 2048]:
            X = rng.standard_normal((M, K)).astype(np.float32)

            g_v0    = bench_v0(dev, W, X, M, N, K)
            g_bf16  = bench_gemm(dev, "gemmf_bf16",      W, X, M, N, K, TG_BF16, 64, 128)
            g_sb    = bench_gemm(dev, "gemmf_bf16_sb",   W, X, M, N, K, TG_SB,   64, 128)
            g_bfmma = bench_gemm(dev, "gemmf_bf16_bfmma", W, X, M, N, K, TG_BFMMA, 64, 128)
            g_swiglu = bench_swiglu(dev, W, W_up, X, M, N, K) if has_swiglu else float("nan")

            spd_sb = g_sb / g_v0 if not math.isnan(g_v0) and g_v0 > 0 else float("nan")
            pct_sb = g_sb / (mma_tflops * 1e3) * 100.0

            def fmt(v):  return f"{v:7.0f}" if not math.isnan(v) else "    n/a"
            def fmtx(v): return f"{v:7.2f}x" if not math.isnan(v) else "    n/a"
            def fmtp(v): return f"{v:8.1f}%"

            print(f"{name:>10} {M:>5} {N:>5} {K:>5} "
                  f"{fmt(g_v0)} {fmt(g_bf16)} {fmt(g_sb)} {fmt(g_bfmma)} {fmt(g_swiglu)} "
                  f"{fmtx(spd_sb)} {fmtp(pct_sb)}")
        print()

    # ── gemms_* vs MLX table ─────────────────────────────────────────────────
    print()
    hdr2 = (f"{'Layer':>10} {'M':>5} {'N':>5} {'K':>5} "
            f"{'v0':>7} {'gemmsA':>8} {'gemmsB':>8} {'MLX':>7} {'swiglu':>8} "
            f"{'%mmaA':>7} {'%MLX':>7}")
    print("── gemms_* vs MLX ──")
    print(hdr2)
    print("-" * len(hdr2))

    for name, N, K, has_swiglu in LAYER_SHAPES:
        W    = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32))
        W_up = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32)) \
               if has_swiglu else None

        for M in M_VALUES:
            X = rng.standard_normal((M, K)).astype(np.float32)

            g_v0  = bench_v0(dev, W, X, M, N, K)
            g_a   = bench_gemms(dev, "gemms_bf16a", W, X, M, N, K, TG_GEMMS_A)
            g_b   = bench_gemms(dev, "gemms_bf16b", W, X, M, N, K, TG_GEMMS_B)
            g_mlx = bench_mlx(W, X, M, N, K)
            g_sw  = bench_gemms_swiglu(dev, W, W_up, X, M, N, K) \
                    if has_swiglu else float("nan")

            pct_a   = g_a   / (mma_tflops * 1e3) * 100.0
            pct_mlx = g_a   / g_mlx * 100.0 if not math.isnan(g_mlx) and g_mlx > 0 \
                      else float("nan")

            def fmt(v):  return f"{v:7.0f}" if not math.isnan(v) else "    n/a"
            def fmtp(v): return f"{v:7.1f}%" if not math.isnan(v) else "    n/a"

            print(f"{name:>10} {M:>5} {N:>5} {K:>5} "
                  f"{fmt(g_v0)} {fmt(g_a):>8} {fmt(g_b):>8} {fmt(g_mlx)} {fmt(g_sw):>8} "
                  f"{fmtp(pct_a)} {fmtp(pct_mlx)}")
        print()

    print(f"\nMMA peak: {mma_tflops:.2f} TFLOP/s.  Target: ≥3000 GFLOP/s at M=2048.")

    # ── Double-buffer variants vs single-buffer and MLX ─────────────────────
    print()
    hdr3 = (f"{'Layer':>10} {'M':>5} {'N':>5} {'K':>5} "
            f"{'gemmsA':>8} {'db32':>8} {'db16':>8} {'n32':>7} {'n32_db':>8} "
            f"{'MLX':>7} {'winner':>10}")
    print("── bf16a double-buffer vs single-buffer vs MLX ──")
    print(hdr3)
    print("-" * len(hdr3))

    DB_SHAPES = [
        ("qkvzab",   8224, 1024),
        ("gate|up",  7168, 1024),
        ("down",     1024, 3584),
        ("out_proj", 1024, 2048),
        ("q|k|v",    5120, 1024),
    ]
    for name, N, K in DB_SHAPES:
        W = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32))
        for M in [512, 2048]:
            X = rng.standard_normal((M, K)).astype(np.float32)
            g_a    = bench_gemms(dev, "gemms_bf16a",      W, X, M, N, K, TG_GEMMS_A)
            g_db32 = bench_gemms_db(dev, "gemms_bf16a_db",   W, X, M, N, K, TG_DB32_A)
            g_db16 = bench_gemms_db(dev, "gemms_bf16a_db16", W, X, M, N, K, TG_DB16_A)
            g_n32  = bench_gemms_db(dev, "gemms_bf16a_n32",  W, X, M, N, K, TG_GEMMS_A // 128 * 96, tile_n=32)  # single-buf n32
            g_n32db= bench_gemms_db(dev, "gemms_bf16a_n32_db", W, X, M, N, K, TG_DBN32_A, tile_n=32)
            g_mlx  = bench_mlx(W, X, M, N, K)

            best_qie = max(g_a, g_db32, g_db16, g_n32, g_n32db)
            names_map = {g_a: "gemmsA", g_db32: "db32", g_db16: "db16",
                         g_n32: "n32", g_n32db: "n32_db"}
            winner = names_map[best_qie]
            if not math.isnan(g_mlx) and g_mlx > best_qie:
                winner = "MLX"

            def fmt(v):  return f"{v/1e3:7.3f}T" if not math.isnan(v) else "    n/a"
            print(f"{name:>10} {M:>5} {N:>5} {K:>5} "
                  f"{fmt(g_a)} {fmt(g_db32)} {fmt(g_db16)} {fmt(g_n32)} {fmt(g_n32db)} "
                  f"{fmt(g_mlx)} {winner:>10}")
        print()

    # ── x2 (split-bf16) double-buffer ───────────────────────────────────────
    print()
    hdr4 = (f"{'Layer':>10} {'M':>5} {'N':>5} {'K':>5} "
            f"{'x2':>8} {'x2_db':>8} {'x2_db16':>9} {'x2n32':>8} {'x2n32db':>9} "
            f"{'2.5T?':>7}")
    print("── x2 (split-bf16) double-buffer ──")
    print(hdr4)
    print("-" * len(hdr4))

    for name, N, K in DB_SHAPES:
        W = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32))
        for M in [512, 2048]:
            X = rng.standard_normal((M, K)).astype(np.float32)
            g_x2    = bench_gemms(dev, "gemms_bf16x2",      W, X, M, N, K, TG_GEMMS_A)
            g_x2db  = bench_gemms_db(dev, "gemms_bf16x2_db",   W, X, M, N, K, TG_DB32_A)
            g_x2d16 = bench_gemms_db(dev, "gemms_bf16x2_db16", W, X, M, N, K, TG_DB16_A)
            g_x2n32 = bench_gemms_db(dev, "gemms_bf16x2_n32",  W, X, M, N, K, TG_GEMMS_A // 128 * 96, tile_n=32)
            g_x2n3d = bench_gemms_db(dev, "gemms_bf16x2_n32_db", W, X, M, N, K, TG_DBN32_A, tile_n=32)
            best = max(g_x2, g_x2db, g_x2d16, g_x2n32, g_x2n3d)
            meets = "YES" if best >= 2500 else "no"

            def fmt(v):  return f"{v/1e3:7.3f}T" if not math.isnan(v) else "    n/a"
            print(f"{name:>10} {M:>5} {N:>5} {K:>5} "
                  f"{fmt(g_x2)} {fmt(g_x2db)} {fmt(g_x2d16)} {fmt(g_x2n32)} {fmt(g_x2n3d)} "
                  f"{meets:>7}")
        print()

    print("Selection rule:")
    print("  bf16 mode:   prefer db16 (10 KB, 3 TG/core) if db16>=db32-5%,"
          " else db32; use n32_db for N<=1024")
    print("  split mode:  prefer db16 for large N; x2_n32_db for N<=1024")

    # ── gemms_f32w16 exact-fp32 table ───────────────────────────────────────
    print()
    hdr5 = (f"{'Layer':>10} {'M':>5} {'N':>5} {'K':>5} "
            f"{'gemmsA':>8} {'bf16x2':>8} {'gemmsB':>8} "
            f"{'f32bk16':>9} {'f32bk32':>9} {'MLX':>7} "
            f"{'%bk16/A':>9} {'winner':>9}")
    print("── gemms_f32w16 exact-fp32 vs bf16a / bf16x2 / gemmsB / MLX ──")
    print(hdr5)
    print("-" * len(hdr5))

    F32_BENCH_SHAPES = [
        ("qkvzab",   8224, 1024),
        ("gate|up",  7168, 1024),
        ("down",     1024, 3584),
        ("out_proj", 1024, 2048),
        ("q|k|v",    5120, 1024),
    ]
    for name, N, K in F32_BENCH_SHAPES:
        W = f32_to_bf16(rng.standard_normal((N, K)).astype(np.float32))
        for M in [512, 2048]:
            X = rng.standard_normal((M, K)).astype(np.float32)
            g_a    = bench_gemms(dev, "gemms_bf16a",  W, X, M, N, K, TG_GEMMS_A)
            g_x2   = bench_gemms(dev, "gemms_bf16x2", W, X, M, N, K, TG_GEMMS_A)
            g_b    = bench_gemms(dev, "gemms_bf16b",  W, X, M, N, K, TG_GEMMS_B)
            g_f16  = bench_gemms_f32w16(dev, "gemms_f32w16",      W, X, M, N, K, TG_F32W16)
            g_f32  = bench_gemms_f32w16(dev, "gemms_f32w16_bk32", W, X, M, N, K, TG_F32W16_BK32)
            g_mlx  = bench_mlx(W, X, M, N, K)

            best_exact = max(g_f16, g_f32)
            pct = g_f16 / g_a * 100.0 if g_a > 0 else float("nan")
            winner = "bk16" if g_f16 >= g_f32 else "bk32"

            def fmt(v):  return f"{v/1e3:7.3f}T" if not math.isnan(v) else "    n/a"
            def fmtp(v): return f"{v:8.1f}%"
            print(f"{name:>10} {M:>5} {N:>5} {K:>5} "
                  f"{fmt(g_a)} {fmt(g_x2)} {fmt(g_b)} "
                  f"{fmt(g_f16):>9} {fmt(g_f32):>9} {fmt(g_mlx)} "
                  f"{fmtp(pct)} {winner:>9}")
        print()

    print("Target: gemms_f32w16 >= 90% of gemms_bf16a throughput at exact fp32 accuracy.")
    print("Selection rule (exact preset host):")
    print("  N > 1024: gemms_f32w16 (BK=16 if wins) or gemms_f32w16_bk32 (BK=32 if wins)")
    print("  N <= 1024: gemms_f32w16_n32 (BK=16, BN=32)")


if __name__ == "__main__":
    main()
