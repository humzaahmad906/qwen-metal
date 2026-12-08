"""
bench/bench_qie.py — prefill and decode throughput for the QIE Metal engine.

Usage:
    PYTHONPATH=build python bench/bench_qie.py [--model-dir models/Qwen3.5-0.8B]

Outputs tok/s to stdout (tab-separated) and to bench/results_qie.json.
Matches bench/bench_mlx.py structure for direct comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (match bench_mlx.py)
# ---------------------------------------------------------------------------
PREFILL_LENGTHS = [128, 512, 2048, 8192]
DECODE_DEPTHS   = [128, 2048, 8192]
DECODE_TOKENS   = 256
REPEATS         = 3

FILLER = (
    "The quick brown fox jumps over the lazy dog. "
    "Metal is Apple's low-level GPU programming API. "
    "Qwen is a large language model series from Alibaba. "
)

_REPO      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_REPO, "models", "Qwen3.5-0.8B")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ids(n: int) -> np.ndarray:
    """Return n token ids as int32 (repeating filler-derived pattern)."""
    base = np.arange(1, 500, dtype=np.int32)  # plausible token ids
    reps = (n + len(base) - 1) // len(base)
    return np.tile(base, reps)[:n].copy()


def _bench_prefill(session, length: int) -> float:
    """Return mean prefill throughput in tok/s over REPEATS runs."""
    ids = _make_ids(length)
    timings = []
    for _ in range(REPEATS):
        session.reset()
        t0 = time.perf_counter()
        session.prefill(ids)
        t1 = time.perf_counter()
        timings.append(length / (t1 - t0))
    logger.info("prefill T=%d: %.1f tok/s", length, float(np.mean(timings)))
    return float(np.mean(timings))


def _bench_decode(session, depth: int) -> float:
    """Return mean decode throughput in tok/s over REPEATS runs."""
    # Prefill 'depth' tokens to simulate the KV cache state
    prompt_ids = _make_ids(depth)
    timings = []
    for _ in range(REPEATS):
        session.reset()
        session.prefill(prompt_ids)
        # Decode DECODE_TOKENS tokens and time them
        tok = int(prompt_ids[-1])
        t0 = time.perf_counter()
        for _ in range(DECODE_TOKENS):
            session.decode(tok)
            # Read argmax from GPU buffer (synchronous after commit)
            # The session exposes past_tokens which increments; tok from argmax_buf
            # is already in logits after decode. We just re-use the same token id
            # since we're benchmarking throughput, not quality.
        t1 = time.perf_counter()
        timings.append(DECODE_TOKENS / (t1 - t0))
    logger.info("decode depth=%d: %.1f tok/s", depth, float(np.mean(timings)))
    return float(np.mean(timings))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="QIE throughput benchmark")
    parser.add_argument("--model-dir", default=_MODEL_DIR,
                        help="Path to Qwen3.5-0.8B model directory")
    parser.add_argument("--max-kv", type=int, default=10000,
                        help="KV cache capacity (tokens)")
    args = parser.parse_args()

    try:
        import _qie
    except ImportError as exc:
        raise SystemExit(
            "Cannot import _qie — run from repo root with PYTHONPATH=build"
        ) from exc

    if not os.path.isdir(args.model_dir):
        raise SystemExit(f"Model directory not found: {args.model_dir}")

    max_len = max(PREFILL_LENGTHS + DECODE_DEPTHS) + DECODE_TOKENS + 1
    max_kv  = args.max_kv

    logger.info("Creating QIE session (max_prefill_T=%d, kv_capacity=%d)",
                max_len, max_kv)
    session = _qie.Session(
        model_dir=args.model_dir,
        max_prefill_T=max_len,
        kv_capacity=max_kv,
    )
    logger.info("Session ready")

    results: dict = {"prefill": {}, "decode": {}}

    print("\n=== Prefill throughput ===")
    print(f"{'Length':>8}  {'tok/s':>10}")
    for length in PREFILL_LENGTHS:
        if length >= max_kv:
            logger.warning("Skipping prefill T=%d (exceeds kv_capacity)", length)
            continue
        tps = _bench_prefill(session, length)
        results["prefill"][str(length)] = tps
        print(f"{length:>8}  {tps:>10.1f}")

    print("\n=== Decode throughput ===")
    print(f"{'Depth':>8}  {'tok/s':>10}")
    for depth in DECODE_DEPTHS:
        if depth + DECODE_TOKENS >= max_kv:
            logger.warning("Skipping decode depth=%d (would exceed kv_capacity)", depth)
            continue
        tps = _bench_decode(session, depth)
        results["decode"][str(depth)] = tps
        print(f"{depth:>8}  {tps:>10.1f}")

    out_path = os.path.join(_REPO, "bench", "results_qie.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results written to %s", out_path)


if __name__ == "__main__":
    main()
