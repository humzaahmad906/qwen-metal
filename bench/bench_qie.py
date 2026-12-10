"""qwen-metal engine: prefill and batch-1 decode throughput, same protocol as bench/bench_mlx.py.

Same filler text and tokenizer, same prefill lengths and decode depths, warmup,
median of 3. Decode runs entirely in the engine (greedy, argmax on the GPU, no
per-token Python), and decode tok/s excludes the prefill, matching how
bench_mlx.py measures from the first to the last generated token.

Usage:
    PYTHONPATH=build .venv/bin/python bench/bench_qie.py --model models/Qwen3.5-0.8B
"""

import argparse
import json
import logging
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import _qie

log = logging.getLogger(__name__)

PREFILL_LENGTHS = [128, 512, 2048, 8192]
DECODE_DEPTHS = [128, 2048, 8192]
DECODE_TOKENS = 256
REPEATS = 3

# Identical to bench/bench_mlx.py so both engines see the same tokens.
FILLER = (
    "The quick brown fox jumps over the lazy dog. Apple silicon uses unified memory, "
    "so the GPU and CPU share one pool of RAM. Inference speed for small batches is "
    "bound by how many bytes each decode step must read from memory. "
)


def chip_name() -> str:
    out = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def make_ids(tokenizer, n: int) -> np.ndarray:
    ids: list[int] = []
    chunk = tokenizer.encode(FILLER, add_special_tokens=False)
    while len(ids) < n:
        ids.extend(chunk)
    return np.asarray(ids[:n], dtype=np.int32)


def time_prefill(session, ids: np.ndarray, chunk_size: int = 2048) -> float:
    """Seconds for a prefill that returns the last token's logits."""
    session.reset()
    tic = time.perf_counter()
    session.prefill(ids, chunk_size=chunk_size)
    return time.perf_counter() - tic


def time_decode(session, ids: np.ndarray, n_tokens: int, chunk_size: int = 2048) -> float:
    """Decode tok/s: greedy generation time minus the prefill time, over n_tokens."""
    t_prefill = time_prefill(session, ids, chunk_size=chunk_size)
    session.reset()
    tic = time.perf_counter()
    session.greedy(ids, n_tokens + 1, chunk_size=chunk_size)
    total = time.perf_counter() - tic
    return n_tokens / (total - t_prefill)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3.5-0.8B")
    parser.add_argument("--out", default="bench/results")
    # preset: "fast" = bf16 GEMM + plain steel; "split" = split-bf16 GEMM + split steel
    parser.add_argument("--preset", choices=["fast", "split", "both"], default="both")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # max_prefill_T=2048: activation arena for one chunk; long sequences are auto-chunked.
    # kv_capacity: enough for all decode_depths + decode_tokens.
    kv_cap = max(PREFILL_LENGTHS + DECODE_DEPTHS) + DECODE_TOKENS + 8
    presets = ["fast", "split"] if args.preset == "both" else [args.preset]

    all_results: dict = {}
    for preset in presets:
        log.info("=== preset: %s ===", preset)
        session = _qie.Session(args.model, max_prefill_T=2048, kv_capacity=kv_cap,
                               use_fast=True)
        session.prefill_gemm = "bf16" if preset == "fast" else "split"

        # Warm up pipelines and caches.
        time_prefill(session, make_ids(tokenizer, 256))
        time_decode(session, make_ids(tokenizer, 64), 16)

        results: dict = {"prefill_tok_s": {}, "ttft_ms": {}, "decode_tok_s": {}}
        for n in PREFILL_LENGTHS:
            ids = make_ids(tokenizer, n)
            secs = statistics.median(time_prefill(session, ids) for _ in range(REPEATS))
            results["prefill_tok_s"][n] = round(n / secs, 1)
            results["ttft_ms"][n] = round(secs * 1000, 2)
            log.info("prefill %6d tokens: %8.1f tok/s  (TTFT %.1f ms)",
                     n, n / secs, secs * 1000)

        for depth in DECODE_DEPTHS:
            ids = make_ids(tokenizer, depth)
            tps = statistics.median(time_decode(session, ids, DECODE_TOKENS)
                                    for _ in range(REPEATS))
            results["decode_tok_s"][depth] = round(tps, 1)
            log.info("decode at depth %6d: %8.1f tok/s", depth, tps)

        all_results[preset] = results
        del session

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    meta = {
        "engine": "qwen-metal",
        "model": args.model,
        "chip": chip_name(),
        "macos": platform.mac_ver()[0],
        "commit": git.stdout.strip(),
        "decode_tokens": DECODE_TOKENS,
        "repeats": REPEATS,
        "max_prefill_T": 2048,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    chip_tag = chip_name().replace(" ", "_")
    for preset, results in all_results.items():
        results["meta"] = meta
        name = f"qie_{preset}_{Path(args.model).name}_{chip_tag}.json"
        (out_dir / name).write_text(json.dumps(results, indent=2))
        log.info("wrote %s", out_dir / name)


if __name__ == "__main__":
    main()
