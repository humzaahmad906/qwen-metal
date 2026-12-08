"""MLX baseline for Qwen3.5 text: prefill and batch-1 decode throughput.

This is the number the engine has to beat on the same Mac. It drives
mlx-vlm's own generate_step (with its async-eval pipelining), greedy,
no EOS stop, bf16 checkpoint as downloaded.

Usage:
    .venv/bin/python bench/bench_mlx.py --model models/Qwen3.5-0.8B
"""

import argparse
import importlib.metadata
import json
import logging
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate.ar import generate_step

log = logging.getLogger(__name__)

PREFILL_LENGTHS = [128, 512, 2048, 8192]
DECODE_DEPTHS = [128, 2048, 8192]
DECODE_TOKENS = 256
REPEATS = 3

# Deterministic filler text; repeated until the prompt reaches the target length.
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


def make_ids(tokenizer, n: int) -> mx.array:
    ids: list[int] = []
    chunk = tokenizer.encode(FILLER, add_special_tokens=False)
    while len(ids) < n:
        ids.extend(chunk)
    return mx.array(ids[:n])[None]


def time_prefill(model, ids: mx.array) -> float:
    """Seconds from call to first generated token (prefill + one sample)."""
    tic = time.perf_counter()
    gen = generate_step(ids, model, None, None, max_tokens=1, temperature=0.0)
    token, _ = next(gen)
    mx.eval(token)
    elapsed = time.perf_counter() - tic
    gen.close()
    return elapsed


def time_decode(model, ids: mx.array, n_tokens: int) -> float:
    """Decode tok/s after prefill, measured from the first to the last token."""
    gen = generate_step(ids, model, None, None, max_tokens=n_tokens + 1, temperature=0.0)
    stamps = []
    for token, _ in gen:
        mx.eval(token)
        stamps.append(time.perf_counter())
    return n_tokens / (stamps[-1] - stamps[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3.5-0.8B")
    parser.add_argument("--out", default="bench/results")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    model, processor = load(args.model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # Warm up kernels and the allocator.
    time_prefill(model, make_ids(tokenizer, 256))
    time_decode(model, make_ids(tokenizer, 64), 16)

    results: dict = {"prefill_tok_s": {}, "ttft_ms": {}, "decode_tok_s": {}}
    for n in PREFILL_LENGTHS:
        ids = make_ids(tokenizer, n)
        secs = statistics.median(time_prefill(model, ids) for _ in range(REPEATS))
        results["prefill_tok_s"][n] = round(n / secs, 1)
        results["ttft_ms"][n] = round(secs * 1000, 2)
        log.info("prefill %6d tokens: %8.1f tok/s  (TTFT %.1f ms)", n, n / secs, secs * 1000)

    for depth in DECODE_DEPTHS:
        ids = make_ids(tokenizer, depth)
        tps = statistics.median(time_decode(model, ids, DECODE_TOKENS) for _ in range(REPEATS))
        results["decode_tok_s"][depth] = round(tps, 1)
        log.info("decode at depth %6d: %8.1f tok/s", depth, tps)

    results["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 3)
    results["meta"] = {
        "engine": "mlx-vlm",
        "model": args.model,
        "chip": chip_name(),
        "macos": platform.mac_ver()[0],
        "mlx": importlib.metadata.version("mlx"),
        "mlx_vlm": importlib.metadata.version("mlx-vlm"),
        "decode_tokens": DECODE_TOKENS,
        "repeats": REPEATS,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"mlx_{Path(args.model).name}_{results['meta']['chip'].replace(' ', '_')}.json"
    (out_dir / name).write_text(json.dumps(results, indent=2))
    log.info("wrote %s", out_dir / name)


if __name__ == "__main__":
    main()
