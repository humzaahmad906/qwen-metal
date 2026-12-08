"""MLX MTP speculative decoding benchmark for Qwen3.5.

Follows the same protocol as bench/bench_mlx.py (same filler, same prefill/decode
depths, same REPEATS=3 median) but with mlx-vlm's MTP drafter active.

Writes bench/results/mlx_mtp_<model>_<chip>.json alongside the baseline JSON.
MTP-specific fields added to output:
  - mtp_mean_alpha1: overall acceptance rate across all decode timing runs
  - mtp_total_rounds: total speculative rounds (summed over all timing runs)
  - mtp_drafter_kind: drafter kind string resolved by load_drafter

Usage:
    .venv/bin/python bench/bench_mlx_mtp.py --model models/Qwen3.5-0.8B
    .venv/bin/python bench/bench_mlx_mtp.py --model models/Qwen3.5-0.8B --smoke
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
from mlx_vlm.speculative.drafters import load_drafter

log = logging.getLogger(__name__)

PREFILL_LENGTHS = [128, 512, 2048, 8192]
DECODE_DEPTHS = [128, 2048, 8192]
DECODE_TOKENS = 256
REPEATS = 3

# Identical filler text to bench_mlx.py for fair comparison.
FILLER = (
    "The quick brown fox jumps over the lazy dog. Apple silicon uses unified memory, "
    "so the GPU and CPU share one pool of RAM. Inference speed for small batches is "
    "bound by how many bytes each decode step must read from memory. "
)


def chip_name() -> str:
    out = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def make_ids(tokenizer, n: int) -> mx.array:
    ids: list[int] = []
    chunk = tokenizer.encode(FILLER, add_special_tokens=False)
    while len(ids) < n:
        ids.extend(chunk)
    return mx.array(ids[:n])[None]


def _reset_drafter_stats(drafter) -> None:
    """Clear accept/draft lens lists between runs."""
    drafter.accept_lens = []
    drafter.draft_lens  = []


def _collect_drafter_stats(drafter) -> dict:
    """Return acceptance stats from drafter buffers."""
    total_accepted = sum(drafter.accept_lens)
    total_drafted  = sum(drafter.draft_lens)
    rounds         = len(drafter.accept_lens)
    alpha1 = total_accepted / total_drafted if total_drafted > 0 else float("nan")
    return {
        "rounds":   rounds,
        "accepted": total_accepted,
        "drafted":  total_drafted,
        "alpha1":   alpha1,
    }


def time_prefill(model, drafter, drafter_kind: str, ids: mx.array) -> float:
    """TTFT: seconds from call to first generated token with MTP drafter."""
    _reset_drafter_stats(drafter)
    tic = time.perf_counter()
    gen = generate_step(
        ids, model, None, None,
        max_tokens=1,
        temperature=0.0,
        draft_model=drafter,
        draft_kind=drafter_kind,
    )
    token, _ = next(gen)
    mx.eval(token)
    elapsed = time.perf_counter() - tic
    gen.close()
    return elapsed


def time_decode(model, drafter, drafter_kind: str, ids: mx.array,
                n_tokens: int) -> tuple[float, dict]:
    """Decode tok/s with MTP drafter. Returns (tok_per_sec, acceptance_stats)."""
    _reset_drafter_stats(drafter)
    gen = generate_step(
        ids, model, None, None,
        max_tokens=n_tokens + 1,
        temperature=0.0,
        draft_model=drafter,
        draft_kind=drafter_kind,
    )
    stamps: list[float] = []
    for token, _ in gen:
        mx.eval(token)
        stamps.append(time.perf_counter())
    tps = n_tokens / (stamps[-1] - stamps[0]) if len(stamps) >= 2 else 0.0
    stats = _collect_drafter_stats(drafter)
    return tps, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3.5-0.8B")
    parser.add_argument("--out", default="bench/results")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick smoke test: 16 tokens, 1 repeat, depths [128] only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Smoke mode: minimal run to verify correctness, not timing.
    if args.smoke:
        smoke_depths = [128]
        smoke_tokens = 16
        smoke_repeats = 1
    else:
        smoke_depths = DECODE_DEPTHS
        smoke_tokens = DECODE_TOKENS
        smoke_repeats = REPEATS

    model, processor = load(args.model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    log.info("Loading MTP drafter from %s", args.model)
    drafter, drafter_kind = load_drafter(args.model, kind="mtp")
    log.info("Drafter kind: %s", drafter_kind)

    # Warm up kernels and allocator (same warm-up as bench_mlx.py but with drafter).
    log.info("Warming up...")
    time_prefill(model, drafter, drafter_kind, make_ids(tokenizer, 256))
    time_decode(model, drafter, drafter_kind, make_ids(tokenizer, 64), 16)
    log.info("Warm-up done")

    results: dict = {
        "prefill_tok_s": {},
        "ttft_ms":       {},
        "decode_tok_s":  {},
        "mtp_alpha1_by_depth": {},
    }

    # Prefill (TTFT) — MTP drafter active during prefill too
    prefill_lengths = [128] if args.smoke else PREFILL_LENGTHS
    for n in prefill_lengths:
        ids = make_ids(tokenizer, n)
        secs = statistics.median(
            time_prefill(model, drafter, drafter_kind, ids)
            for _ in range(smoke_repeats)
        )
        results["prefill_tok_s"][n] = round(n / secs, 1)
        results["ttft_ms"][n] = round(secs * 1000, 2)
        log.info(
            "prefill %6d tokens: %8.1f tok/s  (TTFT %.1f ms)",
            n, n / secs, secs * 1000,
        )

    # Decode timing + acceptance stats
    all_alpha1_runs: list[float] = []
    all_rounds_total: int = 0

    for depth in smoke_depths:
        ids = make_ids(tokenizer, depth)
        run_tps: list[float] = []
        run_stats: list[dict] = []
        for _ in range(smoke_repeats):
            tps, stat = time_decode(
                model, drafter, drafter_kind, ids, smoke_tokens
            )
            run_tps.append(tps)
            run_stats.append(stat)
            if not (tps != tps):  # skip NaN
                all_alpha1_runs.append(stat["alpha1"])
            all_rounds_total += stat["rounds"]

        median_tps = statistics.median(run_tps)
        # Acceptance averaged over repeats (weighted by rounds)
        total_acc = sum(s["accepted"] for s in run_stats)
        total_dr  = sum(s["drafted"]  for s in run_stats)
        depth_alpha1 = total_acc / total_dr if total_dr > 0 else float("nan")

        results["decode_tok_s"][depth] = round(median_tps, 1)
        results["mtp_alpha1_by_depth"][depth] = round(depth_alpha1, 4)
        log.info(
            "decode at depth %6d: %8.1f tok/s  alpha1=%.3f  rounds=%d",
            depth, median_tps, depth_alpha1,
            sum(s["rounds"] for s in run_stats),
        )

    # Overall MTP stats
    overall_alpha1 = (
        sum(all_alpha1_runs) / len(all_alpha1_runs)
        if all_alpha1_runs else float("nan")
    )
    results["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 3)
    results["mtp_mean_alpha1"]  = round(overall_alpha1, 4)
    results["mtp_total_rounds"] = all_rounds_total
    results["mtp_drafter_kind"] = drafter_kind
    results["meta"] = {
        "engine":       "mlx-vlm+mtp",
        "model":        args.model,
        "chip":         chip_name(),
        "macos":        platform.mac_ver()[0],
        "mlx":          importlib.metadata.version("mlx"),
        "mlx_vlm":      importlib.metadata.version("mlx-vlm"),
        "decode_tokens": smoke_tokens,
        "repeats":       smoke_repeats,
        "drafter_kind":  drafter_kind,
        "smoke":         args.smoke,
        "timestamp":    datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    chip_slug = results["meta"]["chip"].replace(" ", "_")
    name = f"mlx_mtp_{Path(args.model).name}_{chip_slug}.json"
    (out_dir / name).write_text(json.dumps(results, indent=2))
    log.info("wrote %s", out_dir / name)
    log.info(
        "Overall MTP alpha1=%.3f over %d speculative rounds",
        overall_alpha1, all_rounds_total,
    )


if __name__ == "__main__":
    main()
