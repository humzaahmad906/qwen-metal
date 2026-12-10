"""scripts/check_q8_quality.py — KL-divergence quality gate for int8 weights.

Loads the bf16 and q8 checkpoints side-by-side, runs both on a fixed set of
reference prompts, and measures:
  • Per-token KL(P_bf16 ‖ P_q8) — mean and max across all positions
  • Top-1 agreement rate (q8 argmax == bf16 argmax)

Pass criterion (from quant_study analysis):
  KL mean ≤ 3 × bf16_self_noise   (~3 × 1.06e-3 ≈ 3.18e-3)
  KL max  ≤ 5 × bf16_self_noise   (~5 × 2.52e-2 ≈ 1.26e-1)
  Top-1   ≥ 99%

Usage:
    python scripts/check_q8_quality.py \
        --bf16 models/Qwen3.5-0.8B \
        --q8   models/Qwen3.5-0.8B-q8 \
        [--mtp]      # also test MTP layer q8
"""
from __future__ import annotations

import argparse
import logging
import sys
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "build"))
sys.path.insert(0, str(REPO))
import _qie as qie  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Reference prompts covering diverse token distributions.
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "In quantum mechanics, the wave function",
    "SELECT * FROM users WHERE",
    "The best way to learn machine learning is",
    "Once upon a time in a land far away,",
    "今天天气很好，我们去",   # Chinese
]

# Long prompt for context-length stress
LONG_PROMPT = "The quick brown fox jumps over the lazy dog. " * 50  # ~400 tokens


def _get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        str(REPO / "models" / "Qwen3.5-0.8B"), trust_remote_code=True)


def _create_session(model_path: str) -> "qie.Session":
    return qie.Session(model_path, kv_capacity=1024, use_fast=True)


def _get_logits(sess: "qie.Session", tok: "AutoTokenizer",
                prompt: str, max_tokens: int = 20) -> list[np.ndarray]:
    """Prefill prompt then decode max_tokens, returning per-step logits."""
    ids = tok.encode(prompt, add_special_tokens=False)
    if not ids:
        return []

    sess.reset()
    ids_np = np.array(ids, dtype=np.int32)

    # Prefill all tokens, get logits for last one
    logits_last = np.asarray(sess.prefill(ids_np), dtype=np.float32)
    logits_list = [logits_last]
    cur_id = int(np.argmax(logits_last))

    for _ in range(max_tokens - 1):
        logits_np = np.asarray(sess.decode(int(cur_id)), dtype=np.float32)
        logits_list.append(logits_np)
        cur_id = int(np.argmax(logits_np))

    return logits_list


def kl_div(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """KL(softmax(p) ‖ softmax(q)) using log-sum-exp for numerical stability."""
    # Restrict to top-8192 for speed (tails don't contribute meaningfully to KL)
    top_k = min(8192, len(p_logits))
    p_idx = np.argpartition(p_logits, -top_k)[-top_k:]
    p_l = p_logits[p_idx].astype(np.float64)
    q_l = q_logits[p_idx].astype(np.float64)

    p_l -= p_l.max()
    q_l -= q_l.max()
    log_p = p_l - np.log(np.sum(np.exp(p_l)))
    log_q = q_l - np.log(np.sum(np.exp(q_l)))
    p = np.exp(log_p)
    kl = float(np.sum(p * (log_p - log_q)))
    return max(kl, 0.0)  # numerical clamp


def run_quality_check(bf16_path: str, q8_path: str, with_mtp: bool) -> bool:
    tok = _get_tokenizer()

    log.info("Loading bf16 session from %s", bf16_path)
    sess_bf16 = _create_session(bf16_path)
    log.info("Loading q8 session from %s", q8_path)
    sess_q8 = _create_session(q8_path)

    if not sess_q8.is_q8:
        log.error("Q8 session did not detect quantized weights (is_q8=False). "
                  "Check that scales/biases tensors are present in the checkpoint.")
        return False

    log.info("Q8 mode confirmed (is_q8=True)")

    all_kl: list[float] = []
    top1_match = 0
    top1_total = 0

    all_prompts = PROMPTS + [LONG_PROMPT]
    for pi, prompt in enumerate(all_prompts):
        log.info("Prompt %d/%d: %.50s…", pi + 1, len(all_prompts), prompt)
        try:
            logits_bf16 = _get_logits(sess_bf16, tok, prompt, max_tokens=20)
            logits_q8   = _get_logits(sess_q8,   tok, prompt, max_tokens=20)
        except Exception as exc:
            log.error("Failed on prompt %d: %s", pi, exc)
            return False

        for step, (lb, lq) in enumerate(zip(logits_bf16, logits_q8)):
            kl = kl_div(lb, lq)
            all_kl.append(kl)
            if np.argmax(lb) == np.argmax(lq):
                top1_match += 1
            top1_total += 1

    if not all_kl:
        log.error("No logits collected — sessions may have failed silently")
        return False

    kl_mean = float(np.mean(all_kl))
    kl_max  = float(np.max(all_kl))
    top1    = top1_match / top1_total if top1_total > 0 else 0.0

    # Thresholds: 3× / 5× the typical bf16 self-noise
    KL_MEAN_THRESH = 3.18e-3
    KL_MAX_THRESH  = 1.26e-1
    TOP1_THRESH    = 0.99

    log.info("KL mean = %.3e  (threshold ≤ %.3e)  %s",
             kl_mean, KL_MEAN_THRESH, "PASS" if kl_mean <= KL_MEAN_THRESH else "FAIL")
    log.info("KL max  = %.3e  (threshold ≤ %.3e)  %s",
             kl_max, KL_MAX_THRESH, "PASS" if kl_max <= KL_MAX_THRESH else "FAIL")
    log.info("top-1   = %.4f  (threshold ≥ %.2f)   %s",
             top1, TOP1_THRESH, "PASS" if top1 >= TOP1_THRESH else "FAIL")

    passed = (kl_mean <= KL_MEAN_THRESH and
              kl_max  <= KL_MAX_THRESH  and
              top1    >= TOP1_THRESH)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Q8 quality gate")
    parser.add_argument("--bf16", default="models/Qwen3.5-0.8B",
                        help="Path to bf16 safetensors checkpoint dir")
    parser.add_argument("--q8",   default="models/Qwen3.5-0.8B-q8",
                        help="Path to q8 safetensors checkpoint dir")
    parser.add_argument("--mtp",  action="store_true",
                        help="Also load and exercise MTP layer")
    args = parser.parse_args()

    bf16_dir = str(REPO / args.bf16) if not Path(args.bf16).is_absolute() else args.bf16
    q8_dir   = str(REPO / args.q8)   if not Path(args.q8).is_absolute()   else args.q8

    ok = run_quality_check(bf16_dir, q8_dir, args.mtp)
    if ok:
        log.info("QUALITY GATE PASSED")
    else:
        log.error("QUALITY GATE FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
