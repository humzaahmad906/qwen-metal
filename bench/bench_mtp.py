"""bench/bench_mtp.py — MTP speculative decode benchmark on natural prompts.

Measures per-category: acceptance rate, tokens/step, plain tok/s, MTP tok/s.
Also profiles one spec step (draft ms vs verify ms vs plain step ms) and
benchmarks draft-vocab trimming (untrimmed vs K=32768).

Usage:
    PYTHONPATH=build QIE_FAST=1 QIE_MTP=1 \\
        .venv/bin/python bench/bench_mtp.py --model models/Qwen3.5-0.8B
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "build"))
os.environ.setdefault("QIE_FAST", "1")
os.environ.setdefault("QIE_MTP",  "1")

import _qie  # noqa: E402

log = logging.getLogger(__name__)

N_TOKENS = 128  # tokens to generate per prompt
KV_CAP   = 2048

# ---------------------------------------------------------------------------
# Natural prompts (same as scripts/mtp_study.py)
# ---------------------------------------------------------------------------
PROMPTS: dict[str, list[str]] = {
    "factual_qa": [
        "What is the boiling point of water at sea level in Celsius?",
        "Who invented the telephone?",
        "What is the chemical symbol for gold?",
        "In which year did the Berlin Wall fall?",
    ],
    "code_gen": [
        "Write a Python function to compute the nth Fibonacci number using dynamic programming.",
        "Implement a binary search algorithm in Python.",
        "Write a Python class for a stack with push, pop, and peek.",
        "Write a Python function that flattens a nested list.",
    ],
    "code_edit": [
        "Below is a Python function. Add proper error handling and type hints:\n\ndef divide(a, b):\n    return a / b\n\nFixed version:",
        "Add logging to this Python class:\n\nclass DataProcessor:\n    def __init__(self, data):\n        self.data = data\n    def process(self):\n        return [x * 2 for x in self.data]\n\nLogged version:",
        "Convert this function to handle None values:\n\ndef get_name(user):\n    return user['name'].strip()\n\nFixed version:",
        "Refactor to use list comprehension:\n\ndef filter_evens(nums):\n    result = []\n    for n in nums:\n        if n % 2 == 0:\n            result.append(n)\n    return result\n\nRefactored:",
    ],
    "math_reasoning": [
        "Solve step by step: A train travels at 60 mph and needs to cover 150 miles. How long will it take?",
        "Find the derivative of f(x) = 3x^2 + 2x - 1. Show all steps.",
        "A rectangle has perimeter 24 cm and length twice its width. Find the area.",
        "If log(x) = 2 and log(y) = 3, what is log(x*y)?",
    ],
    "chinese": [
        "用中文解释什么是量子纠缠。",
        "请用简单的语言解释人工智能是如何工作的。",
        "中国的四大发明是什么？",
        "什么是机器学习？它和深度学习有什么区别？",
    ],
    "json_output": [
        'Output a JSON object for a user profile: name "Alice", age 28, email "alice@example.com", hobbies ["reading","hiking"].',
        'Generate a JSON error response: status 404, error "Not Found", message "Resource does not exist".',
        'Create a JSON book record: title "1984", author "George Orwell", year 1949, genres ["dystopian","political"].',
        'Output a JSON array of two products: Widget (id 1, price 9.99, in_stock true) and Gadget (id 2, price 24.99, in_stock false).',
    ],
    "summarisation": [
        "Summarise in 2-3 sentences:\n\nThe water cycle describes the continuous movement of water within Earth and its atmosphere. It involves evaporation from oceans, condensation to form clouds, precipitation as rain or snow, and collection in bodies of water. This cycle is fundamental to life on Earth as it distributes fresh water.\n\nSummary:",
        "Summarise in 2-3 sentences:\n\nThe Industrial Revolution, which began in Britain in the mid-18th century, transformed largely rural societies into industrialized urban ones. New manufacturing processes including the steam engine dramatically increased productive capacity. This revolution spread to Europe and North America, fundamentally changing economic and social structures.\n\nSummary:",
        "Summarise in 2-3 sentences:\n\nPhotovoltaic solar cells convert sunlight into electricity through the photovoltaic effect. When photons strike the solar cell they knock electrons loose, creating an electric current. Modern solar panels achieve efficiency rates of 15-22%, and solar power costs have declined dramatically over the past decade.\n\nSummary:",
        "Summarise in 2-3 sentences:\n\nThe human immune system is a complex network of cells, tissues, and organs that defend against pathogens. It consists of the innate immune system (immediate non-specific defense) and the adaptive immune system (learns to recognise specific pathogens). Vaccines work by training the adaptive immune system without causing disease.\n\nSummary:",
    ],
}
CATEGORIES = list(PROMPTS.keys())


def tokenize(tok, text: str) -> np.ndarray:
    return np.asarray(tok.encode(text, add_special_tokens=True), dtype=np.int32)


def run_plain(sess, ids: np.ndarray, n_tokens: int) -> tuple[list[int], float]:
    """Returns (generated_ids, elapsed_s excluding prefill)."""
    sess.reset()
    sess.prefill(ids)
    t0 = time.perf_counter()
    out = sess.greedy(ids[-1:], n_tokens)
    t1 = time.perf_counter()
    return list(out), t1 - t0


def run_spec(sess, ids: np.ndarray, n_tokens: int) -> tuple[list[int], float]:
    """Returns (generated_ids, elapsed_s including prefill + spec decode)."""
    sess.reset()
    sess.mtp_reset()
    t0 = time.perf_counter()
    out = sess.spec_greedy(ids, n_tokens)
    t1 = time.perf_counter()
    return list(out), t1 - t0


def run_spec_no_prefill(sess, ids: np.ndarray, n_tokens: int) -> tuple[list[int], float, float, float]:
    """Prefill first, then measure only spec decode time.
    Returns (generated_ids, elapsed_s, accept_rate, toks_per_step)."""
    sess.reset()
    sess.mtp_reset()
    sess.prefill(ids)
    t0 = time.perf_counter()
    out = list(sess.spec_greedy(ids[-1:], n_tokens))
    t1 = time.perf_counter()
    steps  = sess.spec_step_count
    accept = sess.spec_accept_count
    accept_rate = float(accept / steps) if steps > 0 else 0.0
    # tok/step counts only tokens emitted BY spec steps (each step emits 1 or 2):
    #   accepted step  → 2 tokens (draft + bonus)
    #   rejected step  → 1 token  (correction)
    # = (accept + steps) / steps = 1 + accept_rate.  Always in [1.0, 2.0].
    # Plain-fallback steps are reported separately via pct_spec / adapt_plain_steps.
    toks_per_step = 1.0 + accept_rate if steps > 0 else 0.0
    return out, t1 - t0, accept_rate, toks_per_step


def bench_category(tok, sess_plain, sess_spec, cat: str,
                   n_tokens: int) -> dict:
    """Benchmark one category with alternating plain/spec order per prompt.

    Protocol:
    - For each prompt: warmup, then run plain and spec back-to-back in
      alternating order (even prompts: plain first; odd: spec first).
    - Report per-prompt plain tok/s so thermal throttling is visible.
    - Also reports % steps that used spec vs adaptive-fallback plain.
    """
    plain_toks_s_per_prompt = []
    spec_toks_s_list  = []
    accept_list       = []
    toks_per_step_list = []
    pct_spec_list     = []

    for pi, prompt in enumerate(PROMPTS[cat]):
        ids = tokenize(tok, prompt)

        # Warmup (one short pass each)
        run_plain(sess_plain, ids, 16)
        run_spec(sess_spec, ids, 16)

        # Alternating order to balance thermal effects
        if pi % 2 == 0:
            # even: plain first, then spec
            _, plain_t = run_plain(sess_plain, ids, n_tokens)
            _, spec_t, ar, tps = run_spec_no_prefill(sess_spec, ids, n_tokens)
        else:
            # odd: spec first, then plain
            _, spec_t, ar, tps = run_spec_no_prefill(sess_spec, ids, n_tokens)
            _, plain_t = run_plain(sess_plain, ids, n_tokens)

        plain_toks_s = n_tokens / plain_t
        spec_toks_s  = n_tokens / spec_t

        adapt_s = sess_spec.adapt_spec_steps
        adapt_p = sess_spec.adapt_plain_steps
        total   = adapt_s + adapt_p
        pct_spec = float(adapt_s / total) if total > 0 else 1.0

        plain_toks_s_per_prompt.append(plain_toks_s)
        spec_toks_s_list.append(spec_toks_s)
        accept_list.append(ar)
        toks_per_step_list.append(tps)
        pct_spec_list.append(pct_spec)

    return {
        "cat":                   cat,
        "plain_toks_s_pp":       plain_toks_s_per_prompt,       # per-prompt list
        "plain_toks_s":          float(np.mean(plain_toks_s_per_prompt)),
        "spec_toks_s":           float(np.mean(spec_toks_s_list)),
        "accept":                float(np.mean(accept_list)),
        "toks_per_step":         float(np.mean(toks_per_step_list)),
        "speedup":               float(np.mean(spec_toks_s_list)) / float(np.mean(plain_toks_s_per_prompt)),
        "pct_spec":              float(np.mean(pct_spec_list)),
    }


def profile_one_step(tok, sess_spec, model_path: str) -> None:
    """Profile a single spec step: MTP draft ms, verify T=2 ms, plain step ms.

    Strategy:
      - Plain: N decode tokens → T_plain_per_token
      - Spec (untrimmed): N tokens → N_steps = spec_step_count → T_per_step_untrimmed
      - Spec (trimmed K=32768): N tokens → T_per_step_trimmed
      - Derive:
          T_mtp_untrimmed ≈ T_per_step_untrimmed - T_per_step_trimmed
            (difference = extra 443 MB of LM head reads)
          T_mtp_trimmed ≈ T_per_step_trimmed * (90 MB / (90+backbone MB)) [mem-BW model]
          T_verify ≈ T_per_step_trimmed - T_mtp_trimmed
    """
    N = 128
    prompt = PROMPTS["code_gen"][0]
    ids = tokenize(tok, prompt)

    # Build a plain session for comparison
    sess_plain = _qie.Session(model_path, max_prefill_T=512, kv_capacity=KV_CAP)

    # Warmup both sessions
    for _ in range(2):
        sess_plain.reset(); sess_plain.prefill(ids)
        sess_plain.greedy(ids[-1:], N)
        run_spec(sess_spec, ids, 32)

    # 1. Plain: N decode tokens
    times_plain = []
    for _ in range(3):
        sess_plain.reset()
        sess_plain.prefill(ids)
        t0 = time.perf_counter()
        sess_plain.greedy(ids[-1:], N)
        t1 = time.perf_counter()
        times_plain.append(N / (t1 - t0))
    plain_toks_s = float(np.median(times_plain))
    plain_step_ms = 1000.0 / plain_toks_s

    # 2. Spec untrimmed
    times_untrimmed = []
    steps_untrimmed = []
    sess_spec.mtp_draft_vocab = 0
    for _ in range(3):
        _, spec_t, _, tps = run_spec_no_prefill(sess_spec, ids, N)
        n_steps = sess_spec.spec_step_count
        times_untrimmed.append(spec_t / n_steps * 1000)  # ms/step
        steps_untrimmed.append(n_steps)
    untrimmed_step_ms = float(np.median(times_untrimmed))
    untrimmed_toks_per_step = N / float(np.mean(steps_untrimmed))

    # 3. Spec trimmed K=32768
    sess_spec_t = _qie.Session(model_path, max_prefill_T=512, kv_capacity=KV_CAP)
    sess_spec_t.mtp_draft_vocab = 32768
    run_spec(sess_spec_t, ids, 32)  # warmup
    times_trimmed = []
    steps_trimmed = []
    for _ in range(3):
        _, spec_t, _, tps = run_spec_no_prefill(sess_spec_t, ids, N)
        n_steps = sess_spec_t.spec_step_count
        times_trimmed.append(spec_t / n_steps * 1000)
        steps_trimmed.append(n_steps)
    trimmed_step_ms = float(np.median(times_trimmed))
    trimmed_toks_per_step = N / float(np.mean(steps_trimmed))

    # Derive estimates
    # T_mtp_lmhead_overhead = step_untrimmed - step_trimmed
    #   (since trimming only affects the LM head read)
    t_mtp_lmhead_overhead_ms = untrimmed_step_ms - trimmed_step_ms
    # MTP LM head (508 MB) vs full overhead (443 MB saved) → scale to full
    t_mtp_lmhead_full_ms = t_mtp_lmhead_overhead_ms * 508.0 / 443.0
    # T_mtp_trimmed ≈ T_mtp_layer + T_mtp_lmhead_trimmed
    #   T_mtp_lmhead_trimmed = T_mtp_lmhead_full * (65/508)
    t_mtp_lmhead_trimmed_ms = t_mtp_lmhead_full_ms * 65.0 / 508.0
    t_mtp_layer_ms = t_mtp_lmhead_overhead_ms * 25.0 / 443.0  # ~25 MB MTP layer / 443 MB overhead
    t_mtp_trimmed_total_ms = t_mtp_lmhead_trimmed_ms + t_mtp_layer_ms
    t_verify_ms = trimmed_step_ms - t_mtp_trimmed_total_ms

    print(f"\n--- Step timing profile (code_gen, N={N}) ---")
    print(f"  {'component':<30}  {'ms/step':>9}  {'× plain':>8}")
    print(f"  {'-'*48}")
    print(f"  {'plain decode step':<30}  {plain_step_ms:>9.2f}  {'1.000x':>8}")
    print(f"  {'verify T=2 (est.)':<30}  {t_verify_ms:>9.2f}  "
          f"{t_verify_ms/plain_step_ms:>8.3f}x")
    print(f"  {'MTP draft untrimmed (est.)':<30}  {t_mtp_lmhead_full_ms + t_mtp_layer_ms:>9.2f}  "
          f"{(t_mtp_lmhead_full_ms + t_mtp_layer_ms)/plain_step_ms:>8.3f}x")
    print(f"  {'  MTP layer (~25 MB)':<30}  {t_mtp_layer_ms:>9.2f}  "
          f"{t_mtp_layer_ms/plain_step_ms:>8.3f}x")
    print(f"  {'  MTP LM head (508 MB)':<30}  {t_mtp_lmhead_full_ms:>9.2f}  "
          f"{t_mtp_lmhead_full_ms/plain_step_ms:>8.3f}x")
    print(f"  {'MTP draft trimmed K=32768':<30}  {t_mtp_trimmed_total_ms:>9.2f}  "
          f"{t_mtp_trimmed_total_ms/plain_step_ms:>8.3f}x")
    print(f"  {'-'*48}")
    print(f"  {'spec step untrimmed':<30}  {untrimmed_step_ms:>9.2f}  "
          f"{untrimmed_step_ms/plain_step_ms:>8.3f}x  "
          f"({untrimmed_toks_per_step:.3f} tok/step)")
    print(f"  {'spec step trimmed K=32768':<30}  {trimmed_step_ms:>9.2f}  "
          f"{trimmed_step_ms/plain_step_ms:>8.3f}x  "
          f"({trimmed_toks_per_step:.3f} tok/step)")
    print(f"\n  For 1.3x speedup need step_cost ≤ {untrimmed_toks_per_step/1.3:.2f}x plain "
          f"(accept={untrimmed_toks_per_step - 1:.2f} → tps={untrimmed_toks_per_step:.2f})")
    print(f"  Current bottleneck: verify T=2 = {t_verify_ms/plain_step_ms:.2f}x plain "
          f"(goal: 1.1x — requires true batched GEMV)")

    log.info("profile: plain=%.2f ms  verify=%.2f ms  mtp_untrim=%.2f ms  "
             "mtp_trim=%.2f ms  step_untrim=%.2f ms  step_trim=%.2f ms",
             plain_step_ms, t_verify_ms,
             t_mtp_lmhead_full_ms + t_mtp_layer_ms, t_mtp_trimmed_total_ms,
             untrimmed_step_ms, trimmed_step_ms)


def bench_vocab_trim(tok, model_path: str, cat: str = "code_gen") -> None:
    """Compare untrimmed (V=248320) vs trimmed (V=32768) MTP draft."""
    prompt = PROMPTS[cat][0]
    ids = tokenize(tok, prompt)
    N = N_TOKENS

    results = {}
    for draft_v in [0, 32768, 65536]:
        label = "untrimmed" if draft_v == 0 else f"trim={draft_v}"
        sess = _qie.Session(model_path, max_prefill_T=512, kv_capacity=KV_CAP)
        sess.mtp_draft_vocab = draft_v

        # warmup
        run_spec(sess, ids, 32)

        times = []
        accepts = []
        toks_per_step_list = []
        for _ in range(3):
            _, spec_t, ar, tps = run_spec_no_prefill(sess, ids, N)
            times.append(N / spec_t)
            accepts.append(ar)
            toks_per_step_list.append(tps)

        results[label] = {
            "toks_s":      float(np.median(times)),
            "accept":      float(np.mean(accepts)),
            "toks_per_step": float(np.mean(toks_per_step_list)),
        }

    print(f"\n--- Draft-vocab trimming ({cat}, {N} tokens) ---")
    hdr = f"{'variant':<18}  {'tok/s':>8}  {'accept':>8}  {'tok/step':>8}"
    print(hdr)
    print("-" * len(hdr))
    for label, r in results.items():
        print(f"{label:<18}  {r['toks_s']:>8.1f}  {r['accept']:>8.3f}  "
              f"{r['toks_per_step']:>8.3f}")

    keys = list(results.keys())
    if len(keys) == 2:
        speedup = results[keys[1]]["toks_s"] / results[keys[0]]["toks_s"]
        print(f"  trimmed / untrimmed speedup: {speedup:.3f}x")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s — %(message)s",
        stream=sys.stdout,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.5-0.8B")
    ap.add_argument("--n-tokens", type=int, default=N_TOKENS)
    ap.add_argument("--categories", nargs="*", default=CATEGORIES)
    ap.add_argument("--profile", action="store_true", help="Profile step timing")
    ap.add_argument("--trim", action="store_true", help="Benchmark vocab trimming")
    args = ap.parse_args()

    model_path = str(REPO / args.model) if not str(args.model).startswith("/") else args.model
    tok = AutoTokenizer.from_pretrained(model_path)

    sess_plain = _qie.Session(model_path, max_prefill_T=512, kv_capacity=KV_CAP)
    sess_spec  = _qie.Session(model_path, max_prefill_T=512, kv_capacity=KV_CAP)

    if not sess_spec.mtp_enabled:
        log.error("MTP not enabled — set QIE_MTP=1 and QIE_FAST=1")
        sys.exit(1)

    log.info("kv_bf16=%s  mtp_enabled=%s", sess_spec.kv_bf16, sess_spec.mtp_enabled)

    # ---- Two-sweep per-category benchmark with 20 s cooldown ----
    # Repeat twice so run-to-run variance (thermal throttling) is visible.
    # plain tok/s is reported per prompt so throttling can be spotted.
    all_sweeps: list[list[dict]] = []

    for sweep in range(2):
        print(f"\n{'='*70}")
        print(f"=== SWEEP {sweep + 1}/2 ===")
        print(f"{'='*70}")
        sweep_rows = []
        for ci, cat in enumerate(args.categories):
            if ci > 0:
                log.info("cooldown 20 s between categories ...")
                time.sleep(20)
            r = bench_category(tok, sess_plain, sess_spec, cat, args.n_tokens)
            sweep_rows.append(r)
            # Per-prompt plain tok/s inline so thermal droop is visible
            pp = "  ".join(f"{v:.0f}" for v in r["plain_toks_s_pp"])
            log.info(
                "sweep%d  %-18s  plain=[%s] tok/s  spec=%.1f tok/s  "
                "accept=%.3f  speedup=%.3fx  %%spec=%.0f%%",
                sweep + 1, cat, pp, r["spec_toks_s"],
                r["accept"], r["speedup"], r["pct_spec"] * 100,
            )

        # Print per-sweep table
        print(f"\n--- Per-category results (sweep {sweep + 1}/2) ---")
        hdr = (f"{'category':<18}  {'plain tok/s':>11}  {'spec tok/s':>10}  "
               f"{'accept':>8}  {'tok/step':>8}  {'speedup':>8}  {'%spec':>6}")
        print(hdr)
        print("-" * len(hdr))
        for r in sweep_rows:
            pp_min = min(r["plain_toks_s_pp"])
            pp_max = max(r["plain_toks_s_pp"])
            print(
                f"{r['cat']:<18}  {r['plain_toks_s']:>11.1f}  "
                f"{r['spec_toks_s']:>10.1f}  {r['accept']:>8.3f}  "
                f"{r['toks_per_step']:>8.3f}  {r['speedup']:>8.3f}x  "
                f"{r['pct_spec']*100:>5.0f}%"
                f"  [plain range: {pp_min:.0f}–{pp_max:.0f}]"
            )

        mean_speedup = float(np.mean([r["speedup"] for r in sweep_rows]))
        print(f"  mean speedup: {mean_speedup:.3f}x  (sweep {sweep + 1})")
        all_sweeps.append(sweep_rows)

    # ---- Cross-sweep summary ----
    if len(all_sweeps) == 2:
        print(f"\n--- Cross-sweep speedup variance (plain throttle check) ---")
        for ci, cat in enumerate(args.categories):
            sp1 = all_sweeps[0][ci]["speedup"]
            sp2 = all_sweeps[1][ci]["speedup"]
            pt1 = all_sweeps[0][ci]["plain_toks_s"]
            pt2 = all_sweeps[1][ci]["plain_toks_s"]
            print(f"  {cat:<18}  plain: {pt1:.1f} vs {pt2:.1f} tok/s  "
                  f"speedup: {sp1:.3f}x vs {sp2:.3f}x")

    if args.profile:
        profile_one_step(tok, sess_spec, model_path)

    if args.trim:
        for cat in ["code_gen", "json_output", "math_reasoning"]:
            bench_vocab_trim(tok, model_path, cat)


if __name__ == "__main__":
    main()
