"""Quick M1a parity check: engine vs Hugging Face fp32 reference logits.

For each short reference prompt: teacher-forced decode logits (prefill 1 token, then
decode each next token), full-prompt prefill last-token logits, and chunked prefill
(chunk 8) vs one-chunk prefill. Gate per prompt: KL mean below that prompt's
HF bf16-vs-fp32 noise floor, top-1 = 100%, top-5 >= 99%.

Usage (from the repo root; QIE_FAST=0 selects the v0 reference kernels):
    PYTHONPATH=build .venv/bin/python scripts/check_parity.py
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

import _qie

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "ref" / "data"
MODEL = ROOT / "models" / "Qwen3.5-0.8B"
VOCAB = 248320
PROMPTS = ["short_chat", "code", "math", "chinese", "repeated_token", "tool_use", "continuation"]

log = logging.getLogger("parity")


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(p || q) per row; p is the HF reference."""
    lp, lq = log_softmax(p_logits), log_softmax(q_logits)
    return (np.exp(lp) * (lp - lq)).sum(-1)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    floors = json.loads((REF / "noise_floor.json").read_text())
    sess = _qie.Session(str(MODEL), max_prefill_T=2048, kv_capacity=4096)
    all_pass = True
    for key in PROMPTS:
        ids = np.load(REF / "fp32" / f"{key}_token_ids.npy").astype(np.int32).ravel()
        hf = np.load(REF / "fp32" / f"{key}_logits.npy").reshape(-1, VOCAB)

        sess.reset()
        ours = [sess.prefill(ids[:1]).copy()]
        for t in ids[1:]:
            ours.append(sess.decode(int(t)).copy())
        ours = np.stack(ours)[: len(hf)]

        k = kl(hf, ours)
        top1 = float((hf.argmax(-1) == ours.argmax(-1)).mean())
        t5h, t5o = np.argsort(-hf, -1)[:, :5], np.argsort(-ours, -1)[:, :5]
        top5 = float(np.mean([len(set(a) & set(b)) / 5 for a, b in zip(t5h, t5o)]))

        sess.reset()
        last = sess.prefill(ids)
        kl_prefill = float(kl(hf[-1:], last[None])[0])
        sess.reset()
        chunked = sess.prefill(ids, chunk_size=8)
        chunk_diff = float(np.abs(chunked - last).max())

        floor = floors[key]["kl_fp32_bf16_mean"]
        ok = bool(k.mean() < floor and top1 == 1.0 and top5 >= 0.99 and np.isfinite(ours).all())
        all_pass &= ok
        log.info("%-15s T=%3d  KLmean=%.2e KLmax=%.2e (floor %.2e)  top1=%.3f top5=%.3f  "
                 "prefillKL=%.2e  chunk8_maxdiff=%.2e  %s",
                 key, len(ids), k.mean(), k.max(), floor, top1, top5, kl_prefill, chunk_diff,
                 "PASS" if ok else "FAIL")
    log.info("M1a gate: %s", "PASS" if all_pass else "FAIL")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
