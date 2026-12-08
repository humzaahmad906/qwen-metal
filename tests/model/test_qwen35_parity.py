"""
tests/model/test_qwen35_parity.py — teacher-forced parity gate for Qwen3.5-0.8B.

For each prompt in noise_floor.json the test:
  1. Tokenises with the HF tokenizer.
  2. Runs teacher-forced prefill through QIE (one forward per token using the
     previous token as input, so each step is an independent decode of T=1).
     This matches the measurement method used to build noise_floor.json.
  3. Collects per-step KL(QIE || HF), top-1 agreement, top-5 agreement.
  4. Asserts mean KL < noise_floor * GATE and top-1/top-5 >= noise_floor.

Gate factor: 10× on KL (generous; real diff should be < 2× numeric noise).

Skipped if:
  - _qie not built (PYTHONPATH=build not set).
  - Model dir absent (models/Qwen3.5-0.8B).
  - HF reference logits absent (tests/ref/data/logits/<prompt>.npy).
  - transformers / tokenizer not installed.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import numpy as np
import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODEL    = os.path.join(_REPO, "models", "Qwen3.5-0.8B")
_NF_FILE  = os.path.join(_REPO, "tests", "ref", "data", "noise_floor.json")
_LOG_DIR  = os.path.join(_REPO, "tests", "ref", "data", "logits")
_TOK_DIR  = os.path.join(_REPO, "tests", "ref", "data")

# ---------------------------------------------------------------------------
# Availability guards
# ---------------------------------------------------------------------------
try:
    import _qie
    _QIE_AVAILABLE = True
except ImportError:
    _QIE_AVAILABLE = False

_model_available = os.path.isdir(_MODEL)
_nf_available    = os.path.isfile(_NF_FILE)

skip_no_qie   = pytest.mark.skipif(not _QIE_AVAILABLE,   reason="build _qie first")
skip_no_model = pytest.mark.skipif(not _model_available, reason="model dir absent")
skip_no_nf    = pytest.mark.skipif(not _nf_available,    reason="noise_floor.json absent")

GATE_KL      = 10.0   # max(qie_kl) <= GATE_KL * noise_floor_kl
MIN_TOP1     = 1.0    # top-1 agreement must be perfect (noise_floor all = 1.0)
MIN_TOP5     = 1.0    # top-5 agreement must be perfect

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_noise_floor() -> dict[str, Any]:
    with open(_NF_FILE) as f:
        return json.load(f)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _kl_div(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    """KL(p || q) in nats.  p and q are raw logit arrays [V]."""
    p_sm = _softmax(p.astype(np.float64))
    q_sm = _softmax(q.astype(np.float64))
    return float(np.sum(p_sm * np.log((p_sm + eps) / (q_sm + eps))))


def _top1_agree(p: np.ndarray, q: np.ndarray) -> bool:
    return bool(np.argmax(p) == np.argmax(q))


def _top5_agree(p: np.ndarray, q: np.ndarray) -> bool:
    p5 = set(np.argsort(p)[-5:].tolist())
    q5 = set(np.argsort(q)[-5:].tolist())
    return len(p5 & q5) == 5


def _logit_path(prompt_key: str) -> str:
    return os.path.join(_LOG_DIR, f"{prompt_key}.npy")


def _tok_path(prompt_key: str) -> str:
    return os.path.join(_TOK_DIR, f"{prompt_key}_token_ids.npy")


def _hf_logits_available(prompt_key: str) -> bool:
    return os.path.isfile(_logit_path(prompt_key))


def _teacher_forced_logits(session: Any,
                            input_ids: np.ndarray) -> list[np.ndarray]:
    """Return per-step logit arrays using teacher-forcing (T=1 each step).

    Step 0: prefill first token, collect logits.
    Step i: decode token[i] (teacher label), collect logits.
    Returns len(input_ids) - 1 arrays, one per prediction step.
    """
    ids = input_ids.astype(np.int32).ravel()
    n = len(ids)
    if n < 2:
        return []

    logits_list: list[np.ndarray] = []

    logits = session.prefill(ids[:1])
    logits_list.append(logits.copy())

    for i in range(1, n - 1):
        logits = session.decode(int(ids[i]))
        logits_list.append(logits.copy())

    return logits_list


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def session():
    if not _QIE_AVAILABLE:
        pytest.skip("_qie not available")
    if not _model_available:
        pytest.skip("model not available")
    sess = _qie.Session(
        model_dir=_MODEL,
        max_prefill_T=8192,
        kv_capacity=8192,
    )
    return sess


@pytest.fixture(scope="module")
def noise_floor():
    if not _nf_available:
        pytest.skip("noise_floor.json absent")
    return _load_noise_floor()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

PROMPT_KEYS = [
    "short_chat", "code", "math", "chinese",
    "repeated_token", "long_2k", "tool_use", "continuation",
]


@skip_no_qie
@skip_no_model
@skip_no_nf
class TestQwen35Parity:

    @pytest.mark.parametrize("prompt_key", PROMPT_KEYS)
    def test_parity_vs_noise_floor(self, session, noise_floor, prompt_key):
        """Compare QIE logits against HF reference logits; gate against noise_floor.json."""
        nf = noise_floor.get(prompt_key)
        if nf is None:
            pytest.skip(f"prompt '{prompt_key}' absent from noise_floor.json")

        nf_kl    = nf["kl_fp32_bf16_mean"]
        nf_top1  = nf["top1_agree_fp32_bf16"]
        nf_top5  = nf["top5_agree_fp32_bf16"]

        # Load stored token ids
        tok_path = _tok_path(prompt_key)
        if not os.path.isfile(tok_path):
            pytest.skip(f"Token ids absent: {tok_path}")
        input_ids = np.load(tok_path).astype(np.int32).ravel()

        hf_path = _logit_path(prompt_key)
        if not os.path.isfile(hf_path):
            pytest.skip(f"HF reference logits absent: {hf_path}")

        hf_logits: np.ndarray = np.load(hf_path)  # [steps, V]
        logger.info("Prompt '%s': %d tokens, %d ref steps",
                    prompt_key, len(input_ids), len(hf_logits))

        session.reset()
        qie_logits = _teacher_forced_logits(session, input_ids)
        n_steps    = min(len(qie_logits), len(hf_logits))
        if n_steps == 0:
            pytest.skip("No teacher-forced steps (prompt too short?)")

        kl_vals: list[float]   = []
        top1_vals: list[float] = []
        top5_vals: list[float] = []
        for i in range(n_steps):
            q_l  = qie_logits[i]
            hf_l = hf_logits[i]
            kl_vals.append(_kl_div(q_l, hf_l))
            top1_vals.append(1.0 if _top1_agree(q_l, hf_l) else 0.0)
            top5_vals.append(1.0 if _top5_agree(q_l, hf_l) else 0.0)

        kl_mean   = float(np.mean(kl_vals))
        top1_mean = float(np.mean(top1_vals))
        top5_mean = float(np.mean(top5_vals))

        logger.info(
            "Prompt '%s': KL=%.3e (gate=%.3e), top1=%.3f, top5=%.3f",
            prompt_key, kl_mean, nf_kl * GATE_KL, top1_mean, top5_mean,
        )

        assert kl_mean <= nf_kl * GATE_KL, (
            f"{prompt_key}: KL {kl_mean:.3e} > {GATE_KL}x noise_floor {nf_kl:.3e}"
        )
        assert top1_mean >= MIN_TOP1, (
            f"{prompt_key}: top1 {top1_mean:.3f} < {MIN_TOP1}"
        )
        assert top5_mean >= MIN_TOP5, (
            f"{prompt_key}: top5 {top5_mean:.3f} < {MIN_TOP5}"
        )

    def test_reset_clears_state(self):
        """Reset then identical prefill must give identical logits (3 repetitions).

        Uses a fresh isolated session to avoid Metal command-buffer resource
        accumulation from other tests sharing the module-scoped session.
        """
        if not _QIE_AVAILABLE:
            pytest.skip("_qie not available")
        if not _model_available:
            pytest.skip("model not available")

        tok_path = _tok_path("short_chat")
        if not os.path.isfile(tok_path):
            pytest.skip(f"Token ids absent: {tok_path}")

        # Fresh session for this test only
        fresh = _qie.Session(_MODEL, max_prefill_T=128, kv_capacity=128)
        input_ids = np.load(tok_path).astype(np.int32).ravel()[:4]

        results = []
        for _ in range(3):
            fresh.reset()
            logits = fresh.prefill(input_ids)
            results.append(logits.copy())

        for i in range(1, len(results)):
            np.testing.assert_array_equal(
                results[0], results[i],
                err_msg=f"reset_clears_state: logits differ on run {i+1} vs run 1",
            )
