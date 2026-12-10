"""
tests/model/test_mtp.py — Exactness tests for MTP speculative decoding.

Verifies spec_greedy (MTP k=1) produces token-for-token identical output to
plain greedy on all 7 reference prompts.

For greedy (argmax) decoding, backbone verify T=2 is an exact check: if
draft == t_N then [t_N, t_{N+1}] is exactly what plain greedy would have
produced, so the output sequence is identical to plain greedy regardless of
acceptance rate.

Run with:
    PYTHONPATH=build QIE_FAST=1 QIE_MTP=1 \\
        .venv/bin/pytest tests/model/test_mtp.py -v

Both KV modes (fp32, bf16) are tested when QIE_KV_BF16=1 is set; the default
run only tests fp32 KV.  MTP weights are required; the module forces QIE_MTP=1
and QIE_FAST=1 and fails (not skips) if the session cannot load them.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths / preconditions
# ---------------------------------------------------------------------------
_REPO  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODEL = os.path.join(_REPO, "models", "Qwen3.5-0.8B")
_FP32  = os.path.join(_REPO, "tests", "ref", "data", "fp32")

try:
    import _qie
except ImportError as _exc:
    pytest.exit(
        f"Cannot import _qie — build first and set PYTHONPATH=build\n{_exc}"
    )

if not os.path.isdir(_MODEL):
    pytest.exit(f"Model directory absent: {_MODEL}", returncode=2)

# Force MTP + fast path so every test in this module exercises the real code
# paths.  setdefault leaves the value alone if the caller already set it.
os.environ.setdefault("QIE_FAST", "1")
os.environ.setdefault("QIE_MTP",  "1")

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sess_plain():
    """Plain fast-path greedy session (no MTP)."""
    # QIE_FAST is controlled by env var at Session construction.
    return _qie.Session(_MODEL, max_prefill_T=512, kv_capacity=512)


@pytest.fixture(scope="module")
def sess_mtp():
    """Fast-path session with MTP loaded."""
    s = _qie.Session(_MODEL, max_prefill_T=512, kv_capacity=512)
    if not s.mtp_enabled:
        pytest.fail(
            "MTP not loaded — model directory may be missing MTP weights. "
            "QIE_MTP=1 and QIE_FAST=1 are set by this module; if mtp_enabled "
            "is still False, the weight files are absent or the build is stale."
        )
    return s


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(filename: str) -> np.ndarray:
    path = os.path.join(_FP32, filename)
    if not os.path.isfile(path):
        pytest.fail(f"Reference file missing: {path}")
    return np.load(path)


_KEYS = [
    "short_chat", "code", "math", "chinese",
    "repeated_token", "tool_use", "continuation",
]

# Number of tokens to generate in exactness tests.
# Must fit in kv_capacity=512 minus max prompt length (~30 tokens).
_N_GEN = 32


# ---------------------------------------------------------------------------
# 1. spec_greedy == plain greedy (token-for-token)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", _KEYS)
def test_spec_greedy_eq_plain(sess_plain, sess_mtp, key):
    """spec_greedy output must be token-for-token identical to plain greedy."""
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()

    # Plain greedy
    sess_plain.reset()
    plain_toks = np.asarray(sess_plain.greedy(ids, _N_GEN), dtype=np.int32).ravel()

    # MTP spec_greedy
    sess_mtp.reset()
    sess_mtp.mtp_reset()
    spec_toks = np.asarray(sess_mtp.spec_greedy(ids, _N_GEN), dtype=np.int32).ravel()

    n = min(len(plain_toks), len(spec_toks), _N_GEN)
    mismatches = int((plain_toks[:n] != spec_toks[:n]).sum())

    logger.info(
        "%s  plain=%s  spec=%s  mismatches=%d/%d",
        key, plain_toks[:8].tolist(), spec_toks[:8].tolist(), mismatches, n,
    )

    assert mismatches == 0, (
        f"{key}: spec_greedy mismatches {mismatches}/{n}\n"
        f"  plain[:8]: {plain_toks[:8].tolist()}\n"
        f"  spec[:8]:  {spec_toks[:8].tolist()}"
    )


# ---------------------------------------------------------------------------
# 2. spec_greedy == HF greedy32 reference (output quality gate)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", _KEYS)
def test_spec_greedy_eq_hf_ref(sess_mtp, key):
    """spec_greedy must match the HF fp32 greedy32 reference."""
    ids   = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()
    ref32 = _load(f"{key}_greedy32.npy").astype(np.int32).ravel()
    n_gen = min(len(ref32), _N_GEN)

    sess_mtp.reset()
    sess_mtp.mtp_reset()
    spec_toks = np.asarray(sess_mtp.spec_greedy(ids, n_gen), dtype=np.int32).ravel()

    n = min(len(spec_toks), n_gen)
    mismatches = int((spec_toks[:n] != ref32[:n]).sum())

    logger.info(
        "%s  spec[:8]=%s  ref[:8]=%s  mismatches=%d/%d",
        key, spec_toks[:8].tolist(), ref32[:n_gen][:8].tolist(), mismatches, n,
    )

    assert mismatches == 0, (
        f"{key}: spec_greedy vs HF ref mismatches {mismatches}/{n}\n"
        f"  spec[:8]: {spec_toks[:8].tolist()}\n"
        f"  ref[:8]:  {ref32[:n_gen][:8].tolist()}"
    )


# ---------------------------------------------------------------------------
# 3. Determinism: two spec_greedy runs on the same prompt are identical
# ---------------------------------------------------------------------------

def test_spec_greedy_determinism(sess_mtp):
    """Two spec_greedy runs on the same prompt must produce identical tokens."""
    key = "short_chat"
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()

    results = []
    for _ in range(3):
        sess_mtp.reset()
        sess_mtp.mtp_reset()
        results.append(
            np.asarray(sess_mtp.spec_greedy(ids, _N_GEN), dtype=np.int32).ravel().copy()
        )

    for i in range(1, len(results)):
        mismatches = int((results[0] != results[i]).sum())
        assert mismatches == 0, (
            f"spec_greedy determinism: run {i+1} differs from run 1 by "
            f"{mismatches}/{_N_GEN} tokens"
        )
