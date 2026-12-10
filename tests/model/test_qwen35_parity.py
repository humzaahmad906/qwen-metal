"""
tests/model/test_qwen35_parity.py — full parity gate for Qwen3.5-0.8B Metal engine.

Run with:
    PYTHONPATH=build .venv/bin/pytest tests/model/test_qwen35_parity.py -v

Reference data lives in tests/ref/data/fp32/:
  {key}_token_ids.npy          int32 [T]
  {key}_logits.npy             float32 [steps, V]  (teacher-forced / last-token)
  {key}_hidden_layer{n}.npy    float32 [T, D]      (HF FP32 per-slot hidden states)
  {key}_greedy32.npy           int32 [32]           (greedy token ids)

Tests FAIL (not skip) when reference files are absent so regressions are
visible immediately. Only the _qie import and model directory absence are
treated as hard preconditions (reported as errors, not test failures).

Required tests
--------------
1  test_layer_hidden_states          -- 25 slots, T=1 and full prefill
2  test_teacher_forced_gate          -- KL < noise_floor, top1=100%, top5>=99%
3  test_prefill_last_token_gate      -- full prefill last-token KL (incl. long_2k)
4  test_chunked_prefill_eq_full      -- chunk 8 and 128 == one-chunk (bitwise)
5  test_prefill_plus_decode_eq_tf    -- prefill+decode within 1e-3 of teacher forcing
6  test_greedy_32token               -- greedy 32-token output vs HF reference
7  test_determinism                  -- 20 identical calls bitwise-identical
8  test_reset_fresh                  -- reset + rerun == fresh session (bitwise)
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MODEL = os.path.join(_REPO, "models", "Qwen3.5-0.8B")
_FP32  = os.path.join(_REPO, "tests", "ref", "data", "fp32")
_NF    = os.path.join(_REPO, "tests", "ref", "data", "noise_floor.json")
_V     = 248320   # vocabulary size

# ---------------------------------------------------------------------------
# Hard preconditions — missing these is an ERROR, not a test failure
# ---------------------------------------------------------------------------
try:
    import _qie
except ImportError as _exc:
    pytest.exit(
        f"Cannot import _qie — build first and set PYTHONPATH=build\n{_exc}"
    )

if not os.path.isdir(_MODEL):
    pytest.exit(f"Model directory absent: {_MODEL}", returncode=2)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _logsoftmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def _kl(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(HF || engine) per row, both inputs shape [*, V]."""
    lp, lq = _logsoftmax(p_logits), _logsoftmax(q_logits)
    return (np.exp(lp) * (lp - lq)).sum(-1)


def _load(filename: str) -> np.ndarray:
    path = os.path.join(_FP32, filename)
    if not os.path.isfile(path):
        pytest.fail(f"Reference file missing: {path}")
    return np.load(path)


def _tf_logits(sess, ids: np.ndarray) -> np.ndarray:
    """Teacher-forced decode: returns [T, V] logits array.
    Prefills first token, then decodes remaining tokens using ground-truth ids.
    """
    ids = ids.astype(np.int32).ravel()
    out = [sess.prefill(ids[:1]).copy()]
    for tok in ids[1:]:
        out.append(sess.decode(int(tok)).copy())
    return np.stack(out)   # [T, V]


def _noise_floors() -> dict:
    if not os.path.isfile(_NF):
        pytest.fail(f"noise_floor.json missing: {_NF}")
    with open(_NF) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sess():
    return _qie.Session(_MODEL, max_prefill_T=2048, kv_capacity=4096)


@pytest.fixture(scope="module")
def noise_floor():
    return _noise_floors()


# ---------------------------------------------------------------------------
# 1. Per-layer hidden states (25 slots, T=1 and full prefill)
#
# capture_hidden_states(ids) -> list[ndarray shape (D,)] with 25 entries.
# Entry i = hidden state at slot i for the LAST token of the run.
# Reference: {key}_hidden_layer{i}.npy shape [T_ref, D]; compare row ref_row.
# ---------------------------------------------------------------------------

_HIDDEN_KEYS = [
    "short_chat", "code", "math", "chinese",
    "repeated_token", "tool_use", "continuation",
]
# Generous threshold: observed worst-case < 1.5e-04; regression guard at 5e-04.
_SLOT_TOL = 5e-4


@pytest.mark.parametrize("key", _HIDDEN_KEYS)
@pytest.mark.parametrize("mode", ["T=1", "full"])
def test_layer_hidden_states(sess, key, mode):
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()

    if mode == "T=1":
        run_ids = ids[:1]
        ref_row = 0
    else:
        run_ids = ids
        ref_row = len(ids) - 1

    sess.reset()
    slots = sess.capture_hidden_states(run_ids)
    assert len(slots) == 25, f"Expected 25 slots, got {len(slots)}"

    failures = []
    for i, h in enumerate(slots):
        ref_all = _load(f"{key}_hidden_layer{i}.npy").reshape(-1, 1024)
        ref_row_arr = ref_all[ref_row]
        h_arr = np.asarray(h).ravel()
        if not np.isfinite(h_arr).all():
            failures.append(f"slot {i}: non-finite values")
            continue
        maxabs = float(np.abs(h_arr - ref_row_arr).max())
        if maxabs > _SLOT_TOL:
            failures.append(f"slot {i}: maxabs={maxabs:.3e} > {_SLOT_TOL:.3e}")

    if failures:
        pytest.fail(f"{key} mode={mode} hidden state errors:\n" + "\n".join(failures))


# ---------------------------------------------------------------------------
# 2. Teacher-forced decode logit gate
#    KL < noise_floor, top1=100%, top5>=99%
#    Not run for long_2k (reference only has 1 position there).
# ---------------------------------------------------------------------------

_TF_KEYS = [
    "short_chat", "code", "math", "chinese",
    "repeated_token", "tool_use", "continuation",
]


@pytest.mark.parametrize("key", _TF_KEYS)
def test_teacher_forced_gate(sess, noise_floor, key):
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()
    hf  = _load(f"{key}_logits.npy").reshape(-1, _V)
    nf  = noise_floor[key]
    floor = nf["kl_fp32_bf16_mean"]

    sess.reset()
    ours = _tf_logits(sess, ids)[: len(hf)]

    kl_vals = _kl(hf, ours)
    kl_mean = float(kl_vals.mean())
    top1    = float((hf.argmax(-1) == ours.argmax(-1)).mean())
    t5h = np.argsort(-hf, axis=-1)[:, :5]
    t5o = np.argsort(-ours, axis=-1)[:, :5]
    top5 = float(np.mean([
        len(set(a.tolist()) & set(b.tolist())) / 5
        for a, b in zip(t5h, t5o)
    ]))

    logger.info("%s  KLmean=%.2e (floor %.2e)  top1=%.3f  top5=%.3f",
                key, kl_mean, floor, top1, top5)

    assert kl_mean < floor, \
        f"{key}: KL mean {kl_mean:.3e} >= noise floor {floor:.3e}"
    assert top1 == 1.0, \
        f"{key}: top-1 {top1:.4f} < 1.0"
    assert top5 >= 0.99, \
        f"{key}: top-5 {top5:.4f} < 0.99"


# ---------------------------------------------------------------------------
# 3. Full-prompt prefill last-token gate (includes long_2k)
#    prefill(all_ids) returns last-token logit vector shape (V,).
# ---------------------------------------------------------------------------

_PREFILL_KEYS = [
    "short_chat", "code", "math", "chinese",
    "repeated_token", "tool_use", "continuation", "long_2k",
]


@pytest.mark.parametrize("key", _PREFILL_KEYS)
def test_prefill_last_token_gate(sess, noise_floor, key):
    ids   = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()
    hf    = _load(f"{key}_logits.npy").reshape(-1, _V)
    floor = noise_floor[key]["kl_fp32_bf16_mean"]

    sess.reset()
    logit = sess.prefill(ids)   # shape (V,) — last token only

    kl_pf = float(_kl(hf[-1:], logit[None])[0])
    logger.info("%s  prefillKL=%.2e (floor=%.2e)", key, kl_pf, floor)
    assert kl_pf < floor, \
        f"{key}: prefill last-token KL {kl_pf:.3e} >= noise floor {floor:.3e}"


# ---------------------------------------------------------------------------
# 4. Chunked prefill == one-chunk prefill (bitwise identical last-token logit)
# ---------------------------------------------------------------------------

_CHUNK_KEYS = [
    "short_chat", "code", "math", "repeated_token", "continuation",
]


@pytest.mark.parametrize("chunk_size", [8, 128])
@pytest.mark.parametrize("key", _CHUNK_KEYS)
def test_chunked_prefill_eq_full(sess, key, chunk_size):
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()

    sess.reset()
    logits_full = sess.prefill(ids).copy()

    sess.reset()
    logits_chunk = sess.prefill(ids, chunk_size=chunk_size).copy()

    diff = float(np.abs(logits_full - logits_chunk).max())
    assert diff == 0.0, \
        f"{key} chunk_size={chunk_size}: last-token logit maxdiff={diff:.3e} (expected 0)"


# ---------------------------------------------------------------------------
# 5. Prefill + decode == teacher forcing (within 1e-3 raw logit diff)
#    Prefill uses GEMM (parallel); TF-decode uses GEMV (sequential).
#    Numerically close but NOT bitwise-identical due to different reduction order.
#    Observed max diff < 4e-5; tolerance set to 1e-3 (25x headroom).
# ---------------------------------------------------------------------------

_PTF_KEYS = ["short_chat", "code", "repeated_token"]
_PTF_TOL  = 1e-3


@pytest.mark.parametrize("key", _PTF_KEYS)
def test_prefill_plus_decode_eq_tf(sess, key):
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()
    n   = min(len(ids), 10)
    ids = ids[:n]

    # TF-decode: logit at position k = "after seeing ids[0..k]"
    sess.reset()
    tf_log = _tf_logits(sess, ids)   # [n, V]

    # Prefill first `split` tokens; decode the rest one-by-one.
    split = max(1, n // 2)
    sess.reset()
    pf_logit = sess.prefill(ids[:split]).copy()   # logit at pos (split-1)
    pd_logits = [pf_logit]
    for tok in ids[split:]:
        pd_logits.append(sess.decode(int(tok)).copy())
    pd_logits = np.stack(pd_logits)   # [n-split+1, V]

    # tf_log[split-1 : n] should match pd_logits
    diff = float(np.abs(pd_logits - tf_log[split - 1:]).max())
    logger.info("%s  prefill+decode vs TF maxdiff=%.2e (tol=%.2e)",
                key, diff, _PTF_TOL)
    assert diff < _PTF_TOL, \
        f"{key}: prefill+decode vs TF maxdiff {diff:.3e} >= {_PTF_TOL:.3e}"


# ---------------------------------------------------------------------------
# 6. Greedy 32-token output vs HF reference
# ---------------------------------------------------------------------------

_GREEDY_KEYS = [
    "short_chat", "code", "math", "chinese",
    "repeated_token", "tool_use", "continuation",
]


@pytest.mark.parametrize("key", _GREEDY_KEYS)
def test_greedy_32token(sess, key):
    ids   = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()
    ref32 = _load(f"{key}_greedy32.npy").astype(np.int32).ravel()
    n_gen = len(ref32)

    sess.reset()
    gen = sess.greedy(ids, n_gen)   # returns int32 ndarray [n_gen]
    gen_arr = np.asarray(gen, dtype=np.int32).ravel()

    mismatches = int((gen_arr != ref32[:len(gen_arr)]).sum())
    assert mismatches == 0, (
        f"{key}: greedy32 mismatches={mismatches}/{n_gen}\n"
        f"  got[:8]: {gen_arr[:8].tolist()}\n"
        f"  ref[:8]: {ref32[:8].tolist()}"
    )


# ---------------------------------------------------------------------------
# 7. Determinism: 20 identical prefill calls give bitwise-identical logits
# ---------------------------------------------------------------------------

def test_determinism(sess):
    key = "short_chat"
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()

    results = []
    for _ in range(20):
        sess.reset()
        results.append(sess.prefill(ids).copy())

    for i in range(1, 20):
        if not np.array_equal(results[0], results[i]):
            diff = float(np.abs(results[0] - results[i]).max())
            pytest.fail(
                f"Determinism: run {i + 1} differs from run 1 by max {diff:.3e}"
            )


# ---------------------------------------------------------------------------
# 8. Reset + rerun == fresh session (bitwise identical)
# ---------------------------------------------------------------------------

def test_reset_fresh():
    """Two independent session objects must give identical results to reset+rerun."""
    key = "short_chat"
    ids = _load(f"{key}_token_ids.npy").astype(np.int32).ravel()[:6]

    sess_a = _qie.Session(_MODEL, max_prefill_T=128, kv_capacity=128)
    sess_b = _qie.Session(_MODEL, max_prefill_T=128, kv_capacity=128)

    # Fresh session A
    sess_a.reset()
    logits_a = sess_a.prefill(ids).copy()

    # Poison session B with a different partial run, then reset
    sess_b.reset()
    _ = sess_b.prefill(ids[:3])   # dirty all state buffers
    sess_b.reset()
    logits_b = sess_b.prefill(ids).copy()

    diff = float(np.abs(logits_a - logits_b).max())
    assert diff == 0.0, \
        f"reset_fresh: logits differ by {diff:.3e} after reset"
