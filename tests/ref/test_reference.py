"""
pytest: validate np_qwen35 NumPy reference against HF fp32 reference data.

Checks:
  1. NumPy logits vs HF fp32 logits (max abs diff, top-1 agreement)
  2. Per-layer hidden states vs HF fp32
  3. Layer 0 (GDN) sub-op intermediates vs HF fp32
  4. Layer 3 (full attention) sub-op intermediates vs HF fp32
  5. NumPy prefill + incremental decode == NumPy full prefill (self-consistency)

Usage:
    (from the repo root)
    .venv/bin/pytest tests/ref -q
"""

import logging
from pathlib import Path

import numpy as np
import pytest

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "Qwen3.5-0.8B"
DATA_DIR = ROOT / "tests" / "ref" / "data"
FP32_DIR = DATA_DIR / "fp32"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_weights():
    """Load model weights once; cached at module level."""
    if not hasattr(_load_weights, "_cache"):
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from np_qwen35 import load_weights
        _load_weights._cache = load_weights(str(MODEL_DIR))
    return _load_weights._cache


def _get_config():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from np_qwen35 import ModelConfig
    return ModelConfig()


def _load_ref(name: str, suffix: str, dir_: Path = FP32_DIR) -> np.ndarray:
    """Load a reference .npy file."""
    path = dir_ / f"{name}_{suffix}.npy"
    if not path.exists():
        pytest.skip(f"Reference file not found: {path}")
    return np.load(str(path))


def _prompt_names():
    """Return list of prompt names that have reference data."""
    names = ["short_chat", "code", "math", "chinese",
             "repeated_token", "long_2k", "tool_use", "continuation"]
    available = []
    for n in names:
        if (FP32_DIR / f"{n}_logits.npy").exists():
            available.append(n)
    if not available:
        pytest.skip("No reference data found in " + str(FP32_DIR))
    return available


# ---------------------------------------------------------------------------
# 1. NumPy logits vs HF fp32
# ---------------------------------------------------------------------------

_SHORT_PROMPTS = [n for n in _prompt_names() if n != "long_2k"] if FP32_DIR.exists() else ["short_chat"]


@pytest.mark.parametrize("prompt_name", _SHORT_PROMPTS)
def test_np_logits_vs_hf_fp32(prompt_name):
    """NumPy logits must match HF fp32 logits: max_abs_diff < 1.0, top-1 agree = 100%.

    long_2k is excluded: 2000-token pure-NumPy forward is too slow for pytest and
    the reference stores only the last token (1, V) while NumPy returns (2000, V).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from np_qwen35 import forward, ModelConfig

    # token_ids are saved to the root DATA_DIR (shared between fp32/bf16)
    token_ids = _load_ref(prompt_name, "token_ids", dir_=DATA_DIR).astype(np.int64)
    ref_logits = _load_ref(prompt_name, "logits")   # [T, V]  float32

    weights = _load_weights()
    config = ModelConfig()
    input_ids = token_ids[np.newaxis, :]   # [1, T]

    result = forward(input_ids, weights, config)
    np_logits = result["logits"][0]   # [T, V]

    # ref may cover fewer positions than np_logits (truncated long prompts)
    n_ref = ref_logits.shape[0]
    if np_logits.shape[0] > n_ref:
        np_logits = np_logits[-n_ref:]

    max_abs = float(np.max(np.abs(np_logits - ref_logits)))
    top1_np = np.argmax(np_logits, axis=-1)
    top1_hf = np.argmax(ref_logits, axis=-1)
    top1_agree = float(np.mean(top1_np == top1_hf))

    logger.info("[%s] max_abs_diff=%.4e top1_agree=%.4f", prompt_name, max_abs, top1_agree)

    assert max_abs < 1.0, f"[{prompt_name}] max abs logit diff {max_abs:.4e} >= 1.0"
    assert top1_agree == 1.0, (
        f"[{prompt_name}] top-1 agreement {top1_agree:.4f} < 1.0; "
        f"first mismatch at pos {int(np.argwhere(top1_np != top1_hf)[0])}"
    )


# ---------------------------------------------------------------------------
# 2. Per-layer hidden states vs HF fp32
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prompt_name", _prompt_names()[:2] if FP32_DIR.exists() else ["short_chat"])
def test_np_hidden_states_vs_hf_fp32(prompt_name):
    """NumPy hidden states per layer must closely match HF fp32."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from np_qwen35 import forward, ModelConfig

    token_ids = _load_ref(prompt_name, "token_ids", dir_=DATA_DIR).astype(np.int64)
    weights = _load_weights()
    config = ModelConfig()
    input_ids = token_ids[np.newaxis, :]

    result = forward(input_ids, weights, config, capture_layer_outputs=True)
    np_hidden = result["hidden_states"]   # list of [1, T, 1024], length = 25 (embed + 24 layers)

    max_diffs = []
    for layer_idx in range(25):   # 0 = embedding output, 1-24 = after layers 0-23
        ref_path = FP32_DIR / f"{prompt_name}_hidden_layer{layer_idx}.npy"
        if not ref_path.exists():
            continue
        ref_hs = np.load(str(ref_path))   # [T, 1024]
        np_hs = np_hidden[layer_idx][0]    # [T, 1024]
        diff = float(np.max(np.abs(np_hs - ref_hs)))
        max_diffs.append(diff)
        logger.debug("  layer %d max_abs=%.4e", layer_idx, diff)

    if not max_diffs:
        pytest.skip("No hidden-state reference files found")

    overall_max = max(max_diffs)
    # Allow larger tolerance for hidden states due to fp32 accumulation differences
    assert overall_max < 0.1, (
        f"[{prompt_name}] hidden state max abs diff {overall_max:.4e} >= 0.1"
    )


# ---------------------------------------------------------------------------
# 3. Layer 0 (GDN) sub-op intermediates
# ---------------------------------------------------------------------------

def test_layer0_intermediates(prompt_name=None):
    """NumPy layer-0 GDN intermediates vs HF fp32 hooks."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from np_qwen35 import forward, ModelConfig

    names = _prompt_names()
    if not names:
        pytest.skip("No reference data")
    prompt_name = names[0]

    token_ids = _load_ref(prompt_name, "token_ids", dir_=DATA_DIR).astype(np.int64)
    weights = _load_weights()
    config = ModelConfig()
    input_ids = token_ids[np.newaxis, :]

    result = forward(input_ids, weights, config,
                     capture_layer0_intermediates=True)
    l0 = result.get("layer0_intermediates")
    if l0 is None:
        pytest.skip("layer0 intermediates not captured")

    int_dir = FP32_DIR / "intermediates"
    checked = 0
    for key in ["layer0_input_norm_out", "layer0_in_proj_qkv_out",
                "layer0_conv1d_out", "layer0_gated_norm_out", "layer0_out_proj_out"]:
        ref_path = int_dir / f"{prompt_name}_{key}.npy"
        if not ref_path.exists():
            continue
        ref = np.load(str(ref_path))   # [T, D] (HF hook output, batch dim removed)

        # Map to our intermediate names
        np_key_map = {
            "layer0_input_norm_out": "normed_input",
            "layer0_in_proj_qkv_out": "mixed_qkv_before_conv",
            "layer0_conv1d_out": "conv_out",
            "layer0_gated_norm_out": "gated_norm_out",
            "layer0_out_proj_out": "attn_out",
        }
        np_key = np_key_map.get(key)
        if np_key not in l0:
            continue

        np_val = l0[np_key]
        if np_val.ndim == 3:
            np_val = np_val[0]   # remove batch dim → [T, D]

        # Handle shape mismatches where the data is equivalent but memory layout differs
        # e.g. gated_norm_out: (T, Hv*Dv) vs ref (T*Hv, Dv)
        if np_val.shape != ref.shape and np_val.size == ref.size:
            np_val = np_val.reshape(ref.shape)
        elif np_val.shape != ref.shape:
            logger.warning("[layer0] %s shape mismatch %s vs %s, skipping", key, np_val.shape, ref.shape)
            continue

        diff = float(np.max(np.abs(np_val.astype(np.float32) - ref)))
        logger.info("[layer0] %s max_abs=%.4e", key, diff)
        assert diff < 0.1, f"Layer 0 {key}: max_abs {diff:.4e} >= 0.1"
        checked += 1

    if checked == 0:
        pytest.skip("No layer-0 intermediate reference files found")


# ---------------------------------------------------------------------------
# 4. Layer 3 (full attention) sub-op intermediates
# ---------------------------------------------------------------------------

def test_layer3_intermediates():
    """NumPy layer-3 full-attention intermediates vs HF fp32 hooks."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from np_qwen35 import forward, ModelConfig

    names = _prompt_names()
    if not names:
        pytest.skip("No reference data")
    prompt_name = names[0]

    token_ids = _load_ref(prompt_name, "token_ids", dir_=DATA_DIR).astype(np.int64)
    weights = _load_weights()
    config = ModelConfig()
    input_ids = token_ids[np.newaxis, :]

    result = forward(input_ids, weights, config,
                     capture_layer3_intermediates=True)
    l3 = result.get("layer3_intermediates")
    if l3 is None:
        pytest.skip("layer3 intermediates not captured")

    int_dir = FP32_DIR / "intermediates"
    checked = 0
    for key in ["layer3_input_norm_out", "layer3_q_proj_out", "layer3_k_proj_out",
                "layer3_q_norm_out", "layer3_o_proj_out"]:
        ref_path = int_dir / f"{prompt_name}_{key}.npy"
        if not ref_path.exists():
            continue
        ref = np.load(str(ref_path))

        np_key_map = {
            "layer3_input_norm_out": "normed_input",
            "layer3_q_proj_out": None,   # raw q_proj output not easily captured
            "layer3_k_proj_out": None,
            "layer3_q_norm_out": None,
            "layer3_o_proj_out": "attn_out",
        }
        np_key = np_key_map.get(key)
        if np_key is None or np_key not in l3:
            continue

        np_val = l3[np_key]
        if np_val.ndim == 3:
            np_val = np_val[0]

        diff = float(np.max(np.abs(np_val.astype(np.float32) - ref)))
        logger.info("[layer3] %s max_abs=%.4e", key, diff)
        assert diff < 0.1, f"Layer 3 {key}: max_abs {diff:.4e} >= 0.1"
        checked += 1

    if checked == 0:
        pytest.skip("No layer-3 intermediate reference files found")


# ---------------------------------------------------------------------------
# 5. Self-consistency: prefill + incremental decode == full prefill
# ---------------------------------------------------------------------------

def test_incremental_decode_matches_full_prefill():
    """NumPy: prefill_logits + decode step must equal one-shot full prefill on extended input."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from np_qwen35 import forward, ModelConfig

    names = _prompt_names()
    if not names:
        pytest.skip("No reference data")
    prompt_name = names[0]

    token_ids = _load_ref(prompt_name, "token_ids", dir_=DATA_DIR).astype(np.int64)
    # Use a short slice for speed
    short_ids = token_ids[:min(32, len(token_ids))]
    weights = _load_weights()
    config = ModelConfig()

    # --- Full prefill on [prompt + 1 extra token] ---
    # Pick the greedy next token from full-prompt prefill
    result_full = forward(short_ids[np.newaxis, :], weights, config)
    next_tok = int(np.argmax(result_full["logits"][0, -1, :]))
    extended_ids = np.concatenate([short_ids, [next_tok]])[np.newaxis, :]
    result_extended = forward(extended_ids, weights, config)
    ref_logits_last = result_extended["logits"][0, -1, :]  # logits at extended last position

    # --- Incremental: prefill, then single decode step ---
    from np_qwen35 import ForwardCache
    cache = ForwardCache()
    result_prefill = forward(short_ids[np.newaxis, :], weights, config, cache=cache)
    cache = result_prefill["cache"]

    next_tok_prefill = int(np.argmax(result_prefill["logits"][0, -1, :]))
    assert next_tok_prefill == next_tok, (
        f"First greedy token differs between full ({next_tok}) and prefill ({next_tok_prefill})"
    )

    decode_input = np.array([[next_tok]], dtype=np.int64)
    result_decode = forward(decode_input, weights, config, cache=cache)
    inc_logits_last = result_decode["logits"][0, 0, :]

    # Allow reasonable tolerance: the incremental path should give same top-1
    top1_ref = int(np.argmax(ref_logits_last))
    top1_inc = int(np.argmax(inc_logits_last))

    max_diff = float(np.max(np.abs(ref_logits_last - inc_logits_last)))
    logger.info("Self-consistency: max_abs=%.4e, top1 ref=%d inc=%d", max_diff, top1_ref, top1_inc)

    # Top-1 must agree; logit diff < 1.0 (fp32 accumulation differences are acceptable)
    assert top1_ref == top1_inc, (
        f"Incremental decode top-1 ({top1_inc}) != full prefill top-1 ({top1_ref})"
    )
    assert max_diff < 1.0, (
        f"Incremental decode logit diff {max_diff:.4e} >= 1.0"
    )


# ---------------------------------------------------------------------------
# 6. Noise floor check (informational — warns but does not fail)
# ---------------------------------------------------------------------------

def test_noise_floor_json_exists():
    """Verify noise_floor.json was written and has expected structure."""
    import json
    path = DATA_DIR / "noise_floor.json"
    if not path.exists():
        pytest.skip("noise_floor.json not yet generated; run dump_reference.py first")

    with open(str(path)) as f:
        nf = json.load(f)

    assert len(nf) > 0, "noise_floor.json is empty"

    for name, metrics in nf.items():
        assert "kl_fp32_bf16_mean" in metrics
        assert "top1_agree_fp32_bf16" in metrics
        logger.info("[noise_floor] %s: KL_mean=%.4e, top1=%.4f",
                    name, metrics["kl_fp32_bf16_mean"], metrics["top1_agree_fp32_bf16"])
        # bf16 top-1 should agree with fp32 > 95% of positions
        assert metrics["top1_agree_fp32_bf16"] > 0.95, (
            f"fp32/bf16 top-1 agreement for {name}: "
            f"{metrics['top1_agree_fp32_bf16']:.4f} < 0.95"
        )
