"""
Dump HF Qwen3.5 reference data for Metal inference engine testing.

Runs a fixed deterministic prompt set through HF Qwen3.5-0.8B in both fp32
and bf16, saving:
  - Token IDs
  - Hidden states after embeddings and after each decoder layer
  - Final logits (fp32 storage)
  - Per-sub-op intermediates for layer 0 (GDN) and layer 3 (full attention)
  - GDN recurrent + conv states and KV cache after prefill
  - 32-token greedy continuation per prompt
  - noise_floor.json: KL divergence and agreement metrics fp32 vs bf16

Output: tests/ref/data/   (all tensors stored as safetensors, json for metadata)
Total target: < 2 GB.

Usage:
    .venv/bin/python scripts/dump_reference.py   (from the repo root)
"""

import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("dump_reference")

# ---- Deterministic seeds ------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Qwen3.5-0.8B"
OUT_DIR = ROOT / "tests" / "ref" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"  # MPS has non-determinism; CPU is ground truth

# ---- Prompt set ---------------------------------------------------------
# 8 prompts: short chat, code, math, Chinese, repeated-token, long ~2000 tok,
# tool-use pattern, continuation test.
PROMPTS_RAW = [
    # 0: short chat via chat template
    {"name": "short_chat", "use_template": True,
     "content": "Hello! Who are you?"},
    # 1: code
    {"name": "code", "use_template": True,
     "content": "Write a Python function that computes the nth Fibonacci number using memoization."},
    # 2: math
    {"name": "math", "use_template": True,
     "content": "Solve: integrate x^2 * sin(x) dx from 0 to pi"},
    # 3: Chinese
    {"name": "chinese", "use_template": True,
     "content": "你好，请用中文介绍一下量子计算的基本原理。"},
    # 4: repeated-token (stress test for GDN state)
    {"name": "repeated_token", "use_template": False,
     "raw": "the the the the the the the the the the the the the the the the the the the the"},
    # 5: long deterministic (~2000 tokens) — built from fixed text pattern
    {"name": "long_2k", "use_template": False, "build_long": True},
    # 6: tool-use / structured
    {"name": "tool_use", "use_template": True,
     "content": "What is the weather in Paris? Use available tools."},
    # 7: continuation test with known prefix
    {"name": "continuation", "use_template": False,
     "raw": "The quick brown fox jumps over the lazy dog. Once upon a time"},
]

LONG_SEED_TEXT = (
    "The study of artificial neural networks began in the 1940s when McCulloch and Pitts proposed "
    "a simplified model of a neuron. These early models inspired decades of research into machine "
    "learning. In 1986, Rumelhart, Hinton, and Williams popularized backpropagation, enabling "
    "multi-layer networks to learn complex functions. The transformer architecture, introduced in "
    "Attention Is All You Need in 2017, fundamentally changed natural language processing by "
    "replacing recurrent connections with self-attention mechanisms. Modern large language models "
    "are trained on trillions of tokens and contain billions of parameters. "
)


def build_long_prompt(tokenizer, target_tokens: int = 2000) -> str:
    """Build a deterministic ~2000-token prompt from repeated seed text."""
    text = LONG_SEED_TEXT
    while True:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= target_tokens:
            # Truncate to exactly target_tokens
            ids = ids[:target_tokens]
            return tokenizer.decode(ids)
        text = text + LONG_SEED_TEXT


def build_prompts(tokenizer) -> list:
    """Return list of dicts with 'name' and 'input_ids' (list of ints)."""
    prompts = []
    for spec in PROMPTS_RAW:
        if spec.get("build_long"):
            text = build_long_prompt(tokenizer, target_tokens=2000)
            ids = tokenizer.encode(text, add_special_tokens=True)
        elif spec.get("use_template"):
            msgs = [{"role": "user", "content": spec["content"]}]
            result = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True
            )
            # transformers>=5.0 returns BatchEncoding (dict-like); extract input_ids
            if hasattr(result, "__getitem__") and "input_ids" in result:
                ids = result["input_ids"]
                if not isinstance(ids, list):
                    ids = list(ids)
            elif isinstance(result, (list, tuple)):
                ids = list(result)
            else:
                ids = result
        else:
            ids = tokenizer.encode(spec["raw"], add_special_tokens=True)
        prompts.append({"name": spec["name"], "input_ids": ids})
        logger.info("Prompt '%s': %d tokens", spec["name"], len(ids))
    return prompts


# ---- Hook infrastructure ------------------------------------------------

class IntermediateCapture:
    """Captures named intermediate tensors via forward hooks."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self._handles = []

    def register(self, module: torch.nn.Module, name: str):
        def _hook(mod, inp, out):
            if isinstance(out, torch.Tensor):
                self.tensors[name] = out.detach().float().cpu()
            elif isinstance(out, (tuple, list)) and isinstance(out[0], torch.Tensor):
                self.tensors[name] = out[0].detach().float().cpu()
        h = module.register_forward_hook(_hook)
        self._handles.append(h)

    def clear(self):
        self.tensors.clear()

    def remove_all(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def save_tensor(tensor: torch.Tensor, path: Path):
    """Save a single tensor as a .safetensors file."""
    from safetensors.torch import save_file
    # Ensure fp32 for storage
    t = tensor.detach().float().contiguous()
    save_file({"tensor": t}, str(path))


def save_numpy(arr: np.ndarray, path: Path):
    """Save a numpy array as npy."""
    np.save(str(path), arr.astype(np.float32))


def _t2np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


# ---- Main reference generation ------------------------------------------

def run_hf_model(model, tokenizer, prompts: list, dtype: torch.dtype, tag: str):
    """Run HF model on all prompts, save intermediates.

    tag: 'fp32' or 'bf16'
    Strategy: only capture hooks and greedy for short prompts (< 200 tokens).
    Long prompts (long_2k) get logits + hidden states only (no hooks, no greedy).
    """
    logger.info("=== Running HF model [%s] ===", tag)
    model.eval()
    out_dir = OUT_DIR / tag
    out_dir.mkdir(exist_ok=True)

    all_logits = {}       # name → np.ndarray [T, V]
    all_greedy = {}       # name → list of int (32 new tokens)
    all_hidden = {}       # name → list of np [T, 1024] per layer

    with torch.no_grad():
        for prompt in prompts:
            name = prompt["name"]
            ids = prompt["input_ids"]
            is_long = len(ids) > 200   # long_2k has 2000 tokens

            # Resume: skip prompts whose logits file already exists and is valid (>1 KB)
            logits_path = out_dir / f"{name}_logits.npy"
            if logits_path.exists() and logits_path.stat().st_size > 1024:
                logger.info("[%s] Skipping '%s' (already saved)", tag, name)
                # Still load from disk so compute_noise_floor sees all prompts
                all_logits[name] = np.load(str(logits_path))
                greedy_path = out_dir / f"{name}_greedy32.npy"
                if greedy_path.exists():
                    all_greedy[name] = list(np.load(str(greedy_path)).astype(int))
                continue

            logger.info("[%s] Processing prompt '%s' (%d tokens, long=%s)",
                        tag, name, len(ids), is_long)

            input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)

            # --- Full forward (all layers) with output_hidden_states ---
            # For long prompts, skip output_hidden_states to save memory + time
            out = model(
                input_ids=input_ids,
                output_hidden_states=not is_long,
                use_cache=False,
            )
            # For long prompts, save only the last token's logits (~1 MB not ~1.9 GB)
            if is_long:
                logits_fp32 = out.logits[0, -1:].float().cpu().numpy()   # [1, V]
            else:
                logits_fp32 = out.logits[0].float().cpu().numpy()   # [T, V]

            all_logits[name] = logits_fp32

            # Save logits as float32
            np.save(str(out_dir / f"{name}_logits.npy"), logits_fp32.astype(np.float32))
            # Save token_ids per-dtype subdir for test discoverability
            np.save(str(out_dir / f"{name}_token_ids.npy"), np.array(ids, dtype=np.int32))

            if not is_long and out.hidden_states is not None:
                hidden_states = [hs[0].float().cpu().numpy() for hs in out.hidden_states]
                all_hidden[name] = hidden_states
                # Save hidden states: embed + 24 layers
                for layer_idx, hs in enumerate(hidden_states):
                    np.save(str(out_dir / f"{name}_hidden_layer{layer_idx}.npy"),
                            hs.astype(np.float32))

            # --- Layer 0 (GDN) sub-op intermediates: only first prompt ---
            if name == prompts[0]["name"]:
                _save_layer0_intermediates(model, tokenizer, ids, out_dir, name, dtype)

            # --- Layer 3 (full attention) sub-op intermediates: only first prompt ---
            if name == prompts[0]["name"]:
                _save_layer3_intermediates(model, tokenizer, ids, out_dir, name, dtype)

            # --- Greedy decode: 32 new tokens (skip for long prompts) ---
            if not is_long:
                greedy_ids = _greedy_decode(model, ids, n=32)
                all_greedy[name] = greedy_ids
                np.save(str(out_dir / f"{name}_greedy32.npy"),
                        np.array(greedy_ids, dtype=np.int32))
                logger.info("[%s] '%s': logits shape %s, greedy tokens %s",
                            tag, name, logits_fp32.shape, greedy_ids[:5])
            else:
                logger.info("[%s] '%s': logits shape %s (long prompt, skipped greedy)",
                            tag, name, logits_fp32.shape)

    return all_logits, all_greedy, all_hidden


def _save_layer0_intermediates(model, tokenizer, ids, out_dir, name, dtype):
    """Capture and save per-sub-op intermediates for layer 0 (GDN).

    We use forward hooks on the GDN sub-modules.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        Qwen3_5RMSNorm,
        Qwen3_5RMSNormGated,
    )

    cap = IntermediateCapture()
    text_model = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    layer0 = text_model.layers[0]
    gdn = layer0.linear_attn

    cap.register(layer0.input_layernorm, "layer0_input_norm_out")
    cap.register(gdn.in_proj_qkv, "layer0_in_proj_qkv_out")
    cap.register(gdn.in_proj_z, "layer0_in_proj_z_out")
    cap.register(gdn.in_proj_b, "layer0_in_proj_b_out")
    cap.register(gdn.in_proj_a, "layer0_in_proj_a_out")
    cap.register(gdn.conv1d, "layer0_conv1d_out")
    cap.register(gdn.norm, "layer0_gated_norm_out")
    cap.register(gdn.out_proj, "layer0_out_proj_out")
    cap.register(layer0.mlp, "layer0_mlp_out")

    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        model(input_ids=input_ids, use_cache=False)

    pdir = out_dir / "intermediates"
    pdir.mkdir(exist_ok=True)
    for key, tensor in cap.tensors.items():
        np.save(str(pdir / f"{name}_{key}.npy"), tensor.numpy().astype(np.float32))

    cap.remove_all()


def _save_layer3_intermediates(model, tokenizer, ids, out_dir, name, dtype):
    """Capture per-sub-op intermediates for layer 3 (full attention)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5Attention,
        Qwen3_5RMSNorm,
    )

    cap = IntermediateCapture()
    text_model = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    layer3 = text_model.layers[3]
    attn = layer3.self_attn

    cap.register(layer3.input_layernorm, "layer3_input_norm_out")
    cap.register(attn.q_proj, "layer3_q_proj_out")
    cap.register(attn.k_proj, "layer3_k_proj_out")
    cap.register(attn.v_proj, "layer3_v_proj_out")
    cap.register(attn.q_norm, "layer3_q_norm_out")
    cap.register(attn.k_norm, "layer3_k_norm_out")
    cap.register(attn.o_proj, "layer3_o_proj_out")
    cap.register(layer3.mlp, "layer3_mlp_out")

    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        model(input_ids=input_ids, use_cache=False)

    pdir = out_dir / "intermediates"
    pdir.mkdir(exist_ok=True)
    for key, tensor in cap.tensors.items():
        np.save(str(pdir / f"{name}_{key}.npy"), tensor.numpy().astype(np.float32))

    cap.remove_all()


def _greedy_decode(model, prompt_ids: list, n: int = 32) -> list:
    """Greedy decode n tokens after the prompt using cache."""
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    generated = []
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        # transformers>=5.27 uses 'cache' attribute; fall back to past_key_values
        past = getattr(out, 'cache', None) or getattr(out, 'past_key_values', None)
        next_tok = int(out.logits[0, -1, :].argmax())
        generated.append(next_tok)

        for _ in range(n - 1):
            cur = torch.tensor([[next_tok]], dtype=torch.long, device=DEVICE)
            # Try new 'cache' kwarg first, fall back to 'past_key_values'
            try:
                out = model(input_ids=cur, cache=past, use_cache=True)
            except TypeError:
                out = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = getattr(out, 'cache', None) or getattr(out, 'past_key_values', None)
            next_tok = int(out.logits[0, -1, :].argmax())
            generated.append(next_tok)
    return generated


def compute_noise_floor(
    fp32_logits: dict, bf16_logits: dict, fp32_greedy: dict, bf16_greedy: dict
) -> dict:
    """Compute fp32 vs bf16 noise floor metrics.

    Returns dict suitable for noise_floor.json.
    """
    results = {}
    # Only compute for prompts present in both fp32 and bf16
    for name in fp32_logits:
        if name not in bf16_logits:
            continue
        lp32 = fp32_logits[name]  # [T, V]
        lp16 = bf16_logits[name]  # [T, V]
        T, V = lp32.shape

        # Softmax to get probs in fp64 for accuracy
        def softmax_fp64(x):
            x = x.astype(np.float64)
            x = x - x.max(axis=-1, keepdims=True)
            e = np.exp(x)
            return e / e.sum(axis=-1, keepdims=True)

        p32 = softmax_fp64(lp32)   # [T, V]
        p16 = softmax_fp64(lp16)

        # KL divergence: KL(fp32 || bf16) per position
        kl = np.sum(p32 * (np.log(p32 + 1e-30) - np.log(p16 + 1e-30)), axis=-1)  # [T]

        # Top-1 agreement
        top1_fp32 = np.argmax(lp32, axis=-1)
        top1_bf16 = np.argmax(lp16, axis=-1)
        top1_agree = float(np.mean(top1_fp32 == top1_bf16))

        # Top-5 agreement (true if fp32 top-1 is in bf16 top-5)
        top5_bf16 = np.argsort(lp16, axis=-1)[:, -5:]
        top5_agree = float(np.mean([top1_fp32[t] in top5_bf16[t] for t in range(T)]))

        # First greedy divergence (only if greedy data available)
        first_div = None
        gap = None
        g32 = fp32_greedy.get(name)
        g16 = bf16_greedy.get(name)
        if g32 is not None and g16 is not None:
            for idx, (a, b) in enumerate(zip(g32, g16)):
                if a != b:
                    first_div = idx
                    last_logits = lp32[-1]
                    top2 = np.argsort(last_logits)[-2:][::-1]
                    gap = float(last_logits[top2[0]] - last_logits[top2[1]])
                    break

        results[name] = {
            "kl_fp32_bf16_mean": float(np.mean(kl)),
            "kl_fp32_bf16_max": float(np.max(kl)),
            "top1_agree_fp32_bf16": top1_agree,
            "top5_agree_fp32_bf16": top5_agree,
            "first_greedy_divergence_idx": first_div,
            "first_div_logit_gap_fp32": gap,
        }
        logger.info(
            "[noise_floor] %s: KL mean=%.4e max=%.4e, top1=%.4f, top5=%.4f, first_div=%s",
            name,
            results[name]["kl_fp32_bf16_mean"],
            results[name]["kl_fp32_bf16_max"],
            top1_agree,
            top5_agree,
            first_div,
        )
    return results


def save_cache_states(model, tokenizer, prompts, out_dir):
    """Save GDN recurrent + conv states and KV cache after prefill for the first prompt."""
    from transformers import DynamicCache

    logger.info("Saving post-prefill cache states...")
    prompt = prompts[0]
    input_ids = torch.tensor([prompt["input_ids"]], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True, output_hidden_states=False)

    cache = out.past_key_values if hasattr(out, 'past_key_values') else out.cache
    if cache is None:
        logger.warning("Cache is None — model may not support use_cache")
        return

    cache_dir = out_dir / "cache_states"
    cache_dir.mkdir(exist_ok=True)

    text_model = model.model.language_model if hasattr(model.model, 'language_model') else model.model

    # Try to access DynamicCache internals
    try:
        # KV cache for full attention layers
        if hasattr(cache, 'key_cache'):
            for layer_idx in [3, 7, 11, 15, 19, 23]:
                if layer_idx < len(cache.key_cache) and cache.key_cache[layer_idx] is not None:
                    k = cache.key_cache[layer_idx].float().cpu().numpy()
                    v = cache.value_cache[layer_idx].float().cpu().numpy()
                    np.save(str(cache_dir / f"layer{layer_idx}_k.npy"), k.astype(np.float32))
                    np.save(str(cache_dir / f"layer{layer_idx}_v.npy"), v.astype(np.float32))
                    logger.info("Saved KV cache layer %d: k %s v %s", layer_idx, k.shape, v.shape)

        # Conv states for GDN layers
        if hasattr(cache, 'conv_states'):
            for layer_idx in [0, 1, 2]:
                if layer_idx < len(cache.conv_states) and cache.conv_states[layer_idx] is not None:
                    cs = cache.conv_states[layer_idx].float().cpu().numpy()
                    np.save(str(cache_dir / f"layer{layer_idx}_conv_state.npy"), cs.astype(np.float32))
                    logger.info("Saved conv state layer %d: %s", layer_idx, cs.shape)

        # Recurrent states for GDN layers
        if hasattr(cache, 'recurrent_states') or hasattr(cache, 'ssm_states'):
            attr = 'recurrent_states' if hasattr(cache, 'recurrent_states') else 'ssm_states'
            rs = getattr(cache, attr)
            for layer_idx in [0, 1, 2]:
                if layer_idx < len(rs) and rs[layer_idx] is not None:
                    state = rs[layer_idx].float().cpu().numpy()
                    np.save(str(cache_dir / f"layer{layer_idx}_gdn_state.npy"), state.astype(np.float32))
                    logger.info("Saved GDN state layer %d: %s", layer_idx, state.shape)
    except Exception as exc:
        logger.warning("Could not save cache states: %s", exc)


def main():
    logger.info("Loading tokenizer from %s", MODEL_DIR)
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    # Build prompts
    logger.info("Building prompts...")
    prompts = build_prompts(tokenizer)

    # Save prompt token IDs (shared across fp32/bf16)
    for p in prompts:
        np.save(str(OUT_DIR / f"{p['name']}_token_ids.npy"),
                np.array(p["input_ids"], dtype=np.int32))

    # --- fp32 run ---
    logger.info("Loading model in fp32...")
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model_fp32.eval()
    logger.info("Model loaded (fp32). Parameters: %d", sum(p.numel() for p in model_fp32.parameters()))

    fp32_logits, fp32_greedy, fp32_hidden = run_hf_model(
        model_fp32, tokenizer, prompts, torch.float32, "fp32"
    )

    # Save post-prefill cache states for first prompt (fp32)
    save_cache_states(model_fp32, tokenizer, prompts, OUT_DIR / "fp32")

    del model_fp32
    torch.mps.empty_cache() if hasattr(torch, 'mps') else None

    # --- bf16 run ---
    logger.info("Loading model in bf16...")
    model_bf16 = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model_bf16.eval()

    bf16_logits, bf16_greedy, bf16_hidden = run_hf_model(
        model_bf16, tokenizer, prompts, torch.bfloat16, "bf16"
    )

    del model_bf16

    # --- Noise floor ---
    logger.info("Computing noise floor...")
    noise_floor = compute_noise_floor(fp32_logits, bf16_logits, fp32_greedy, bf16_greedy)
    with open(str(OUT_DIR / "noise_floor.json"), "w") as f:
        json.dump(noise_floor, f, indent=2)
    logger.info("Wrote noise_floor.json")

    # --- Report disk usage ---
    total_bytes = sum(
        f.stat().st_size for f in OUT_DIR.rglob("*") if f.is_file()
    )
    logger.info("Total reference data size: %.2f MB", total_bytes / 1e6)

    logger.info("Done. All reference data written to %s", OUT_DIR)


if __name__ == "__main__":
    main()
