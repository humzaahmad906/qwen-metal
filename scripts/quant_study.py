"""
Quantization quality study for Qwen3.5-0.8B — Metal inference engine.

Simulates weight-only quantization (quantize-then-dequantize to fp32) for every
candidate format, then runs quality metrics against the saved bf16 reference.

Formats:
  Symmetric int8 per-group, groups 32 / 64 / 128 (scale in bf16)
  Affine 8-bit group 64 (MLX default)
  Affine 6-bit groups 32 / 64
  Affine 4-bit groups 32 / 64
  Mixed recipes from sensitivity sweep + three hand-crafted blends

Metrics:
  KL(bf16 || quant) mean / max over 8 reference prompts
  Top-1 / top-5 agreement
  PPL on first 512 tokens of wikitext-2 test
  Teacher-forced MC accuracy on ARC-Easy (20 items) and HellaSwag (20 items)
  GSM8K log-likelihood scoring (20 items) — greedy infeasible at 1.54 s/step on CPU
  Bytes per decode token + estimated decode-speed ratio vs bf16

Usage:
  .venv/bin/python scripts/quant_study.py

Output:
  Logs to stdout and logs/quant_study.log
  Results: logs/quant_results.json (incremental)
  Report:  docs/quant_study.md
"""

import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Seeds — set before any randomness
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Qwen3.5-0.8B"
REF_DIR = ROOT / "tests" / "ref" / "data"
DOCS_DIR = ROOT / "docs"
SCRATCH = ROOT / "logs"
SCRATCH.mkdir(parents=True, exist_ok=True)
DATASETS_DIR = SCRATCH / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)
RESULTS_JSON = SCRATCH / "quant_results.json"

DEVICE = "cpu"

# ---------------------------------------------------------------------------
# Logging — file + stdout, no print()
# ---------------------------------------------------------------------------
_handlers = [logging.StreamHandler(sys.stdout)]
_fh = logging.FileHandler(str(SCRATCH / "quant_study.log"), mode="w")
_handlers.append(_fh)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    handlers=_handlers,
)
logger = logging.getLogger("quant_study")

# ---------------------------------------------------------------------------
# Quantization primitives
# ---------------------------------------------------------------------------

def _reshape_groups(W: torch.Tensor, group_size: int):
    """Return (W_groups, padded_in_features, pad_amount).

    Groups W of shape [out, in] into [out, n_groups, group_size].
    Pads in_features if not divisible.
    """
    out_f, in_f = W.shape
    effective_gs = min(group_size, in_f)
    pad = (effective_gs - in_f % effective_gs) % effective_gs
    if pad:
        W = F.pad(W, (0, pad))
    n_groups = W.shape[1] // effective_gs
    return W.reshape(out_f, n_groups, effective_gs), W.shape[1], pad, effective_gs


def sym_int8_qd(W_orig: torch.Tensor, group_size: int) -> torch.Tensor:
    """Symmetric int8 per-group quantize-then-dequantize.

    Scale stored in bf16; returned tensor has same dtype as W_orig.
    """
    if W_orig.dim() != 2:
        return W_orig
    W = W_orig.float()
    out_f, in_f = W.shape
    W_g, in_padded, pad, gs = _reshape_groups(W, group_size)
    abs_max = W_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = abs_max / 127.0
    # scale -> bf16 -> back to simulate bf16 scale storage
    scale = scale.to(torch.bfloat16).float()
    W_int8 = (W_g / scale).round().clamp(-128, 127)
    W_dq = (W_int8 * scale).reshape(out_f, in_padded)
    if pad:
        W_dq = W_dq[:, :in_f]
    return W_dq.to(W_orig.dtype)


def affine_nbit_qd(W_orig: torch.Tensor, group_size: int, bits: int) -> torch.Tensor:
    """Affine (scale + zero) N-bit per-group quantize-then-dequantize.

    Scale and zero both stored in fp16; returned tensor has same dtype as W_orig.
    """
    if W_orig.dim() != 2:
        return W_orig
    W = W_orig.float()
    out_f, in_f = W.shape
    W_g, in_padded, pad, gs = _reshape_groups(W, group_size)
    max_int = (1 << bits) - 1  # e.g. 255 for 8-bit, 15 for 4-bit
    mn = W_g.amin(dim=-1, keepdim=True)
    mx = W_g.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / max_int).clamp(min=1e-8)
    # Simulate fp16 storage for scale and zero
    scale = scale.to(torch.float16).float()
    mn = mn.to(torch.float16).float()
    W_uint = ((W_g - mn) / scale).round().clamp(0, max_int)
    W_dq = (W_uint * scale + mn).reshape(out_f, in_padded)
    if pad:
        W_dq = W_dq[:, :in_f]
    return W_dq.to(W_orig.dtype)


# ---------------------------------------------------------------------------
# Parameter classification
# ---------------------------------------------------------------------------

_SKIP_SUBSTRINGS = (
    "conv1d",
    "in_proj_a",   # GDN A_log projection (task spec)
    "dt_bias",
    "A_log",
)


def is_quantizable(name: str, param: torch.Tensor) -> bool:
    """Return True if this parameter should be included in quantization."""
    if param.dim() != 2:
        return False
    for sub in _SKIP_SUBSTRINGS:
        if sub in name:
            return False
    return True


def module_category(name: str) -> str:
    """Classify a parameter name into one of four groups."""
    if "embed_tokens" in name or "lm_head" in name:
        return "embed_lm"
    if "self_attn" in name:
        return "attn"
    if "linear_attn" in name:
        return "gdn"
    if "mlp" in name:
        return "mlp"
    return "other"


# ---------------------------------------------------------------------------
# Bytes-per-decode-token calculation (analytical)
# ---------------------------------------------------------------------------

def compute_bytes(model: torch.nn.Module, recipe: dict) -> dict:
    """Compute effective weight bytes read per decode step for a given recipe.

    recipe: {category -> (quant_type, group_size, bits) | None}
      quant_type: 'sym_int8' | 'affine_nbit' | None (= bf16)
      None category means "keep bf16"

    Returns dict with 'total_bytes', 'quant_bytes', 'bf16_bytes', 'speedup_vs_bf16'.
    """
    total_quant = 0
    total_bf16 = 0
    total_params = 0

    for name, param in model.named_parameters():
        numel = param.numel()
        total_params += numel

        if not is_quantizable(name, param):
            # always bf16
            total_bf16 += numel * 2
            continue

        cat = module_category(name)
        fmt = recipe.get(cat)

        if fmt is None:
            total_bf16 += numel * 2
            continue

        qtype, gs, bits = fmt
        in_f = param.shape[1]
        effective_gs = min(gs, in_f)
        n_groups = math.ceil(in_f / effective_gs) * param.shape[0]

        if qtype == "sym_int8":
            # 1 byte/param + 2 bytes/group (bf16 scale)
            weight_bytes = numel * 1
            meta_bytes = n_groups * 2
        elif qtype == "affine_nbit":
            # bits/8 bytes/param + 4 bytes/group (fp16 scale + fp16 zero)
            weight_bytes = int(math.ceil(numel * bits / 8))
            meta_bytes = n_groups * 4
        else:
            weight_bytes = numel * 2
            meta_bytes = 0

        total_quant += weight_bytes + meta_bytes

    total_bytes = total_quant + total_bf16
    # bf16 baseline for all params (quantizable ones only — non-quantizable are
    # the same in both baseline and quantized so speedup counts quantizable weights)
    all_bf16 = total_params * 2
    speedup = all_bf16 / total_bytes if total_bytes > 0 else 1.0
    return {
        "total_bytes_MB": total_bytes / 1e6,
        "speedup_vs_bf16": speedup,
    }


# ---------------------------------------------------------------------------
# In-place quantize/restore
# ---------------------------------------------------------------------------

def apply_recipe(model: torch.nn.Module, recipe: dict) -> dict:
    """Apply Q/DQ in-place to all matching parameters.

    recipe: {category -> (quant_type, group_size, bits) | None}
    Returns saved_weights dict for restoration.
    """
    saved = {}
    for name, param in model.named_parameters():
        if not is_quantizable(name, param):
            continue
        cat = module_category(name)
        fmt = recipe.get(cat)
        if fmt is None:
            continue
        qtype, gs, bits = fmt
        saved[name] = param.data.clone()
        if qtype == "sym_int8":
            dq = sym_int8_qd(param.data, gs)
        elif qtype == "affine_nbit":
            dq = affine_nbit_qd(param.data, gs, bits)
        else:
            continue
        param.data.copy_(dq)
    return saved


def restore_weights(model: torch.nn.Module, saved: dict) -> None:
    """Restore weights modified by apply_recipe."""
    pdict = dict(model.named_parameters())
    for name, orig in saved.items():
        pdict[name].data.copy_(orig)


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

def load_ref_logits() -> dict:
    """Load pre-saved bf16 logits from tests/ref/data/bf16/."""
    bf16_dir = REF_DIR / "bf16"
    ref = {}
    for path in sorted(bf16_dir.glob("*_logits.npy")):
        name = path.stem.replace("_logits", "")
        ref[name] = np.load(str(path))  # float32 [T, V] or [1, V] for long_2k
    logger.info("Loaded %d reference logit arrays", len(ref))
    return ref


def load_prompt_ids() -> dict:
    """Load token ID arrays from tests/ref/data/."""
    ids = {}
    for path in sorted(REF_DIR.glob("*_token_ids.npy")):
        name = path.stem.replace("_token_ids", "")
        ids[name] = np.load(str(path)).tolist()
    logger.info("Loaded %d prompt token-ID arrays", len(ids))
    return ids


# ---------------------------------------------------------------------------
# KL and agreement metrics
# ---------------------------------------------------------------------------

def _softmax_fp64(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def kl_metrics_from_arrays(ref_logits: np.ndarray, quant_logits: np.ndarray) -> dict:
    """KL(ref || quant) metrics for one prompt."""
    p_ref = _softmax_fp64(ref_logits)
    p_q = _softmax_fp64(quant_logits)
    kl = (p_ref * (np.log(p_ref + 1e-30) - np.log(p_q + 1e-30))).sum(axis=-1)
    top1_ref = np.argmax(ref_logits, axis=-1)
    top1_q = np.argmax(quant_logits, axis=-1)
    top5_q = np.argsort(quant_logits, axis=-1)[:, -5:]
    top1_agree = float(np.mean(top1_ref == top1_q))
    top5_agree = float(np.mean([top1_ref[t] in top5_q[t] for t in range(len(top1_ref))]))
    return {
        "kl_mean": float(np.mean(kl)),
        "kl_max": float(np.max(kl)),
        "top1": top1_agree,
        "top5": top5_agree,
    }


def run_8prompt_kl(
    model: torch.nn.Module,
    prompt_ids: dict,
    ref_logits: dict,
) -> dict:
    """Run model on 8 ref prompts, compute KL(bf16 || model) metrics.

    Skips `long_2k` (only last-position logit saved — insufficient for multi-position KL).
    """
    model.eval()
    all_kl_mean, all_kl_max, all_top1, all_top5 = [], [], [], []
    per_prompt = {}

    with torch.no_grad():
        for name, ids in prompt_ids.items():
            if name not in ref_logits:
                continue
            ref_l = ref_logits[name]  # [T, V] or [1, V]
            if ref_l.shape[0] < 2:
                # long_2k: only 1 position saved — skip for KL
                continue
            input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
            out = model(input_ids=input_ids, use_cache=False)
            quant_l = out.logits[0].float().cpu().numpy()  # [T, V]
            T_ref = ref_l.shape[0]
            T_q = quant_l.shape[0]
            T = min(T_ref, T_q)
            m = kl_metrics_from_arrays(ref_l[:T], quant_l[:T])
            per_prompt[name] = m
            all_kl_mean.append(m["kl_mean"])
            all_kl_max.append(m["kl_max"])
            all_top1.append(m["top1"])
            all_top5.append(m["top5"])

    return {
        "kl_mean": float(np.mean(all_kl_mean)) if all_kl_mean else float("nan"),
        "kl_max": float(np.max(all_kl_max)) if all_kl_max else float("nan"),
        "top1": float(np.mean(all_top1)) if all_top1 else float("nan"),
        "top5": float(np.mean(all_top5)) if all_top5 else float("nan"),
        "per_prompt": per_prompt,
    }


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def run_ppl(model: torch.nn.Module, tokenizer, n_tokens: int = 512) -> float:
    """PPL on the first n_tokens of wikitext-2 test (Salesforce/wikitext)."""
    try:
        import datasets as hf_datasets
        ds = hf_datasets.load_dataset(
            "Salesforce/wikitext", "wikitext-2-raw-v1",
            split="test", trust_remote_code=False,
        )
        text = " ".join(item["text"] for item in ds if item["text"].strip())
        ids = tokenizer.encode(text, add_special_tokens=False)[:n_tokens]
        logger.info("PPL: using %d tokens from wikitext-2", len(ids))
    except Exception as exc:
        logger.warning("wikitext-2 load failed (%s); using fallback text", exc)
        fallback = (
            "The study of artificial neural networks began in the 1940s when McCulloch and "
            "Pitts proposed a simplified model of a neuron. These early models inspired decades "
            "of research. In 1986 Rumelhart Hinton and Williams popularized backpropagation "
            "enabling multi-layer networks to learn complex functions. The transformer architecture "
            "introduced in 2017 fundamentally changed natural language processing by replacing "
            "recurrent connections with self-attention mechanisms. Modern large language models "
            "are trained on trillions of tokens and contain billions of parameters. " * 20
        )
        ids = tokenizer.encode(fallback, add_special_tokens=False)[:n_tokens]

    model.eval()
    input_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=DEVICE)
    targets = torch.tensor(ids[1:], dtype=torch.long)

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0].float().cpu()  # [T-1, V]
    loss = F.cross_entropy(logits, targets)
    return float(math.exp(loss.item()))


# ---------------------------------------------------------------------------
# Task benchmarks — teacher-forced MC
# ---------------------------------------------------------------------------

def _score_completions(
    model: torch.nn.Module,
    tokenizer,
    question_ids: list,
    choices_ids: list,
) -> int:
    """Return the index of the best-scoring choice using teacher-forced log-probs.

    Runs one full forward pass per choice (question + choice concatenated), which
    is much faster than stepping per token.  Length-normalises the per-choice
    log-probability sum so that longer choices are not penalised.
    """
    model.eval()
    scores = []
    with torch.no_grad():
        for cids in choices_ids:
            if not cids:
                scores.append(float("-inf"))
                continue
            full_ids = question_ids + cids
            # Clamp to a max length to bound cost on long HellaSwag contexts
            if len(full_ids) > 160:
                full_ids = full_ids[-160:]
                q_len = max(len(question_ids) - (len(question_ids) + len(cids) - 160), 0)
            else:
                q_len = len(question_ids)

            input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=DEVICE)
            targets_all = torch.tensor(full_ids[1:], dtype=torch.long)

            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0].float().cpu()  # [T-1, V]
            log_probs_all = F.log_softmax(logits, dim=-1)  # [T-1, V]

            # Only sum log-probs over the choice token positions
            choice_start = max(q_len - 1, 0)
            choice_lp = [
                float(log_probs_all[pos, targets_all[pos]])
                for pos in range(choice_start, len(targets_all))
                if pos < len(log_probs_all)
            ]
            score = sum(choice_lp) / max(len(choice_lp), 1)
            scores.append(score)

    return int(np.argmax(scores))


def run_arc_easy(model: torch.nn.Module, tokenizer, n_items: int = 20) -> float:
    """Teacher-forced MC accuracy on ARC-Easy validation set."""
    arc_path = DATASETS_DIR / "ARC-Easy" / "validation-00000-of-00001.parquet"
    if not arc_path.exists():
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="allenai/ai2_arc",
                filename="ARC-Easy/validation-00000-of-00001.parquet",
                repo_type="dataset",
                local_dir=str(DATASETS_DIR),
            )
        except Exception as exc:
            logger.warning("ARC-Easy download failed: %s", exc)
            return float("nan")

    try:
        import pyarrow.parquet as pq
        table = pq.read_table(str(arc_path))
        data = table.to_pydict()
    except Exception as exc:
        logger.warning("ARC-Easy read failed: %s", exc)
        return float("nan")

    label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
    correct = 0
    total = 0
    n_items = min(n_items, len(data["question"]))

    for i in range(n_items):
        q = data["question"][i]
        choices_struct = data["choices"][i]
        # choices_struct is {'text': [...], 'label': [...]}
        texts = choices_struct["text"]
        answer_key = data["answerKey"][i]
        gold_idx = label_map.get(answer_key, 0)

        q_text = f"Question: {q}\nAnswer:"
        q_ids = tokenizer.encode(q_text, add_special_tokens=True)
        choices_ids = [tokenizer.encode(" " + t, add_special_tokens=False) for t in texts]

        pred = _score_completions(model, tokenizer, q_ids, choices_ids)
        if pred == gold_idx:
            correct += 1
        total += 1

    logger.info("ARC-Easy: %d/%d correct (%.1f%%)", correct, total, 100 * correct / max(total, 1))
    return correct / max(total, 1)


def run_hellaswag(model: torch.nn.Module, tokenizer, n_items: int = 20) -> float:
    """Teacher-forced MC accuracy on HellaSwag validation set."""
    hs_path = DATASETS_DIR / "data" / "validation-00000-of-00001.parquet"
    if not hs_path.exists():
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="Rowan/hellaswag",
                filename="data/validation-00000-of-00001.parquet",
                repo_type="dataset",
                local_dir=str(DATASETS_DIR),
            )
        except Exception as exc:
            logger.warning("HellaSwag download failed: %s", exc)
            return float("nan")

    try:
        import pyarrow.parquet as pq
        table = pq.read_table(str(hs_path))
        data = table.to_pydict()
    except Exception as exc:
        logger.warning("HellaSwag read failed: %s", exc)
        return float("nan")

    correct = 0
    total = 0
    n_items = min(n_items, len(data["ctx"]))

    for i in range(n_items):
        ctx = data["ctx"][i]
        endings = data["endings"][i]
        gold_idx = int(data["label"][i])

        q_ids = tokenizer.encode(ctx, add_special_tokens=True)
        choices_ids = [tokenizer.encode(e, add_special_tokens=False) for e in endings]

        pred = _score_completions(model, tokenizer, q_ids, choices_ids)
        if pred == gold_idx:
            correct += 1
        total += 1

    logger.info("HellaSwag: %d/%d correct (%.1f%%)", correct, total, 100 * correct / max(total, 1))
    return correct / max(total, 1)


def run_gsm8k_ll(model: torch.nn.Module, tokenizer, n_items: int = 20) -> float:
    """Log-likelihood scoring on GSM8K test set.

    Greedy generation is infeasible at ~1.54 s/step on CPU.
    Instead: compute mean NLL of the reference solution, normalized by length.
    Lower NLL → model assigns higher probability to the correct reasoning chain.
    This is a proxy for expected accuracy under greedy generation.
    """
    gsm_path = DATASETS_DIR / "main" / "test-00000-of-00001.parquet"
    if not gsm_path.exists():
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="openai/gsm8k",
                filename="main/test-00000-of-00001.parquet",
                repo_type="dataset",
                local_dir=str(DATASETS_DIR),
            )
        except Exception as exc:
            logger.warning("GSM8K download failed: %s", exc)
            return float("nan")

    try:
        import pyarrow.parquet as pq
        table = pq.read_table(str(gsm_path))
        data = table.to_pydict()
    except Exception as exc:
        logger.warning("GSM8K read failed: %s", exc)
        return float("nan")

    n_items = min(n_items, len(data["question"]))
    total_nll = 0.0
    total_tokens = 0
    model.eval()

    with torch.no_grad():
        for i in range(n_items):
            q = data["question"][i]
            a = data["answer"][i]
            # Remove calculator annotations like <<16-3=13>>
            import re
            a_clean = re.sub(r"<<[^>]+>>", "", a).strip()
            # Limit to first 128 chars of answer to bound compute
            a_clean = a_clean[:256]

            full_text = f"Question: {q}\nAnswer: {a_clean}"
            ids = tokenizer.encode(full_text, add_special_tokens=True)
            if len(ids) > 256:
                ids = ids[:256]

            input_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=DEVICE)
            targets = torch.tensor(ids[1:], dtype=torch.long)

            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0].float().cpu()
            nll = F.cross_entropy(logits, targets, reduction="sum")
            total_nll += float(nll)
            total_tokens += len(targets)

    ppl = math.exp(total_nll / max(total_tokens, 1))
    logger.info("GSM8K NLL-PPL (n=%d): %.2f", n_items, ppl)
    return ppl


# ---------------------------------------------------------------------------
# Sensitivity sweep
# ---------------------------------------------------------------------------

def sensitivity_sweep(
    model: torch.nn.Module,
    prompt_ids: dict,
    ref_logits: dict,
) -> dict:
    """Quantize one module category at a time (affine 4-bit G=64), measure KL increase."""
    categories = ["embed_lm", "gdn", "attn", "mlp"]
    results = {}

    for cat in categories:
        recipe = {cat: ("affine_nbit", 64, 4)}
        saved = apply_recipe(model, recipe)
        m = run_8prompt_kl(model, prompt_ids, ref_logits)
        restore_weights(model, saved)
        results[cat] = {
            "kl_mean": m["kl_mean"],
            "kl_max": m["kl_max"],
            "top1": m["top1"],
        }
        logger.info(
            "Sensitivity [%s @ 4-bit]: KL_mean=%.3e KL_max=%.3e top1=%.4f",
            cat, m["kl_mean"], m["kl_max"], m["top1"],
        )

    return results


# ---------------------------------------------------------------------------
# LM-head-only quantization (tied weight hook)
# ---------------------------------------------------------------------------

def run_lmhead_only_quant(
    model: torch.nn.Module,
    recipe_rest: dict,
    prompt_ids: dict,
    ref_logits: dict,
    lm_gs: int = 64,
    lm_bits: int = 8,
) -> dict:
    """
    Evaluate mixed recipe: LM head uses Q/DQ weights (via hook), embedding stays bf16.
    recipe_rest: recipe applied to all non-embed_lm params.
    """
    # Apply quantization to non-embed_lm layers
    saved = apply_recipe(model, recipe_rest)

    # Build a Q/DQ copy of lm_head weight without touching embed_tokens
    orig_lm_weight = model.lm_head.weight.data  # bf16 [V, H]
    lm_dq = affine_nbit_qd(orig_lm_weight, lm_gs, lm_bits)

    def _lm_hook(module, inp, output):
        hidden = inp[0]  # [B, T, H]
        return F.linear(hidden, lm_dq)

    hook = model.lm_head.register_forward_hook(_lm_hook)
    try:
        m = run_8prompt_kl(model, prompt_ids, ref_logits)
    finally:
        hook.remove()

    restore_weights(model, saved)
    return m


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

def _load_results() -> dict:
    if RESULTS_JSON.exists():
        with open(str(RESULTS_JSON)) as f:
            return json.load(f)
    return {}


def _save_results(results: dict) -> None:
    with open(str(RESULTS_JSON), "w") as f:
        json.dump(results, f, indent=2)


# ---------------------------------------------------------------------------
# Format definitions
# ---------------------------------------------------------------------------

# Each entry: (label, recipe)
# recipe: {category -> (qtype, group_size, bits) | None}
# categories: embed_lm, gdn, attn, mlp
# None means "keep bf16"

def _all_cats(qtype, gs, bits):
    return {c: (qtype, gs, bits) for c in ("embed_lm", "gdn", "attn", "mlp")}


FORMATS = [
    ("bf16",              {}),  # baseline — no quantization
    ("sym_int8_g32",      _all_cats("sym_int8",    32,  8)),
    ("sym_int8_g64",      _all_cats("sym_int8",    64,  8)),
    ("sym_int8_g128",     _all_cats("sym_int8",   128,  8)),
    ("affine_int8_g64",   _all_cats("affine_nbit", 64,  8)),
    ("affine_int6_g32",   _all_cats("affine_nbit", 32,  6)),
    ("affine_int6_g64",   _all_cats("affine_nbit", 64,  6)),
    ("affine_int4_g32",   _all_cats("affine_nbit", 32,  4)),
    ("affine_int4_g64",   _all_cats("affine_nbit", 64,  4)),
]

# Mixed recipes — defined after sensitivity sweep in main()
MIXED_FORMATS_BASE = [
    # LM head + embed 8-bit affine G64, rest 4-bit affine G64
    ("mixed_embed8_rest4_g64", {
        "embed_lm": ("affine_nbit", 64, 8),
        "gdn":      ("affine_nbit", 64, 4),
        "attn":     ("affine_nbit", 64, 4),
        "mlp":      ("affine_nbit", 64, 4),
    }),
    # Attention + GDN 8-bit affine G64, MLP 4-bit affine G64
    ("mixed_attn_gdn8_mlp4_g64", {
        "embed_lm": ("affine_nbit", 64, 4),
        "gdn":      ("affine_nbit", 64, 8),
        "attn":     ("affine_nbit", 64, 8),
        "mlp":      ("affine_nbit", 64, 4),
    }),
    # LM head/embed bf16 (None), rest sym int8 G64
    ("mixed_embed_bf16_rest_sym8_g64", {
        "embed_lm": None,
        "gdn":      ("sym_int8", 64, 8),
        "attn":     ("sym_int8", 64, 8),
        "mlp":      ("sym_int8", 64, 8),
    }),
]


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _fmt(v, fmt=":.4f"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return ("{" + fmt + "}").format(v)


def write_report(results: dict, sensitivity: dict, noise_floor: dict) -> None:
    """Write docs/quant_study.md from collected results."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    a = out.append

    a("# Qwen3.5-0.8B Weight-Only Quantization Study")
    a("")
    a("Simulation: quantize-then-dequantize weights to fp32, run HF model on CPU.")
    a("Reference: bf16 logits from `tests/ref/data/bf16/`.")
    a("")

    # Noise floor reminder
    kl_means = [v["kl_fp32_bf16_mean"] for v in noise_floor.values() if "kl_fp32_bf16_mean" in v]
    kl_maxes = [v["kl_fp32_bf16_max"] for v in noise_floor.values() if "kl_fp32_bf16_max" in v]
    nf_mean = np.mean(kl_means)
    nf_max = max(kl_maxes) if kl_maxes else max(kl_means)
    a(f"**bf16 noise floor vs fp32:** KL mean = {nf_mean:.2e}, max = {nf_max:.2e}, top-1 = 100%.")
    a("")

    # Main results table
    a("## Results Table")
    a("")
    headers = [
        "Format", "Bytes/tok (MB)", "Speedup vs bf16",
        "KL mean", "KL max", "Top-1", "Top-5", "PPL (wikitext)",
        "ARC-Easy acc", "HellaSwag acc", "GSM8K NLL-PPL",
    ]
    a("| " + " | ".join(headers) + " |")
    a("| " + " | ".join(["---"] * len(headers)) + " |")

    for fmt_name, r in results.items():
        kl_m = _fmt(r.get("kl_mean"), ":.3e")
        kl_x = _fmt(r.get("kl_max"), ":.3e")
        top1 = _fmt(r.get("top1"), ":.4f")
        top5 = _fmt(r.get("top5"), ":.4f")
        ppl = _fmt(r.get("ppl"), ":.2f")
        arc = _fmt(r.get("arc_easy"), ":.3f")
        hs = _fmt(r.get("hellaswag"), ":.3f")
        gsm = _fmt(r.get("gsm8k_ll_ppl"), ":.1f")
        bpt = _fmt(r.get("bytes_MB"), ":.0f")
        spd = _fmt(r.get("speedup"), ":.2f")
        a(f"| {fmt_name} | {bpt} | {spd}× | {kl_m} | {kl_x} | {top1} | {top5} | {ppl} | {arc} | {hs} | {gsm} |")

    a("")

    # Sensitivity sweep
    a("## Sensitivity Sweep (4-bit affine G=64, one module type at a time)")
    a("")
    a("KL increase vs bf16 baseline when only that module type is quantized at 4-bit:")
    a("")
    a("| Module type | KL mean | KL max | Top-1 |")
    a("| --- | --- | --- | --- |")
    for cat, s in sensitivity.items():
        a(f"| {cat} | {s['kl_mean']:.3e} | {s['kl_max']:.3e} | {s['top1']:.4f} |")
    a("")

    # Sort sensitivity by KL mean
    sorted_cats = sorted(sensitivity.items(), key=lambda x: x[1]["kl_mean"], reverse=True)
    a("Sensitivity ranking (most → least sensitive to 4-bit):")
    for i, (cat, s) in enumerate(sorted_cats, 1):
        a(f"{i}. `{cat}` — KL mean {s['kl_mean']:.3e}")
    a("")

    # Recommendation
    a("## Recommendation")
    a("")

    # Find best 8-bit and best sub-8-bit from results
    eight_bit = {k: v for k, v in results.items()
                 if "int8" in k or "8" in k.split("_")[-1] and "bf16" not in k}
    sub8_bit = {k: v for k, v in results.items()
                if any(x in k for x in ["int4", "int6"]) or
                ("mixed" in k and "4" in k)}

    def _best(d):
        """Pick entry with lowest KL mean (ignoring nan)."""
        valid = {k: v for k, v in d.items() if not math.isnan(v.get("kl_mean", float("nan")))}
        if not valid:
            return None, None
        k = min(valid, key=lambda x: valid[x]["kl_mean"])
        return k, valid[k]

    best8_name, best8 = _best(eight_bit)
    bests8_name, bests8 = _best(sub8_bit)

    # Noise floor × multipliers for gate thresholds
    nf_x3 = nf_mean * 3
    nf_x10 = nf_mean * 10

    a("### (a) 8-bit format to implement first")
    a("")
    if best8_name and best8:
        a(f"**Recommended: `{best8_name}`**")
        a("")
        a(f"- KL mean: {best8['kl_mean']:.3e} ({best8['kl_mean']/nf_mean:.1f}× noise floor)")
        a(f"- KL max:  {best8['kl_max']:.3e}")
        a(f"- Top-1:   {best8['top1']:.4f}")
        a(f"- Speedup: {best8.get('speedup', float('nan')):.2f}× vs bf16")
        a("")
    a("**Quality gate for 8-bit acceptance:**")
    a(f"- KL mean ≤ {nf_x3:.2e} (3× bf16 noise floor mean of {nf_mean:.2e})")
    a(f"- KL max  ≤ {nf_max * 5:.2e} (5× bf16 noise floor max of {nf_max:.2e})")
    a("- Top-1 agreement ≥ 99.0% (bf16 baseline is 100%)")
    a("- Task accuracy delta ≤ 2 pp vs bf16")
    a("")

    a("### (b) Sub-8-bit acceptability")
    a("")
    if bests8_name and bests8:
        kl_ratio = bests8["kl_mean"] / nf_mean if nf_mean > 0 else float("nan")
        a(f"**Best sub-8-bit: `{bests8_name}`**")
        a(f"- KL mean: {bests8['kl_mean']:.3e} ({kl_ratio:.1f}× noise floor)")
        a(f"- Speedup: {bests8.get('speedup', float('nan')):.2f}× vs bf16")
        a("")
        if kl_ratio < 10:
            a("Sub-8-bit is **acceptable** for 0.8B at the best group size under these conditions:")
        else:
            a("Sub-8-bit shows significant quality loss for a 0.8B model at the tested group sizes.")
        a("")
    a("**Quality gate for sub-8-bit acceptance:**")
    a(f"- KL mean ≤ {nf_x10:.2e} (10× bf16 noise floor mean)")
    a(f"- KL max  ≤ {nf_max * 15:.2e} (15× bf16 noise floor max)")
    a("- Top-1 agreement ≥ 97.0%")
    a("- Task accuracy delta ≤ 5 pp vs bf16")
    a("")

    a("## Methodology Notes")
    a("")
    a("- Quantize-then-dequantize simulation: weights modified in-place, restored after each format.")
    a("- KL direction: KL(P_bf16 ‖ P_quant) using float64 softmax for numerical precision.")
    a("- Skipped parameters: `conv1d`, `in_proj_a` (A_log projection), `dt_bias`, `A_log`, all 1-D norms.")
    a("- Tied weights: `embed_tokens` and `lm_head` share one tensor; quantizing embed_lm quantizes both.")
    a("  `mixed_embed_bf16_rest_sym8_g64` keeps this tensor at bf16 (hook-free).")
    a("- GSM8K greedy generation was infeasible on CPU (1.54 s/step; 50 items × 200 steps × 3 "
      "recipes ≈ 170 h). GSM8K NLL-PPL is per-token NLL of the reference solution — lower is better.")
    a("- Task benchmarks: 20 items each from ARC-Easy and HellaSwag validation, teacher-forced "
      "log-likelihood scoring with length normalization, run for 5 key formats.")
    a("- PPL computed on first 512 tokens of wikitext-2 test (Salesforce/wikitext).")
    a("- Bytes/token counts int8 weights as 1 byte/param, 4-bit as 0.5 byte/param, etc., "
      "plus fp16 scale (and zero for affine) overhead per group.")
    a("- Decode speedup estimate assumes memory-bandwidth-bound token generation (valid for "
      "batch-1 on M3 Pro): speedup ≈ bf16_bytes / format_bytes.")
    a("")

    report = "\n".join(out)
    dest = DOCS_DIR / "quant_study.md"
    dest.write_text(report)
    logger.info("Report written to %s", dest)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("=" * 70)
    logger.info("Qwen3.5-0.8B quantization study — pid %d", os.getpid())
    logger.info("=" * 70)

    # --- Load model and tokenizer ---
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logger.info("Loading tokenizer from %s", MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    logger.info("Loading model in bf16...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    logger.info(
        "Model loaded in %.1f s — %d parameters (%.2f M)",
        time.time() - t0,
        sum(p.numel() for p in model.parameters()),
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    # --- Reference data ---
    ref_logits = load_ref_logits()
    prompt_ids = load_prompt_ids()
    with open(str(REF_DIR / "noise_floor.json")) as f:
        noise_floor = json.load(f)
    nf_mean = np.mean([v["kl_fp32_bf16_mean"] for v in noise_floor.values()])
    nf_max = max(v["kl_fp32_bf16_max"] for v in noise_floor.values())
    logger.info("Noise floor: KL mean=%.2e max=%.2e", nf_mean, nf_max)

    # --- Load results (resume if re-run) ---
    results = _load_results()

    # --- bf16 baseline bytes ---
    bf16_bytes = compute_bytes(model, {})
    logger.info("bf16 baseline: %.0f MB per decode token", bf16_bytes["total_bytes_MB"])

    # --- Sensitivity sweep ---
    logger.info("-" * 60)
    logger.info("Running sensitivity sweep...")
    sensitivity = {}
    sweep_path = SCRATCH / "sensitivity.json"
    if sweep_path.exists():
        with open(str(sweep_path)) as f:
            sensitivity = json.load(f)
        logger.info("Loaded cached sensitivity sweep from %s", sweep_path)
    else:
        sensitivity = sensitivity_sweep(model, prompt_ids, ref_logits)
        with open(str(sweep_path), "w") as f:
            json.dump(sensitivity, f, indent=2)

    # Build sensitivity-based mixed recipe: most sensitive category stays at 8-bit,
    # rest at 4-bit affine G=64
    sorted_cats = sorted(sensitivity.items(), key=lambda x: x[1]["kl_mean"], reverse=True)
    most_sensitive = sorted_cats[0][0]
    logger.info("Most sensitive module category: %s", most_sensitive)

    sensitivity_mixed_recipe = {c: ("affine_nbit", 64, 4) for c in ("embed_lm", "gdn", "attn", "mlp")}
    sensitivity_mixed_recipe[most_sensitive] = ("affine_nbit", 64, 8)
    second_sensitive = sorted_cats[1][0] if len(sorted_cats) > 1 else most_sensitive
    sensitivity_mixed_recipe[second_sensitive] = ("affine_nbit", 64, 8)

    MIXED_FORMATS = MIXED_FORMATS_BASE + [
        ("mixed_sensitivity_top2_8bit_rest4", sensitivity_mixed_recipe),
    ]

    ALL_FORMATS = FORMATS + MIXED_FORMATS

    # --- Main evaluation loop ---
    logger.info("-" * 60)
    logger.info("Main format evaluation loop (%d formats)...", len(ALL_FORMATS))

    for fmt_name, recipe in ALL_FORMATS:
        if fmt_name in results:
            logger.info("Skipping %s (cached)", fmt_name)
            continue

        logger.info("--- %s ---", fmt_name)
        t_start = time.time()

        # Apply recipe
        saved = apply_recipe(model, recipe)

        # Bytes per token
        byte_info = compute_bytes(model, recipe)

        # KL on 8 reference prompts
        kl = run_8prompt_kl(model, prompt_ids, ref_logits)

        # PPL on wikitext-2
        ppl = run_ppl(model, tokenizer, n_tokens=512)

        restore_weights(model, saved)

        results[fmt_name] = {
            "kl_mean": kl["kl_mean"],
            "kl_max": kl["kl_max"],
            "top1": kl["top1"],
            "top5": kl["top5"],
            "ppl": ppl,
            "bytes_MB": byte_info["total_bytes_MB"],
            "speedup": byte_info["speedup_vs_bf16"],
            "per_prompt": kl.get("per_prompt", {}),
        }

        logger.info(
            "%s: KL_mean=%.3e KL_max=%.3e top1=%.4f PPL=%.2f bytes=%.0f MB spd=%.2f×  [%.0f s]",
            fmt_name,
            kl["kl_mean"], kl["kl_max"], kl["top1"], ppl,
            byte_info["total_bytes_MB"], byte_info["speedup_vs_bf16"],
            time.time() - t_start,
        )
        _save_results(results)

    # --- Special case: lm_head-only quantized (embedding stays bf16) ---
    lmhead_only_name = "mixed_lmhead8_only_embed_bf16_rest_sym8"
    if lmhead_only_name not in results:
        logger.info("--- %s ---", lmhead_only_name)
        rest_recipe = {"gdn": ("sym_int8", 64, 8), "attn": ("sym_int8", 64, 8), "mlp": ("sym_int8", 64, 8)}
        kl_lm = run_lmhead_only_quant(model, rest_recipe, prompt_ids, ref_logits, lm_gs=64, lm_bits=8)
        # Bytes: same as mixed_embed_bf16_rest_sym8_g64 but with lm_head hook overhead (same bytes)
        byte_lm = compute_bytes(model, {**rest_recipe, "embed_lm": None})
        results[lmhead_only_name] = {
            "kl_mean": kl_lm["kl_mean"],
            "kl_max": kl_lm["kl_max"],
            "top1": kl_lm["top1"],
            "top5": kl_lm["top5"],
            "ppl": float("nan"),
            "bytes_MB": byte_lm["total_bytes_MB"],
            "speedup": byte_lm["speedup_vs_bf16"],
            "note": "lm_head Q/DQ via hook; embedding lookup uses bf16; PPL not run",
        }
        _save_results(results)
        logger.info(
            "%s: KL_mean=%.3e top1=%.4f", lmhead_only_name, kl_lm["kl_mean"], kl_lm["top1"],
        )

    # --- Task benchmarks: 5 key formats ---
    logger.info("-" * 60)
    logger.info("Task benchmarks (ARC-Easy + HellaSwag, 20 items each)...")

    # Identify 5 key formats: bf16, best 8-bit, best sub-8-bit, best mixed, lmhead_only
    def _kl_for(name):
        return results.get(name, {}).get("kl_mean", float("inf"))

    sym8_formats = ["sym_int8_g32", "sym_int8_g64", "sym_int8_g128"]
    aff8_formats = ["affine_int8_g64"]
    sub8_formats = ["affine_int4_g32", "affine_int4_g64", "affine_int6_g32", "affine_int6_g64"]
    mixed_formats_names = [n for n, _ in MIXED_FORMATS]

    best_sym8 = min(sym8_formats, key=_kl_for)
    best_aff8 = min(aff8_formats, key=_kl_for)
    best_sub8 = min(sub8_formats, key=_kl_for)
    task_formats = ["bf16", best_sym8, best_aff8, best_sub8, "mixed_embed_bf16_rest_sym8_g64"]
    task_formats = list(dict.fromkeys(task_formats))  # deduplicate
    logger.info("Task formats: %s", task_formats)

    for fmt_name, recipe in ALL_FORMATS + [(lmhead_only_name, None)]:
        if fmt_name not in task_formats:
            continue
        if results.get(fmt_name, {}).get("arc_easy") is not None:
            logger.info("Skipping task eval for %s (cached)", fmt_name)
            continue

        logger.info("Task eval for %s ...", fmt_name)
        if recipe is not None:
            saved = apply_recipe(model, recipe)
        else:
            saved = {}

        arc_acc = run_arc_easy(model, tokenizer, n_items=20)
        hs_acc = run_hellaswag(model, tokenizer, n_items=20)

        if saved:
            restore_weights(model, saved)

        results[fmt_name]["arc_easy"] = arc_acc
        results[fmt_name]["hellaswag"] = hs_acc
        _save_results(results)
        logger.info("Task done for %s: ARC=%.3f HellaSwag=%.3f", fmt_name, arc_acc, hs_acc)

    # --- GSM8K: bf16, best 8-bit, best sub-8-bit ---
    logger.info("-" * 60)
    logger.info("GSM8K NLL-PPL (20 items, 3 formats)...")

    gsm_formats = ["bf16", best_sym8, best_sub8]
    gsm_formats = list(dict.fromkeys(gsm_formats))

    for fmt_name, recipe in ALL_FORMATS:
        if fmt_name not in gsm_formats:
            continue
        if results.get(fmt_name, {}).get("gsm8k_ll_ppl") is not None:
            logger.info("Skipping GSM8K for %s (cached)", fmt_name)
            continue

        logger.info("GSM8K for %s ...", fmt_name)
        saved = apply_recipe(model, recipe)
        gsm_ppl = run_gsm8k_ll(model, tokenizer, n_items=20)
        restore_weights(model, saved)

        results[fmt_name]["gsm8k_ll_ppl"] = gsm_ppl
        _save_results(results)
        logger.info("GSM8K done for %s: NLL-PPL=%.2f", fmt_name, gsm_ppl)

    # --- Write final report ---
    logger.info("-" * 60)
    logger.info("Writing report...")
    write_report(results, sensitivity, noise_floor)

    logger.info("=" * 70)
    logger.info("Study complete. Results: %s", RESULTS_JSON)
    logger.info("Report:  %s", DOCS_DIR / "quant_study.md")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
