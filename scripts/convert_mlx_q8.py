"""scripts/convert_mlx_q8.py — Convert MLX 8-bit checkpoint to QIE format.

MLX checkpoint layout (models/Qwen3.5-0.8B-mlx8):
  Keys:  language_model.model.layers.N.X.{weight,scales,biases}
  Dtypes: weight uint32, scales/biases bfloat16

QIE checkpoint layout expected by qie_session_alloc:
  Keys:  model.language_model.layers.N.X.{weight,scales,biases}
         lm_head.{weight,scales,biases}
         (embed_tokens stays bf16 for the gather; lm_head is quantised copy)
  Dtypes: weight uint32 (unchanged), scales/biases float16

This script is a one-time operation (~60s on M3 Pro).  After running it,
load the output dir with the normal QIE path (qie_session_alloc).

Usage:
    python scripts/convert_mlx_q8.py \\
        --mlx  models/Qwen3.5-0.8B-mlx8 \\
        --out  models/Qwen3.5-0.8B-mlx8-qie
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Key translation
# ---------------------------------------------------------------------------

def _remap_key(mlx_key: str) -> list[str]:
    """
    Map one MLX key to one or more QIE output keys.

    Rules:
      language_model.model.X        → model.language_model.X
      language_model.model.embed_tokens.weight/scales/biases:
          weight → embed_tokens kept as bf16, plus lm_head.weight (quantised copy)
          scales/biases → lm_head.scales / lm_head.biases (fp16)
          embed_tokens.weight (bf16 for gather) → model.language_model.embed_tokens.weight
      vision_tower.* / model.visual.*  → dropped
    """
    if mlx_key.startswith("vision_tower.") or mlx_key.startswith("model.visual."):
        return []
    if mlx_key.startswith("language_model.model."):
        base = mlx_key[len("language_model.model."):]
        return ["model.language_model." + base]
    return [mlx_key]


# ---------------------------------------------------------------------------
# Minimal safetensors writer
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path,
                        tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a safetensors file.

    tensors: {name: (dtype_str, ndarray)}
    dtype_str: "BF16", "F16", "F32", "I32", "U8", …
    """
    # Build tensor data blocks (contiguous, no gaps — safetensors requires this)
    blocks: list[bytes] = []
    meta: dict[str, dict] = {}
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        blob = arr.tobytes()
        blocks.append(blob)
        meta[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)

    header_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    hpad = (8 - len(header_bytes) % 8) % 8
    header_bytes += b" " * hpad

    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blocks:
            f.write(b)


# ---------------------------------------------------------------------------
# BF16 ↔ FP16 conversion
# ---------------------------------------------------------------------------

def _is_rmsnorm_weight(k: str) -> bool:
    """True for RMSNorm scale tensors that MLX stores with a +1 offset vs QIE convention.

    QIE kernels apply (1 + w); MLX stores w_actual directly instead of w_actual - 1,
    so every element is off by +1.  We subtract 1 on load.

    Excludes linear_attn.norm.weight — that is a GroupNorm-style weight used via
    dispatch_linear (no +1 formula), and MLX stores it without the offset.
    """
    # All suffixes are relative to the original MLX key (before _remap_key).
    # The final model norm lives at "language_model.model.norm.weight" in MLX,
    # which ends with "model.norm.weight" — distinct from "linear_attn.norm.weight".
    _NORM_SUFFIXES = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "model.norm.weight",    # final LM norm: "language_model.model.norm.weight"
    )
    return any(k.endswith(s) for s in _NORM_SUFFIXES)


def _bf16_arr_to_fp16(arr_uint16: np.ndarray) -> np.ndarray:
    """Reinterpret bfloat16 uint16 bit-patterns as float16 uint16 bit-patterns.

    bfloat16 is sign(1) + exp(8) + mantissa(7).
    float16  is sign(1) + exp(5) + mantissa(10).

    We convert by going through float32:
      bf16 u16 → shift left 16 → f32 → f16
    """
    u32 = arr_uint16.astype(np.uint32) << 16
    f32 = u32.view(np.float32)
    return f32.astype(np.float16)


def _dequant_bf16_embed(wq_uint32: np.ndarray,
                         sc_bf16: np.ndarray,
                         bi_bf16: np.ndarray) -> np.ndarray:
    """Dequantise uint32-packed int8 weights to bf16 for embedding lookup.

    Returns [N, K] uint16 bfloat16 bit patterns.
    """
    N, Kd4 = wq_uint32.shape
    K = Kd4 * 4
    G = K // 64

    # Unpack uint8
    wq = np.stack([
        wq_uint32 & 0xFF,
        (wq_uint32 >> 8) & 0xFF,
        (wq_uint32 >> 16) & 0xFF,
        (wq_uint32 >> 24) & 0xFF,
    ], axis=-1).reshape(N, K).astype(np.float32)   # [N, K]

    # Dequantise through float32
    sc_u32 = sc_bf16.astype(np.uint32) << 16
    bi_u32 = bi_bf16.astype(np.uint32) << 16
    sc_f32 = sc_u32.view(np.float32).reshape(N, G)  # [N, G]
    bi_f32 = bi_u32.view(np.float32).reshape(N, G)  # [N, G]

    # Broadcast scale/bias over groups of 64
    sc_full = np.repeat(sc_f32, 64, axis=1)  # [N, K]
    bi_full = np.repeat(bi_f32, 64, axis=1)  # [N, K]
    w_f32 = wq * sc_full + bi_full           # [N, K]

    # Convert to bfloat16 (round to nearest, store as uint16)
    w_u32 = w_f32.view(np.uint32)
    # Round: add rounding bit, then truncate to upper 16 bits
    rnd = ((w_u32 >> 16) & 1) + 0x7FFF
    w_bf16 = ((w_u32 + rnd) >> 16).astype(np.uint16)
    return w_bf16


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _load_shard(path: Path) -> dict[str, np.ndarray]:
    """Load a safetensors shard; return dict key→numpy array.
    Uses torch for bfloat16 tensors, numpy for others.
    """
    try:
        from safetensors import safe_open
        import torch
    except ImportError as e:
        sys.exit(f"Need safetensors + torch: {e}")

    out: dict[str, tuple[str, np.ndarray]] = {}
    with safe_open(str(path), framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.dtype == torch.bfloat16:
                # Store bits as uint16; track dtype as "BF16"
                out[k] = ("BF16", t.view(torch.uint16).numpy().copy())
            elif t.dtype == torch.float16:
                out[k] = ("F16", t.numpy().copy().view(np.uint16))
            elif t.dtype == torch.uint32:
                out[k] = ("I32", t.numpy().copy().view(np.uint32))
            elif t.dtype == torch.float32:
                out[k] = ("F32", t.numpy().copy())
            elif t.dtype == torch.int32:
                out[k] = ("I32", t.numpy().copy())
            else:
                out[k] = ("I32", t.view(torch.int32).numpy().copy())
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Convert MLX q8 checkpoint to QIE format")
    ap.add_argument("--mlx", required=True, help="Path to MLX checkpoint directory")
    ap.add_argument("--out", required=True, help="Output directory for QIE-format checkpoint")
    args = ap.parse_args()

    mlx_dir = Path(args.mlx)
    out_dir  = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover shards
    index_path = mlx_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        shards = sorted(set(idx["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    shards = [s for s in shards if (mlx_dir / s).exists()]
    if not shards:
        sys.exit(f"No safetensors shards found in {mlx_dir}")

    log.info("Loading %d shard(s) from %s", len(shards), mlx_dir)
    raw: dict[str, tuple[str, np.ndarray]] = {}
    for s in shards:
        log.info("  reading %s", s)
        raw.update(_load_shard(mlx_dir / s))

    out_tensors: dict[str, tuple[str, np.ndarray]] = {}

    # --- embed_tokens: quantised in MLX, needs two QIE entries ---
    et_entry_w  = raw.get("language_model.model.embed_tokens.weight")
    et_entry_sc = raw.get("language_model.model.embed_tokens.scales")
    et_entry_bi = raw.get("language_model.model.embed_tokens.biases")

    if et_entry_w and et_entry_sc and et_entry_bi:
        et_w  = et_entry_w[1].view(np.uint32)   # uint32 [V, K//4]
        et_sc = et_entry_sc[1]                   # uint16 bf16 bits [V, K//64]
        et_bi = et_entry_bi[1]                   # uint16 bf16 bits [V, K//64]

        log.info("Dequantising embed_tokens → bf16 for embedding gather ...")
        embed_bf16 = _dequant_bf16_embed(et_w, et_sc, et_bi)   # uint16 bf16 [V, K]
        out_tensors["model.language_model.embed_tokens.weight"] = ("BF16", embed_bf16)
        log.info("  embed bf16 shape %s", embed_bf16.shape)

        # LM head = quantised embed (weight-tied in Qwen3.5), scales/biases → fp16
        out_tensors["lm_head.weight"]  = ("I32",  et_w)
        out_tensors["lm_head.scales"]  = ("F16",  _bf16_arr_to_fp16(et_sc).view(np.uint16))
        out_tensors["lm_head.biases"]  = ("F16",  _bf16_arr_to_fp16(et_bi).view(np.uint16))
        log.info("  lm_head quantised (tied to embed_tokens)")

    # --- All other tensors ---
    skip_set = {
        "language_model.model.embed_tokens.weight",
        "language_model.model.embed_tokens.scales",
        "language_model.model.embed_tokens.biases",
    }
    # Gather in_proj_a quantized triplets so we can dequantise them in one pass
    # (MLX quantises in_proj_a but QIE dispatches it as a plain bf16 GEMV since it
    # has only 16 output rows and falls below the Q8 threshold).
    in_proj_a_quant: dict[str, dict] = {}  # base_key → {weight, scales, biases}
    for k in raw:
        for suffix in (".weight", ".scales", ".biases"):
            if k.endswith("linear_attn.in_proj_a" + suffix):
                base = k[: -len(suffix)]
                field = suffix.lstrip(".")
                in_proj_a_quant.setdefault(base, {})[field] = raw[k]
    skip_set |= {base + "." + f for base in in_proj_a_quant
                 for f in ("weight", "scales", "biases")}

    # Dequantise each in_proj_a and store as BF16
    for base, parts in in_proj_a_quant.items():
        wq = parts["weight"][1].view(np.uint32)   # uint32 [N, K//4]
        sc = parts["scales"][1]                    # uint16 (fp16) [N, K//64]
        bi = parts["biases"][1]                    # uint16 (fp16) [N, K//64]
        # sc/bi are already fp16 (converted from bf16 earlier in the loop below);
        # here they are still the raw bits from the MLX file (may be BF16 or F16).
        sc_dt, sc_arr = parts["scales"]
        bi_dt, bi_arr = parts["biases"]
        # Convert to float32 for dequantisation
        if sc_dt == "BF16":
            sc_f32 = (sc_arr.astype(np.uint32) << 16).view(np.float32)
            bi_f32 = (bi_arr.astype(np.uint32) << 16).view(np.float32)
        else:  # F16
            sc_f32 = sc_arr.view(np.float16).astype(np.float32)
            bi_f32 = bi_arr.view(np.float16).astype(np.float32)
        # Dequantise uint32 → float32
        wq_arr = parts["weight"][1].view(np.uint32)
        N, Kd4 = wq_arr.shape
        K = Kd4 * 4
        G = K // 64
        w_i8 = np.stack([
            wq_arr & 0xFF,
            (wq_arr >> 8) & 0xFF,
            (wq_arr >> 16) & 0xFF,
            (wq_arr >> 24) & 0xFF,
        ], axis=-1).reshape(N, K).astype(np.float32)
        sc_b = sc_f32.reshape(N, G).repeat(64, axis=1)   # [N, K]
        bi_b = bi_f32.reshape(N, G).repeat(64, axis=1)   # [N, K]
        w_f32 = w_i8 * sc_b + bi_b
        # Round to bf16 (round-to-nearest)
        w_u32 = w_f32.view(np.uint32)
        rnd = ((w_u32 >> 16) & 1) + 0x7FFF
        w_bf16 = ((w_u32 + rnd) >> 16).astype(np.uint16)
        qk = _remap_key(base + ".weight")[0]
        out_tensors[qk] = ("BF16", w_bf16)
        log.info("  dequantised %s → bf16 %s", base, list(w_bf16.shape))

    for k, (dt, v) in raw.items():
        if k in skip_set:
            continue
        qie_keys = _remap_key(k)
        if not qie_keys:
            continue
        for qk in qie_keys:
            # scales/biases: bf16 → fp16
            if (k.endswith(".scales") or k.endswith(".biases")) and dt == "BF16":
                out_tensors[qk] = ("F16", _bf16_arr_to_fp16(v).view(np.uint16))
            # conv1d.weight: MLX stores [N, kernel, 1]; QIE expects [N, 1, kernel].
            elif k.endswith("linear_attn.conv1d.weight") and dt == "BF16":
                out_tensors[qk] = ("BF16", v.transpose(0, 2, 1))
            # linear_attn.norm.weight: dispatch_linear reads f32; no +1 offset.
            elif k.endswith("linear_attn.norm.weight") and dt == "BF16":
                out_tensors[qk] = ("F32", (v.astype(np.uint32) << 16).view(np.float32).copy())
            # RMSNorm scale weights: MLX stores w_actual; QIE kernels apply (1 + w),
            # so QIE needs w_stored = w_actual - 1.  Subtract 1 on conversion.
            elif _is_rmsnorm_weight(k) and dt == "BF16":
                f32_v = (v.astype(np.uint32) << 16).view(np.float32) - 1.0
                # Round to BF16
                u32 = f32_v.view(np.uint32)
                rnd = ((u32 >> 16) & 1) + 0x7FFF
                out_tensors[qk] = ("BF16", ((u32 + rnd) >> 16).astype(np.uint16))
            else:
                out_tensors[qk] = (dt, v)

    # --- Write output shard ---
    out_st = out_dir / "model.safetensors-00001-of-00001.safetensors"
    log.info("Writing %d tensors to %s", len(out_tensors), out_st)
    _write_safetensors(out_st, out_tensors)

    # --- Copy non-weight files ---
    for f in mlx_dir.iterdir():
        if f.is_dir() or f.suffix in (".safetensors",):
            continue
        if f.name == "model.safetensors.index.json":
            continue
        dst = out_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
    log.info("Done. Load with qie_session_alloc from: %s", out_dir)


if __name__ == "__main__":
    main()
