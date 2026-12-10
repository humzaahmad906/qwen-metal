"""scripts/quantize.py — Convert Qwen3.5-0.8B bf16 weights to MLX affine int8 g64.

Format matches mlx-community 8-bit checkpoints:
  • weight  : [N, K//4]  uint32  (4 uint8 packed little-endian per uint32)
  • scales  : [N, K//64] float16 (per-group scale  = (max - min) / 255)
  • biases  : [N, K//64] float16 (per-group offset = min)
  dequant formula: w_f = float(w_q) * scale + bias   (w_q is uint8 in [0,255])

Quantized tensors: all 2-D bf16 linear weight matrices where K % 64 == 0,
EXCLUDING:
  • model.visual.*           (visual encoder — text path only)
  • embed_tokens.weight      (kept bf16 for gather; a quantized LM-head copy is added)
  • 1-D tensors              (layer norms, biases)
  • conv1d.weight            (3-D)
  • in_proj_a.weight         (A_log selective param, sensitive per quant_study.md)
  • A_log, dt_bias           (fp32 scalars, skipped by quant_study.md)
  MTP linear weights ARE quantized.
  A quantized LM head copy (lm_head.*) is emitted alongside the unchanged embed.

Usage:
    python scripts/quantize.py --model models/Qwen3.5-0.8B \
                               --out   models/Qwen3.5-0.8B-q8
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tensors to skip (beyond embed_tokens and visual encoder)
# ---------------------------------------------------------------------------
_SKIP_SUFFIXES = (
    "in_proj_a.weight",   # A_log projection (quant_study.md skip list)
)

# 1-D or non-linear shapes are auto-skipped (ndim<2 or K%64!=0).


def _should_quantize(key: str, arr: np.ndarray) -> bool:
    """Return True if this tensor should be quantized."""
    if key.startswith("model.visual."):
        return False
    if "embed_tokens.weight" in key:
        return False
    if arr.ndim < 2:
        return False
    K = arr.shape[-1]
    if K % 64 != 0:
        return False
    for sfx in _SKIP_SUFFIXES:
        if key.endswith(sfx):
            return False
    return True


def quantize_g64(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MLX affine int8 group-64 quantization.

    Args:
        w: [N, K] float32

    Returns:
        w_packed : [N, K//4]  uint32  (4 uint8 per uint32, little-endian)
        scales   : [N, K//64] float16
        biases   : [N, K//64] float16
    """
    N, K = w.shape
    G = K // 64

    w = w.astype(np.float32)
    wg = w.reshape(N, G, 64)                          # [N, G, 64]

    w_min = wg.min(axis=-1, keepdims=True)             # [N, G, 1]
    w_max = wg.max(axis=-1, keepdims=True)             # [N, G, 1]

    scale = (w_max - w_min) / 255.0
    scale = np.maximum(scale, 1e-10)                   # avoid div-by-zero

    # Quantize to [0, 255] uint8
    w_q = np.round((wg - w_min) / scale).clip(0, 255).astype(np.uint8)  # [N, G, 64]

    # Pack 4 consecutive uint8 → one uint32 (little-endian)
    wf = w_q.reshape(N, K)                            # [N, K]
    w_packed = (
        wf[:, 0::4].astype(np.uint32)
        | (wf[:, 1::4].astype(np.uint32) << 8)
        | (wf[:, 2::4].astype(np.uint32) << 16)
        | (wf[:, 3::4].astype(np.uint32) << 24)
    )                                                  # [N, K//4]

    scales_out = scale.reshape(N, G).astype(np.float16)
    biases_out = w_min.reshape(N, G).astype(np.float16)

    return w_packed, scales_out, biases_out


def _load_safetensors_as_numpy(path: Path) -> dict[str, np.ndarray]:
    """Load a safetensors file as a dict of numpy arrays."""
    try:
        from safetensors.numpy import load_file as np_load
        return np_load(str(path))
    except Exception:
        # Fallback: load via torch then convert
        import torch
        from safetensors.torch import load_file as th_load
        d = th_load(str(path))
        out: dict[str, np.ndarray] = {}
        for k, v in d.items():
            if v.dtype == torch.bfloat16:
                out[k] = v.to(torch.float32).numpy()
            elif v.dtype == torch.float16:
                out[k] = v.numpy().view(np.float16)
            else:
                out[k] = v.numpy()
        return out


def _bf16_bytes_to_f32(arr_bytes: np.ndarray) -> np.ndarray:
    """Convert uint16 bf16 bit-pattern array to float32."""
    u32 = arr_bytes.astype(np.uint32) << 16
    return u32.view(np.float32)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s — %(message)s",
        stream=sys.stdout,
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to bf16 model directory")
    ap.add_argument("--out",   required=True, help="Output directory for q8 model")
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    if args.group_size != 64:
        log.error("Only group_size=64 is supported")
        sys.exit(1)

    model_dir = Path(args.model)
    out_dir   = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files (config, tokenizer, etc.)
    for f in model_dir.iterdir():
        if f.is_dir() or f.name.endswith(".safetensors"):
            continue
        dst = out_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
            log.info("copied %s", f.name)

    # Find the safetensors shard(s)
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        log.error("no .safetensors files in %s", model_dir)
        sys.exit(1)

    total_orig_bytes = 0
    total_quant_bytes = 0
    n_quantized = 0

    for shard in shards:
        log.info("processing %s ...", shard.name)

        import torch
        from safetensors.torch import load_file as th_load
        raw = th_load(str(shard))

        out_tensors: dict[str, np.ndarray] = {}

        # out_tensors: mix of torch tensors (bf16 pass-through) and numpy (uint32)
        # We save with safetensors.torch which accepts both.
        out_torch: dict[str, "torch.Tensor"] = {}

        for key, val in raw.items():
            if val.dtype == torch.bfloat16:
                arr_f32 = val.to(torch.float32).numpy()
            elif val.dtype == torch.float32:
                arr_f32 = val.numpy()
            else:
                out_torch[key] = val   # keep int32 / other dtypes as-is
                continue

            if not _should_quantize(key, arr_f32):
                out_torch[key] = val   # preserve original dtype (bf16 stays bf16)
                total_orig_bytes += val.numel() * val.element_size()
                continue

            # Quantize
            if arr_f32.ndim != 2:
                out_torch[key] = val
                continue

            w_packed, scales, biases = quantize_g64(arr_f32)

            prefix = key[: key.rfind(".weight")]  # strip ".weight"

            # Store packed weights as int32 (bit-identical to uint32; safetensors
            # records I32 dtype — Metal kernel reads as `uint*`, same bit layout).
            out_torch[key] = torch.from_numpy(w_packed.view(np.int32))
            out_torch[prefix + ".scales"] = torch.from_numpy(scales)
            out_torch[prefix + ".biases"] = torch.from_numpy(biases)

            orig_b  = arr_f32.nbytes
            quant_b = w_packed.nbytes + scales.nbytes + biases.nbytes
            total_orig_bytes  += orig_b
            total_quant_bytes += quant_b
            n_quantized += 1
            log.debug("quantized %-70s %s → int32%s  (%.1f%%)",
                      key, arr_f32.shape, tuple(w_packed.shape),
                      100.0 * quant_b / orig_b)

        # Emit quantized LM head copy (tied with embed_tokens, kept bf16 for gather)
        embed_key = "model.language_model.embed_tokens.weight"
        if embed_key in raw:
            embed_f32 = raw[embed_key].to(torch.float32).numpy()
            w_packed_lm, scales_lm, biases_lm = quantize_g64(embed_f32)
            out_torch["lm_head.weight"] = torch.from_numpy(w_packed_lm.view(np.int32))
            out_torch["lm_head.scales"] = torch.from_numpy(scales_lm)
            out_torch["lm_head.biases"] = torch.from_numpy(biases_lm)
            log.info("quantized LM head copy: %s → int32%s",
                     embed_f32.shape, tuple(w_packed_lm.shape))

        # Save shard using torch (preserves bf16 exactly)
        out_path = out_dir / shard.name
        from safetensors.torch import save_file as th_save
        th_save(out_torch, str(out_path))
        log.info("saved %s  (%d tensors)", out_path.name, len(out_torch))

    if total_orig_bytes > 0:
        ratio = total_orig_bytes / max(total_quant_bytes, 1)
        log.info("quantized %d tensors: %.1f MB → %.1f MB  (%.2f× compression)",
                 n_quantized,
                 total_orig_bytes / 1e6,
                 total_quant_bytes / 1e6,
                 ratio)


if __name__ == "__main__":
    main()
