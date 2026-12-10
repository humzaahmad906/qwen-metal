#pragma once
/*
 * quant_loader.h — MLX 8-bit checkpoint → QIE format helpers.
 *
 * Usage (forward-pass owner, two-step):
 *
 * Step 1 — one-time Python conversion (call once, output persists on disk):
 *   python scripts/convert_mlx_q8.py \
 *       --mlx  models/Qwen3.5-0.8B-mlx8 \
 *       --out  models/Qwen3.5-0.8B-mlx8-qie
 *
 *   This translates:
 *     • Key prefix:   language_model.model.X → model.language_model.X
 *     • scales/biases dtype: bfloat16 → float16 (QIE kernel expects half)
 *     • embed_tokens: quantised uint32 → dequantised bfloat16 for gather
 *     • lm_head.*: new keys = quantised copy of embed_tokens (uint32/f16)
 *       (Qwen3.5 ties embed_tokens and lm_head; MLX stores only the former)
 *
 * Step 2 — C++ load (unchanged path, no new code needed):
 *   std::string err, st_path = "models/Qwen3.5-0.8B-mlx8-qie/...safetensors";
 *   auto st  = QIESafeTensors::open(st_path, err, device->mtl_device());
 *   auto buf = static_cast<QIEBuffer*>(st->mtl_buffer_ptr());
 *   qie_session_alloc(device, registry, *st, buf, st->data_start_offset(),
 *                     max_T, kv_cap, err, out_sess);
 *   // The loaded session will have is_q8=true; dispatch gemvq2_int8 for
 *   // decode, gemms_q8 for prefill.
 *
 * C++ detection helper:
 *   qie::is_mlx_q8_checkpoint(dir)   — returns true when the directory
 *   contains keys prefixed with "language_model.model." (MLX layout)
 *   rather than "model.language_model." (QIE layout).
 *   Use to decide whether to run the Python converter first.
 */

#include <string>

namespace qie {

/*
 * Returns true when dir contains a safetensors file whose metadata has
 * keys starting with "language_model.model." (MLX layout), false for
 * the QIE "model.language_model." layout (or on error).
 */
bool is_mlx_q8_checkpoint(const std::string& dir);

}  // namespace qie
