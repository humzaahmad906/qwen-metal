## Third-Party Notices

### MLX steel GEMM (src/kernels/gemms_bf16.metal)

The tiling strategy used in `gemms_bf16.metal` — specifically the BM/BN/BK block
dimensions, simdgroup layout (WM×WN), padded threadgroup memory layout
(lda = BK + 16/sizeof(T)), vectorised BlockLoader pattern, and serpentine N
traversal in the MMA inner loop — is derived from MLX's steel GEMM implementation.

Source: Apple MLX, v0.32.5
  https://github.com/ml-explore/mlx
  Relevant files: mlx/backend/metal/kernels/steel/gemm/{gemm.h,mma.h,loader.h}

License: MIT License
  Copyright © 2024 Apple Inc.

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.

### MLX packed GDN recurrence (src/kernels/gdnf_prefill.metal — gdnf_prefill_v2)

The `gdnf_prefill_v2` kernel adapts the following design elements from MLX's
packed Dk=128 gated-delta kernel:
  - 4-lanes-per-DV-row packing with 32 DK values per lane (values_per_lane=32)
  - Explicit two-level butterfly reduction for the DK partial sums
    (simd_shuffle_xor at xor-masks 1 and 2 within the 4-lane row group, matching
    the tree order simd_sum lowers to on current Apple GPUs)
  - Sequential T-token loop with all (H, DV) positions in parallel

Source: Apple MLX (ml-explore/mlx-lm#1559)
  https://github.com/ml-explore/mlx
  Relevant files:
    mlx/backend/metal/kernels/gated_delta_update.h (gated_delta_seq)
    mlx_vlm/models/qwen3_5/gated_delta.py (_make_gated_delta_packed_kernel,
      "gated_delta_step_packed_btree")

License: MIT License
  Copyright © 2024 Apple Inc.
  (Full MIT text identical to the entry above.)

### MLX steel attention (src/kernels/attns_prefill.metal)

The `attns_prefill` kernel adapts the following design elements from MLX's
steel attention implementation (steel_attention.h, mma.h, loader.h, params.h):
  - Block tile dimensions: BQ=32, BK=32, BD=256 derived from MLX's
    bq64_bk32_bd256_wm4_wn1 configuration for head_dim=256
  - simdgroup_matrix 8×8 MMA layout: fragment coordinate formula
    (fm = (qid&4)+((lane/2)%4), fn = (qid&2)*2+(lane%2)*2) taken verbatim
    from BaseMMAFrag::get_coord() in mlx/.../steel/attn/mma.h
  - Per-row online softmax reduction via simd_shuffle_xor at masks 1 and 8,
    matching BaseMMAFrag::row_reduce() in mma.h
  - K loaded transposed into threadgroup memory (simdgroup_load with
    transpose=true), V non-transposed — same staging strategy as the
    steel attention KBlockLoader/VBlockLoader pattern

QIE-specific additions (not from MLX):
  - GQA sharing: one threadgroup per KV head, 4 simdgroups = 4 Q-heads
    sharing the K/V tile (reduces KV device BW by 4×)
  - Direct KV-cache layout [HK, capacity, HD] (vs. MLX's [B, H, L, D])
  - Chunked prefill via pos0 offset
  - Fused sigmoid output gate in the epilogue (Qwen3.5 attention gate)

Source: Apple MLX, v0.32.5
  https://github.com/ml-explore/mlx
  Relevant files: mlx/backend/metal/kernels/steel/attn/{attn.h,mma.h,loader.h,params.h}
  Kernel name in mlx.metallib: steel_attention_bfloat16_bq64_bk32_bd256_bv256_wm4_wn1

License: MIT License
  Copyright © 2024 Apple Inc.
  (Full MIT text identical to the first entry above.)

### MLX steel attention — faithful port (src/kernels/attns_steel.metal)

The `attns_steel_prefill` kernel is a faithful port of MLX's
`steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn1` structure from
`steel_attention.h`, adapted for BQ=32, BK=16 to fit within 32 KB TGSM at BD=256.
The inner-loop structure (BlockLoaderT K/V staging, MMATile Q@K^T + P@V
accumulation, row-wise online softmax with max/sum rescaling) is taken verbatim
from `steel_attention.h`.

QIE-specific adaptations:
  - fp32 Q buffer with cooperative float→bfloat cast into Q TGSM
  - KV-cache layout [HK, capacity, HD]
  - Chunked prefill via pos0 offset
  - GQA via gqa_factor buffer argument
  - Fused sigmoid output gate in the epilogue

Source: Apple MLX, v0.32.5
  https://github.com/ml-explore/mlx
  Relevant files: mlx/backend/metal/kernels/steel/attn/{steel_attention.h,attn.h,mma.h,loader.h}

License: MIT License
  Copyright © 2024 Apple Inc.
  (Full MIT text identical to the first entry above.)

### MLX qmv_fast_impl (src/kernels/gemvq2_int8.metal)

`gemvq2_int8` and `gemvq2_lmhead_argmax` adapt the following design elements
from MLX's `qmv_fast_impl` template in `quantized.h`:
  - scale/bias-factoring trick: dot(x, q*s+b) = s*dot(x,q) + b*sum(x),
    accumulating raw uint8×float and applying scale/bias once per group
  - 2 uint32 packs per lane per step (256-element blocks, block_size=256)
  - `qdot` helper: `return fma(scale, accum, sum_x * bias)`
  - 4 rows per simdgroup with shared x for the LM-head kernel

QIE-specific additions (not from MLX):
  - RMSNORM(1+w) input mode with TG-cached normalised x
  - FUSE_SWIGLU_OUT fused SwiGLU output
  - ACCUMULATE mode (+=), multi-segment dispatch (up to 4 weight tensors)
  - BATCH_IN_TG bitwise batch-invariance for speculative decoding verify
  - LM-head per-TG argmax partials (no full logit materialisation)
  - PLAIN mode: direct device reads (GPU L1 cache amortises re-reads
    across the 8 simdgroups per TG; no TG barrier added)

Source: Apple MLX, v0.32.5
  https://github.com/ml-explore/mlx
  Relevant file: mlx/backend/metal/kernels/quantized.h (qmv_fast_impl)

License: MIT License
  Copyright © 2023-2024 Apple Inc.
  (Full MIT text identical to the first entry above.)

---

### metal-flash-attention (src/kernels/attns_mfa.metal)

The `attns_mfa_prefill` kernel's blocking scheme (query-row parallelization,
128-key traversal blocks, head-dimension blocking) is adapted from the
attention kernel design in metal-flash-attention.

Source: https://github.com/philipturner/metal-flash-attention
  Relevant files: Sources/FlashAttention/Attention/AttentionDescriptor/
  AttentionDescriptor+Parameters.swift, AttentionKernel+Caching.swift,
  AttentionKernel+OuterProduct.swift

License: MIT License
  Copyright (c) 2024 Philip Turner
  (Full MIT text identical to the first entry above.)
