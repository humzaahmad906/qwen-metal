# Qwen3.5-0.8B Weight-Only Quantization Study

Simulation: quantize-then-dequantize weights to fp32, run HF model on CPU.
Reference: bf16 logits from `tests/ref/data/bf16/`.

**bf16 noise floor vs fp32:** KL mean = 3.53e-04, max = 5.05e-03, top-1 = 100%.

## Results Table

| Format | Bytes/tok (MB) | Speedup vs bf16 | KL mean | KL max | Top-1 | Top-5 | PPL (wikitext) | ARC-Easy acc | HellaSwag acc | GSM8K NLL-PPL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 1505 | 1.00× | 0.000e+00 | 0.000e+00 | 1.0000 | 1.0000 | 14.58 | 0.700 | 0.200 | 5.1 |
| sym_int8_g32 | 800 | 1.88× | 1.427e-03 | 2.992e-02 | 0.9938 | 1.0000 | 14.60 | 0.700 | 0.200 | 5.1 |
| sym_int8_g64 | 777 | 1.94× | 1.602e-03 | 3.799e-02 | 0.9951 | 1.0000 | 14.60 | — | — | — |
| sym_int8_g128 | 765 | 1.97× | 2.179e-03 | 4.043e-02 | 0.9836 | 1.0000 | 14.65 | — | — | — |
| affine_int8_g64 | 800 | 1.88× | 8.975e-04 | 7.863e-03 | 1.0000 | 1.0000 | 14.62 | 0.700 | 0.200 | — |
| affine_int6_g32 | 659 | 2.28× | 1.043e-02 | 2.509e-01 | 0.9633 | 1.0000 | 14.74 | 0.700 | 0.200 | 5.2 |
| affine_int6_g64 | 612 | 2.46× | 1.146e-02 | 8.816e-02 | 0.9503 | 1.0000 | 14.65 | — | — | — |
| affine_int4_g32 | 471 | 3.19× | 2.905e-01 | 3.442e+00 | 0.7877 | 0.9247 | 15.59 | — | — | — |
| affine_int4_g64 | 424 | 3.55× | 5.172e-01 | 8.438e+00 | 0.7220 | 0.9173 | 17.33 | — | — | — |
| mixed_embed8_rest4_g64 | 552 | 2.73× | 4.935e-01 | 8.488e+00 | 0.7669 | 0.9302 | 16.87 | — | — | — |
| mixed_attn_gdn8_mlp4_g64 | 541 | 2.78× | 2.814e-01 | 5.389e+00 | 0.7924 | 0.9473 | 15.96 | — | — | — |
| mixed_embed_bf16_rest_sym8_g64 | 1023 | 1.47× | 1.285e-03 | 1.611e-02 | 1.0000 | 1.0000 | 14.58 | 0.700 | 0.200 | — |
| mixed_sensitivity_top2_8bit_rest4 | 579 | 2.60× | 8.810e-02 | 2.064e+00 | 0.8579 | 1.0000 | 15.98 | — | — | — |
| mixed_lmhead8_only_embed_bf16_rest_sym8 | 1023 | 1.47× | 1.319e-03 | 1.895e-02 | 1.0000 | 1.0000 | — | — | — | — |

## Sensitivity Sweep (4-bit affine G=64, one module type at a time)

KL increase vs bf16 baseline when only that module type is quantized at 4-bit:

| Module type | KL mean | KL max | Top-1 |
| --- | --- | --- | --- |
| embed_lm | 1.810e-02 | 2.977e-01 | 0.9078 |
| gdn | 7.267e-02 | 2.064e+00 | 0.9090 |
| attn | 1.866e-01 | 3.931e+00 | 0.8723 |
| mlp | 2.455e-01 | 5.076e+00 | 0.8240 |

Sensitivity ranking (most → least sensitive to 4-bit):
1. `mlp` — KL mean 2.455e-01
2. `attn` — KL mean 1.866e-01
3. `gdn` — KL mean 7.267e-02
4. `embed_lm` — KL mean 1.810e-02

## Recommendation

### (a) 8-bit format to implement first

**Recommended: `affine_int8_g64`**

- KL mean: 8.975e-04 (2.5× noise floor)
- KL max:  7.863e-03
- Top-1:   1.0000
- Speedup: 1.88× vs bf16

**Quality gate for 8-bit acceptance:**
- KL mean ≤ 1.06e-03 (3× bf16 noise floor mean of 3.53e-04)
- KL max  ≤ 2.52e-02 (5× bf16 noise floor max of 5.05e-03)
- Top-1 agreement ≥ 99.0% (bf16 baseline is 100%)
- Task accuracy delta ≤ 2 pp vs bf16

### (b) Sub-8-bit acceptability

**Best sub-8-bit: `mixed_embed_bf16_rest_sym8_g64`**
- KL mean: 1.285e-03 (3.6× noise floor)
- Speedup: 1.47× vs bf16

Sub-8-bit is **acceptable** for 0.8B at the best group size under these conditions:

**Quality gate for sub-8-bit acceptance:**
- KL mean ≤ 3.53e-03 (10× bf16 noise floor mean)
- KL max  ≤ 7.57e-02 (15× bf16 noise floor max)
- Top-1 agreement ≥ 97.0%
- Task accuracy delta ≤ 5 pp vs bf16

## Methodology Notes

- Quantize-then-dequantize simulation: weights modified in-place, restored after each format.
- KL direction: KL(P_bf16 ‖ P_quant) using float64 softmax for numerical precision.
- Skipped parameters: `conv1d`, `in_proj_a` (A_log projection), `dt_bias`, `A_log`, all 1-D norms.
- Tied weights: `embed_tokens` and `lm_head` share one tensor; quantizing embed_lm quantizes both.
  `mixed_embed_bf16_rest_sym8_g64` keeps this tensor at bf16 (hook-free).
- GSM8K greedy generation was infeasible on CPU (1.54 s/step; 50 items × 200 steps × 3 recipes ≈ 170 h). GSM8K NLL-PPL is per-token NLL of the reference solution — lower is better.
- Task benchmarks: 20 items each from ARC-Easy and HellaSwag validation, teacher-forced log-likelihood scoring with length normalization, run for 5 key formats.
- PPL computed on first 512 tokens of wikitext-2 test (Salesforce/wikitext).
- Bytes/token counts int8 weights as 1 byte/param, 4-bit as 0.5 byte/param, etc., plus fp16 scale (and zero for affine) overhead per group.
- Decode speedup estimate assumes memory-bandwidth-bound token generation (valid for batch-1 on M3 Pro): speedup ≈ bf16_bytes / format_bytes.
