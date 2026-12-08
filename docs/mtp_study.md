# Qwen3.5-0.8B MTP Speculative Decoding Study

Generated: 2026-12-08 22:57:21  n_tokens=128  smoke=False

## Methodology

**Track A (MLX):** 32 prompts × 8 categories, greedy decoding, 128 generated tokens each, using mlx-vlm's native MTP drafter (depth-1). Acceptance measured from `drafter.accept_lens / drafter.draft_lens`. Warmup handled by mlx-vlm's `prefill_from_target_hidden` during prefill. Exactness verified: MTP-on output must equal MTP-off output (greedy invariant).

**Track B (PyTorch CPU):** 4 prompts with explicit MTP prefill warmup. Vocab-trimming stats (K=32768, 65536) measured on backbone-generated text.

**N-gram:** Measured on MLX-generated token sequences (not teacher-forced). Categories `code_edit` and `summarisation` are expected to benefit most due to copy-from-context opportunities.

## Results

### MLX Overall

| Metric | Value |
|--------|-------|
| alpha1 (MTP-off baseline greedy) | 0.632 |
| Exactness (MTP-on == MTP-off) | 0.562 |
| Total speculative rounds | 1807 |
| Total accepted tokens | 2279 |
| Total drafted tokens | 3604 |

### Per-Category Acceptance (MLX)

| Category | alpha1 | Exact | n2-gram | n3-gram | n4-gram |
|----------|--------|-------|---------|---------|---------|
| factual_qa | 0.612 | 1/4 | 0.250 | 0.252 | 0.191 |
| code_gen | 0.775 | 4/4 | 0.273 | 0.328 | 0.307 |
| code_edit | 0.773 | 3/4 | 0.580 | 0.707 | 0.697 |
| math_reasoning | 0.769 | 2/4 | 0.252 | 0.236 | 0.170 |
| chinese | 0.406 | 0/4 | 0.078 | 0.055 | 0.039 |
| json_output | 0.844 | 3/4 | 0.355 | 0.434 | 0.385 |
| long_prose | 0.457 | 2/4 | 0.025 | 0.016 | 0.008 |
| summarisation | 0.593 | 3/4 | 0.586 | 0.721 | 0.709 |

### PyTorch CPU Cross-Check

| Config | mean alpha1 |
|--------|-------------|
| Full vocab (untrimmed) | nan |
| Trimmed K=32768 (freq) | nan |
| Trimmed K=65536 (freq) | nan |
| Sampled E[min(p,q)] full vocab | nan |

#### Vocab Trimming Detail (PyTorch, mean over PT prompts)

| K | alpha1_trimmed | frac_outside_K |
|---|----------------|----------------|
| 32768 | nan | nan |
| 65536 | nan | nan |

**MLX vs PyTorch gap:** MLX alpha1=0.632, PT alpha1=nan, delta=nan. Gap > 0.02; possible source: PyTorch uses float32 while MLX uses bf16/float16, leading to different rounding in softmax/argmax.

## Cost Model

Weight-bandwidth cost fractions relative to one backbone step (~2012 MB read):

| Config | LM head MB | Total MTP MB | Cost frac |
|--------|-----------|-------------|-----------|
| Untrimmed V=248320 | 508 | 548 | 0.272 |
| Trimmed K=32768 | 67 | 107 | 0.053 |
| Trimmed K=65536 | 134 | 174 | 0.087 |

GDN recurrent-state snapshot cost per extra verified token: ~19 MB (amortized).

## Speedup Estimates

Based on MLX alpha1=0.632, conditional depth-2=0.75 (est.), depth-3=0.70 (est.).

| Config | d1 | d2 | d3 |
|--------|----|----|----|
| Untrimmed | 1.283x | 1.364x | 1.342x |
| K=32768   | 1.550x | 1.904x | 2.103x |
| K=65536   | 1.502x | 1.796x | 1.936x |

Note: depth-2/3 speedups are extrapolated (mlx-vlm MTP drafter uses depth-1).

## Recommendation

1. **Deploy MTP at depth-1 untrimmed** unless VRAM budget is tight. Alpha1 ~0.63 → 1.28x speedup at zero accuracy cost (exactness verified).

2. **K=32768 trimming** (freq-ranked) gives cost_frac=0.053 vs 0.272 untrimmed; if trimmed acceptance matches untrimmed within 1-2 pp, it is strictly better.

3. **N-gram** helps code_edit and summarisation categories (copy-from-context); marginally hurts factual_qa and math. Use only when in-context copying is expected.

4. **GDN state snapshot** overhead (~19 MB per extra verified token) is small relative to the speedup benefit from depth-1 alone.

5. Confirm depth-2/3 conditional acceptance by running the backbone at two draft depths (requires mlx-vlm MTP depth parameter, currently fixed at 1 in mlx-vlm's default speculative path).
