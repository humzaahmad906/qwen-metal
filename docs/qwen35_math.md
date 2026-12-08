# Qwen3.5-0.8B Text Forward Pass — Exact Mathematics

**Source file:** `.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py`
*Referred to as `modeling.py` throughout. All line numbers are in that file.*

---

## 0. Configuration (0.8B text model)

| Parameter | Value |
|---|---|
| `hidden_size` (d_model) | 1024 |
| `num_hidden_layers` | 24 |
| `layer_types` | [linear_attention ×3, full_attention ×1] × 6 |
| Full-attention layer indices | 3, 7, 11, 15, 19, 23 |
| `num_attention_heads` | 8 |
| `num_key_value_heads` | 2 |
| `head_dim` | 256 |
| `partial_rotary_factor` | 0.25 → rotary_dim = 64 |
| `rope_theta` | 1e7 |
| `mrope_section` | [11, 11, 10] |
| `linear_num_key_heads` | 16 |
| `linear_num_value_heads` | 16 |
| `linear_key_head_dim` (Dk) | 128 |
| `linear_value_head_dim` (Dv) | 128 |
| `linear_conv_kernel_dim` | 4 |
| `intermediate_size` | 3584 |
| `rms_norm_eps` | 1e-6 |
| `vocab_size` | 248320 |
| `tied_embeddings` | True |
| `mamba_ssm_dtype` | float32 |

---

## 1. RMSNorm Variants

### 1.1 Decoder RMSNorm — `Qwen3_5RMSNorm` (lines 916–934)

Used for: `input_layernorm`, `post_attention_layernorm`, final `model.norm`, attention `q_norm`/`k_norm`.

**Weight initialization:** `torch.zeros(hidden_size)` — weight is a residual around 1.

**Formula:**
```
rms(x) = x ⊙ rsqrt(mean(x²) + ε)          # computed in float32
out = rms(x) ⊙ (1 + w)                      # (1 + weight), weight starts at 0
return out.to(input_dtype)                   # cast after multiply
```

Shape: x ∈ ℝ^{…×D}, w ∈ ℝ^D, ε = 1e-6.

**Key distinction from LLaMA:** LLaMA casts `x` to fp16 and then multiplies by `w`; Qwen3.5 computes `(norm_fp32 * (1+w_fp32))` and casts the product back to input dtype (line 930: `output.type_as(x)`).

**q_norm/k_norm** are identical `Qwen3_5RMSNorm` applied per-head. For head_dim=256, the norm runs over 256 dims, not 1024.

### 1.2 GDN Gated RMSNorm — `Qwen3_5RMSNormGated` (lines 193–210)

Used for: GDN output gate (`linear_attn.norm`), applied per head (Dv=128 dim).

**Weight initialization:** `torch.ones(hidden_size)` — direct scale (not residual).

**Formula:**
```
var = mean(x²)                               # x in float32
norm_x = x ⊙ rsqrt(var + ε)                # still float32
norm_x = w ⊙ norm_x.to(input_dtype)         # multiply by weight after cast-back
out = norm_x ⊙ silu(gate.to(float32))       # silu computed in float32
return out.to(input_dtype)
```

**Notable:** gate is cast to fp32 for silu, then the silu result multiplies norm_x (which is already in input_dtype). The cast-to-input-dtype happens BEFORE the weight multiply (line 207: `self.weight * hidden_states.to(input_dtype)`), then another float32 cast for silu (line 208: `gate.to(torch.float32)`). The final `hidden_states.to(input_dtype)` at line 210 completes the chain.

---

## 2. Token Embedding

```
h = embed_tokens(input_ids)   # [B, T, 1024], lookup from [248320, 1024]
```

No positional embedding is added here; position is encoded via RoPE inside each attention layer.

---

## 3. M-RoPE (Multimodal Rotary Position Embedding)

**Source:** `Qwen3_5TextRotaryEmbedding`, lines 128–189.

### 3.1 Inverse Frequencies (lines 147–165)

```
rotary_dim = head_dim * partial_rotary_factor = 256 * 0.25 = 64
dim_for_inv = rotary_dim = 64
inv_freq[i] = 1 / (rope_theta ^ (2i / dim_for_inv))   i = 0, 1, ..., 31
            = 1 / (1e7 ^ (2i / 64))
```

`inv_freq` has shape [32], stored in float32.

### 3.2 Position IDs for Text-Only

For text-only input (no image/video), position IDs are set at lines 1323–1326:
```
position_ids = arange(T) + past_seen_tokens   # [T]
position_ids = position_ids.view(1, 1, -1).expand(4, B, T)  # [4, B, T]
# Then: text_position_ids = position_ids[0]  → [B, T]  (simple 0..T-1)
#        position_ids = position_ids[1:]     → [3, B, T]  all equal to 0..T-1
```

All three spatial-temporal channels (T, H, W) carry the same sequential integer.

### 3.3 Forward: Freq Computation (lines 168–178)

```python
position_ids = position_ids.expand(3, B, T)   # [3, B, T]
freqs = position_ids[..., None].float() * inv_freq   # [3, B, T, 32]
cos = freqs.cos() * attention_scaling          # [3, B, T, 32]  (scaling=1.0 for default rope)
sin = freqs.sin() * attention_scaling
# recompose...
return cos.to(x.dtype), sin.to(x.dtype)       # [B, T, 64]
```

### 3.4 Frequency Recomposition — `recomposition_frequencies` (lines 180–189)

Interleaves T, H, W frequencies into a single 32-entry array:

```python
freqs_thw = freq[0].clone()     # start from T-channel (all 32 entries)
# H channel (dim=1, offset=1): length = mrope_section[1] * 3 = 33
#   idx = slice(1, 33, 3) → [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31]  (11 entries)
freqs_thw[..., 1::3][:, :, :11] = freq[1, ..., 1::3][:, :, :11]

# W channel (dim=2, offset=2): length = mrope_section[2] * 3 = 30
#   idx = slice(2, 30, 3) → [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]  (10 entries)
freqs_thw[..., 2::3][:, :, :10] = freq[2, ..., 2::3][:, :, :10]

return cat([freqs_thw, freqs_thw], dim=-1)    # [B, T, 64]
```

The result: within the 32-entry frequency array, indices follow the pattern:
- `{0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30}` (11 indices) → T-based frequencies
- `{1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31}` (11 indices) → H-based frequencies
- `{2, 5, 8, 11, 14, 17, 20, 23, 26, 29}` (10 indices) → W-based frequencies

The final cos/sin doubles: `cat([f, f])` produces 64 entries where `out[i] = out[i+32]` for all i.

**For text-only, all T/H/W positions are the same**, so the interleaving has no effect — freq[0] = freq[1] = freq[2]. Result is equivalent to standard RoPE with partial_rotary_factor=0.25.

**For vision (future):** T, H, W carry distinct grid coordinates. freq[0][i] = t_pos × inv_freq[i], freq[1][i] = h_pos × inv_freq[i], freq[2][i] = w_pos × inv_freq[i]; then interleaved so that rotation dimension 3k encodes T, 3k+1 encodes H, 3k+2 encodes W.

### 3.5 Apply RoPE — `apply_rotary_pos_emb` (lines 749–784)

```python
cos = cos.unsqueeze(1)   # [B, 1, T, 64] — broadcasts over num_heads
sin = sin.unsqueeze(1)

rotary_dim = 64
q_rot = q[..., :64]      # [B, H, T, 64]  the rotary slice
q_pass = q[..., 64:]     # [B, H, T, 192]  passed through unchanged

# rotate_half: for x of shape [..., 64]:
#   x1 = x[..., :32], x2 = x[..., 32:]
#   returns cat([-x2, x1], dim=-1)
q_embed = q_rot * cos + rotate_half(q_rot) * sin
q_embed = cat([q_embed, q_pass], dim=-1)   # [B, H, T, 256]
```

**Rotation style: split-half** (NOT interleaved pairs). Pair at position i (i ∈ 0..31):
```
q_out[i]    = q[i]    * cos[i]    - q[i+32] * sin[i]
q_out[i+32] = q[i+32] * cos[i+32] + q[i]    * sin[i+32]
```

Since `cos[i] == cos[i+32]` (from the doubling in recomposition), this reduces to standard 2D rotation:
```
q_out[i]    = q[i]    * cos_i - q[i+32] * sin_i
q_out[i+32] = q[i+32] * cos_i + q[i]    * sin_i
```

Exactly the first 64 of 256 head-dims are rotated; dims 64–255 are unmodified.

---

## 4. Decoder Layer Structure

For every decoder layer `i`, the structure is (lines 960–990):
```
residual = x
x = input_layernorm(x)       # Qwen3_5RMSNorm (1+w form)
x = token_mixer(x, ...)      # GDN or full attention
x = residual + x
residual = x
x = post_attention_layernorm(x)   # Qwen3_5RMSNorm (1+w form)
x = mlp(x)
x = residual + x
```

---

## 5. Full Attention Layer (`Qwen3_5Attention`, layers 3,7,11,15,19,23)

**Source:** lines 824–897.

### 5.1 Q Projection with Output Gate

```python
q_proj_out = q_proj(x)                               # [B, T, 4096]  (W: 4096×1024)
q_proj_view = q_proj_out.view(B, T, num_heads, head_dim*2)  # [B, T, 8, 512]
query_states, gate = torch.chunk(q_proj_view, 2, dim=-1)
# query_states: [B, T, 8, 256]
# gate:         [B, T, 8, 256]  → then reshaped to [B, T, 2048]
gate = gate.reshape(B, T, -1)                         # [B, T, 2048]
```

**Layout (q/gate split):** per-head interleaved in the last dim. For head h, the first 256 values of `q_proj_out[:, :, h*512:(h+1)*512]` are q[h] and the next 256 are gate[h]. NOT concatenated block-of-all-q + block-of-all-gate.

### 5.2 Q/K Norm + KV Projections

```python
query_states = q_norm(query_states.view(B, T, -1, 256))   # Qwen3_5RMSNorm per head-dim
key_states   = k_norm(k_proj(x).view(B, T, -1, 256))      # k_proj→[B,T,512], view→[B,T,2,256]
value_states = v_proj(x).view(B, T, -1, 256)              # [B, T, 2, 256]
# Then transpose → [B, num_heads, T, 256] for q; [B, 2, T, 256] for k,v
```

No bias on q/k/v/o projections (`attention_bias = False`).

### 5.3 Grouped Query Attention (GQA)

- 8 Q heads, 2 KV heads → `num_key_value_groups = 4`
- KV repeated: `repeat_kv(k, 4)` expands `[B, 2, T, 256]` → `[B, 8, T, 256]` (line 787–796)

### 5.4 Attention Computation

```
attn_weights = (Q @ K^T) * scale    # scale = head_dim^{-0.5} = 256^{-0.5} ≈ 0.0625
attn_weights = attn_weights + causal_mask   # additive mask (0 or -inf)
attn_weights = softmax(attn_weights, dim=-1, dtype=float32).to(input_dtype)
attn_out = attn_weights @ V          # [B, 8, T, 256]
attn_out = attn_out.transpose(1,2).reshape(B, T, 2048)
```

Softmax is computed in float32 (line 816) and cast back.

### 5.5 Sigmoid Output Gate

```python
attn_out = attn_out * torch.sigmoid(gate)   # [B, T, 2048] ⊙ sigmoid([B, T, 2048])
attn_out = o_proj(attn_out)                 # [B, T, 1024]  (W: 1024×2048)
```

Gate is sigmoid, NOT silu. This is applied element-wise to the flat 2048-dim output BEFORE the output projection.

---

## 6. GatedDeltaNet Layer (`Qwen3_5GatedDeltaNet`, linear_attention layers)

**Source:** lines 552–738.

### 6.1 Layer Dimensions

| Quantity | Value |
|---|---|
| `key_dim` = Hk × Dk | 16 × 128 = 2048 |
| `value_dim` = Hv × Dv | 16 × 128 = 2048 |
| `conv_dim` = key_dim×2 + value_dim | 6144 |
| Recurrent state shape | [B, Hv=16, Dk=128, Dv=128] |

### 6.2 Input Projections (lines 616–623)

```python
mixed_qkv = in_proj_qkv(x)        # [B, T, 6144]  W: 6144×1024
z = in_proj_z(x)                   # [B, T, 2048]  W: 2048×1024
b = in_proj_b(x)                   # [B, T, 16]    W: 16×1024
a = in_proj_a(x)                   # [B, T, 16]    W: 16×1024
```

No bias on any of these projections.

### 6.3 Causal Depthwise Conv1d (lines 625–633)

**Weights:** `conv1d.weight` shape `[6144, 1, 4]` (depthwise, kernel_size=4, no bias).

**Prefill (lines 245–267):**
```python
# Input to conv: mixed_qkv transposed to [B, 6144, T]
padding = (4 - 1) * 1 = 3   # symmetric padding
out = F.conv1d(x, weight, padding=3, groups=6144)   # output: [B, 6144, T+3]
out = out[:, :, :T]   # causal slice → [B, 6144, T]
out = silu(out)
```

For position t (0-indexed), output uses input positions max(0, t-3)..t, zero-padded if t < 3.
Kernel indices: `w[0]` multiplies the OLDEST token in the receptive field, `w[3]` multiplies the NEWEST.

**Decode (lines 225–242), `causal_conv1d_update`:**
```python
# conv_state: [B, 6144, 3]  (last K-1=3 inputs)
h = cat([conv_state, x_new], dim=-1)   # [B, 6144, 4]
conv_state[:] = h[:, :, -3:]          # update state to last 3
out = F.conv1d(h, weight, padding=0, groups=6144)[:, :, -1:]  # [B, 6144, 1]
out = silu(out)
```

**Conv state shape for decode:** `[B, conv_dim=6144, kernel_size-1=3]`.

### 6.4 QKV Split After Conv (lines 635–647)

```python
mixed_qkv = mixed_qkv.transpose(1,2)     # back to [B, T, 6144]
query, key, value = torch.split(mixed_qkv, [2048, 2048, 2048], dim=-1)
query = query.reshape(B, T, 16, 128)   # [B, T, Hk, Dk]
key   = key.reshape(B, T, 16, 128)
value = value.reshape(B, T, 16, 128)   # [B, T, Hv, Dv]
```

Split order in `in_proj_qkv` output (and after conv): `[q_part | k_part | v_part]` where each is 2048 dims.

### 6.5 Gate and Decay (lines 649–651)

```python
beta = sigmoid(b)                           # [B, T, 16], fp32 input, output in original dtype
g = -exp(A_log.float()) * softplus(a.float() + dt_bias)   # [B, T, 16], float32
```

Where:
- `A_log` ∈ ℝ^{16}, stored in float32, initialized `uniform(0.01, 16).log()`
- `dt_bias` ∈ ℝ^{16}, initialized to ones, float32
- `a`: output of `in_proj_a`, shape [B, T, 16]
- `g < 0` always (sum of two positive terms, negated)
- `exp(g) ∈ (0, 1)` is the per-head per-token decay factor

### 6.6 Recurrent GDN Update — `torch_recurrent_gated_delta_rule` (lines 474–539)

All ops cast to float32 at line 500. L2-norm applied to q and k:

```python
# q,k: [B, Hv, T, Dk]  (after transpose + repeat-interleave if Hv > Hk)
q = l2norm(q, dim=-1, eps=1e-6)   # q = q / sqrt(sum(q²) + eps)  per head-token
k = l2norm(k, dim=-1, eps=1e-6)
q = q / sqrt(Dk)                  # scale by head dim^{-0.5} = 128^{-0.5}
```

**L2 norm formula** (line 326–329):
```
l2norm(x) = x * rsqrt(sum(x²) + ε)    # sum (not mean!) over Dk
```

**Token-step recurrence** (lines 522–533):
```
S ∈ ℝ^{Hv × Dk × Dv}  (recurrent state)

for t in 0..T-1:
    S = S * exp(g_t)[..., None, None]           # decay: [B, Hv, 1, 1]
    kv_mem = sum_over_Dk(S * k_t[..., None])    # S: [B,Hv,Dk,Dv], k_t: [B,Hv,Dk,1]
                                                  # → kv_mem: [B, Hv, Dv]  (= S^T k_t)
    delta = (v_t - kv_mem) * beta_t[..., None]  # [B, Hv, Dv]  correction term
    S = S + k_t[..., None] * delta[..., None, :]  # outer product: [B,Hv,Dk,1]×[B,Hv,1,Dv]
    y_t = sum_over_Dk(S * q_t[..., None])        # [B, Hv, Dv]  (= S^T q_t)
```

**State layout (HF):** `S[B, Hv, Dk, Dv]` — key dimension is dim-2, value dimension is dim-3.
**State layout (mlx-vlm):** `S[B, Hv, Dv, Dk]` — transposed relative to HF. The math is identical; the memory layout differs.

**Grouped KV:** Since `Hk == Hv == 16` for 0.8B, no GQA repeat occurs.

### 6.7 Chunked Prefill — `torch_chunk_gated_delta_rule` (lines 332–471)

Mathematically equivalent to the token-step recurrence. The chunked algorithm:
1. Pads sequence to multiple of `chunk_size=64`
2. Computes intra-chunk attention and UT (unit lower-triangular) system in parallel
3. Solves triangular systems (using `torch.linalg.solve_triangular`)
4. Sequential scan over chunks to propagate recurrent state

The chunked and recurrent forms give identical outputs (up to floating-point order of operations in fp32). For the NumPy reference, the recurrent form is used.

### 6.8 GDN Gated Norm + Output (lines 731–738)

```python
# core_attn_out: [B, T, Hv, Dv] = [B, T, 16, 128]
core_attn_out = core_attn_out.reshape(-1, Dv)   # [B*T*Hv, 128]
z_flat = z.reshape(-1, Dv)                       # z from in_proj_z: [B*T*Hv, 128]
core_attn_out = norm(core_attn_out, z_flat)       # Qwen3_5RMSNormGated per 128-dim block
core_attn_out = core_attn_out.reshape(B, T, -1)  # [B, T, 2048]
output = out_proj(core_attn_out)                  # [B, T, 1024]  W: 1024×2048
```

The gated RMSNorm (Section 1.2) normalizes `core_attn_out` per 128-dim slice, then multiplies by `silu(z)`.

---

## 7. SwiGLU MLP (`Qwen3_5MLP`, line 900–913)

```
out = down_proj(silu(gate_proj(x)) * up_proj(x))
```

Shapes for 0.8B:
- `x`: [B, T, 1024]
- `gate_proj`, `up_proj`: W ∈ ℝ^{3584×1024}, no bias
- `down_proj`: W ∈ ℝ^{1024×3584}, no bias
- intermediate: [B, T, 3584]

---

## 8. Final Layer Norm + LM Head

```
h = model_norm(h)         # Qwen3_5RMSNorm (1+w), h: [B, T, 1024]
logits = lm_head(h)       # linear W ∈ ℝ^{248320×1024}, no bias
```

`lm_head.weight` is **tied** to `embed_tokens.weight` (lines 1737, 1817). The same [248320, 1024] matrix is used for both embedding lookup and projection to vocabulary.

---

## 9. Dtype Summary

| Computation | Dtype |
|---|---|
| Weights (checkpoint) | bfloat16 |
| Embedding lookup | model dtype (bf16/fp32) |
| All linear projections | model dtype |
| RMSNorm body (`_norm`) | float32 (upcast inside `forward`) |
| RMSNorm weight multiply | float32 × (1 + w_fp32) → cast back |
| GDN gated norm: norm body | float32 |
| GDN gated norm: silu(gate) | float32 (gate upcast for silu) |
| GDN A_log, dt_bias | float32 (always) |
| g = -exp(A_log)*softplus(a+dt_bias) | float32 |
| GDN recurrent state S | float32 |
| GDN q/k L2-norm, scale, recurrence | float32 |
| Attention softmax | float32 (line 816) |
| Attention output gate sigmoid | model dtype |

---

## 10. Chat Template and Special Token IDs

| Token | ID |
|---|---|
| `<|endoftext|>` | 248044 |
| `<|im_start|>` | 248045 |
| `<|im_end|>` | 248046 |
| `<think>` | 248068 |
| `</think>` | 248069 |
| `<|vision_start|>` | 248053 |
| `<|vision_end|>` | 248054 |
| `<|image_pad|>` | 248056 |
| `eos_token_id` | 248046 |
| `pad_token_id` | 248044 |

Chat template (from `tokenizer_config.json`):
```
<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

The model inserts a `<think>...</think>` block after the assistant turn start by default (thinking model).

---

## 11. Surprises / Differences from Standard Qwen3

1. **RMSNorm weight form:** `(1 + w)` with `w` initialized to zero, NOT the standard `w` initialized to one. This is unusual and means the effective scale starts at 1 but is a residual around 1.

2. **Attention output gate:** Sigmoid gate on the flat 2048-dim output BEFORE `o_proj`. Gate comes from the extra half of `q_proj` output. Layout is per-head-interleaved: `[q₀|gate₀|q₁|gate₁|...|q₇|gate₇]` in the 4096-dim q_proj output (after viewing as `[B, T, 8, 512]` and chunking on the last dim).

3. **GDN state layout differs between HF and mlx-vlm:** HF stores state as `[B, Hv, Dk, Dv]` (key-major), mlx-vlm uses `[B, Hv, Dv, Dk]` (value-major). Same math, transposed buffer.

4. **L2 norm (not RMS norm) on GDN q/k:** `x / sqrt(sum(x²) + ε)` using SUM, not mean. Applied in float32 before the head-dim scaling.

5. **MRoPE with `mrope_interleaved=True`:** Frequencies within each 32-entry inv_freq array are interleaved T/H/W at stride 3 (positions 0,1,2 / 3,4,5 / ...). For text-only, T=H=W=sequential position, so it's equivalent to standard RoPE.

6. **GDN conv_dim:** The conv1d input/output is 6144 channels, covering [q_conv | k_conv | v_conv]. `z` (the gate for the gated norm) is projected separately with `in_proj_z` and NOT convolved.

7. **Partial rotary factor 0.25:** Only the first 64 of 256 head dimensions are rotated. The remaining 192 dims are position-unaware. This is significantly smaller than typical (Qwen2 uses full rotary).

8. **HF vs mlx-vlm GDN RMSNorm:** mlx-vlm calls `mx.fast.rms_norm(x, weight, eps)` where weight is ones-init; this matches the HF formula but with different intermediate cast behavior. mlx `_precise_swiglu` upcasts both gate and normalized hidden to float32 before multiplying, then casts result back — same as HF but the silu vs swiglu naming differs; operationally it's `norm_x * silu(gate)`, identical to HF.

9. **`in_proj_qkv` split order:** `[q_part=2048 | k_part=2048 | v_part=2048]` in dim-1 of the [6144,1024] weight matrix. Query channels come first, then key, then value.
