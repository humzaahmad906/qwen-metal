# Qwen3.5 MTP Forward Math

Reference for the Multi-Token Prediction (MTP) head used in Qwen3.5-0.8B.
All code citations are from the mlx-vlm package unless stated otherwise.

## Notation

| Symbol | Shape | Description |
|--------|-------|-------------|
| B | scalar | batch size |
| T | scalar | number of tokens in this call (usually 1) |
| H | 1024 | hidden dimension |
| V | 248320 | vocabulary size |
| `tok[N]` | int | token id at absolute sequence position N |
| `h[N]` | [B,1,H] | backbone post-final-norm hidden at position N |
| `h_mtp1[N]` | [B,1,H] | MTP post-norm hidden at position N after depth-1 call |

## MTP Module Architecture

Source: `mlx_vlm/speculative/drafters/qwen3_5_mtp/qwen3_5_mtp.py` lines 37-50

```
pre_fc_norm_embedding  : RMSNorm(1024)         # normalises embed(tok)
pre_fc_norm_hidden     : RMSNorm(1024)         # normalises backbone h
fc                     : Linear(2048 → 1024, bias=False)
layers[0]              : Qwen3_5DecoderLayer(full_attention only)
norm                   : RMSNorm(1024)
```

The decoder layer uses the SAME config as the backbone but with
`num_hidden_layers=1, full_attention_interval=1` so its single layer is
`full_attention` (not GDN). Source: lines 32-36.

The LM head is NOT a separate parameter. It uses the backbone's
`embed_tokens.weight` directly (tied embeddings,
`_tied_weights_keys` at line 1737 of `modeling_qwen3_5.py`):

```
logits = h_norm @ embed_tokens.weight.T    # [B, T, 248320]
```

## Depth-1 Forward (single draft token)

Given: current token `tok[N]` at absolute position N,
       backbone post-norm hidden `h[N-1]` (the hidden that predicted tok[N]).

```
Step 1  e  = embed_tokens(tok[N])            # [B, 1, 1024]
Step 2  h_ = cat([norm_e(e), norm_h(h[N-1])], dim=-1)  # [B, 1, 2048]
Step 3  h_ = fc(h_)                          # [B, 1, 1024]
Step 4  h_ = decoder_layer(h_, pos_ids=[N], cache=mtp_kv)  # [B, 1, 1024]
Step 5  h_mtp1 = norm(h_)                   # [B, 1, 1024]  (post-norm, stored for chaining)
Step 6  logits = h_mtp1 @ embed_tokens.weight.T  # [B, 1, 248320]
        draft1 = argmax(logits)              # [B, 1]  greedy draft for tok[N+1]
```

Source: `_forward_hidden()` lines 155-182; `draft_block()` lines 426-469.

## Depth-2 Chaining

Given: draft1 and h_mtp1 from depth-1.

```
Step 1  e2  = embed_tokens(draft1)           # [B, 1, 1024]
Step 2  h2_ = cat([norm_e(e2), norm_h(h_mtp1)], dim=-1)  # [B, 1, 2048]
Step 3  h2_ = fc(h2_)                       # [B, 1, 1024]
Step 4  h2_ = decoder_layer(h2_, pos_ids=[N+1], cache=mtp_kv)  # [B, 1, 1024]
Step 5  h_mtp2 = norm(h2_)
Step 6  draft2 = argmax(h_mtp2 @ embed_tokens.weight.T)
```

Key detail: `h_mtp1` (post-norm depth-1 output) is used as the `hidden`
input at depth 2, NOT the backbone's `h[N]`. The backbone hidden input
is replaced by the MTP's own output. Source: `draft_block()` lines 459-465,
where `h_prev = self._forward_token(tok, h_prev, ...)` replaces `h_prev`
with the MTP layer output at each iteration.

## Depth-3 Chaining

Same pattern: (embed(draft2), h_mtp2) → decoder_layer → h_mtp3 → draft3.

## KV Cache Handling

The MTP decoder layer is `full_attention` (standard KV attention, no GDN).
It uses a plain `DynamicCache` (without config), not the backbone's
`DynamicCache(config=self.config)` which sets up hybrid recurrent+KV layers.

At each speculative decoding ROUND (k proposals):
- MTP cache grows by k new KV entries (one per depth call)
- After verification accepts `a` out of k proposals: trim MTP cache back by `k - a` entries
- Source: `accept_verified_tokens()` lines 277-313

Backbone cache: managed by `Qwen3_5TextModel` itself via the internal
`DynamicCache(config=self.config)` at `modeling_qwen3_5.py` line 1320.
Backbone and MTP caches are SEPARATE objects.

## Position Embedding

The backbone uses MRoPE with 4 channels (text, temporal, height, width).
For text-only inference all 4 channels carry the same 1D position:
`position_ids` shaped `[4, B, T]`.

The backbone forward strips the first channel for recurrent-attention position
tracking and feeds `position_ids[1:]` (shape `[3, B, T]`) to `rotary_emb`.
Source: `modeling_qwen3_5.py` lines 1331-1352.

For the MTP layer's position embedding:
- MTP at depth 1 at absolute position N: `pos_ids = [[[N]]]` shaped `[3, 1, 1]`
- MTP at depth 2: `pos_ids = [[[N+1]]]`
- In teacher-forcing on T tokens: `pos_ids` shaped `[3, 1, T]` with values `[N, N+1, ..., N+T-1]`

The same `backbone.rotary_emb` module is reused for the MTP layer's position
embeddings (mrope_section `[11, 11, 10]`, partial_rotary_factor 0.25,
head_dim_rope = 256 × 0.25 = 64 dims).

## Weight Shapes (HF safetensors)

All 15 MTP keys live under prefix `mtp.` in `model.safetensors-00001-of-00001.safetensors`:

| Key (without `mtp.` prefix) | Shape | Notes |
|------------------------------|-------|-------|
| `pre_fc_norm_embedding.weight` | [1024] | (1+w) norm, w stored as 0s |
| `pre_fc_norm_hidden.weight` | [1024] | (1+w) norm, w stored as 0s |
| `fc.weight` | [1024, 2048] | Linear 2048→1024 |
| `layers.0.input_layernorm.weight` | [1024] | (1+w) norm |
| `layers.0.self_attn.q_proj.weight` | [4096, 1024] | 8 heads × 256 head_dim × 2 (gate) |
| `layers.0.self_attn.k_proj.weight` | [512, 1024] | 2 KV heads × 256 head_dim |
| `layers.0.self_attn.v_proj.weight` | [512, 1024] | |
| `layers.0.self_attn.o_proj.weight` | [1024, 2048] | o_proj input = 8 × 256 |
| `layers.0.self_attn.q_norm.weight` | [256] | per-head QK norm |
| `layers.0.self_attn.k_norm.weight` | [256] | |
| `layers.0.mlp.gate_proj.weight` | [3584, 1024] | intermediate_size=3584 |
| `layers.0.mlp.up_proj.weight` | [3584, 1024] | |
| `layers.0.mlp.down_proj.weight` | [1024, 3584] | |
| `layers.0.post_attention_layernorm.weight` | [1024] | (1+w) norm |
| `norm.weight` | [1024] | final MTP norm, (1+w) form |

## RMSNorm (1+w) Form

HF implementation (`Qwen3_5RMSNorm`, `modeling_qwen3_5.py` line 917):
```python
self.weight = nn.Parameter(torch.zeros(hidden_size))  # zero-init

def forward(self, x):
    output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    output = output * (1.0 + self.weight.float())   # <-- 1+w here
    return output.type_as(x)
```

Weights are stored as ZERO in the safetensors file and loaded directly into
the HF model. The HF `Qwen3_5RMSNorm` adds 1.0 at runtime. No manual
adjustment needed when using the HF model class.

The mlx-vlm `sanitize()` function (line 486) adds `+1.0` to these weights
because MLX's `nn.RMSNorm` does NOT add 1.0 internally.

## Attention Gate

Source: `modeling_qwen3_5.py` lines 836-894.

`q_proj` outputs `num_attention_heads × head_dim × 2 = 4096` values.
These are split into `query_states` and `gate` (each `[B, H_A, T, D]`).
After attention:
```
attn_output = attn_output * torch.sigmoid(gate.reshape(*input_shape, -1))
```
Gate activates on the flat 2048-dim attention output BEFORE `o_proj`.

## Ambiguities and Caveats

1. **backbone_h definition**: The backbone hidden fed to MTP is the
   post-final-norm output (`model.norm(h)` = `last_hidden_state`).
   This is confirmed by the mlx-vlm `mtp.py` line that sets
   `hidden = hidden[:, -1:]` (the prefill's last_hidden_state slice).

2. **No MTP prefill warmup in this study**: In production mlx-vlm, the
   MTP cache is warmed up over the prompt via `prefill_from_target_hidden`.
   This study starts MTP fresh (empty KV cache), which slightly
   underestimates acceptance rate for early generated tokens.

3. **Teacher-forcing vs autoregressive**: This study measures MTP
   acceptance on backbone's greedy predictions over a fixed text
   corpus (wikitext-2). In real speculative decoding the backbone
   generates its own text; acceptance may differ modestly.

4. **Depth-k independence**: Depth-k chaining at step N depends on
   the MTP's OWN depth-(k-1) hidden, not the backbone's hidden at N+k-1.
   The backbone is NOT called again between depth steps.

5. **Shared weights**: All calls to `mtp.layers[0]`, regardless of
   depth, use the SAME decoder layer weights. The chaining is purely
   through hidden state propagation.
