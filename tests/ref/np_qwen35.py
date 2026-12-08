"""
Pure-NumPy (float32/float64) reference implementation of the Qwen3.5 text forward pass.

Loads weights from safetensors. Intended as a golden reference for per-op tests.
All functions operate on np.ndarray; inputs and outputs are documented with shapes.

Naming conventions for 0.8B config:
  B  = batch size
  T  = sequence length
  d  = hidden_size = 1024
  Hq = num_attention_heads = 8
  Hk = num_key_value_heads = 2
  hd = head_dim = 256
  r  = rotary_dim = 64
  Hi = linear_num_key_heads = linear_num_value_heads = 16
  Dk = linear_key_head_dim = 128
  Dv = linear_value_head_dim = 128
  Im = intermediate_size = 3584
  V  = vocab_size = 248320
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GDNConfig:
    num_k_heads: int = 16
    num_v_heads: int = 16
    head_k_dim: int = 128
    head_v_dim: int = 128
    conv_kernel_size: int = 4
    hidden_size: int = 1024
    rms_norm_eps: float = 1e-6


@dataclass
class AttnConfig:
    num_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 256
    hidden_size: int = 1024
    rotary_dim: int = 64   # head_dim * partial_rotary_factor = 256 * 0.25
    rope_theta: float = 1e7
    mrope_section: tuple = (11, 11, 10)
    rms_norm_eps: float = 1e-6


@dataclass
class ModelConfig:
    hidden_size: int = 1024
    num_layers: int = 24
    intermediate_size: int = 3584
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    # layer 3,7,11,15,19,23 are full attention; rest are GDN
    layer_types: list = field(default_factory=lambda: [
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ])
    gdn: GDNConfig = field(default_factory=GDNConfig)
    attn: AttnConfig = field(default_factory=AttnConfig)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Qwen3_5RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + weight).

    HF lines 916-934. Weight is zero-centered: effective scale = 1 + w.

    Args:
        x:      [..., D]  input (any dtype)
        weight: [D]       norm weight (zero-initialized at training start)
        eps:    float     variance epsilon

    Returns:
        [..., D]  same dtype as input
    """
    input_dtype = x.dtype
    x_f = x.astype(np.float32)
    variance = np.mean(x_f ** 2, axis=-1, keepdims=True)
    x_normed = x_f * np.reciprocal(np.sqrt(variance + eps))
    # (1 + weight) form — weight initialized to 0, effective scale is 1 at init
    out = x_normed * (1.0 + weight.astype(np.float32))
    return out.astype(input_dtype)


def gated_rms_norm(
    x: np.ndarray, gate: np.ndarray, weight: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Qwen3_5RMSNormGated: (x/rms(x)) * weight * silu(gate).

    HF lines 193-210. Weight is ones-initialized. Gate is cast to fp32 for silu.

    Args:
        x:      [..., D]  hidden states (any dtype)
        gate:   [..., D]  gate values (any dtype)
        weight: [D]       norm weight (ones-initialized)
        eps:    float     variance epsilon

    Returns:
        [..., D]  same dtype as x
    """
    input_dtype = x.dtype
    x_f = x.astype(np.float32)
    variance = np.mean(x_f ** 2, axis=-1, keepdims=True)
    x_normed = x_f * np.reciprocal(np.sqrt(variance + eps))
    # Weight multiply happens after cast-back (HF line 207)
    x_normed_cast = x_normed.astype(input_dtype)
    x_weighted = weight.astype(input_dtype) * x_normed_cast
    # Gate in fp32 for silu
    gate_f = gate.astype(np.float32)
    silu_gate = gate_f * (1.0 / (1.0 + np.exp(-gate_f)))  # silu(x) = x * sigmoid(x)
    out = x_weighted * silu_gate.astype(input_dtype)
    return out.astype(input_dtype)


def l2norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """L2 normalize along last dim (sum, not mean).

    HF lines 326-329: inv_norm = rsqrt(sum(x*x) + eps).
    Used for GDN query and key vectors in the recurrence.

    Args:
        x:   [..., D]
        eps: float

    Returns:
        [..., D]  normalized, same dtype as input
    """
    sq_sum = np.sum(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    inv_norm = np.reciprocal(np.sqrt(sq_sum + eps))
    return (x.astype(np.float32) * inv_norm).astype(x.dtype)


# ---------------------------------------------------------------------------
# M-RoPE
# ---------------------------------------------------------------------------

def build_inv_freq(rope_theta: float = 1e7, rotary_dim: int = 64) -> np.ndarray:
    """Compute inv_freq for the text rotary embedding.

    HF lines 147-165. rotary_dim = head_dim * partial_rotary_factor = 256 * 0.25 = 64.

    Returns:
        [rotary_dim // 2 = 32]  float32
    """
    half_dim = rotary_dim // 2  # 32
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    return inv_freq  # [32]


def mrope_frequencies(
    position_ids: np.ndarray,
    inv_freq: np.ndarray,
    mrope_section: tuple = (11, 11, 10),
) -> tuple:
    """Compute M-RoPE cos/sin for text-only (or general T/H/W positions).

    HF lines 168-189.

    Args:
        position_ids: [3, B, T]  T/H/W positions (all equal for text-only)
        inv_freq:     [32]       inverse frequencies
        mrope_section: (11, 11, 10)  T, H, W frequency slots

    Returns:
        cos: [B, T, 64]  float32
        sin: [B, T, 64]  float32
    """
    # freqs: [3, B, T, 32]
    freqs = position_ids[..., np.newaxis].astype(np.float32) * inv_freq  # broadcast

    cos_3 = np.cos(freqs)  # [3, B, T, 32]
    sin_3 = np.sin(freqs)

    def recompose(freq_3):
        # freq_3: [3, B, T, 32]
        # Start from T channel (index 0) and overwrite H and W slots
        freqs_thw = freq_3[0].copy()   # [B, T, 32]

        # H channel (dim=1, offset=1): length = mrope_section[1]*3 = 33
        # idx = slice(1, 33, 3) → [1,4,7,10,13,16,19,22,25,28,31]
        h_idx = list(range(1, mrope_section[1] * 3, 3))  # 11 elements
        freqs_thw[..., h_idx] = freq_3[1][..., h_idx]

        # W channel (dim=2, offset=2): length = mrope_section[2]*3 = 30
        # idx = slice(2, 30, 3) → [2,5,8,11,14,17,20,23,26,29]
        w_idx = list(range(2, mrope_section[2] * 3, 3))  # 10 elements
        freqs_thw[..., w_idx] = freq_3[2][..., w_idx]

        # Double: cat([freqs_thw, freqs_thw], dim=-1) → [B, T, 64]
        return np.concatenate([freqs_thw, freqs_thw], axis=-1)

    cos = recompose(cos_3)
    sin = recompose(sin_3)
    return cos, sin  # [B, T, 64]


def rotate_half(x: np.ndarray) -> np.ndarray:
    """Split-half rotation: cat([-x2, x1]) where x1=x[..., :D//2], x2=x[..., D//2:].

    HF lines 741-745. Used in apply_rotary_pos_emb.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_mrope(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    rotary_dim: int = 64,
) -> tuple:
    """Apply M-RoPE to query and key tensors.

    HF lines 749-784. Only the first rotary_dim=64 dims are rotated.

    Args:
        q:   [B, Hq, T, hd=256]
        k:   [B, Hk, T, hd=256]
        cos: [B, T, rotary_dim=64]
        sin: [B, T, rotary_dim=64]

    Returns:
        q_embed, k_embed: same shapes as input
    """
    # Unsqueeze for head broadcast: [B, 1, T, 64]
    cos_hd = cos[:, np.newaxis, :, :]  # [B, 1, T, 64]
    sin_hd = sin[:, np.newaxis, :, :]

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = q_rot * cos_hd + rotate_half(q_rot) * sin_hd
    k_embed = k_rot * cos_hd + rotate_half(k_rot) * sin_hd

    q_embed = np.concatenate([q_embed, q_pass], axis=-1)
    k_embed = np.concatenate([k_embed, k_pass], axis=-1)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Causal depthwise conv1d
# ---------------------------------------------------------------------------

def causal_conv1d_prefill(
    x: np.ndarray, weight: np.ndarray, prev_state: Optional[np.ndarray] = None
) -> tuple:
    """Causal depthwise conv1d for prefill.

    HF lines 245-267 (causal_conv1d_fn) + lines 304-321 (causal_conv1d_forward).

    Args:
        x:          [B, C, T]  input (C = conv_dim = 6144)
        weight:     [C, K=4]   depthwise conv weights (squeezed from [C, 1, K])
        prev_state: [B, C, K-1=3] prior conv state (zeros if None / first prefill)

    Returns:
        out:       [B, C, T]  convolved + silu activated
        new_state: [B, C, 3]  last K-1 inputs (for decode)
    """
    B, C, T = x.shape
    K = weight.shape[-1]  # 4
    state_len = K - 1  # 3

    if prev_state is None:
        prev_state = np.zeros((B, C, state_len), dtype=x.dtype)

    # Prepend state to input → [B, C, state_len + T]
    x_padded = np.concatenate([prev_state, x], axis=-1)  # [B, C, 3+T]

    # Apply causal depthwise conv: each channel independently
    # out[c, t] = sum_{k=0}^{K-1} weight[c, k] * x_padded[c, t+k]
    # for t in 0..T-1
    out = np.zeros((B, C, T), dtype=np.float32)
    for k in range(K):
        out += weight[:, k][np.newaxis, :, np.newaxis] * x_padded[:, :, k: k + T].astype(np.float32)

    # Save last K-1 of the original input as new conv state
    new_state = x[:, :, -state_len:]  # [B, C, 3]

    # silu activation
    out_act = out * (1.0 / (1.0 + np.exp(-out)))
    return out_act.astype(x.dtype), new_state.astype(x.dtype)


def causal_conv1d_decode(
    x: np.ndarray, weight: np.ndarray, conv_state: np.ndarray
) -> tuple:
    """Single-token causal depthwise conv1d for decode.

    HF lines 225-242 (causal_conv1d_update).

    Args:
        x:          [B, C, 1]  new token
        weight:     [C, K=4]   depthwise weights
        conv_state: [B, C, K-1=3]  prior K-1 inputs

    Returns:
        out:       [B, C, 1]  convolved + silu
        new_state: [B, C, 3]  updated state
    """
    K = weight.shape[-1]
    state_len = K - 1

    # Concatenate: [state | new] = [B, C, K]
    h = np.concatenate([conv_state, x], axis=-1)  # [B, C, 4]
    new_state = h[:, :, -state_len:]              # [B, C, 3]

    # Dot product: sum_k weight[c,k] * h[b, c, k]
    out = np.sum(weight[np.newaxis, :, :] * h.astype(np.float32), axis=-1, keepdims=True)  # [B, C, 1]
    out_act = out * (1.0 / (1.0 + np.exp(-out)))
    return out_act.astype(x.dtype), new_state.astype(x.dtype)


# ---------------------------------------------------------------------------
# GDN recurrence
# ---------------------------------------------------------------------------

def gdn_recurrent(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    initial_state: Optional[np.ndarray] = None,
    output_final_state: bool = True,
) -> tuple:
    """Token-step Gated Delta Rule recurrence (HF torch_recurrent_gated_delta_rule).

    HF lines 474-539. All ops in float32.

    Args:
        query: [B, T, Hk, Dk]  not yet transposed
        key:   [B, T, Hk, Dk]
        value: [B, T, Hv, Dv]
        g:     [B, T, Hv]      log-domain decay (must be <= 0)
        beta:  [B, T, Hv]      update gate in (0, 1)
        initial_state: [B, Hv, Dk, Dv]  or None → zeros

    Returns:
        out:         [B, T, Hv, Dv]
        final_state: [B, Hv, Dk, Dv] if output_final_state else None
    """
    B, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[2], value.shape[3]

    # Cast everything to float32
    q = query.astype(np.float32)   # [B, T, Hk, Dk]
    k = key.astype(np.float32)
    v = value.astype(np.float32)
    g_f = g.astype(np.float32)     # [B, T, Hv]
    b_f = beta.astype(np.float32)  # [B, T, Hv]

    # Grouped: if Hv > Hk, repeat q and k (not applicable for 0.8B where Hk==Hv)
    if Hv != Hk:
        rep = Hv // Hk
        q = np.repeat(q, rep, axis=2)   # [B, T, Hv, Dk]
        k = np.repeat(k, rep, axis=2)

    # L2-normalize q and k per head (HF lines 505-511)
    sq_q = np.sum(q ** 2, axis=-1, keepdims=True)
    q = q * np.reciprocal(np.sqrt(sq_q + 1e-6))
    sq_k = np.sum(k ** 2, axis=-1, keepdims=True)
    k = k * np.reciprocal(np.sqrt(sq_k + 1e-6))

    # Scale q by head dimension (HF line 510: q / Dk**0.5)
    q = q / np.sqrt(Dk)

    # Transpose to [B, Hv, T, Dk]
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)   # [B, Hv, T, Dv]
    g_f = g_f.transpose(0, 2, 1)  # [B, Hv, T]
    b_f = b_f.transpose(0, 2, 1)  # [B, Hv, T]

    # Recurrent state [B, Hv, Dk, Dv]
    if initial_state is None:
        S = np.zeros((B, Hv, Dk, Dv), dtype=np.float32)
    else:
        S = initial_state.astype(np.float32)

    out = np.zeros((B, Hv, T, Dv), dtype=np.float32)

    for t in range(T):
        q_t = q[:, :, t, :]      # [B, Hv, Dk]
        k_t = k[:, :, t, :]      # [B, Hv, Dk]
        v_t = v[:, :, t, :]      # [B, Hv, Dv]
        g_t = g_f[:, :, t]       # [B, Hv]
        b_t = b_f[:, :, t]       # [B, Hv]

        # Decay: S = S * exp(g_t)  (g_t < 0, so this shrinks S)
        decay = np.exp(g_t)[:, :, np.newaxis, np.newaxis]  # [B, Hv, 1, 1]
        S = S * decay

        # kv_mem = S^T k_t: sum over Dk dim
        # S: [B, Hv, Dk, Dv], k_t: [B, Hv, Dk]
        # kv_mem[b, h, dv] = sum_dk S[b, h, dk, dv] * k_t[b, h, dk]
        kv_mem = np.sum(S * k_t[:, :, :, np.newaxis], axis=2)  # [B, Hv, Dv]

        # delta = beta * (v - kv_mem)
        delta = (v_t - kv_mem) * b_t[:, :, np.newaxis]  # [B, Hv, Dv]

        # Outer product update: S += k_t ⊗ delta
        # k_t: [B, Hv, Dk, 1], delta: [B, Hv, 1, Dv]
        S = S + k_t[:, :, :, np.newaxis] * delta[:, :, np.newaxis, :]

        # Output: sum over Dk dim
        out[:, :, t, :] = np.sum(S * q_t[:, :, :, np.newaxis], axis=2)  # [B, Hv, Dv]

    # Transpose back to [B, T, Hv, Dv]
    out = out.transpose(0, 2, 1, 3).astype(query.dtype)

    final_state = S if output_final_state else None
    return out, final_state


def gdn_decode_step(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
) -> tuple:
    """Single-token GDN recurrence step (decode).

    Args:
        query: [B, 1, Hk, Dk]
        key:   [B, 1, Hk, Dk]
        value: [B, 1, Hv, Dv]
        g:     [B, 1, Hv]
        beta:  [B, 1, Hv]
        state: [B, Hv, Dk, Dv]

    Returns:
        out:       [B, 1, Hv, Dv]
        new_state: [B, Hv, Dk, Dv]
    """
    out, new_state = gdn_recurrent(query, key, value, g, beta, initial_state=state, output_final_state=True)
    return out, new_state


# ---------------------------------------------------------------------------
# Full attention with KV cache
# ---------------------------------------------------------------------------

@dataclass
class KVCache:
    """Simple KV cache for full attention decode."""
    k: Optional[np.ndarray] = None   # [B, Hk, T_cache, hd]
    v: Optional[np.ndarray] = None   # [B, Hk, T_cache, hd]


def attention_prefill(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal_mask: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
) -> tuple:
    """Eager scaled dot-product attention with optional causal mask.

    HF lines 799-821. Softmax computed in float32.

    Args:
        q: [B, Hq, T, hd]
        k: [B, Hk, T, hd]  (before GQA repeat)
        v: [B, Hk, T, hd]
        causal_mask: [B, 1, T, T] or None (additive, 0 or -inf)
        scale: float or None → head_dim^{-0.5}

    Returns:
        out:    [B, Hq, T, hd]
        weights: [B, Hq, T, T]  (fp32)
    """
    B, Hq, T, hd = q.shape
    Hk = k.shape[1]
    n_rep = Hq // Hk  # GQA repeat factor

    if scale is None:
        scale = hd ** -0.5

    # GQA: repeat k, v
    if n_rep > 1:
        k = np.repeat(k, n_rep, axis=1)  # [B, Hq, T, hd]
        v = np.repeat(v, n_rep, axis=1)

    attn_weights = np.matmul(q.astype(np.float32), k.astype(np.float32).transpose(0, 1, 3, 2)) * scale
    if causal_mask is not None:
        attn_weights = attn_weights + causal_mask.astype(np.float32)

    attn_weights = _softmax(attn_weights, axis=-1)  # fp32 softmax
    out = np.matmul(attn_weights, v.astype(np.float32))  # [B, Hq, T, hd]
    return out.astype(q.dtype), attn_weights


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def build_causal_mask(T: int, T_past: int = 0) -> np.ndarray:
    """Build additive causal mask for attention.

    Returns:
        mask: [1, 1, T, T+T_past]  float32, 0 for attend, -inf for mask
    """
    total = T + T_past
    # For position i (from T_past to T_past+T-1), can attend to j in [0, i]
    # In matrix form: q-index is row (0..T-1), kv-index is col (0..total-1)
    mask = np.zeros((T, total), dtype=np.float32)
    for i in range(T):
        # future keys relative to q position i + T_past are masked
        future_start = T_past + i + 1
        mask[i, future_start:] = -np.inf
    return mask[np.newaxis, np.newaxis, :, :]   # [1, 1, T, total]


def attention_decode(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    kv_cache: KVCache,
    scale: Optional[float] = None,
) -> tuple:
    """Single-token attention decode step with KV cache.

    Args:
        q: [B, Hq, 1, hd]
        k: [B, Hk, 1, hd]  new key
        v: [B, Hk, 1, hd]  new value
        kv_cache: holds previous k, v

    Returns:
        out:       [B, Hq, 1, hd]
        kv_cache:  updated (in-place modification)
    """
    if kv_cache.k is None:
        kv_cache.k = k
        kv_cache.v = v
    else:
        kv_cache.k = np.concatenate([kv_cache.k, k], axis=2)
        kv_cache.v = np.concatenate([kv_cache.v, v], axis=2)

    B, Hq, _, hd = q.shape
    Hk = kv_cache.k.shape[1]
    n_rep = Hq // Hk

    if scale is None:
        scale = hd ** -0.5

    k_all = kv_cache.k  # [B, Hk, T_cache, hd]
    v_all = kv_cache.v  # [B, Hk, T_cache, hd]

    if n_rep > 1:
        k_all = np.repeat(k_all, n_rep, axis=1)
        v_all = np.repeat(v_all, n_rep, axis=1)

    # q: [B, Hq, 1, hd], k_all: [B, Hq, T_cache, hd]
    attn_weights = np.matmul(
        q.astype(np.float32),
        k_all.astype(np.float32).transpose(0, 1, 3, 2)
    ) * scale  # [B, Hq, 1, T_cache]

    attn_weights = _softmax(attn_weights, axis=-1)
    out = np.matmul(attn_weights, v_all.astype(np.float32))  # [B, Hq, 1, hd]
    return out.astype(q.dtype), kv_cache


# ---------------------------------------------------------------------------
# SwiGLU MLP
# ---------------------------------------------------------------------------

def swiglu(
    x: np.ndarray,
    gate_weight: np.ndarray,
    up_weight: np.ndarray,
    down_weight: np.ndarray,
) -> np.ndarray:
    """SwiGLU MLP: down(silu(gate(x)) * up(x)).

    HF lines 911-913.

    Args:
        x:            [B, T, d=1024]
        gate_weight:  [3584, 1024]
        up_weight:    [3584, 1024]
        down_weight:  [1024, 3584]

    Returns:
        [B, T, 1024]
    """
    gate = x @ gate_weight.T.astype(x.dtype)   # [B, T, 3584]
    up   = x @ up_weight.T.astype(x.dtype)
    act  = gate * (1.0 / (1.0 + np.exp(-gate.astype(np.float32)))).astype(gate.dtype)
    hidden = act * up                           # [B, T, 3584]
    return hidden @ down_weight.T.astype(x.dtype)   # [B, T, 1024]


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_weights(model_dir: str) -> dict:
    """Load all text model weights from safetensors into a dict of float32 numpy arrays.

    Uses the safetensors numpy API (no torch dependency).

    Args:
        model_dir: path to Qwen3.5-0.8B model directory

    Returns:
        dict mapping weight name → np.ndarray (float32)
    """
    from safetensors import safe_open

    model_dir = Path(model_dir)
    index_file = model_dir / "model.safetensors.index.json"

    if index_file.exists():
        import json
        with open(index_file) as f:
            index = json.load(f)
        weight_map = index["weight_map"]
        # Collect unique shard files
        shards = sorted(set(weight_map.values()))
    else:
        # Single file
        shards = ["model.safetensors"]
        weight_map = None

    weights = {}
    for shard in shards:
        shard_path = model_dir / shard
        # Use pytorch framework since weights may be bfloat16, which numpy doesn't support
        with safe_open(str(shard_path), framework="pt") as f:
            for key in f.keys():
                # Skip MTP and vision weights
                if key.startswith("mtp.") or ".visual." in key:
                    continue
                tensor = f.get_tensor(key)
                weights[key] = tensor.float().numpy()
    return weights


def _strip_prefix(weights: dict, prefix: str) -> dict:
    """Strip a common prefix from weight keys."""
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


# ---------------------------------------------------------------------------
# Single-layer forward passes
# ---------------------------------------------------------------------------

def gdn_layer_forward(
    x: np.ndarray,
    weights: dict,
    layer_prefix: str,
    conv_state: Optional[np.ndarray] = None,
    gdn_state: Optional[np.ndarray] = None,
    decode: bool = False,
    capture_intermediates: bool = False,
) -> tuple:
    """GDN (linear_attention) decoder layer forward pass.

    Args:
        x:              [B, T, 1024]  pre-norm input
        weights:        full weights dict
        layer_prefix:   e.g. "model.language_model.layers.0."
        conv_state:     [B, 6144, 3]  conv state for decode
        gdn_state:      [B, 16, 128, 128]  recurrent state for decode
        decode:         bool  True = single token, use states
        capture_intermediates: bool  return dict of intermediate tensors

    Returns:
        attn_out:       [B, T, 1024]
        new_conv_state: [B, 6144, 3]
        new_gdn_state:  [B, 16, 128, 128]
        intermediates:  dict (if capture_intermediates) else None
    """
    p = layer_prefix + "linear_attn."
    rms_eps = 1e-6

    # --- Input projections ---
    # in_proj_qkv: [6144, 1024]
    mixed_qkv = x @ weights[p + "in_proj_qkv.weight"].T   # [B, T, 6144]
    z = x @ weights[p + "in_proj_z.weight"].T              # [B, T, 2048]
    b = x @ weights[p + "in_proj_b.weight"].T              # [B, T, 16]
    a = x @ weights[p + "in_proj_a.weight"].T              # [B, T, 16]

    # --- Causal depthwise conv1d on qkv ---
    # conv1d.weight: [6144, 1, 4] → squeeze to [6144, 4]
    conv_weight = weights[p + "conv1d.weight"].squeeze(1)  # [6144, 4]
    B, T, _ = x.shape
    mixed_qkv_t = mixed_qkv.transpose(0, 2, 1)  # [B, 6144, T]

    if decode:
        mixed_qkv_conv, new_conv_state = causal_conv1d_decode(mixed_qkv_t, conv_weight, conv_state)
    else:
        mixed_qkv_conv, new_conv_state = causal_conv1d_prefill(mixed_qkv_t, conv_weight, conv_state)

    mixed_qkv_out = mixed_qkv_conv.transpose(0, 2, 1)  # [B, T, 6144]

    # --- Split QKV ---
    key_dim = 2048
    q_raw, k_raw, v_raw = (
        mixed_qkv_out[:, :, :key_dim],
        mixed_qkv_out[:, :, key_dim:2*key_dim],
        mixed_qkv_out[:, :, 2*key_dim:],
    )
    q_hd = q_raw.reshape(B, T, 16, 128)   # [B, T, Hk, Dk]
    k_hd = k_raw.reshape(B, T, 16, 128)
    v_hd = v_raw.reshape(B, T, 16, 128)   # [B, T, Hv, Dv]

    # --- Compute beta and g (always float32) ---
    beta = 1.0 / (1.0 + np.exp(-b.astype(np.float32)))  # [B, T, 16]
    A_log = weights[p + "A_log"].astype(np.float32)      # [16]
    dt_bias = weights[p + "dt_bias"].astype(np.float32)  # [16]
    softplus_a = np.log1p(np.exp((a.astype(np.float32) + dt_bias)))  # [B, T, 16]
    g = -np.exp(A_log) * softplus_a   # [B, T, 16], fp32, all negative

    # --- GDN recurrence ---
    if decode:
        core_out, new_gdn_state = gdn_decode_step(q_hd, k_hd, v_hd, g, beta, gdn_state)
    else:
        core_out, new_gdn_state = gdn_recurrent(
            q_hd, k_hd, v_hd, g, beta,
            initial_state=gdn_state,
            output_final_state=True,
        )

    # core_out: [B, T, Hv, Dv] = [B, T, 16, 128]
    # z: [B, T, 2048] → reshape [B, T, 16, 128]
    z_hd = z.reshape(B, T, 16, 128)

    # --- Gated RMSNorm (per 128-dim block) ---
    norm_w = weights[p + "norm.weight"]  # [128], ones-init
    core_flat = core_out.reshape(-1, 128)   # [B*T*16, 128]
    z_flat = z_hd.reshape(-1, 128)         # [B*T*16, 128]
    normed = gated_rms_norm(core_flat, z_flat, norm_w, rms_eps)  # [B*T*16, 128]
    normed = normed.reshape(B, T, 2048)

    # --- Output projection ---
    out = normed @ weights[p + "out_proj.weight"].T   # [B, T, 1024]

    intermediates = None
    if capture_intermediates:
        intermediates = {
            "normed_input": x,
            "mixed_qkv_before_conv": mixed_qkv,
            "conv_out": mixed_qkv_out,
            "q": q_hd, "k": k_hd, "v": v_hd,
            "g": g, "beta": beta,
            "z": z_hd,
            "core_out": core_out,
            "gated_norm_out": normed,
            "attn_out": out,
        }

    return out, new_conv_state, new_gdn_state, intermediates


def attn_layer_forward(
    x: np.ndarray,
    weights: dict,
    layer_prefix: str,
    cos: np.ndarray,
    sin: np.ndarray,
    kv_cache: Optional[KVCache] = None,
    decode: bool = False,
    capture_intermediates: bool = False,
) -> tuple:
    """Full attention decoder layer forward pass.

    Args:
        x:            [B, T, 1024]
        weights:      full weights dict
        layer_prefix: e.g. "model.language_model.layers.3."
        cos, sin:     [B, T, 64]  M-RoPE cos/sin
        kv_cache:     KVCache or None
        decode:       bool  True = single-token

    Returns:
        attn_out:  [B, T, 1024]
        kv_cache:  updated KVCache
        intermediates: dict or None
    """
    p = layer_prefix + "self_attn."
    B, T, d = x.shape
    rms_eps = 1e-6
    hd = 256
    Hq, Hk = 8, 2
    rotary_dim = 64

    # Q projection: [B, T, 4096]
    q_proj_out = x @ weights[p + "q_proj.weight"].T   # [B, T, 4096]
    # Reshape to [B, T, 8, 512], split into q and gate on last dim
    q_proj_view = q_proj_out.reshape(B, T, Hq, hd * 2)
    query_states = q_proj_view[:, :, :, :hd]    # [B, T, 8, 256]
    gate = q_proj_view[:, :, :, hd:]            # [B, T, 8, 256]
    gate = gate.reshape(B, T, Hq * hd)          # [B, T, 2048]

    # q_norm: Qwen3_5RMSNorm on [B, T, 8, 256]
    q_norm_w = weights[p + "q_norm.weight"]     # [256], zero-init
    query_states = rms_norm(query_states.reshape(B, T * Hq, hd), q_norm_w, rms_eps)
    query_states = query_states.reshape(B, T, Hq, hd)

    # K projection + k_norm
    k_proj_out = x @ weights[p + "k_proj.weight"].T   # [B, T, 512]
    k_proj_view = k_proj_out.reshape(B, T, Hk, hd)
    k_norm_w = weights[p + "k_norm.weight"]           # [256], zero-init
    key_states = rms_norm(k_proj_view.reshape(B, T * Hk, hd), k_norm_w, rms_eps)
    key_states = key_states.reshape(B, T, Hk, hd)

    # V projection (no norm)
    v_proj_out = x @ weights[p + "v_proj.weight"].T   # [B, T, 512]
    value_states = v_proj_out.reshape(B, T, Hk, hd)

    # Transpose to [B, H, T, hd] for RoPE and attention
    q_t = query_states.transpose(0, 2, 1, 3)   # [B, 8, T, 256]
    k_t = key_states.transpose(0, 2, 1, 3)     # [B, 2, T, 256]
    v_t = value_states.transpose(0, 2, 1, 3)   # [B, 2, T, 256]

    # Apply M-RoPE
    q_t, k_t = apply_mrope(q_t, k_t, cos, sin, rotary_dim)

    # KV cache update
    if decode:
        attn_out, kv_cache = attention_decode(q_t, k_t, v_t, kv_cache)
    else:
        if kv_cache is None:
            kv_cache = KVCache()
        kv_cache.k = k_t
        kv_cache.v = v_t
        T_past = 0
        causal_mask = build_causal_mask(T, T_past)
        attn_out, _ = attention_prefill(q_t, k_t, v_t, causal_mask)

    # attn_out: [B, Hq, T, hd] → [B, T, Hq*hd]
    attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, Hq * hd)

    # Sigmoid output gate (line 894)
    attn_out = attn_out * (1.0 / (1.0 + np.exp(-gate.astype(np.float32)))).astype(attn_out.dtype)

    # Output projection
    attn_out = attn_out @ weights[p + "o_proj.weight"].T   # [B, T, 1024]

    intermediates = None
    if capture_intermediates:
        intermediates = {
            "normed_input": x,
            "q": query_states, "k": key_states, "v": value_states,
            "gate": gate,
            "q_rope": q_t, "k_rope": k_t,
            "attn_out_pre_gate": attn_out,
        }

    return attn_out, kv_cache, intermediates


# ---------------------------------------------------------------------------
# Full forward pass
# ---------------------------------------------------------------------------

@dataclass
class ForwardCache:
    """Cache for incremental decoding."""
    conv_states: list = field(default_factory=list)   # per GDN layer: [B, 6144, 3] or None
    gdn_states: list = field(default_factory=list)    # per GDN layer: [B, 16, 128, 128] or None
    kv_caches: list = field(default_factory=list)     # per full-attn layer: KVCache or None
    seq_len: int = 0  # total tokens processed so far

    def __post_init__(self):
        # pre-allocate None slots for 24 layers
        if not self.conv_states:
            self.conv_states = [None] * 24
        if not self.gdn_states:
            self.gdn_states = [None] * 24
        if not self.kv_caches:
            self.kv_caches = [None] * 24


def forward(
    input_ids: np.ndarray,
    weights: dict,
    config: ModelConfig = None,
    cache: Optional[ForwardCache] = None,
    capture_layer_outputs: bool = False,
    capture_layer0_intermediates: bool = False,
    capture_layer3_intermediates: bool = False,
) -> dict:
    """Full text forward pass.

    Args:
        input_ids:   [B, T]  int64 token IDs
        weights:     dict from load_weights()
        config:      ModelConfig (default: 0.8B config)
        cache:       ForwardCache for incremental decode, or None
        capture_layer_outputs: if True, return hidden states after every layer
        capture_layer0_intermediates: return sub-op tensors for layer 0 (GDN)
        capture_layer3_intermediates: return sub-op tensors for layer 3 (full attn)

    Returns:
        dict with keys:
            "logits": [B, T, vocab_size]  float32
            "embed_out": [B, T, 1024]  embeddings
            "hidden_states": list of [B, T, 1024] per layer (if capture_layer_outputs)
            "layer0_intermediates": dict (if capture_layer0_intermediates)
            "layer3_intermediates": dict (if capture_layer3_intermediates)
            "cache": updated ForwardCache
    """
    if config is None:
        config = ModelConfig()

    B, T = input_ids.shape
    decode = (cache is not None and cache.seq_len > 0)

    # --- Token embedding ---
    embed_w = weights["model.language_model.embed_tokens.weight"]   # [248320, 1024]
    h = embed_w[input_ids].astype(np.float32)   # [B, T, 1024]
    logger.debug("embed out shape: %s", h.shape)

    # --- Build M-RoPE ---
    past_len = cache.seq_len if cache is not None else 0
    pos = np.arange(past_len, past_len + T, dtype=np.float32)  # [T]
    pos_ids = pos[np.newaxis, np.newaxis, :] * np.ones((3, B, T), dtype=np.float32)
    pos_ids = pos_ids.astype(np.int64)  # [3, B, T]  all equal for text

    inv_freq = build_inv_freq(config.attn.rope_theta, config.attn.rotary_dim)
    cos, sin = mrope_frequencies(pos_ids.astype(np.float32), inv_freq, config.attn.mrope_section)
    # cos, sin: [B, T, 64]

    # --- Decoder layers ---
    if cache is None:
        cache = ForwardCache()

    hidden_states_list = [h.copy()] if capture_layer_outputs else []
    layer0_intermediates = None
    layer3_intermediates = None

    for i, layer_type in enumerate(config.layer_types):
        prefix = f"model.language_model.layers.{i}."

        # Pre-norm
        ln_w = weights[prefix + "input_layernorm.weight"]   # [1024]
        x_normed = rms_norm(h, ln_w, config.rms_norm_eps)

        if layer_type == "linear_attention":
            cap = capture_layer0_intermediates and i == 0
            attn_out, new_conv, new_gdn, intermediates = gdn_layer_forward(
                x_normed, weights, prefix,
                conv_state=cache.conv_states[i],
                gdn_state=cache.gdn_states[i],
                decode=decode,
                capture_intermediates=cap,
            )
            cache.conv_states[i] = new_conv
            cache.gdn_states[i] = new_gdn
            if cap:
                layer0_intermediates = intermediates

        else:  # full_attention
            cap = capture_layer3_intermediates and i == 3
            if cache.kv_caches[i] is None:
                cache.kv_caches[i] = KVCache()
            attn_out, kv_cache, intermediates = attn_layer_forward(
                x_normed, weights, prefix, cos, sin,
                kv_cache=cache.kv_caches[i],
                decode=decode,
                capture_intermediates=cap,
            )
            cache.kv_caches[i] = kv_cache
            if cap:
                layer3_intermediates = intermediates

        h = h + attn_out

        # Post-attention norm + MLP
        post_w = weights[prefix + "post_attention_layernorm.weight"]   # [1024]
        x_post = rms_norm(h, post_w, config.rms_norm_eps)
        mlp_out = swiglu(
            x_post,
            weights[prefix + "mlp.gate_proj.weight"],
            weights[prefix + "mlp.up_proj.weight"],
            weights[prefix + "mlp.down_proj.weight"],
        )
        h = h + mlp_out

        # Capture after every layer EXCEPT the last: the last slot (index 24)
        # matches HF's @capture_outputs convention which puts the final-normed
        # output there (not the pre-norm last-layer output).
        if capture_layer_outputs and i < config.num_layers - 1:
            hidden_states_list.append(h.copy())

        logger.debug("layer %d done, h.shape=%s, h mean=%.4f", i, h.shape, float(np.mean(h)))

    # --- Final norm + LM head ---
    final_norm_w = weights["model.language_model.norm.weight"]   # [1024]
    h = rms_norm(h, final_norm_w, config.rms_norm_eps)
    # Append final-normed state (matches HF hidden_states[-1] from @capture_outputs)
    if capture_layer_outputs:
        hidden_states_list.append(h.copy())

    # Tied LM head = embed_tokens.weight
    lm_head_w = weights["model.language_model.embed_tokens.weight"]   # [248320, 1024]
    logits = h @ lm_head_w.T.astype(np.float32)   # [B, T, 248320]

    cache.seq_len += T

    result = {
        "logits": logits,
        "embed_out": embed_w[input_ids].astype(np.float32),
        "cache": cache,
    }
    if capture_layer_outputs:
        result["hidden_states"] = hidden_states_list
    if layer0_intermediates is not None:
        result["layer0_intermediates"] = layer0_intermediates
    if layer3_intermediates is not None:
        result["layer3_intermediates"] = layer3_intermediates

    return result


# ---------------------------------------------------------------------------
# Convenience: prefill + incremental decode
# ---------------------------------------------------------------------------

def prefill_and_decode(
    input_ids: np.ndarray,
    weights: dict,
    n_new_tokens: int = 1,
    config: Optional[ModelConfig] = None,
) -> dict:
    """Run prefill, then greedy-decode n_new_tokens tokens incrementally.

    Args:
        input_ids:    [1, T]  prompt tokens
        weights:      weight dict
        n_new_tokens: int  tokens to generate after prefill

    Returns:
        dict with:
            "prefill_logits":  [1, T, vocab_size]  logits at prefill
            "decode_logits":   [1, n_new_tokens, vocab_size]  logits at each decode step
            "decode_ids":      [1, n_new_tokens]  greedy tokens
            "cache":           ForwardCache after all decode steps
    """
    if config is None:
        config = ModelConfig()

    # Prefill
    prefill_result = forward(input_ids, weights, config,
                             cache=None, capture_layer_outputs=False)
    cache = prefill_result["cache"]
    prefill_logits = prefill_result["logits"]  # [1, T, V]

    # First greedy token from last prefill position
    next_id = np.argmax(prefill_logits[0, -1, :])  # scalar
    decode_ids = [next_id]

    decode_logits_list = []
    for _ in range(n_new_tokens - 1):
        cur_input = np.array([[next_id]], dtype=np.int64)
        dec_result = forward(cur_input, weights, config, cache=cache)
        cache = dec_result["cache"]
        step_logits = dec_result["logits"]   # [1, 1, V]
        decode_logits_list.append(step_logits)
        next_id = int(np.argmax(step_logits[0, 0, :]))
        decode_ids.append(next_id)

    decode_logits = np.concatenate(decode_logits_list, axis=1) if decode_logits_list else np.zeros((1, 0, config.vocab_size))

    return {
        "prefill_logits": prefill_logits,
        "decode_logits": decode_logits,
        "decode_ids": np.array([decode_ids], dtype=np.int64),
        "cache": cache,
    }
