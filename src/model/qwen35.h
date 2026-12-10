#pragma once
#include "../include/qie.h"
#include "safetensors.h"
#include "model_descriptor.h"
#include "../metal/Buffer.h"
#include "../metal/CommandBuffer.h"
#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include <unordered_map>

class QIEDevice;
class QIEKernelRegistry;

/*
 * QieWeightRef — a weight tensor bound as (MTLBuffer*, byte_offset).
 * No data copy is made; the tensor lives in the safetensors mmap.
 * For misaligned fp32 tensors a small aligned copy buffer is used instead.
 */
struct QieWeightRef {
    QIEBuffer* buf    = nullptr;  /* non-owning; either the mmap buf or a copy buf */
    size_t     offset = 0;        /* byte offset within buf */
};

/*
 * QieSession — inference session for Qwen3.5-0.8B text path.
 *
 * All activation buffers are pre-allocated at session creation; no allocation
 * occurs per token.  Weights are referenced via (buffer, offset) into the
 * safetensors mmap.  B=1 everywhere.
 */
struct QieSession {
    /* ---- Configuration ---- */
    int max_prefill_T;   /* activation arena size */
    int kv_capacity;     /* max total tokens in KV cache */
    int past_tokens = 0; /* tokens processed so far */

    /* ---- Owned copy buffers for misaligned / converted weights ---- */
    /* conv1d.weight (BF16→F32): one per GDN layer, [6144,4] fp32 */
    std::vector<std::unique_ptr<QIEBuffer>> conv_w_fp32;   /* 18 entries */
    /* dt_bias (BF16→F32): one per GDN layer, [16] fp32 */
    std::vector<std::unique_ptr<QIEBuffer>> dt_bias_fp32;  /* 18 entries */

    /* ---- Shared MTLBuffer over safetensors mmap (non-owning) ---- */
    QIEBuffer* st_buf = nullptr;      /* the whole mmap buffer */
    uint64_t   data_start = 0;        /* data region offset within st_buf */

    /* ---- Activation / state buffers (owned, shared storage) ---- */
    std::unique_ptr<QIEBuffer> h_buf;      /* [max_prefill_T, 1024] fp32  residual */
    std::unique_ptr<QIEBuffer> x_buf;      /* [max_prefill_T, 1024] fp32  normed  */
    std::unique_ptr<QIEBuffer> gdn_qkv;    /* [max_prefill_T, 6144] fp32  GDN qkv */
    std::unique_ptr<QIEBuffer> gdn_z;      /* [max_prefill_T, 2048] fp32  GDN z   */
    std::unique_ptr<QIEBuffer> gdn_a;      /* [max_prefill_T,   16] fp32  a       */
    std::unique_ptr<QIEBuffer> gdn_b;      /* [max_prefill_T,   16] fp32  b       */
    std::unique_ptr<QIEBuffer> gdn_g;      /* [max_prefill_T,   16] fp32  g       */
    std::unique_ptr<QIEBuffer> gdn_beta;   /* [max_prefill_T,   16] fp32  beta    */
    std::unique_ptr<QIEBuffer> gdn_out;    /* [max_prefill_T, 2048] fp32  core out*/
    std::unique_ptr<QIEBuffer> q_proj_buf; /* [max_prefill_T, 4096] fp32  q_proj  */
    std::unique_ptr<QIEBuffer> k_proj_buf; /* [max_prefill_T,  512] fp32  k_proj  */
    std::unique_ptr<QIEBuffer> v_proj_buf; /* [max_prefill_T,  512] fp32  v_proj  */
    std::unique_ptr<QIEBuffer> q_norm_buf; /* [max_prefill_T, 2048] fp32  q+rope  */
    std::unique_ptr<QIEBuffer> k_norm_buf; /* [max_prefill_T,  512] fp32  k+rope  */
    std::unique_ptr<QIEBuffer> gate_buf;   /* [max_prefill_T, 2048] fp32  gate    */
    std::unique_ptr<QIEBuffer> attn_out;   /* [max_prefill_T, 2048] fp32  attn out*/
    std::unique_ptr<QIEBuffer> mlp_gate;   /* [max_prefill_T, 3584] fp32  MLP gate*/
    std::unique_ptr<QIEBuffer> mlp_up;     /* [max_prefill_T, 3584] fp32  MLP up  */

    /* ---- Fast-path extra buffers ---- */
    /* concat GDN projection [max_prefill_T, 8224] fp32  (qkv=6144|z=2048|b=16|a=16) */
    std::unique_ptr<QIEBuffer> gdn_all_buf;
    /* concat attn QKV [max_prefill_T, 5120] fp32  (q=4096|k=512|v=512) */
    std::unique_ptr<QIEBuffer> attnf_qkv_buf;
    /* split-K partials: [S*N_max] = [4*1024] fp32 */
    std::unique_ptr<QIEBuffer> splitk_parts;
    /* attnf_decode partials (MAX_SPLITS=512, Hq=8, hd=256) */
    std::unique_ptr<QIEBuffer> attnf_part_max;  /* [Hq * MAX_SPLITS] fp32  */
    std::unique_ptr<QIEBuffer> attnf_part_lse;  /* [Hq * MAX_SPLITS] fp32  */
    std::unique_ptr<QIEBuffer> attnf_part_out;  /* [Hq * MAX_SPLITS * hd] fp32 */
    /* lmhead argmax partials */
    std::unique_ptr<QIEBuffer> lmhead_part_vals; /* [N_TG=31040] fp32 */
    std::unique_ptr<QIEBuffer> lmhead_part_idxs; /* [N_TG=31040] uint32 */

    /* Runtime path switch: false = v0 (reference), true = fast kernels */
    bool use_fast_path = false;
    /* Prefill GEMM precision: 0=fp32 (gemms_bf16b, no X narrow),
     *   1=split (gemms_bf16x2/x2_n32, X=hi+lo, ~2e-5 rel err) [default],
     *   2=bf16  (gemms_bf16a/a_n32, bf16 narrow, fastest) */
    int prefill_gemm_mode = 1;

    /* Profiling mode: when true, forward passes split each op group into its
     * own command buffer commit so GPUStartTime/GPUEndTime can be read. */
    struct ProfEntry { int count = 0; double gpu_ms = 0.0; };
    bool profile_mode = false;
    std::unordered_map<std::string, ProfEntry> prof_data;

    /* Duplicate-dispatch ablation: when non-empty, the named op class is
     * encoded twice per forward pass (second dispatch uses scratch buffers).
     * Δ = time_dupe − time_normal gives that class's true incremental cost. */
    std::string dupe_class;

    /* ---- Persistent state ---- */
    /* GDN recurrent state: 18 layers, each [H=16, DK=128, DV=128] fp32 */
    std::unique_ptr<QIEBuffer> gdn_states; /* 18 * 16 * 128 * 128 * 4 bytes */
    /* GDN conv state: 18 layers, each [C=6144, K-1=3] fp32 */
    std::unique_ptr<QIEBuffer> conv_states;/* 18 * 6144 * 3 * 4 bytes */
    /* KV cache for 6 attention layers: [6, kv_capacity, Hk=2, hd=256] fp32 */
    std::unique_ptr<QIEBuffer> kv_cache_k;
    std::unique_ptr<QIEBuffer> kv_cache_v;

    /* ---- Output / scratch ---- */
    std::unique_ptr<QIEBuffer> logits_buf;  /* [vocab_size] fp32 (last token) */
    std::unique_ptr<QIEBuffer> argmax_buf;  /* [1] uint32 */
    /* inv_freq for RoPE: [32] fp32 (precomputed, never changes) */
    std::unique_ptr<QIEBuffer> inv_freq_buf;
    /* pos_ids: [3 * max_prefill_T] int32 — written before each forward call */
    std::unique_ptr<QIEBuffer> pos_ids_buf;

    /* ---- Layer 0..23 weight lookup tables ---- */
    /* Layer i, weight w: st_buf + (data_start + tensor_offset) */
    struct LayerWeights {
        /* Shared across both layer types */
        QieWeightRef input_ln_w;        /* [1024] BF16 */
        QieWeightRef post_attn_ln_w;    /* [1024] BF16 */
        /* GDN weights */
        QieWeightRef in_proj_qkv_w;     /* [6144,1024] BF16 */
        QieWeightRef in_proj_z_w;       /* [2048,1024] BF16 */
        QieWeightRef in_proj_b_w;       /* [16,1024]   BF16 */
        QieWeightRef in_proj_a_w;       /* [16,1024]   BF16 */
        QieWeightRef conv1d_w;          /* [6144,4] FP32 (copy buffer) */
        QieWeightRef A_log;             /* [16]     FP32 */
        QieWeightRef dt_bias;           /* [16]     FP32 (copy buffer) */
        QieWeightRef norm_w;            /* [128]    FP32 */
        QieWeightRef out_proj_w;        /* [1024,2048] BF16 */
        /* MLP weights */
        QieWeightRef gate_proj_w;       /* [3584,1024] BF16 */
        QieWeightRef up_proj_w;         /* [3584,1024] BF16 */
        QieWeightRef down_proj_w;       /* [1024,3584] BF16 */
        /* Attention weights */
        QieWeightRef q_proj_w;          /* [4096,1024] BF16 */
        QieWeightRef k_proj_w;          /* [512,1024]  BF16 */
        QieWeightRef v_proj_w;          /* [512,1024]  BF16 */
        QieWeightRef q_norm_w;          /* [256]  BF16 */
        QieWeightRef k_norm_w;          /* [256]  BF16 */
        QieWeightRef o_proj_w;          /* [1024,2048] BF16 */
        /* Q8 auxiliary — only valid when QieSession::is_q8=true.
         * Scales/biases are fp16, shape [N, K//64] matching the weight above. */
        QieWeightRef in_proj_qkv_sc, in_proj_qkv_bi;
        QieWeightRef in_proj_z_sc,   in_proj_z_bi;
        QieWeightRef in_proj_b_sc,   in_proj_b_bi;
        QieWeightRef out_proj_sc,    out_proj_bi;
        QieWeightRef gate_proj_sc,   gate_proj_bi;
        QieWeightRef up_proj_sc,     up_proj_bi;
        QieWeightRef down_proj_sc,   down_proj_bi;
        QieWeightRef q_proj_sc,      q_proj_bi;
        QieWeightRef k_proj_sc,      k_proj_bi;
        QieWeightRef v_proj_sc,      v_proj_bi;
        QieWeightRef o_proj_sc,      o_proj_bi;
    };
    std::vector<LayerWeights> layer_w;  /* [24] */

    /* Final norm + embed */
    QieWeightRef final_norm_w;   /* [1024] BF16 */
    QieWeightRef embed_w;        /* [248320,1024] BF16 (embedding gather, always bf16) */

    /* Q8 mode flag: set by loader when scales/biases tensors are found */
    bool is_q8 = false;
    /* Q8 LM head copy (quantized of embed_w; used for the LM projection only) */
    QieWeightRef lm_head_q_w;      /* [248320, K//4] I32 (packed uint8) */
    QieWeightRef lm_head_q_scales; /* [248320, K//64] F16 */
    QieWeightRef lm_head_q_biases; /* [248320, K//64] F16 */

    /* Layer type lookup */
    bool is_attn[24];   /* true for layers 3,7,11,15,19,23 */
    int  gdn_idx[24];   /* 0..17 for GDN layers, -1 otherwise */
    int  attn_idx[24];  /* 0..5  for attn layers, -1 otherwise */

    /* ---- Metal objects (non-owning) ---- */
    QIEDevice*         device   = nullptr;
    QIEKernelRegistry* registry = nullptr;
    std::unique_ptr<QIEComputePass> pass;

    /* ---- Debug hidden-state capture (CPU-readable after prefill) ---- */
    bool capture_hidden = false;
    /* 25 slots: slot 0 = embedding output, slots 1–24 = after each layer's h update.
     * Each slot: last-token hidden state [D] fp32. Filled by prefill(). */
    std::vector<std::vector<float>> captured_states;
    /* Debug buffer in GPU shared memory: [25, D] fp32. */
    std::unique_ptr<QIEBuffer> debug_buf;

    /* ---- bf16 KV cache flag ---- */
    bool kv_bf16 = false;  /* true → kv_cache_k/v stored as bf16; set before alloc */

    /* ---- MTP weights ---- */
    struct MtpWeights {
        QieWeightRef pre_fc_norm_e_w;  /* [D]          BF16 — norm of embed(tok)      */
        QieWeightRef pre_fc_norm_h_w;  /* [D]          BF16 — norm of backbone h       */
        QieWeightRef fc_w;             /* [D, 2*D]     BF16 — fc 2048→1024             */
        QieWeightRef input_ln_w;       /* [D]          BF16 — attn layer input norm     */
        QieWeightRef q_proj_w;         /* [Hq*hd*2, D] BF16                            */
        QieWeightRef k_proj_w;         /* [Hk*hd, D]   BF16                            */
        QieWeightRef v_proj_w;         /* [Hk*hd, D]   BF16                            */
        QieWeightRef q_norm_w;         /* [hd]         BF16                            */
        QieWeightRef k_norm_w;         /* [hd]         BF16                            */
        QieWeightRef o_proj_w;         /* [D, Hq*hd]   BF16                            */
        QieWeightRef gate_proj_w;      /* [Im, D]      BF16                            */
        QieWeightRef up_proj_w;        /* [Im, D]      BF16                            */
        QieWeightRef down_proj_w;      /* [D, Im]      BF16                            */
        QieWeightRef post_attn_ln_w;   /* [D]          BF16                            */
        QieWeightRef norm_w;           /* [D]          BF16 — final MTP norm            */
        bool loaded = false;
        /* Q8 auxiliary — only valid when QieSession::is_q8=true */
        QieWeightRef fc_sc,        fc_bi;
        QieWeightRef q_proj_sc,    q_proj_bi;
        QieWeightRef k_proj_sc,    k_proj_bi;
        QieWeightRef v_proj_sc,    v_proj_bi;
        QieWeightRef o_proj_sc,    o_proj_bi;
        QieWeightRef gate_proj_sc, gate_proj_bi;
        QieWeightRef up_proj_sc,   up_proj_bi;
        QieWeightRef down_proj_sc, down_proj_bi;
    } mtp_w;

    /* ---- MTP state ---- */
    bool     mtp_enabled     = false;
    int      mtp_past_tokens = 0;
    /* Draft LM head vocab size: if > 0 and < V, MTP argmax only over the first
     * mtp_draft_vocab rows of embed_w.  Verification always uses full V. */
    uint32_t mtp_draft_vocab = 0;
    /* Per-run acceptance tracking: reset by mtp_reset(). */
    int      spec_step_count   = 0;
    int      spec_accept_count = 0;

    /* Adaptive speculative decode switch.
     * Rolling acceptance window over last ADAPT_WINDOW spec_steps.
     * When rolling rate < adapt_threshold, fall back to plain decode for
     * ADAPT_COOLDOWN steps, then resume speculative decoding.
     * adapt_spec_steps / adapt_plain_steps count since last mtp_reset(). */
    static constexpr int   ADAPT_WINDOW   = 8;
    static constexpr int   ADAPT_COOLDOWN = 8;
    float    adapt_win[ADAPT_WINDOW] = {};
    int      adapt_win_pos       = 0;
    int      adapt_win_fill      = 0;
    int      adapt_cooldown_rem  = 0;
    bool     adapt_in_fallback   = false;
    float    adapt_threshold     = 0.6f;
    int      adapt_spec_steps    = 0;    /* spec_step calls this run */
    int      adapt_plain_steps   = 0;    /* fallback plain steps this run */

    /* MTP activation + KV buffers (pre-allocated when mtp_enabled) */
    std::unique_ptr<QIEBuffer> mtp_kv_cache_k;   /* [1*Hk*kv_cap*hd] fp32 or bf16    */
    std::unique_ptr<QIEBuffer> mtp_kv_cache_v;
    std::unique_ptr<QIEBuffer> mtp_cat_buf;       /* [2*D] fp32  cat(norm_e, norm_h)  */
    std::unique_ptr<QIEBuffer> mtp_qkv_buf;       /* [Hq*hd*2 + 2*Hk*hd] fp32        */
    std::unique_ptr<QIEBuffer> mtp_argmax_buf;    /* [1] uint32  draft token          */
    std::unique_ptr<QIEBuffer> argmax1_buf;        /* [1] uint32  verify row-1 argmax  */

    /* Backbone post-final-norm h: saved after each decode step, fed to MTP.
     * backbone_h_norm  = rms_norm(h[row 0]) after verify_t2 (last_tok position).
     * backbone_h1_norm = rms_norm(h[row 1]) after verify_t2 (draft_tok position);
     * spec_step blits h1_norm → h_norm on acceptance. */
    std::unique_ptr<QIEBuffer> backbone_h_norm;   /* [D] fp32                         */
    std::unique_ptr<QIEBuffer> backbone_h1_norm;  /* [D] fp32  verify row-1 norm      */

    /* GDN step states: saved during T=2 verify for rollback on rejection */
    std::unique_ptr<QIEBuffer> gdn_step_states;   /* [18, H, DK, DV] fp32            */
    std::unique_ptr<QIEBuffer> gdn_step_conv;     /* [18, CONV_C, 3] fp32            */

    /* ---- Methods ---- */
    /* prefill: run n tokens through the model.
     *   ids         : token ids [n]
     *   n           : number of tokens
     *   out_logits  : [vocab_size] fp32 for the last token; may be nullptr
     *   chunk_size  : 0 → no chunking; > 0 → chunked prefill
     */
    qie_status prefill(const int32_t* ids, int n,
                       float* out_logits,
                       int chunk_size);
    qie_status decode(int32_t id, float* out_logits);
    qie_status reset();
    qie_status debug_forward_layer0(int32_t token_id); /* debug only */

    /* MTP speculative decode — requires mtp_enabled=true and mtp_w.loaded=true.
     *
     * mtp_forward: draft one token given the last backbone token and the
     *   backbone post-final-norm h (backbone_h_norm buffer).
     *   pos     : MTP sequence position (use mtp_past_tokens).
     *   Updates mtp_past_tokens and writes mtp_argmax_buf.
     *
     * backbone_verify_t2: run backbone T=2 verify on [tok0, tok1] at
     *   positions [pos0, pos0+1] using fast kernels with SAVE_STEP_STATES.
     *   Saves backbone_h_norm = rms_norm(h_buf[0]) for the next MTP call.
     *   Fills argmax_buf (row 0) and argmax1_buf (row 1).
     *   Does NOT update past_tokens.
     *
     * rollback_gdn_state: copy gdn_step_states → gdn_states, step_conv → conv_states.
     *   Call this in a NEW command buffer after rejection.
     *
     * spec_step: one k=1 speculative decode round.
     *   last_tok    : last generated/verified token id
     *   out_toks    : [2] int32 output — filled with 1 or 2 generated tokens
     *   n_out       : set to 1 (rejected) or 2 (accepted)
     *   Updates past_tokens, mtp_past_tokens, backbone_h_norm.
     *
     * mtp_reset: clear MTP KV cache and reset mtp_past_tokens.
     */
    qie_status mtp_forward(int32_t tok_id, int pos);
    qie_status backbone_verify_t2(int32_t tok0, int32_t tok1, int pos0);
    qie_status rollback_gdn_state();
    qie_status spec_step(int32_t last_tok, int32_t* out_toks, int* n_out);
    qie_status mtp_reset();
};

/* Factory: create session from an open model. */
qie_status qie_session_alloc(QIEDevice*             device,
                              QIEKernelRegistry*     registry,
                              const QIESafeTensors&  tensors,
                              QIEBuffer*             st_buf_ptr,
                              uint64_t               data_start,
                              int                    max_prefill_T,
                              int                    kv_capacity,
                              std::string&           out_error,
                              std::unique_ptr<QieSession>& out_session);
