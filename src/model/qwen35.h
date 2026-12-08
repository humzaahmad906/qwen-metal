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
    };
    std::vector<LayerWeights> layer_w;  /* [24] */

    /* Final norm + embed */
    QieWeightRef final_norm_w;   /* [1024] BF16 */
    QieWeightRef embed_w;        /* [248320,1024] BF16 (also LM head) */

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
