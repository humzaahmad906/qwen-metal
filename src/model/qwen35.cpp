/*
 * qwen35.cpp — Qwen3.5-0.8B text forward pass, Metal GPU v0.
 *
 * Design:
 *   - ONE command buffer per forward chunk (embedding → 24 layers → final norm → LM head → argmax).
 *     No mid-chunk CPU readbacks.  One commit + waitUntilCompleted per chunk.
 *   - MTLDispatchTypeSerial: all dispatches within a chunk are strictly ordered.
 *   - Attention: kv_append → attention_prefill (all T) on GPU.  No CPU math.
 *   - GDN: all 4 kernels (conv1d, gating, recurrent, gated_norm) on GPU.
 *   - Weights: BF16 from safetensors mmap (no-copy MTLBuffer).
 *   - conv1d.weight / dt_bias: converted BF16→F32 at load time.
 *   - Debug capture: blit last-token h after each layer into debug_buf (same cmd buf).
 *
 * Dispatch count per decode step (T=1):
 *   1 embedding  +  18 GDN layers × 17 dispatches  +  6 attn layers × 16 dispatches
 *   +  1 final_norm  +  1 LM-head gemv  +  1 argmax  =  406 dispatches, 1 commit.
 */

#include "qwen35.h"
#include "../metal/Device.h"
#include "../metal/KernelRegistry.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Model constants
// ---------------------------------------------------------------------------
static constexpr int D       = 1024;
static constexpr int Hq      = 8;
static constexpr int Hk      = 2;
static constexpr int hd      = 256;
static constexpr int rot_dim = 64;
static constexpr int Im      = 3584;
static constexpr int V       = 248320;
static constexpr int GDN_H   = 16;
static constexpr int GDN_DK  = 128;
static constexpr int GDN_DV  = 128;
static constexpr int CONV_C  = 6144;
static constexpr int NUM_LAYERS = 24;
static constexpr float RMS_EPS   = 1e-6f;
static constexpr float ROPE_THETA = 1e7f;

static constexpr bool LAYER_IS_ATTN[24] = {
    false,false,false,true,
    false,false,false,true,
    false,false,false,true,
    false,false,false,true,
    false,false,false,true,
    false,false,false,true
};

// ---------------------------------------------------------------------------
// Low-level dispatch helpers — all assume an encoder is open
// ---------------------------------------------------------------------------

static void dispatch_gemv(QIEComputePass& pass,
                           QieWeightRef& W, QIEBuffer* x, QIEBuffer* y,
                           uint32_t N, uint32_t K,
                           size_t x_off = 0, size_t y_off = 0) {
    std::string err;
    if (!pass.set_pipeline("gemv_bf16w_f32",
            {QIEConstantDescriptor::from_bool(0, false)}, err))
        throw std::runtime_error("gemv pipeline: " + err);

    uint32_t B_v = 1u;
    pass.set_buffer(0, W.buf, W.offset);
    pass.set_buffer(1, x, x_off);
    pass.set_buffer(2, y, y_off);
    pass.set_bytes(3, &N, 4);
    pass.set_bytes(4, &K, 4);
    pass.set_bytes(5, &B_v, 4);
    pass.set_tg_memory(0, 128 * 4);
    uint32_t grid[3] = {N, 1, 1};
    uint32_t tg[3]   = {128, 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

static void dispatch_gemm(QIEComputePass& pass,
                           QieWeightRef& W, QIEBuffer* X, QIEBuffer* Y,
                           uint32_t M, uint32_t N, uint32_t K) {
    std::string err;
    if (!pass.set_pipeline("gemm_bf16w_f32",
            {QIEConstantDescriptor::from_bool(0, false)}, err))
        throw std::runtime_error("gemm pipeline: " + err);

    pass.set_buffer(0, W.buf, W.offset);
    pass.set_buffer(1, X, 0);
    pass.set_buffer(2, Y, 0);
    pass.set_bytes(3, &M, 4);
    pass.set_bytes(4, &N, 4);
    pass.set_bytes(5, &K, 4);
    pass.set_tg_memory(0, 2048);
    uint32_t gx = (N + 7u) / 8u;
    uint32_t gy = (M + 7u) / 8u;
    uint32_t grid[3] = {gx, gy, 1};
    uint32_t tg[3]   = {32, 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

static void dispatch_linear(QIEComputePass& pass,
                              QieWeightRef& W, QIEBuffer* X, QIEBuffer* Y,
                              int T, uint32_t N, uint32_t K) {
    if (T == 1) {
        dispatch_gemv(pass, W, X, Y, N, K);
    } else {
        dispatch_gemm(pass, W, X, Y, (uint32_t)T, N, K);
    }
}

static void dispatch_rms_norm(QIEComputePass& pass,
                               QIEBuffer* x, QieWeightRef& w,
                               QIEBuffer* out, QIEBuffer* r,
                               int T, int H) {
    std::string err;
    if (!pass.set_pipeline("rms_norm", {
            QIEConstantDescriptor::from_int32(0, H),
            QIEConstantDescriptor::from_bool(1, false),
            QIEConstantDescriptor::from_float32(2, RMS_EPS)}, err))
        throw std::runtime_error("rms_norm pipeline: " + err);

    uint32_t T_v = (uint32_t)T;
    pass.set_buffer(0, x, 0);
    pass.set_buffer(1, w.buf, w.offset);
    pass.set_buffer(2, out, 0);
    pass.set_buffer(3, r, 0);
    pass.set_bytes(4, &T_v, 4);
    uint32_t grid[3] = {T_v, 1, 1};
    uint32_t tg[3]   = {32, 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

static void dispatch_add_f32(QIEComputePass& pass,
                              QIEBuffer* a, QIEBuffer* b, QIEBuffer* out,
                              uint32_t n) {
    std::string err;
    if (!pass.set_pipeline("add_f32", {}, err))
        throw std::runtime_error("add_f32 pipeline: " + err);
    pass.set_buffer(0, a, 0);
    pass.set_buffer(1, b, 0);
    pass.set_buffer(2, out, 0);
    pass.set_bytes(3, &n, 4);
    uint32_t grid[3] = {n, 1, 1};
    uint32_t tg[3]   = {256, 1, 1};
    pass.dispatch_threads(grid, tg);
}

static void dispatch_swiglu(QIEComputePass& pass,
                             QIEBuffer* gate, QIEBuffer* up, QIEBuffer* out,
                             uint32_t n) {
    std::string err;
    if (!pass.set_pipeline("swiglu", {}, err))
        throw std::runtime_error("swiglu pipeline: " + err);
    pass.set_buffer(0, gate, 0);
    pass.set_buffer(1, up,   0);
    pass.set_buffer(2, out,  0);
    pass.set_bytes(3, &n, 4);
    uint32_t grid[3] = {n, 1, 1};
    uint32_t tg[3]   = {256, 1, 1};
    pass.dispatch_threads(grid, tg);
}

static void dispatch_sigmoid_gate_mul(QIEComputePass& pass,
                                       QIEBuffer* x, QIEBuffer* gate,
                                       QIEBuffer* out, uint32_t n) {
    std::string err;
    if (!pass.set_pipeline("sigmoid_gate_mul", {}, err))
        throw std::runtime_error("sigmoid_gate_mul pipeline: " + err);
    pass.set_buffer(0, x,    0);
    pass.set_buffer(1, gate, 0);
    pass.set_buffer(2, out,  0);
    pass.set_bytes(3, &n, 4);
    uint32_t grid[3] = {n, 1, 1};
    uint32_t tg[3]   = {256, 1, 1};
    pass.dispatch_threads(grid, tg);
}

// ---------------------------------------------------------------------------
// GDN layer (9 dispatches within the open encoder)
// ---------------------------------------------------------------------------

static void dispatch_gdn_layer(QieSession& sess, int T, int layer_i) {
    int gi = sess.gdn_idx[layer_i];
    QieSession::LayerWeights& lw = sess.layer_w[layer_i];
    QIEComputePass& pass = *sess.pass;
    std::string err;

    /* ---- in_proj: 4 projections from x_buf → scratch buffers ---- */
    dispatch_linear(pass, lw.in_proj_qkv_w, sess.x_buf.get(),
                    sess.gdn_qkv.get(), T, (uint32_t)CONV_C, (uint32_t)D);
    dispatch_linear(pass, lw.in_proj_z_w, sess.x_buf.get(),
                    sess.gdn_z.get(), T, (uint32_t)(GDN_H * GDN_DV), (uint32_t)D);
    dispatch_linear(pass, lw.in_proj_b_w, sess.x_buf.get(),
                    sess.gdn_b.get(), T, (uint32_t)GDN_H, (uint32_t)D);
    dispatch_linear(pass, lw.in_proj_a_w, sess.x_buf.get(),
                    sess.gdn_a.get(), T, (uint32_t)GDN_H, (uint32_t)D);

    /* ---- gdn_conv1d: in-place over gdn_qkv — no FCs per gdn.metal ---- */
    {
        if (!pass.set_pipeline("gdn_conv1d", {}, err))
            throw std::runtime_error("gdn_conv1d pipeline: " + err);
        uint32_t T_v = (uint32_t)T;
        size_t state_off = (size_t)gi * CONV_C * 3 * sizeof(float);
        pass.set_buffer(0, sess.gdn_qkv.get(), 0);
        pass.set_buffer(1, lw.conv1d_w.buf, lw.conv1d_w.offset);
        pass.set_buffer(2, sess.conv_states.get(), state_off);
        pass.set_buffer(3, sess.gdn_qkv.get(), 0);  /* in-place */
        pass.set_bytes(4, &T_v, 4);
        uint32_t grid[3] = {(uint32_t)CONV_C, 1, 1};
        uint32_t tg[3]   = {64, 1, 1};
        pass.dispatch_threads(grid, tg);            /* dispatch_threadgroups=false */
    }

    /* ---- gdn_gating: a, b → g, beta; FC(0) = H_V ---- */
    {
        if (!pass.set_pipeline("gdn_gating", {
                QIEConstantDescriptor::from_int32(0, GDN_H)}, err))
            throw std::runtime_error("gdn_gating pipeline: " + err);
        uint32_t T_v = (uint32_t)T;
        pass.set_buffer(0, sess.gdn_a.get(),    0);
        pass.set_buffer(1, sess.gdn_b.get(),    0);
        pass.set_buffer(2, lw.A_log.buf,  lw.A_log.offset);
        pass.set_buffer(3, lw.dt_bias.buf, lw.dt_bias.offset);
        pass.set_buffer(4, sess.gdn_g.get(),    0);
        pass.set_buffer(5, sess.gdn_beta.get(), 0);
        pass.set_bytes(6, &T_v, 4);
        uint32_t grid[3] = {(uint32_t)(T * GDN_H), 1, 1};
        uint32_t tg[3]   = {64, 1, 1};
        pass.dispatch_threads(grid, tg);            /* dispatch_threadgroups=false */
    }

    /* ---- gdn_recurrent: FC(0)=H, FC(1)=DK, FC(2)=DV ---- */
    {
        if (!pass.set_pipeline("gdn_recurrent", {
                QIEConstantDescriptor::from_int32(0, GDN_H),
                QIEConstantDescriptor::from_int32(1, GDN_DK),
                QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
            throw std::runtime_error("gdn_recurrent pipeline: " + err);
        uint32_t T_v = (uint32_t)T;
        size_t state_off = (size_t)gi * GDN_H * GDN_DK * GDN_DV * sizeof(float);
        pass.set_buffer(0, sess.gdn_qkv.get(),   0);
        pass.set_buffer(1, sess.gdn_g.get(),      0);
        pass.set_buffer(2, sess.gdn_beta.get(),   0);
        pass.set_buffer(3, sess.gdn_states.get(), state_off);
        pass.set_buffer(4, sess.gdn_out.get(),    0);
        pass.set_bytes(5, &T_v, 4);
        pass.set_tg_memory(0, 3 * GDN_DK * 4);
        uint32_t grid[3] = {(uint32_t)GDN_H, 1, 1};
        uint32_t tg[3]   = {(uint32_t)GDN_DV, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* ---- gdn_gated_norm: FC(2) = DV  (gdn.metal declares GDN_DV at index 2) ---- */
    {
        if (!pass.set_pipeline("gdn_gated_norm", {
                QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
            throw std::runtime_error("gdn_gated_norm pipeline: " + err);
        uint32_t rows = (uint32_t)(T * GDN_H);
        pass.set_buffer(0, sess.gdn_out.get(), 0);
        pass.set_buffer(1, sess.gdn_z.get(),   0);
        pass.set_buffer(2, lw.norm_w.buf, lw.norm_w.offset);
        pass.set_buffer(3, sess.gdn_out.get(), 0);  /* in-place */
        pass.set_tg_memory(0, (size_t)GDN_DV * 4);
        uint32_t grid[3] = {rows, 1, 1};
        uint32_t tg[3]   = {(uint32_t)GDN_DV, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* ---- out_proj: gdn_out [T, H*DV] → x_buf [T, D] ---- */
    dispatch_linear(pass, lw.out_proj_w, sess.gdn_out.get(),
                    sess.x_buf.get(), T, (uint32_t)D, (uint32_t)(GDN_H * GDN_DV));
}

// ---------------------------------------------------------------------------
// MLP (within the open encoder)
// ---------------------------------------------------------------------------

static void dispatch_mlp(QieSession& sess, int T, int layer_i) {
    QieSession::LayerWeights& lw = sess.layer_w[layer_i];
    QIEComputePass& pass = *sess.pass;

    dispatch_linear(pass, lw.gate_proj_w, sess.x_buf.get(), sess.mlp_gate.get(),
                    T, (uint32_t)Im, (uint32_t)D);
    dispatch_linear(pass, lw.up_proj_w, sess.x_buf.get(), sess.mlp_up.get(),
                    T, (uint32_t)Im, (uint32_t)D);

    uint32_t n_mlp = (uint32_t)(T * Im);
    dispatch_swiglu(pass, sess.mlp_gate.get(), sess.mlp_up.get(),
                    sess.mlp_gate.get(), n_mlp);

    dispatch_linear(pass, lw.down_proj_w, sess.mlp_gate.get(),
                    sess.x_buf.get(), T, (uint32_t)D, (uint32_t)Im);
}

// ---------------------------------------------------------------------------
// Attention layer (all GPU, within the open encoder)
// ---------------------------------------------------------------------------

static void dispatch_attn_layer_gpu(QieSession& sess, int T, int layer_i,
                                     int chunk_offset) {
    int ai = sess.attn_idx[layer_i];
    QieSession::LayerWeights& lw = sess.layer_w[layer_i];
    QIEComputePass& pass = *sess.pass;
    std::string err;

    std::vector<QIEConstantDescriptor> attn_fcs = {
        QIEConstantDescriptor::from_int32(0, Hk),
        QIEConstantDescriptor::from_int32(1, Hq),
        QIEConstantDescriptor::from_int32(2, Hq / Hk),
        QIEConstantDescriptor::from_int32(3, hd),
    };

    /* q / k / v projections */
    dispatch_linear(pass, lw.q_proj_w, sess.x_buf.get(),
                    sess.q_proj_buf.get(), T, (uint32_t)(Hq * hd * 2), (uint32_t)D);
    dispatch_linear(pass, lw.k_proj_w, sess.x_buf.get(),
                    sess.k_proj_buf.get(), T, (uint32_t)(Hk * hd), (uint32_t)D);
    dispatch_linear(pass, lw.v_proj_w, sess.x_buf.get(),
                    sess.v_proj_buf.get(), T, (uint32_t)(Hk * hd), (uint32_t)D);

    /* qk_norm_rope: q_proj_buf, k_proj_buf → q_norm_buf, k_norm_buf, gate_buf */
    {
        uint32_t T_v = (uint32_t)T;
        if (!pass.set_pipeline("qk_norm_rope", {
                QIEConstantDescriptor::from_int32(10, Hq),
                QIEConstantDescriptor::from_int32(11, Hk),
                QIEConstantDescriptor::from_int32(12, hd),
                QIEConstantDescriptor::from_int32(13, rot_dim),
                QIEConstantDescriptor::from_float32(15, RMS_EPS)}, err))
            throw std::runtime_error("qk_norm_rope: " + err);
        pass.set_buffer(0, sess.q_proj_buf.get(), 0);
        pass.set_buffer(1, sess.k_proj_buf.get(), 0);
        pass.set_buffer(2, lw.q_norm_w.buf, lw.q_norm_w.offset);
        pass.set_buffer(3, lw.k_norm_w.buf, lw.k_norm_w.offset);
        pass.set_buffer(4, sess.pos_ids_buf.get(), 0);
        pass.set_buffer(5, sess.q_norm_buf.get(),  0);
        pass.set_buffer(6, sess.k_norm_buf.get(),  0);
        pass.set_buffer(7, sess.gate_buf.get(),    0);
        pass.set_bytes(8, &T_v, 4);
        pass.set_buffer(9, sess.inv_freq_buf.get(), 0);
        uint32_t grid[3] = {T_v, (uint32_t)(Hq + Hk), 1};
        uint32_t tg[3]   = {32, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* kv_append */
    {
        size_t k_off  = (size_t)ai * Hk * sess.kv_capacity * hd * sizeof(float);
        uint32_t pos0 = (uint32_t)chunk_offset;
        uint32_t T_new = (uint32_t)T;
        uint32_t cap   = (uint32_t)sess.kv_capacity;
        if (!pass.set_pipeline("kv_append", attn_fcs, err))
            throw std::runtime_error("kv_append: " + err);
        pass.set_buffer(0, sess.k_norm_buf.get(), 0);
        pass.set_buffer(1, sess.v_proj_buf.get(), 0);
        pass.set_buffer(2, sess.kv_cache_k.get(), k_off);
        pass.set_buffer(3, sess.kv_cache_v.get(), k_off);
        pass.set_bytes(4, &pos0, 4);
        pass.set_bytes(5, &T_new, 4);
        pass.set_bytes(6, &cap, 4);
        uint32_t grid[3] = {T_new * (uint32_t)Hk, 1, 1};
        uint32_t tg[3]   = {(uint32_t)hd, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* attention_prefill (causal, reads all stored KV from 0 to pos0+T-1) */
    {
        size_t k_off  = (size_t)ai * Hk * sess.kv_capacity * hd * sizeof(float);
        uint32_t pos0 = (uint32_t)chunk_offset;
        uint32_t T_new = (uint32_t)T;
        uint32_t cap   = (uint32_t)sess.kv_capacity;
        if (!pass.set_pipeline("attention_prefill", attn_fcs, err))
            throw std::runtime_error("attention_prefill: " + err);
        pass.set_buffer(0, sess.q_norm_buf.get(), 0);
        pass.set_buffer(1, sess.kv_cache_k.get(), k_off);
        pass.set_buffer(2, sess.kv_cache_v.get(), k_off);
        pass.set_buffer(3, sess.attn_out.get(),   0);
        pass.set_bytes(4, &pos0, 4);
        pass.set_bytes(5, &T_new, 4);
        pass.set_bytes(6, &cap, 4);
        pass.set_tg_memory(0, 16384);
        uint32_t grid[3] = {(uint32_t)Hq, T_new, 1};
        uint32_t tg[3]   = {32, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* sigmoid_gate_mul then o_proj */
    {
        uint32_t n_gate = (uint32_t)(T * Hq * hd);
        dispatch_sigmoid_gate_mul(pass, sess.attn_out.get(), sess.gate_buf.get(),
                                  sess.attn_out.get(), n_gate);
    }
    dispatch_linear(pass, lw.o_proj_w, sess.attn_out.get(),
                    sess.x_buf.get(), T, (uint32_t)D, (uint32_t)(Hq * hd));
}

// ---------------------------------------------------------------------------
// CPU-side setup (before recording)
// ---------------------------------------------------------------------------

static void setup_pos_ids(QieSession& sess, int T, int offset) {
    int32_t* pos = static_cast<int32_t*>(sess.pos_ids_buf->contents());
    /* Write compact [3, T] layout matching the kernel's indexing: pos_ids[ch * T + tok].
     * The token-id staging area starts at byte offset 3*max_prefill_T*4, which is
     * always beyond 3*T*4 (since T <= max_prefill_T), so no overlap. */
    for (int ch = 0; ch < 3; ++ch) {
        for (int t = 0; t < T; ++t) {
            pos[ch * T + t] = offset + t;
        }
    }
}

static void stage_token_ids(QieSession& sess, const int32_t* ids, int T) {
    int32_t* base    = static_cast<int32_t*>(sess.pos_ids_buf->contents());
    uint32_t* staging = reinterpret_cast<uint32_t*>(base + 3 * sess.max_prefill_T);
    for (int i = 0; i < T; ++i) {
        staging[i] = static_cast<uint32_t>(ids[i]);
    }
}

// ---------------------------------------------------------------------------
// Embedding dispatch (within open encoder)
// ---------------------------------------------------------------------------

static void dispatch_embedding(QieSession& sess, int T) {
    QIEComputePass& pass = *sess.pass;
    std::string err;
    if (!pass.set_pipeline("embedding_gather_bf16", {}, err))
        throw std::runtime_error("embedding_gather_bf16: " + err);

    uint32_t H_v  = (uint32_t)D;
    size_t id_off = (size_t)(3 * sess.max_prefill_T) * sizeof(int32_t);
    pass.set_buffer(0, sess.embed_w.buf, sess.embed_w.offset);
    pass.set_buffer(1, sess.pos_ids_buf.get(), id_off);
    pass.set_buffer(2, sess.h_buf.get(), 0);
    pass.set_bytes(3, &H_v, 4);
    uint32_t grid[3] = {(uint32_t)(T * D), 1, 1};
    uint32_t tg[3]   = {256, 1, 1};
    pass.dispatch_threads(grid, tg);
}

// ---------------------------------------------------------------------------
// Forward chunk — ONE command buffer; one commit at the end
// ---------------------------------------------------------------------------

static void forward_chunk(QieSession& sess, const int32_t* ids, int T,
                           int chunk_offset, bool is_last_chunk) {
    /* CPU pre-compute (no encoder open yet) */
    setup_pos_ids(sess, T, chunk_offset);
    stage_token_ids(sess, ids, T);

    std::string err;
    if (!sess.pass->begin(err))
        throw std::runtime_error("forward_chunk begin: " + err);

    uint32_t n_full = (uint32_t)(T * D);

    /* 1. Embedding: ids → h_buf */
    dispatch_embedding(sess, T);

    if (sess.capture_hidden) {
        size_t src_off = (size_t)(T - 1) * D * sizeof(float);
        if (!sess.pass->blit_copy(sess.h_buf.get(), src_off,
                                   sess.debug_buf.get(), 0,
                                   D * sizeof(float), err))
            throw std::runtime_error("blit slot 0: " + err);
    }

    /* 2. All 24 layers */
    for (int i = 0; i < NUM_LAYERS; ++i) {
        QieSession::LayerWeights& lw = sess.layer_w[i];

        /* Input norm */
        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), lw.input_ln_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        /* Token mixer */
        if (sess.is_attn[i]) {
            dispatch_attn_layer_gpu(sess, T, i, chunk_offset);
        } else {
            dispatch_gdn_layer(sess, T, i);
        }

        /* Residual 1: h = h + x */
        dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                          sess.h_buf.get(), n_full);

        /* Post-attention norm */
        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), lw.post_attn_ln_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        /* MLP */
        dispatch_mlp(sess, T, i);

        /* Residual 2: h = h + x */
        dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                          sess.h_buf.get(), n_full);

        /* slot i+1 = after layer i; slot 24 = after final norm (written below) */
        if (sess.capture_hidden && i < NUM_LAYERS - 1) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            size_t dst_off = (size_t)(i + 1) * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.h_buf.get(), src_off,
                                       sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit slot " + std::to_string(i + 1) + ": " + err);
        }
    }

    /* 3. Final norm + LM head + argmax (last chunk only) */
    if (is_last_chunk) {
        /* final norm: x = rms_norm(h, final_norm_w) */
        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        /* slot 24 = post-final-norm last token (x_buf row T-1) */
        if (sess.capture_hidden) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            size_t dst_off = (size_t)24 * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.x_buf.get(), src_off,
                                       sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit slot 24: " + err);
        }

        /* LM head (gemv for last token) */
        {
            uint32_t N_lm  = (uint32_t)V;
            uint32_t K_lm  = (uint32_t)D;
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            dispatch_gemv(*sess.pass, sess.embed_w, sess.x_buf.get(),
                          sess.logits_buf.get(), N_lm, K_lm, last_off, 0);
        }

        /* GPU argmax */
        {
            uint32_t V_v = (uint32_t)V;
            if (!sess.pass->set_pipeline("argmax_f32", {}, err))
                throw std::runtime_error("argmax_f32 pipeline: " + err);
            sess.pass->set_buffer(0, sess.logits_buf.get(), 0);
            sess.pass->set_buffer(1, sess.argmax_buf.get(), 0);
            sess.pass->set_bytes(2, &V_v, 4);
            sess.pass->set_tg_memory(0, 2048);
            uint32_t grid[3] = {1, 1, 1};
            uint32_t tg[3]   = {256, 1, 1};
            sess.pass->dispatch_threadgroups(grid, tg);
        }
    }

    /* ONE commit for the entire chunk */
    auto res = sess.pass->commit();
    if (!res.ok)
        throw std::runtime_error("forward_chunk commit: " + res.error);

    /* CPU-side: recover debug states */
    if (sess.capture_hidden) {
        const float* dbg = static_cast<const float*>(sess.debug_buf->contents());
        for (int slot = 0; slot < 25; ++slot) {
            sess.captured_states.push_back(
                std::vector<float>(dbg + (size_t)slot * D,
                                   dbg + (size_t)(slot + 1) * D));
        }
    }
}

// ---------------------------------------------------------------------------
// Session public methods
// ---------------------------------------------------------------------------

qie_status QieSession::prefill(const int32_t* ids, int n,
                                float* out_logits,
                                int chunk_size) {
    if (!ids || n <= 0 || n > max_prefill_T) return QIE_ERR_INVALID_ARG;
    if (past_tokens + n > kv_capacity)       return QIE_ERR_INVALID_ARG;

    if (capture_hidden) captured_states.clear();

    try {
        if (chunk_size <= 0 || chunk_size >= n) {
            forward_chunk(*this, ids, n, past_tokens, true);
        } else {
            int pos = 0;
            while (pos < n) {
                int ct   = std::min(chunk_size, n - pos);
                bool last = (pos + ct >= n);
                forward_chunk(*this, ids + pos, ct, past_tokens + pos, last);
                pos += ct;
            }
        }

        if (out_logits) {
            const float* lptr = static_cast<const float*>(logits_buf->contents());
            std::memcpy(out_logits, lptr, (size_t)V * sizeof(float));
        }

        past_tokens += n;

    } catch (const std::exception& e) {
        (void)e;
        return QIE_ERR_INTERNAL;
    }
    return QIE_OK;
}

qie_status QieSession::decode(int32_t id, float* out_logits) {
    if (past_tokens >= kv_capacity) return QIE_ERR_INVALID_ARG;
    int32_t ids[1] = {id};
    return prefill(ids, 1, out_logits, 0);
}

qie_status QieSession::reset() {
    past_tokens = 0;
    /* Persistent model state: recurrent/conv states and KV cache. */
    if (gdn_states)  std::memset(gdn_states->contents(),  0, gdn_states->size());
    if (conv_states) std::memset(conv_states->contents(), 0, conv_states->size());
    if (kv_cache_k)  std::memset(kv_cache_k->contents(),  0, kv_cache_k->size());
    if (kv_cache_v)  std::memset(kv_cache_v->contents(),  0, kv_cache_v->size());
    /* Activation scratch: zero h_buf so stale NaN from prior large-T
     * runs in rows T..max_T-1 cannot corrupt the add_f32 residual stream
     * when a subsequent smaller-T call touches the same h_buf slice. */
    if (h_buf)       std::memset(h_buf->contents(),   0, h_buf->size());
    if (x_buf)       std::memset(x_buf->contents(),   0, x_buf->size());
    if (gdn_out)     std::memset(gdn_out->contents(),  0, gdn_out->size());
    captured_states.clear();
    return QIE_OK;
}

// ---------------------------------------------------------------------------
// Weight binding helpers
// ---------------------------------------------------------------------------

static QieWeightRef bind_tensor(QIEBuffer* st_buf, uint64_t data_start,
                                 const QIESafeTensors& st,
                                 const std::string& name,
                                 QIEDevice* dev,
                                 std::vector<std::unique_ptr<QIEBuffer>>& copy_bufs) {
    const QIETensorInfo* ti = st.find(name);
    if (!ti) throw std::runtime_error("Tensor not found: " + name);

    size_t off = (size_t)(data_start + ti->data_offset);
    bool is_fp32   = (ti->dtype == "F32");
    bool misaligned = is_fp32 && ((off % 4) != 0);

    if (misaligned) {
        size_t byte_count = (size_t)(ti->data_end - ti->data_offset);
        std::string cerr;
        auto buf = QIEBuffer::create_shared(dev, byte_count, cerr);
        if (!buf) throw std::runtime_error("copy buf alloc: " + cerr);
        const uint8_t* src = static_cast<const uint8_t*>(st.mmap_ptr())
                             + data_start + ti->data_offset;
        std::memcpy(buf->contents(), src, byte_count);
        std::fprintf(stderr, "[QIE] copied misaligned F32 '%s' off=%zu\n",
                     name.c_str(), off);
        QIEBuffer* raw = buf.get();
        copy_bufs.push_back(std::move(buf));
        return QieWeightRef{raw, 0};
    }
    return QieWeightRef{st_buf, off};
}

static std::unique_ptr<QIEBuffer> bf16_to_fp32_buf(
        const QIESafeTensors& st, uint64_t data_start, const std::string& name,
        QIEDevice* dev, std::string& err) {
    const QIETensorInfo* ti = st.find(name);
    if (!ti) { err = "not found: " + name; return nullptr; }
    size_t n_elem = 1;
    for (auto d : ti->shape) n_elem *= (size_t)d;

    auto buf = QIEBuffer::create_shared(dev, n_elem * sizeof(float), err);
    if (!buf) return nullptr;

    const uint8_t* src = static_cast<const uint8_t*>(st.mmap_ptr())
                         + data_start + ti->data_offset;
    const uint16_t* bf = reinterpret_cast<const uint16_t*>(src);
    float* dst = static_cast<float*>(buf->contents());
    for (size_t i = 0; i < n_elem; ++i) {
        uint32_t u = static_cast<uint32_t>(bf[i]) << 16;
        std::memcpy(&dst[i], &u, 4);
    }
    return buf;
}

// ---------------------------------------------------------------------------
// Session allocation
// ---------------------------------------------------------------------------

qie_status qie_session_alloc(QIEDevice*             device,
                              QIEKernelRegistry*     registry,
                              const QIESafeTensors&  tensors,
                              QIEBuffer*             st_buf_ptr,
                              uint64_t               data_start,
                              int                    max_prefill_T,
                              int                    kv_capacity,
                              std::string&           out_error,
                              std::unique_ptr<QieSession>& out_session) {
    auto sess = std::make_unique<QieSession>();
    sess->device        = device;
    sess->registry      = registry;
    sess->st_buf        = st_buf_ptr;
    sess->data_start    = data_start;
    sess->max_prefill_T = max_prefill_T;
    sess->kv_capacity   = kv_capacity;

    int gdn_count = 0, attn_count = 0;
    for (int i = 0; i < NUM_LAYERS; ++i) {
        sess->is_attn[i] = LAYER_IS_ATTN[i];
        if (LAYER_IS_ATTN[i]) {
            sess->gdn_idx[i]  = -1;
            sess->attn_idx[i] = attn_count++;
        } else {
            sess->gdn_idx[i]  = gdn_count++;
            sess->attn_idx[i] = -1;
        }
    }

    std::string ae;
    auto alloc = [&](size_t bytes) -> std::unique_ptr<QIEBuffer> {
        auto b = QIEBuffer::create_shared(device, bytes, ae);
        if (!b) throw std::runtime_error("alloc " + std::to_string(bytes) + ": " + ae);
        return b;
    };

    try {
        sess->h_buf      = alloc((size_t)max_prefill_T * D * 4);
        sess->x_buf      = alloc((size_t)max_prefill_T * D * 4);
        sess->gdn_qkv    = alloc((size_t)max_prefill_T * CONV_C * 4);
        sess->gdn_z      = alloc((size_t)max_prefill_T * GDN_H * GDN_DV * 4);
        sess->gdn_a      = alloc((size_t)max_prefill_T * GDN_H * 4);
        sess->gdn_b      = alloc((size_t)max_prefill_T * GDN_H * 4);
        sess->gdn_g      = alloc((size_t)max_prefill_T * GDN_H * 4);
        sess->gdn_beta   = alloc((size_t)max_prefill_T * GDN_H * 4);
        sess->gdn_out    = alloc((size_t)max_prefill_T * GDN_H * GDN_DV * 4);
        sess->q_proj_buf = alloc((size_t)max_prefill_T * Hq * hd * 2 * 4);
        sess->k_proj_buf = alloc((size_t)max_prefill_T * Hk * hd * 4);
        sess->v_proj_buf = alloc((size_t)max_prefill_T * Hk * hd * 4);
        sess->q_norm_buf = alloc((size_t)max_prefill_T * Hq * hd * 4);
        sess->k_norm_buf = alloc((size_t)max_prefill_T * Hk * hd * 4);
        sess->gate_buf   = alloc((size_t)max_prefill_T * Hq * hd * 4);
        sess->attn_out   = alloc((size_t)max_prefill_T * Hq * hd * 4);
        sess->mlp_gate   = alloc((size_t)max_prefill_T * Im * 4);
        sess->mlp_up     = alloc((size_t)max_prefill_T * Im * 4);

        /* Persistent GDN + KV state */
        sess->gdn_states  = alloc((size_t)18 * GDN_H * GDN_DK * GDN_DV * 4);
        sess->conv_states = alloc((size_t)18 * CONV_C * 3 * 4);
        /* KV cache: [6, Hk, kv_cap, hd] fp32  (layout per attn.metal: [Hk][cap][hd]) */
        sess->kv_cache_k  = alloc((size_t)6 * Hk * kv_capacity * hd * 4);
        sess->kv_cache_v  = alloc((size_t)6 * Hk * kv_capacity * hd * 4);

        std::memset(sess->gdn_states->contents(),  0, sess->gdn_states->size());
        std::memset(sess->conv_states->contents(), 0, sess->conv_states->size());

        sess->logits_buf  = alloc((size_t)V * 4);
        sess->argmax_buf  = alloc(4);
        /* pos_ids: [3*max_T] int32 (positions) + [max_T] uint32 (token id staging) */
        sess->pos_ids_buf = alloc((size_t)(3 * max_prefill_T + max_prefill_T) * 4);
        /* Debug: 25 slots x D floats for per-layer hidden state capture */
        sess->debug_buf   = alloc((size_t)25 * D * 4);

    } catch (const std::exception& e) {
        out_error = e.what();
        return QIE_ERR_OOM;
    }

    /* Precompute inv_freq */
    {
        std::string err;
        sess->inv_freq_buf = QIEBuffer::create_shared(device, 32 * 4, err);
        if (!sess->inv_freq_buf) { out_error = "inv_freq: " + err; return QIE_ERR_OOM; }
        float* ifp = static_cast<float*>(sess->inv_freq_buf->contents());
        for (int i = 0; i < 32; ++i)
            ifp[i] = 1.0f / std::pow(ROPE_THETA, (float)i / 32.0f);
    }

    /* Compute pass */
    {
        std::string err;
        sess->pass = QIEComputePass::create(device, registry, err);
        if (!sess->pass) { out_error = "pass: " + err; return QIE_ERR_INTERNAL; }
    }

    /* Weight references */
    std::vector<std::unique_ptr<QIEBuffer>> all_copies;
    auto bind = [&](const std::string& name) -> QieWeightRef {
        return bind_tensor(st_buf_ptr, data_start, tensors, name, device, all_copies);
    };

    try {
        sess->embed_w      = bind("model.language_model.embed_tokens.weight");
        sess->final_norm_w = bind("model.language_model.norm.weight");

        for (int i = 0; i < NUM_LAYERS; ++i) {
            std::string pfx = "model.language_model.layers." + std::to_string(i) + ".";
            QieSession::LayerWeights lw{};

            lw.input_ln_w     = bind(pfx + "input_layernorm.weight");
            lw.post_attn_ln_w = bind(pfx + "post_attention_layernorm.weight");
            lw.gate_proj_w    = bind(pfx + "mlp.gate_proj.weight");
            lw.up_proj_w      = bind(pfx + "mlp.up_proj.weight");
            lw.down_proj_w    = bind(pfx + "mlp.down_proj.weight");

            if (!LAYER_IS_ATTN[i]) {
                std::string gp = pfx + "linear_attn.";
                lw.in_proj_qkv_w = bind(gp + "in_proj_qkv.weight");
                lw.in_proj_z_w   = bind(gp + "in_proj_z.weight");
                lw.in_proj_b_w   = bind(gp + "in_proj_b.weight");
                lw.in_proj_a_w   = bind(gp + "in_proj_a.weight");
                lw.A_log         = bind(gp + "A_log");
                lw.norm_w        = bind(gp + "norm.weight");
                lw.out_proj_w    = bind(gp + "out_proj.weight");

                std::string cerr;
                auto cw = bf16_to_fp32_buf(tensors, data_start, gp + "conv1d.weight",
                                            device, cerr);
                if (!cw) { out_error = "conv1d.weight: " + cerr; return QIE_ERR_IO; }
                lw.conv1d_w = QieWeightRef{cw.get(), 0};
                sess->conv_w_fp32.push_back(std::move(cw));

                auto db = bf16_to_fp32_buf(tensors, data_start, gp + "dt_bias",
                                            device, cerr);
                if (!db) { out_error = "dt_bias: " + cerr; return QIE_ERR_IO; }
                lw.dt_bias = QieWeightRef{db.get(), 0};
                sess->dt_bias_fp32.push_back(std::move(db));
            } else {
                std::string ap = pfx + "self_attn.";
                lw.q_proj_w = bind(ap + "q_proj.weight");
                lw.k_proj_w = bind(ap + "k_proj.weight");
                lw.v_proj_w = bind(ap + "v_proj.weight");
                lw.q_norm_w = bind(ap + "q_norm.weight");
                lw.k_norm_w = bind(ap + "k_norm.weight");
                lw.o_proj_w = bind(ap + "o_proj.weight");
            }

            sess->layer_w.push_back(std::move(lw));
        }

        for (auto& b : all_copies)
            sess->conv_w_fp32.push_back(std::move(b));

    } catch (const std::exception& e) {
        out_error = e.what();
        return QIE_ERR_IO;
    }

    out_session = std::move(sess);
    return QIE_OK;
}
