/*
 * qwen35.cpp — Qwen3.5-0.8B text forward pass.
 *
 * Two paths selectable at runtime via QieSession::use_fast_path:
 *
 * v0 path (use_fast_path = false):
 *   ONE command buffer per forward chunk. 406 dispatches per decode step.
 *
 * Fast path (use_fast_path = true):
 *   Decode (T=1):  ~183 dispatches.
 *     embed → 18× GDN(7) + 6× Attn(9) → lmhead+argmax(2)
 *     GDN layer:   gemvf_rmsnorm_multiseg → gdnf_decode → splitk(out_proj) →
 *                  gemvf_rmsnorm_swiglu(gate|up) → splitk(down)
 *     Attn layer:  gemvf_rmsnorm_multiseg(q|k|v) → attnf_qkv_prep →
 *                  attnf_decode → attnf_decode_combine → splitk(o_proj) →
 *                  gemvf_rmsnorm_swiglu(gate|up) → splitk(down)
 *     Final:       gemvf_lmhead_argmax → gemvf_argmax_reduce
 *   Prefill (T>1): v0 GDN + v0 GEMM + attnf_prefill(FUSE_GATE) for attention.
 *
 * Conv1d.weight / dt_bias: BF16→F32 at load time (fp32 required by gdnf_decode).
 * Debug capture: blit last-token h after each layer into debug_buf (same cmd buf).
 */

#include "qwen35.h"
#include "../metal/Device.h"
#include "../metal/KernelRegistry.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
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
// Fast-path helpers
// ---------------------------------------------------------------------------

/* gemvf_bf16 dispatch — RMSNORM input, multi-segment, with optional FUSE_SWIGLU_OUT.
 * When fuse_swiglu=false: single-output GEMV; W1p..W3p may be nullptr (N1..N3=0).
 * When fuse_swiglu=true : W0p=gate seg, W1p=up seg, N_total=N0, N1=N2=N3=0.
 * norm_w : [K] BF16 — the rms_norm weight for the input.
 * x      : source buffer (residual h_buf), offset x_off bytes.
 * y      : output buffer, offset y_off bytes.
 */
static void dispatch_gemvf_rmsnorm(
        QIEComputePass& pass,
        QieWeightRef& W0, QieWeightRef* W1p, QieWeightRef* W2p, QieWeightRef* W3p,
        QieWeightRef& norm_w,
        QIEBuffer* x, size_t x_off,
        QIEBuffer* y, size_t y_off,
        uint32_t N0, uint32_t N1, uint32_t N2, uint32_t N3, uint32_t N_total,
        uint32_t K, int rows_per_tg, bool fuse_swiglu, int rows = 1)
{
    std::string err;
    int n_segs = 1 + (N1 > 0 ? 1 : 0) + (N2 > 0 ? 1 : 0) + (N3 > 0 ? 1 : 0);
    bool batch_in_tg = (rows > 1);  /* one TG handles all rows; reduces W DRAM traffic */
    std::vector<QIEConstantDescriptor> fcs = {
        QIEConstantDescriptor::from_int32(20, 1),                     /* RMSNORM */
        QIEConstantDescriptor::from_bool (21, false),                  /* ACCUMULATE=false */
        QIEConstantDescriptor::from_int32(22, n_segs),
        QIEConstantDescriptor::from_int32(23, rows_per_tg),
        QIEConstantDescriptor::from_bool (24, false),                  /* EMIT_LOGITS */
        QIEConstantDescriptor::from_bool (25, fuse_swiglu),            /* FUSE_SWIGLU_OUT */
        QIEConstantDescriptor::from_int32(26, 1),                      /* SPLITK_S=1 */
        QIEConstantDescriptor::from_bool (27, batch_in_tg),            /* BATCH_IN_TG */
    };
    if (!pass.set_pipeline("gemvf_bf16", fcs, err))
        throw std::runtime_error("gemvf_bf16(rmsnorm): " + err);

    uint32_t B = (uint32_t)rows;
    QIEBuffer* dummy_w = W0.buf;  /* non-null placeholder for unused segs */
    pass.set_buffer(0, W0.buf,  W0.offset);
    pass.set_buffer(1, x, x_off);
    pass.set_buffer(2, norm_w.buf, norm_w.offset);
    pass.set_buffer(3, y, y_off);
    pass.set_bytes(4,  &N0, 4);
    pass.set_bytes(5,  &N1, 4);
    pass.set_bytes(6,  &N2, 4);
    pass.set_bytes(7,  &N3, 4);
    pass.set_bytes(8,  &N_total, 4);
    pass.set_bytes(9,  &K, 4);
    pass.set_bytes(10, &B, 4);
    pass.set_buffer(11, W1p ? W1p->buf : dummy_w, W1p ? W1p->offset : 0);
    pass.set_buffer(12, W2p ? W2p->buf : dummy_w, W2p ? W2p->offset : 0);
    pass.set_buffer(13, W3p ? W3p->buf : dummy_w, W3p ? W3p->offset : 0);

    /* TG memory: BATCH_IN_TG=true → (B*K + rpt + 1) * 4; else (K + rpt + 1) * 4 */
    size_t tg_k_factor = batch_in_tg ? (size_t)B : 1u;
    pass.set_tg_memory(0, (tg_k_factor * K + (uint32_t)rows_per_tg + 1u) * 4);

    uint32_t n_tgs = (N_total + (uint32_t)rows_per_tg - 1u) / (uint32_t)rows_per_tg;
    /* BATCH_IN_TG=true: grid has only n_tgs TGs (no B factor); kernel loops over B */
    uint32_t grid[3] = {batch_in_tg ? n_tgs : n_tgs * B, 1, 1};
    uint32_t tg[3]   = {(uint32_t)(rows_per_tg * 32), 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

/* Split-K pass 1: W[N,K] @ x[K] → partials[S*N].
 * rows_per_tg=4 recommended for N=1024. S=4. B=1.
 */
static void dispatch_splitk_p1(
        QIEComputePass& pass,
        QieWeightRef& W, QIEBuffer* x,
        QIEBuffer* partials,
        uint32_t N, uint32_t K, int S, int rows_per_tg, int rows = 1)
{
    std::string err;
    bool batch_in_tg = (rows > 1);
    std::vector<QIEConstantDescriptor> fcs = {
        QIEConstantDescriptor::from_int32(23, rows_per_tg),
        QIEConstantDescriptor::from_int32(26, S),
        QIEConstantDescriptor::from_bool (27, batch_in_tg),  /* BATCH_IN_TG */
    };
    if (!pass.set_pipeline("gemvf_splitk_p1", fcs, err))
        throw std::runtime_error("gemvf_splitk_p1: " + err);

    uint32_t B = (uint32_t)rows;
    pass.set_buffer(0, W.buf, W.offset);
    pass.set_buffer(1, x, 0);
    pass.set_buffer(2, partials, 0);
    pass.set_bytes(3, &N, 4);
    pass.set_bytes(4, &K, 4);
    pass.set_bytes(5, &B, 4);

    uint32_t n_tgs = (N + (uint32_t)rows_per_tg - 1u) / (uint32_t)rows_per_tg;
    /* BATCH_IN_TG=true: grid has only n_tgs * S TGs; kernel loops over B */
    uint32_t grid[3] = {batch_in_tg ? n_tgs * (uint32_t)S : n_tgs * B * (uint32_t)S, 1, 1};
    uint32_t tg[3]   = {(uint32_t)(rows_per_tg * 32), 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

/* Split-K pass 2: sum S partials → y[N*B], optionally ACCUMULATE. */
static void dispatch_splitk_p2(
        QIEComputePass& pass,
        QIEBuffer* partials, QIEBuffer* y,
        uint32_t N, int S, bool accumulate, int rows = 1)
{
    std::string err;
    std::vector<QIEConstantDescriptor> fcs = {
        QIEConstantDescriptor::from_bool(21, accumulate),
        QIEConstantDescriptor::from_int32(26, S),
    };
    if (!pass.set_pipeline("gemvf_splitk_p2", fcs, err))
        throw std::runtime_error("gemvf_splitk_p2: " + err);

    uint32_t B = (uint32_t)rows;
    pass.set_buffer(0, partials, 0);
    pass.set_buffer(1, y, 0);
    pass.set_bytes(2, &N, 4);
    pass.set_bytes(3, &B, 4);

    uint32_t grid[3] = {(N * B + 255u) / 256u, 1, 1};
    uint32_t tg[3]   = {256, 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

/* Fused split-K: p1 + p2 in sequence (ACCUMULATE into y). */
static void dispatch_splitk(
        QIEComputePass& pass,
        QieWeightRef& W, QIEBuffer* x, QIEBuffer* partials, QIEBuffer* y,
        uint32_t N, uint32_t K, int S, int rows_per_tg, bool accumulate, int rows = 1)
{
    dispatch_splitk_p1(pass, W, x, partials, N, K, S, rows_per_tg, rows);
    dispatch_splitk_p2(pass, partials, y, N, S, accumulate, rows);
}

/* ── gemvq_int8 RMSNORM dispatch ─────────────────────────────────────────────
 * Q8 analog of dispatch_gemvf_rmsnorm.  Accepts up to 4 segments, each with
 * its own (W_q, scales, biases) triple.  Pass nullptr for unused segments.
 * in_proj_a (always bf16) is never passed here; caller dispatches it separately.
 * RESTRICTION: B>1 (batch_in_tg) only works when N_total spans all segments.
 * For GDN qkv the caller uses N_SEGS=3 and rows=1 only.
 */
static void dispatch_gemvq_rmsnorm(
        QIEComputePass& pass,
        QieWeightRef& W0_q, QieWeightRef& W0_sc, QieWeightRef& W0_bi,
        QieWeightRef* W1_q,  QieWeightRef* W1_sc,  QieWeightRef* W1_bi,
        QieWeightRef* W2_q,  QieWeightRef* W2_sc,  QieWeightRef* W2_bi,
        QieWeightRef* W3_q,  QieWeightRef* W3_sc,  QieWeightRef* W3_bi,
        QieWeightRef& norm_w,
        QIEBuffer* x, size_t x_off,
        QIEBuffer* y, size_t y_off,
        uint32_t N0, uint32_t N1, uint32_t N2, uint32_t N3, uint32_t N_total,
        uint32_t K, int rows_per_tg, bool fuse_swiglu, int rows = 1)
{
    std::string err;
    int n_segs = 1 + (N1>0?1:0) + (N2>0?1:0) + (N3>0?1:0);
    bool batch_in_tg = (rows > 1);
    std::vector<QIEConstantDescriptor> fcs = {
        QIEConstantDescriptor::from_int32(40, 1),              /* GEMVQ_INPUT_MODE=RMSNORM */
        QIEConstantDescriptor::from_bool (41, false),           /* GEMVQ_ACCUMULATE=false   */
        QIEConstantDescriptor::from_int32(42, n_segs),          /* GEMVQ_N_SEGS             */
        QIEConstantDescriptor::from_int32(43, rows_per_tg),     /* GEMVQ_ROWS_PER_TG        */
        QIEConstantDescriptor::from_bool (44, fuse_swiglu),     /* GEMVQ_FUSE_SWIGLU_OUT    */
        QIEConstantDescriptor::from_bool (45, batch_in_tg),     /* GEMVQ_BATCH_IN_TG        */
    };
    if (!pass.set_pipeline("gemvq2_int8", fcs, err))
        throw std::runtime_error("gemvq2_int8(rmsnorm): " + err);

    uint32_t B = (uint32_t)rows;
    QIEBuffer* dummy_w = W0_q.buf;  /* non-null placeholder for unused segs */
    pass.set_buffer(0,  W0_q.buf, W0_q.offset);
    pass.set_buffer(1,  x, x_off);
    pass.set_buffer(2,  norm_w.buf, norm_w.offset);
    pass.set_buffer(3,  y, y_off);
    pass.set_bytes(4,  &N0, 4);
    pass.set_bytes(5,  &N1, 4);
    pass.set_bytes(6,  &N2, 4);
    pass.set_bytes(7,  &N3, 4);
    pass.set_bytes(8,  &N_total, 4);
    pass.set_bytes(9,  &K, 4);
    pass.set_bytes(10, &B, 4);
    pass.set_buffer(11, W0_sc.buf, W0_sc.offset);
    pass.set_buffer(12, W0_bi.buf, W0_bi.offset);
    pass.set_buffer(13, W1_q  ? W1_q->buf  : dummy_w, W1_q  ? W1_q->offset  : 0);
    pass.set_buffer(14, W1_sc ? W1_sc->buf : dummy_w, W1_sc ? W1_sc->offset : 0);
    pass.set_buffer(15, W1_bi ? W1_bi->buf : dummy_w, W1_bi ? W1_bi->offset : 0);
    pass.set_buffer(16, W2_q  ? W2_q->buf  : dummy_w, W2_q  ? W2_q->offset  : 0);
    pass.set_buffer(17, W2_sc ? W2_sc->buf : dummy_w, W2_sc ? W2_sc->offset : 0);
    pass.set_buffer(18, W2_bi ? W2_bi->buf : dummy_w, W2_bi ? W2_bi->offset : 0);
    pass.set_buffer(19, W3_q  ? W3_q->buf  : dummy_w, W3_q  ? W3_q->offset  : 0);
    pass.set_buffer(20, W3_sc ? W3_sc->buf : dummy_w, W3_sc ? W3_sc->offset : 0);
    pass.set_buffer(21, W3_bi ? W3_bi->buf : dummy_w, W3_bi ? W3_bi->offset : 0);

    size_t tg_k_factor = batch_in_tg ? (size_t)B : 1u;
    pass.set_tg_memory(0, (tg_k_factor * K + (uint32_t)rows_per_tg + 1u) * 4);

    uint32_t n_tgs = (N_total + (uint32_t)rows_per_tg - 1u) / (uint32_t)rows_per_tg;
    uint32_t grid[3] = {batch_in_tg ? n_tgs : n_tgs * B, 1, 1};
    uint32_t tg[3]   = {(uint32_t)(rows_per_tg * 32), 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

/* Q8 single-segment PLAIN-mode GEMV: W[N,K] @ x[B,K] → y[B,N] (optionally ACCUMULATE).
 * No normalization; x is fp32 direct input.  norm_w_dummy is a non-null placeholder
 * passed to satisfy the buffer slot; it is not read in PLAIN mode.
 */
static void dispatch_gemvq_plain(
        QIEComputePass& pass,
        QieWeightRef& W_q, QieWeightRef& W_sc, QieWeightRef& W_bi,
        QieWeightRef& norm_w_dummy,
        QIEBuffer* x, QIEBuffer* y,
        uint32_t N, uint32_t K, int rows_per_tg, bool accumulate, int rows = 1)
{
    std::string err;
    bool batch_in_tg = (rows > 1);
    std::vector<QIEConstantDescriptor> fcs = {
        QIEConstantDescriptor::from_int32(40, 0),              /* GEMVQ_INPUT_MODE=PLAIN   */
        QIEConstantDescriptor::from_bool (41, accumulate),      /* GEMVQ_ACCUMULATE         */
        QIEConstantDescriptor::from_int32(42, 1),              /* GEMVQ_N_SEGS=1           */
        QIEConstantDescriptor::from_int32(43, rows_per_tg),     /* GEMVQ_ROWS_PER_TG        */
        QIEConstantDescriptor::from_bool (44, false),           /* GEMVQ_FUSE_SWIGLU_OUT    */
        QIEConstantDescriptor::from_bool (45, batch_in_tg),     /* GEMVQ_BATCH_IN_TG        */
    };
    if (!pass.set_pipeline("gemvq2_int8", fcs, err))
        throw std::runtime_error("gemvq2_int8(plain): " + err);

    uint32_t B = (uint32_t)rows;
    uint32_t N0 = N, N1 = 0, N2 = 0, N3 = 0, N_total = N;
    QIEBuffer* dummy_w = W_q.buf;
    pass.set_buffer(0,  W_q.buf, W_q.offset);
    pass.set_buffer(1,  x, 0);
    pass.set_buffer(2,  norm_w_dummy.buf, norm_w_dummy.offset);  /* unused in PLAIN */
    pass.set_buffer(3,  y, 0);
    pass.set_bytes(4,  &N0, 4);
    pass.set_bytes(5,  &N1, 4);
    pass.set_bytes(6,  &N2, 4);
    pass.set_bytes(7,  &N3, 4);
    pass.set_bytes(8,  &N_total, 4);
    pass.set_bytes(9,  &K, 4);
    pass.set_bytes(10, &B, 4);
    pass.set_buffer(11, W_sc.buf, W_sc.offset);
    pass.set_buffer(12, W_bi.buf, W_bi.offset);
    for (int b = 13; b <= 21; ++b)  /* unused segment slots → dummy */
        pass.set_buffer(b, dummy_w, 0);

    /* PLAIN mode does not cache x in TG memory; minimal TG allocation */
    pass.set_tg_memory(0, ((uint32_t)rows_per_tg + 1u) * 4u);

    uint32_t n_tgs = (N + (uint32_t)rows_per_tg - 1u) / (uint32_t)rows_per_tg;
    uint32_t grid[3] = {batch_in_tg ? n_tgs : n_tgs * B, 1, 1};
    uint32_t tg[3]   = {(uint32_t)(rows_per_tg * 32), 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

/* Forward declaration — defined after the prefill section. */
static void prof_ckpt(QieSession& sess, const char* label);

/* Fast GDN layer for T=1..4. rows=batch size (1 for decode, 2 for batched verify).
 * save_step=true enables SAVE_STEP_STATES for rollback. */
static void dispatch_fast_gdn_layer(QieSession& sess, int T, int layer_i,
                                     bool save_step = false, int rows = 1) {
    static constexpr int GDNF_ROW = 8224;  /* 6144+2048+16+16 */
    int gi = sess.gdn_idx[layer_i];
    QieSession::LayerWeights& lw = sess.layer_w[layer_i];
    QIEComputePass& pass = *sess.pass;
    std::string err;

    /* ---- 1. projection: h → gdn_all_buf ---- */
    if (sess.is_q8 && rows == 1) {
        /* Q8 B=1 path: N_SEGS=3 for qkv+z+b via q8 kernel, in_proj_a stays bf16.
         * N_total=8208 for q8 dispatch; bf16 dispatch writes rows 8208..8223 via y_off.
         * B>1 (verify_t2) uses bf16 path: gdn_all_buf N_total stride must equal 8224. */
        static constexpr uint32_t N_Q8_3 = CONV_C + GDN_H * GDN_DV + GDN_H; /* 8208 */
        dispatch_gemvq_rmsnorm(pass,
            lw.in_proj_qkv_w, lw.in_proj_qkv_sc, lw.in_proj_qkv_bi,
            &lw.in_proj_z_w,  &lw.in_proj_z_sc,   &lw.in_proj_z_bi,
            &lw.in_proj_b_w,  &lw.in_proj_b_sc,   &lw.in_proj_b_bi,
            nullptr, nullptr, nullptr,
            lw.input_ln_w,
            sess.h_buf.get(), 0,
            sess.gdn_all_buf.get(), 0,
            (uint32_t)CONV_C, (uint32_t)(GDN_H * GDN_DV), (uint32_t)GDN_H, 0, N_Q8_3,
            (uint32_t)D, 8, /*fuse_swiglu=*/false, 1);
        /* in_proj_a: bf16, writes element offset 8208 (byte offset 8208*4) */
        static constexpr size_t A_OFF = (CONV_C + GDN_H * GDN_DV + GDN_H) * sizeof(float);
        dispatch_gemvf_rmsnorm(pass,
            lw.in_proj_a_w, nullptr, nullptr, nullptr,
            lw.input_ln_w,
            sess.h_buf.get(), 0,
            sess.gdn_all_buf.get(), A_OFF,
            (uint32_t)GDN_H, 0, 0, 0, (uint32_t)GDN_H,
            (uint32_t)D, 8, /*fuse_swiglu=*/false, 1);
    } else {
        dispatch_gemvf_rmsnorm(pass,
            lw.in_proj_qkv_w, &lw.in_proj_z_w, &lw.in_proj_b_w, &lw.in_proj_a_w,
            lw.input_ln_w,
            sess.h_buf.get(), 0,
            sess.gdn_all_buf.get(), 0,
            (uint32_t)CONV_C, (uint32_t)(GDN_H * GDN_DV), (uint32_t)GDN_H, (uint32_t)GDN_H,
            (uint32_t)GDNF_ROW,
            (uint32_t)D, 8, /*fuse_swiglu=*/false, rows);
    }

    /* ---- 2. gdnf_decode: gdn_all_buf → gdn_out ---- */
    {
        std::vector<QIEConstantDescriptor> fcs = {
            QIEConstantDescriptor::from_int32( 0, GDN_H),
            QIEConstantDescriptor::from_int32( 1, GDN_DK),
            QIEConstantDescriptor::from_int32( 2, GDN_DV),
            QIEConstantDescriptor::from_bool (10, save_step), /* SAVE_STEP_STATES */
        };
        if (!pass.set_pipeline("gdnf_decode_v2", fcs, err))
            throw std::runtime_error("gdnf_decode_v2: " + err);

        uint32_t T_v = (uint32_t)T;
        size_t conv_off  = (size_t)gi * CONV_C * 3 * sizeof(float);
        size_t state_off = (size_t)gi * GDN_H * GDN_DK * GDN_DV * sizeof(float);

        pass.set_buffer(0, sess.gdn_all_buf.get(), 0);
        pass.set_buffer(1, lw.conv1d_w.buf, lw.conv1d_w.offset);
        pass.set_buffer(2, lw.A_log.buf, lw.A_log.offset);
        pass.set_buffer(3, lw.dt_bias.buf, lw.dt_bias.offset);
        pass.set_buffer(4, lw.norm_w.buf, lw.norm_w.offset);
        pass.set_buffer(5, sess.conv_states.get(), conv_off);
        pass.set_buffer(6, sess.gdn_states.get(), state_off);
        pass.set_buffer(7, sess.gdn_out.get(), 0);
        pass.set_bytes( 8, &T_v, 4);
        /* step_states/step_conv: real buffers when save_step, else dummy */
        if (save_step && sess.gdn_step_states) {
            pass.set_buffer(9,  sess.gdn_step_states.get(), state_off);
            pass.set_buffer(10, sess.gdn_step_conv.get(),   conv_off);
        } else {
            pass.set_buffer(9,  sess.splitk_parts.get(), 0);
            pass.set_buffer(10, sess.splitk_parts.get(), 0);
        }
        /* TG memory: tg_q[128]+tg_k[128]+tg_v[128]+tg_extra[8]+tg_norm[4] = 396 floats */
        pass.set_tg_memory(0, 1680u); /* gdnf_decode_v2: (3*128 + 4 + 32)*4 = 1680 B */

        uint32_t grid[3] = {(uint32_t)GDN_H, 1, 1};
        uint32_t tg[3]   = {1024u, 1, 1};  /* gdnf_decode_v2: 1024 threads */
        pass.dispatch_threadgroups(grid, tg);
    }

    /* ---- 3. out_proj (K=2048, N=1024) ACCUMULATE into h ---- */
    if (sess.is_q8 && rows == 1) {
        dispatch_gemvq_plain(pass,
            lw.out_proj_w, lw.out_proj_sc, lw.out_proj_bi,
            lw.input_ln_w,  /* norm_w slot unused in PLAIN mode */
            sess.gdn_out.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)(GDN_H * GDN_DV), 8, /*accumulate=*/true, 1);
    } else {
        dispatch_splitk(pass,
            lw.out_proj_w, sess.gdn_out.get(), sess.splitk_parts.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)(GDN_H * GDN_DV), 4, 4, /*accumulate=*/true, rows);
    }

    /* ---- 4. FUSE_SWIGLU: h → mlp_gate (silu(gate)*up) ---- */
    if (sess.is_q8 && rows == 1) {
        dispatch_gemvq_rmsnorm(pass,
            lw.gate_proj_w, lw.gate_proj_sc, lw.gate_proj_bi,
            &lw.up_proj_w, &lw.up_proj_sc, &lw.up_proj_bi,
            nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            lw.post_attn_ln_w,
            sess.h_buf.get(), 0,
            sess.mlp_gate.get(), 0,
            (uint32_t)Im, 0, 0, 0, (uint32_t)Im,
            (uint32_t)D, 8, /*fuse_swiglu=*/true, 1);
    } else {
        dispatch_gemvf_rmsnorm(pass,
            lw.gate_proj_w, &lw.up_proj_w, nullptr, nullptr,
            lw.post_attn_ln_w,
            sess.h_buf.get(), 0,
            sess.mlp_gate.get(), 0,
            (uint32_t)Im, 0, 0, 0, (uint32_t)Im,
            (uint32_t)D, 8, /*fuse_swiglu=*/true, rows);
    }

    /* ---- 5. down_proj (K=3584, N=1024) ACCUMULATE into h ---- */
    if (sess.is_q8 && rows == 1) {
        dispatch_gemvq_plain(pass,
            lw.down_proj_w, lw.down_proj_sc, lw.down_proj_bi,
            lw.input_ln_w,  /* norm_w slot unused in PLAIN mode */
            sess.mlp_gate.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)Im, 8, /*accumulate=*/true, 1);
    } else {
        dispatch_splitk(pass,
            lw.down_proj_w, sess.mlp_gate.get(), sess.splitk_parts.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)Im, 4, 4, /*accumulate=*/true, rows);
    }
}

/* Function constants for attnf kernels in attnf.metal (qkv_prep, decode, combine).
 * All FCs 20-26 are declared in attnf.metal. FC 27 (FUSE_GATE) exists only in
 * attnf_prefill.metal.  attnf_decode_combine in attnf.metal does not use FC 27. */
static std::vector<QIEConstantDescriptor> make_attnf_fcs(bool kv_bf16 = false) {
    return {
        QIEConstantDescriptor::from_bool  (20, kv_bf16), /* KV_BF16 */
        QIEConstantDescriptor::from_int32 (21, Hq),
        QIEConstantDescriptor::from_int32 (22, Hk),
        QIEConstantDescriptor::from_int32 (23, Hq / Hk),
        QIEConstantDescriptor::from_int32 (24, hd),
        QIEConstantDescriptor::from_int32 (25, rot_dim),
        QIEConstantDescriptor::from_float32(26, RMS_EPS),
    };
}

/* Fast attention decode layer (T=1..4 for speculative; typically T=1). */
static void dispatch_fast_attn_layer(QieSession& sess, int T, int layer_i,
                                      int chunk_offset) {
    static constexpr int ATTNF_QKV_ROW = Hq * hd * 2 + Hk * hd * 2;  /* 5120 */

    int ai = sess.attn_idx[layer_i];
    QieSession::LayerWeights& lw = sess.layer_w[layer_i];
    QIEComputePass& pass = *sess.pass;
    std::string err;

    size_t kv_elem = (size_t)(sess.kv_bf16 ? 2 : 4);
    size_t kv_off = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem;

    /* ---- 1. projection: h → attnf_qkv_buf ---- */
    /* q_proj [Hq*hd*2, D] | k_proj [Hk*hd, D] | v_proj [Hk*hd, D] → [5120] */
    if (sess.is_q8) {
        dispatch_gemvq_rmsnorm(pass,
            lw.q_proj_w, lw.q_proj_sc, lw.q_proj_bi,
            &lw.k_proj_w, &lw.k_proj_sc, &lw.k_proj_bi,
            &lw.v_proj_w, &lw.v_proj_sc, &lw.v_proj_bi,
            nullptr, nullptr, nullptr,
            lw.input_ln_w,
            sess.h_buf.get(), 0,
            sess.attnf_qkv_buf.get(), 0,
            (uint32_t)(Hq * hd * 2), (uint32_t)(Hk * hd), (uint32_t)(Hk * hd), 0,
            (uint32_t)ATTNF_QKV_ROW,
            (uint32_t)D, 8, /*fuse_swiglu=*/false, T);
    } else {
        dispatch_gemvf_rmsnorm(pass,
            lw.q_proj_w, &lw.k_proj_w, &lw.v_proj_w, nullptr,
            lw.input_ln_w,
            sess.h_buf.get(), 0,
            sess.attnf_qkv_buf.get(), 0,
            (uint32_t)(Hq * hd * 2), (uint32_t)(Hk * hd), (uint32_t)(Hk * hd), 0,
            (uint32_t)ATTNF_QKV_ROW,
            (uint32_t)D, 8, /*fuse_swiglu=*/false, T);
    }

    /* ---- 2. attnf_qkv_prep: q/k-norm + RoPE + KV append ---- */
    {
        auto fcs = make_attnf_fcs(sess.kv_bf16);
        if (!pass.set_pipeline("attnf_qkv_prep", fcs, err))
            throw std::runtime_error("attnf_qkv_prep: " + err);

        uint32_t T_new = (uint32_t)T;
        uint32_t pos0  = (uint32_t)chunk_offset;
        uint32_t cap   = (uint32_t)sess.kv_capacity;

        pass.set_buffer(0, sess.attnf_qkv_buf.get(), 0);
        pass.set_buffer(1, lw.q_norm_w.buf, lw.q_norm_w.offset);
        pass.set_buffer(2, lw.k_norm_w.buf, lw.k_norm_w.offset);
        pass.set_buffer(3, sess.pos_ids_buf.get(), 0);
        pass.set_buffer(4, sess.inv_freq_buf.get(), 0);
        pass.set_buffer(5, sess.q_norm_buf.get(), 0);     /* q_out [T,Hq,hd] */
        pass.set_buffer(6, sess.gate_buf.get(), 0);       /* gate_out [T,Hq*hd] */
        pass.set_buffer(7, sess.kv_cache_k.get(), kv_off);
        pass.set_buffer(8, sess.kv_cache_v.get(), kv_off);
        pass.set_bytes(9,  &T_new, 4);
        pass.set_bytes(10, &pos0, 4);
        pass.set_bytes(11, &cap, 4);

        uint32_t grid[3] = {T_new, (uint32_t)(Hq + Hk), 1};
        uint32_t tg[3]   = {32, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* ---- 3. attnf_decode: GQA split-KV partial attention ---- */
    {
        auto fcs = make_attnf_fcs(sess.kv_bf16);
        if (!pass.set_pipeline("attnf_decode", fcs, err))
            throw std::runtime_error("attnf_decode: " + err);

        uint32_t Q_len = (uint32_t)T;
        uint32_t pos0  = (uint32_t)chunk_offset;
        uint32_t cap   = (uint32_t)sess.kv_capacity;
        /* num_splits for the last query: ceil((pos0+T)/64), capped at 512 */
        uint32_t L_max = pos0 + Q_len;
        uint32_t max_splits = std::max(1u, std::min((L_max + 63u) / 64u, 512u));

        pass.set_buffer(0, sess.q_norm_buf.get(), 0);
        pass.set_buffer(1, sess.kv_cache_k.get(), kv_off);
        pass.set_buffer(2, sess.kv_cache_v.get(), kv_off);
        pass.set_buffer(3, sess.attnf_part_max.get(), 0);
        pass.set_buffer(4, sess.attnf_part_lse.get(), 0);
        pass.set_buffer(5, sess.attnf_part_out.get(), 0);
        pass.set_bytes(6, &Q_len, 4);
        pass.set_bytes(7, &pos0, 4);
        pass.set_bytes(8, &cap, 4);
        pass.set_tg_memory(0, 1032 * 4);  /* ATTNF_MERGE_SZ=1032 floats */

        uint32_t grid[3] = {max_splits, (uint32_t)Hk, Q_len};
        uint32_t tg[3]   = {128, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* ---- 4. attnf_decode_combine: merge partials + sigmoid gate → attn_out ---- */
    {
        auto fcs = make_attnf_fcs(sess.kv_bf16);
        if (!pass.set_pipeline("attnf_decode_combine", fcs, err))
            throw std::runtime_error("attnf_decode_combine: " + err);

        uint32_t Q_len = (uint32_t)T;
        uint32_t pos0  = (uint32_t)chunk_offset;

        pass.set_buffer(0, sess.attnf_part_max.get(), 0);
        pass.set_buffer(1, sess.attnf_part_lse.get(), 0);
        pass.set_buffer(2, sess.attnf_part_out.get(), 0);
        pass.set_buffer(3, sess.gate_buf.get(), 0);
        pass.set_buffer(4, sess.attn_out.get(), 0);
        pass.set_bytes(5, &Q_len, 4);
        pass.set_bytes(6, &pos0, 4);

        uint32_t grid[3] = {(uint32_t)Hq, Q_len, 1};
        uint32_t tg[3]   = {32, 1, 1};
        pass.dispatch_threadgroups(grid, tg);
    }

    /* ---- 5. o_proj (K=Hq*hd=2048, N=D=1024) ACCUMULATE into h ---- */
    if (sess.is_q8) {
        dispatch_gemvq_plain(pass,
            lw.o_proj_w, lw.o_proj_sc, lw.o_proj_bi,
            lw.input_ln_w,  /* norm_w slot unused in PLAIN mode */
            sess.attn_out.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)(Hq * hd), 8, /*accumulate=*/true, T);
    } else {
        dispatch_splitk(pass,
            lw.o_proj_w, sess.attn_out.get(), sess.splitk_parts.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)(Hq * hd), 4, 4, /*accumulate=*/true, T);
    }

    /* ---- 6. FUSE_SWIGLU: h → mlp_gate ---- */
    if (sess.is_q8) {
        dispatch_gemvq_rmsnorm(pass,
            lw.gate_proj_w, lw.gate_proj_sc, lw.gate_proj_bi,
            &lw.up_proj_w, &lw.up_proj_sc, &lw.up_proj_bi,
            nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            lw.post_attn_ln_w,
            sess.h_buf.get(), 0,
            sess.mlp_gate.get(), 0,
            (uint32_t)Im, 0, 0, 0, (uint32_t)Im,
            (uint32_t)D, 8, /*fuse_swiglu=*/true, T);
    } else {
        dispatch_gemvf_rmsnorm(pass,
            lw.gate_proj_w, &lw.up_proj_w, nullptr, nullptr,
            lw.post_attn_ln_w,
            sess.h_buf.get(), 0,
            sess.mlp_gate.get(), 0,
            (uint32_t)Im, 0, 0, 0, (uint32_t)Im,
            (uint32_t)D, 8, /*fuse_swiglu=*/true, T);
    }

    /* ---- 7. down_proj (K=Im=3584, N=D=1024) ACCUMULATE into h ---- */
    if (sess.is_q8) {
        dispatch_gemvq_plain(pass,
            lw.down_proj_w, lw.down_proj_sc, lw.down_proj_bi,
            lw.input_ln_w,  /* norm_w slot unused in PLAIN mode */
            sess.mlp_gate.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)Im, 8, /*accumulate=*/true, T);
    } else {
        dispatch_splitk(pass,
            lw.down_proj_w, sess.mlp_gate.get(), sess.splitk_parts.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)Im, 4, 4, /*accumulate=*/true, T);
    }
}

/* Steel prefill attention — bf16 KV path.
 * split_mode=false → plain (bfloat Q, one MMA per tile).
 * split_mode=true  → split-bf16 (fp32 Q, two MMAs for exact accumulation).
 *
 * No layout transposes: qk_norm_rope (called just before this function in
 * forward_chunk_fast_prefill) already wrote Q head-first [HQ, T, hd] into
 * attnf_qkv_buf (at offset 0) and gate head-first [HQ, T, hd] into
 * attnf_qkv_buf+q_hf_bytes (via FC29=QKN_HF_OUT, FC30=QKN_Q_BF16).
 * attns_steel_prefill writes O directly in token-first [T, HQ, hd] into
 * attn_out (via FC29=STEEL_TF_OUTPUT).
 */
static void dispatch_steel_prefill(QieSession& sess, int T, int layer_i,
                                    int chunk_offset, bool split_mode) {
    int ai = sess.attn_idx[layer_i];
    QIEComputePass& pass = *sess.pass;
    std::string err;

    /* byte offset in attnf_qkv_buf where gate head-first starts */
    const size_t q_elem_bytes = split_mode ? 4u : 2u;
    const size_t q_hf_bytes   = (size_t)T * Hq * hd * q_elem_bytes;

    size_t kv_elem = 2u;  // always bf16 in this path
    size_t kv_off  = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem;

    uint32_t T_new   = (uint32_t)T;
    uint32_t pos0    = (uint32_t)chunk_offset;
    uint32_t cap     = (uint32_t)sess.kv_capacity;
    uint32_t gqa_fac = (uint32_t)(Hq / Hk);
    uint32_t hq_tot  = (uint32_t)Hq;
    bool     align_q = (T % 32 == 0);
    int      kL      = chunk_offset + T;
    bool     align_k = (kL % 16 == 0);

    std::vector<QIEConstantDescriptor> steel_fcs = {
        QIEConstantDescriptor::from_bool(27, true),          /* STEEL_FUSE_GATE   */
        QIEConstantDescriptor::from_bool(28, split_mode),    /* STEEL_SPLIT_BF16  */
        QIEConstantDescriptor::from_bool(29, true),          /* STEEL_TF_OUTPUT   */
        QIEConstantDescriptor::from_bool(200, align_q),      /* align_Q           */
        QIEConstantDescriptor::from_bool(201, align_k),      /* align_K           */
    };
    if (!pass.set_pipeline("attns_steel_prefill", steel_fcs, err))
        throw std::runtime_error("attns_steel_prefill: " + err);

    pass.set_buffer(0, sess.attnf_qkv_buf.get(), 0);            /* Q_hf [HQ,T,hd] bf16/f32  */
    pass.set_buffer(1, sess.kv_cache_k.get(),    kv_off);        /* K_cache [HK,cap,hd] bf16  */
    pass.set_buffer(2, sess.kv_cache_v.get(),    kv_off);        /* V_cache [HK,cap,hd] bf16  */
    pass.set_buffer(3, sess.attnf_qkv_buf.get(), q_hf_bytes);    /* gate_hf [HQ,T,hd] fp32   */
    pass.set_buffer(4, sess.attn_out.get(),      0);             /* O_out [T,HQ,hd] fp32 tf  */
    pass.set_bytes(5, &T_new,   4);
    pass.set_bytes(6, &pos0,    4);
    pass.set_bytes(7, &cap,     4);
    pass.set_bytes(8, &gqa_fac, 4);
    pass.set_bytes(9, &hq_tot,  4);

    uint32_t steel_grid[3] = {((uint32_t)T + 31u) / 32u, (uint32_t)Hq, 1u};
    uint32_t steel_tg[3]   = {128u, 1u, 1u};
    pass.dispatch_threadgroups(steel_grid, steel_tg);
}

/* Fast prefill attention: v0 kv_append already done; replaces attention_prefill +
 * sigmoid_gate_mul with attnf_prefill(FUSE_GATE=true). */
static void dispatch_attnf_prefill(QieSession& sess, int T, int layer_i,
                                    int chunk_offset) {
    int ai = sess.attn_idx[layer_i];
    QIEComputePass& pass = *sess.pass;
    std::string err;

    size_t kv_elem = (size_t)(sess.kv_bf16 ? 2 : 4);
    size_t kv_off = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem;

    /* attnf_prefill declares FCs 20-24, 26, 27 (NOT 25=ATTNF_ROT).
     * Pass only what the function declares. */
    std::vector<QIEConstantDescriptor> fcs = {
        QIEConstantDescriptor::from_bool  (20, sess.kv_bf16),  /* KV_BF16 */
        QIEConstantDescriptor::from_int32 (21, Hq),
        QIEConstantDescriptor::from_int32 (22, Hk),
        QIEConstantDescriptor::from_int32 (23, Hq / Hk),      /* GQA */
        QIEConstantDescriptor::from_int32 (24, hd),
        QIEConstantDescriptor::from_float32(26, RMS_EPS),
        QIEConstantDescriptor::from_bool  (27, true),          /* ATTNF_FUSE_GATE */
    };
    if (!pass.set_pipeline("attnf_prefill", fcs, err))
        throw std::runtime_error("attnf_prefill: " + err);

    uint32_t T_new = (uint32_t)T;
    uint32_t pos0  = (uint32_t)chunk_offset;
    uint32_t cap   = (uint32_t)sess.kv_capacity;

    pass.set_buffer(0, sess.q_norm_buf.get(), 0);    /* q_in  [T, Hq, hd] */
    pass.set_buffer(1, sess.kv_cache_k.get(), kv_off);
    pass.set_buffer(2, sess.kv_cache_v.get(), kv_off);
    pass.set_buffer(3, sess.gate_buf.get(), 0);      /* gate_in [T, Hq*hd] */
    pass.set_buffer(4, sess.attn_out.get(), 0);      /* o_out   [T, Hq*hd] */
    pass.set_bytes(5, &T_new, 4);
    pass.set_bytes(6, &pos0, 4);
    pass.set_bytes(7, &cap, 4);
    pass.set_tg_memory(0, 16u * 256u * 4u);         /* 16KB for K tile */

    uint32_t grid[3] = {((uint32_t)T + 3u) / 4u, (uint32_t)Hk, 1};
    uint32_t tg[3]   = {128, 1, 1};
    pass.dispatch_threadgroups(grid, tg);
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
        QIEConstantDescriptor::from_bool(4, sess.kv_bf16),  // KV_BF16 for kv_append
    };

    /* q / k / v projections */
    dispatch_linear(pass, lw.q_proj_w, sess.x_buf.get(),
                    sess.q_proj_buf.get(), T, (uint32_t)(Hq * hd * 2), (uint32_t)D);
    dispatch_linear(pass, lw.k_proj_w, sess.x_buf.get(),
                    sess.k_proj_buf.get(), T, (uint32_t)(Hk * hd), (uint32_t)D);
    dispatch_linear(pass, lw.v_proj_w, sess.x_buf.get(),
                    sess.v_proj_buf.get(), T, (uint32_t)(Hk * hd), (uint32_t)D);

    size_t kv_elem = (size_t)(sess.kv_bf16 ? 2 : 4);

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
        size_t k_off  = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem;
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
        size_t k_off  = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem;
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
// Forward chunk — v0 path — ONE command buffer; one commit at the end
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
// Fast forward chunk — T=1 decode only
// ---------------------------------------------------------------------------

static void forward_chunk_fast_decode(QieSession& sess, const int32_t* ids,
                                       int chunk_offset) {
    /* T=1 fast decode: embed → 24 fast layers → gemvf_lmhead_argmax */
    static constexpr int T = 1;
    static constexpr uint32_t LMHEAD_RPT      = 8u;
    static constexpr uint32_t LMHEAD_N_TG     = ((uint32_t)V + LMHEAD_RPT - 1u) / LMHEAD_RPT; /* 31040 */
    /* Q8 lmhead: GEMVQ2L_RPS=8 → 16 rows/TG → half as many TGs. */
    static constexpr uint32_t LMHEAD_N_TG_Q8  = ((uint32_t)V + 15u) / 16u;  /* 15520 */
    static constexpr uint32_t LMHEAD_REDUCE_TG = 1024u;

    setup_pos_ids(sess, T, chunk_offset);
    stage_token_ids(sess, ids, T);

    std::string err;
    if (!sess.pass->begin(err))
        throw std::runtime_error("forward_chunk_fast begin: " + err);

    /* 1. Embedding: ids → h_buf */
    dispatch_embedding(sess, T);
    prof_ckpt(sess, "dec_embed");

    if (sess.capture_hidden) {
        if (!sess.pass->blit_copy(sess.h_buf.get(), 0, sess.debug_buf.get(), 0,
                                   D * sizeof(float), err))
            throw std::runtime_error("blit slot 0 fast: " + err);
    }

    /* 2. All 24 layers (fast: no separate rms_norm / add dispatches) */
    for (int i = 0; i < NUM_LAYERS; ++i) {
        if (sess.is_attn[i]) {
            dispatch_fast_attn_layer(sess, T, i, chunk_offset);
            prof_ckpt(sess, "dec_attn_layer");
        } else {
            dispatch_fast_gdn_layer(sess, T, i);
            prof_ckpt(sess, "dec_gdn_layer");
        }

        if (sess.capture_hidden && i < NUM_LAYERS - 1) {
            size_t dst_off = (size_t)(i + 1) * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.h_buf.get(), 0,
                                       sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit fast slot " + std::to_string(i+1) + ": " + err);
        }
    }

    /* 3. lmhead + partial argmax (norm fused into kernel).
     * Q8 mode: gemvq2_lmhead_argmax reads packed int8 lm_head_q_w (half bandwidth).
     * BF16 mode: gemvf_lmhead_argmax reads embed_w as bf16. */
    {
        uint32_t N_v = (uint32_t)V;
        uint32_t K_v = (uint32_t)D;

        if (sess.is_q8) {
            /* GEMVQ2L_RPS=8 → 16 rows/TG → grid = LMHEAD_N_TG_Q8 = ceil(V/16). */
            uint32_t N_TG = LMHEAD_N_TG_Q8;
            std::vector<QIEConstantDescriptor> fcs = {
                QIEConstantDescriptor::from_bool(46, true),  /* GEMVQ2_EMIT_LOGITS */
            };
            if (!sess.pass->set_pipeline("gemvq2_lmhead_argmax", fcs, err))
                throw std::runtime_error("gemvq2_lmhead_argmax: " + err);
            sess.pass->set_buffer(0, sess.lm_head_q_w.buf, sess.lm_head_q_w.offset);
            sess.pass->set_buffer(1, sess.h_buf.get(), 0);
            sess.pass->set_buffer(2, sess.final_norm_w.buf, sess.final_norm_w.offset);
            sess.pass->set_buffer(3, sess.lmhead_part_vals.get(), 0);
            sess.pass->set_buffer(4, sess.lmhead_part_idxs.get(), 0);
            sess.pass->set_buffer(5, sess.logits_buf.get(), 0);
            sess.pass->set_bytes(6, &N_v, 4);
            sess.pass->set_bytes(7, &K_v, 4);
            sess.pass->set_bytes(8, &N_TG, 4);
            sess.pass->set_buffer(9,  sess.lm_head_q_scales.buf, sess.lm_head_q_scales.offset);
            sess.pass->set_buffer(10, sess.lm_head_q_biases.buf, sess.lm_head_q_biases.offset);
            sess.pass->set_tg_memory(0, (size_t)(D + 7u) * 4u);
            uint32_t grid[3] = {LMHEAD_N_TG_Q8, 1, 1};
            uint32_t tg[3]   = {64u, 1u, 1u};
            sess.pass->dispatch_threadgroups(grid, tg);
        } else {
            uint32_t N_TG = LMHEAD_N_TG;
            std::vector<QIEConstantDescriptor> fcs = {
                QIEConstantDescriptor::from_int32(23, (int)LMHEAD_RPT),
                QIEConstantDescriptor::from_bool (24, true),   /* EMIT_LOGITS */
            };
            if (!sess.pass->set_pipeline("gemvf_lmhead_argmax", fcs, err))
                throw std::runtime_error("gemvf_lmhead_argmax: " + err);
            sess.pass->set_buffer(0, sess.embed_w.buf, sess.embed_w.offset);
            sess.pass->set_buffer(1, sess.h_buf.get(), 0);
            sess.pass->set_buffer(2, sess.final_norm_w.buf, sess.final_norm_w.offset);
            sess.pass->set_buffer(3, sess.lmhead_part_vals.get(), 0);
            sess.pass->set_buffer(4, sess.lmhead_part_idxs.get(), 0);
            sess.pass->set_buffer(5, sess.logits_buf.get(), 0);
            sess.pass->set_bytes(6, &N_v, 4);
            sess.pass->set_bytes(7, &K_v, 4);
            sess.pass->set_bytes(8, &N_TG, 4);
            sess.pass->set_tg_memory(0, (size_t)(D + 3u * LMHEAD_RPT + 1u) * 4u);
            uint32_t grid[3] = {LMHEAD_N_TG, 1, 1};
            uint32_t tg[3]   = {LMHEAD_RPT * 32u, 1, 1};
            sess.pass->dispatch_threadgroups(grid, tg);
        }
    }

    /* slot 24 = post-final-norm last token, matching v0 which captures x_buf after
     * dispatch_rms_norm.  In the fast path the norm is fused into lmhead_argmax, so
     * we materialise it explicitly here — only when capture_hidden=true (parity tests)
     * OR when mtp_enabled (saves backbone_h_norm for the MTP forward).             */
    if (sess.capture_hidden || sess.mtp_enabled) {
        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                           sess.x_buf.get(), sess.h_buf.get(), 1, D);
        if (sess.capture_hidden) {
            size_t dst_off = (size_t)24 * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.x_buf.get(), 0, sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit fast slot 24: " + err);
        }
        if (sess.mtp_enabled && sess.backbone_h_norm) {
            /* Save backbone post-final-norm h for the upcoming MTP forward. */
            if (!sess.pass->blit_copy(sess.x_buf.get(), 0,
                                       sess.backbone_h_norm.get(), 0,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit backbone_h_norm: " + err);
        }
    }

    /* 4. gemvf_argmax_reduce — N_TG matches whichever lmhead kernel ran above */
    {
        uint32_t N_TG = sess.is_q8 ? LMHEAD_N_TG_Q8 : LMHEAD_N_TG;
        uint32_t REDUCE_TG = LMHEAD_REDUCE_TG;
        /* FC 24 (EMIT_LOGITS) not used by argmax_reduce; pass empty */
        if (!sess.pass->set_pipeline("gemvf_argmax_reduce", {}, err))
            throw std::runtime_error("gemvf_argmax_reduce: " + err);
        sess.pass->set_buffer(0, sess.lmhead_part_vals.get(), 0);
        sess.pass->set_buffer(1, sess.lmhead_part_idxs.get(), 0);
        sess.pass->set_buffer(2, sess.argmax_buf.get(), 0);
        sess.pass->set_bytes(3, &N_TG, 4);
        sess.pass->set_tg_memory(0, REDUCE_TG * 2u * 4u);  /* vals + idxs */

        uint32_t grid[3] = {1, 1, 1};
        uint32_t tg[3]   = {REDUCE_TG, 1, 1};
        sess.pass->dispatch_threadgroups(grid, tg);
    }
    prof_ckpt(sess, "dec_lmhead");

    auto res = sess.pass->commit();
    if (!res.ok)
        throw std::runtime_error("forward_chunk_fast_decode commit: " + res.error);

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
// ---------------------------------------------------------------------------
// Steel-tiled GEMM helpers for fast prefill (T > 1).  Never used for T=1.
// ABI: W[N,K] bf16, X[M,K] fp32, Y[M,N] fp32.
// ---------------------------------------------------------------------------

/* gemms_bf16a:    64×64 tiles, bf16 MMA, fp32 accum, TG=10240 B, grid (⌈N/64⌉,⌈M/64⌉,1)
 * gemms_bf16a_n32: 64×32 tiles, same ABI,              TG=7680 B,  grid (⌈N/32⌉,⌈M/64⌉,1)
 * Host selection: N ≤ 1024 && M ≤ 512 → n32, else → a.
 * Both narrow X to bf16 on TG load (expected precision change per coordinator brief). */
static constexpr size_t GEMMS_TG_A    = 128u * 40u * 2u;  /* 10240 B — bf16a 64×64 */
static constexpr size_t GEMMS_TG_N32  = 96u  * 40u * 2u;  /*  7680 B — bf16a_n32 64×32 */
static constexpr size_t GEMMS_TG_SWGL = 192u * 40u * 2u;  /* 15360 B — swiglu */

/* Dispatch GEMM with mode-selected kernel.
 * mode 0 = fp32   : gemms_bf16b   (fp32 TG, no X narrow, 64×64 only)
 * mode 1 = split  : gemms_bf16x2  or gemms_bf16x2_n32  (X=hi+lo bf16)
 * mode 2 = bf16   : gemms_bf16a   or gemms_bf16a_n32   (X→bf16 narrow)
 * Selection rule (mode 1/2): N ≤ 1024 && M ≤ 512 → _n32, else 64×64. */
static void dispatch_gemms_bf16a(QIEComputePass& pass,
                                  QieWeightRef& W, QIEBuffer* X, QIEBuffer* Y,
                                  uint32_t M, uint32_t N, uint32_t K,
                                  bool accumulate = false,
                                  int mode = 0) {
    bool use_n32 = (mode != 0) && (N <= 1024u && M <= 512u);
    const char* name;
    if (mode == 2)      name = use_n32 ? "gemms_bf16a_n32"  : "gemms_bf16a";
    else if (mode == 1) name = use_n32 ? "gemms_bf16x2_n32" : "gemms_bf16x2";
    else                name = "gemms_bf16b";
    std::string err;
    if (!pass.set_pipeline(name,
            {QIEConstantDescriptor::from_bool(0, accumulate)}, err))
        throw std::runtime_error(std::string(name) + ": " + err);
    pass.set_buffer(0, W.buf, W.offset);
    pass.set_buffer(1, X, 0);
    pass.set_buffer(2, Y, 0);
    pass.set_bytes(3, &M, 4); pass.set_bytes(4, &N, 4); pass.set_bytes(5, &K, 4);
    if (use_n32) {
        pass.set_tg_memory(0, GEMMS_TG_N32);
        uint32_t grid[3] = {(N+31u)/32u, (M+63u)/64u, 1u};
        uint32_t tg[3]   = {128u, 1u, 1u};
        pass.dispatch_threadgroups(grid, tg);
    } else {
        pass.set_tg_memory(0, GEMMS_TG_A);
        uint32_t grid[3] = {(N+63u)/64u, (M+63u)/64u, 1u};
        uint32_t tg[3]   = {128u, 1u, 1u};
        pass.dispatch_threadgroups(grid, tg);
    }
}

/* Like dispatch_gemms_bf16a but X starts at a byte offset within X_buf. */
static void dispatch_gemms_bf16a_xoff(QIEComputePass& pass,
                                       QieWeightRef& W, QIEBuffer* X, size_t x_off,
                                       QIEBuffer* Y,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       bool accumulate = false,
                                       int mode = 0) {
    bool use_n32 = (mode != 0) && (N <= 1024u && M <= 512u);
    const char* name;
    if (mode == 2)      name = use_n32 ? "gemms_bf16a_n32"  : "gemms_bf16a";
    else if (mode == 1) name = use_n32 ? "gemms_bf16x2_n32" : "gemms_bf16x2";
    else                name = "gemms_bf16b";
    std::string err;
    if (!pass.set_pipeline(name,
            {QIEConstantDescriptor::from_bool(0, accumulate)}, err))
        throw std::runtime_error(std::string(name) + "_xoff: " + err);
    pass.set_buffer(0, W.buf, W.offset);
    pass.set_buffer(1, X, x_off);
    pass.set_buffer(2, Y, 0);
    pass.set_bytes(3, &M, 4); pass.set_bytes(4, &N, 4); pass.set_bytes(5, &K, 4);
    if (use_n32) {
        pass.set_tg_memory(0, GEMMS_TG_N32);
        uint32_t grid[3] = {(N+31u)/32u, (M+63u)/64u, 1u};
        uint32_t tg[3]   = {128u, 1u, 1u};
        pass.dispatch_threadgroups(grid, tg);
    } else {
        pass.set_tg_memory(0, GEMMS_TG_A);
        uint32_t grid[3] = {(N+63u)/64u, (M+63u)/64u, 1u};
        uint32_t tg[3]   = {128u, 1u, 1u};
        pass.dispatch_threadgroups(grid, tg);
    }
}

static void dispatch_gemms_swiglu(QIEComputePass& pass,
                                   QieWeightRef& W_gate, QieWeightRef& W_up,
                                   QIEBuffer* X, QIEBuffer* Y,
                                   uint32_t M, uint32_t N, uint32_t K) {
    std::string err;
    if (!pass.set_pipeline("gemms_swiglu",
            {QIEConstantDescriptor::from_bool(0, false)}, err))
        throw std::runtime_error("gemms_swiglu: " + err);
    pass.set_buffer(0, W_gate.buf, W_gate.offset);
    pass.set_buffer(1, X, 0);
    pass.set_buffer(2, Y, 0);
    pass.set_bytes(3, &M, 4); pass.set_bytes(4, &N, 4); pass.set_bytes(5, &K, 4);
    pass.set_buffer(6, W_up.buf, W_up.offset);
    pass.set_tg_memory(0, GEMMS_TG_SWGL);
    uint32_t grid[3] = {(N+63u)/64u, (M+63u)/64u, 1u};
    uint32_t tg[3]   = {128u, 1u, 1u};
    pass.dispatch_threadgroups(grid, tg);
}

/* Q8 prefill GEMM: packed int8 weights + fp16 scales/biases → fp32 output.
 * Same 64×64 tile as gemms_bf16a; TG memory 10240 B.
 * grid = (ceil(N/64), ceil(M/64), 1), TG = (128,1,1).
 * ABI matches gemms_q8.metal: buf0=W_q, buf1=X, buf2=Y, buf3-5=M/N/K,
 *   buf6=W_scales, buf7=W_biases, FC(0)=GS_ACCUMULATE. */
static void dispatch_gemms_q8(QIEComputePass& pass,
                               QieWeightRef& W_q,
                               QieWeightRef& W_sc,
                               QieWeightRef& W_bi,
                               QIEBuffer* X, size_t x_off,
                               QIEBuffer* Y,
                               uint32_t M, uint32_t N, uint32_t K,
                               bool accumulate = false) {
    std::string err;
    if (!pass.set_pipeline("gemms_q8a",
            {QIEConstantDescriptor::from_bool(0, accumulate)}, err))
        throw std::runtime_error("gemms_q8a: " + err);
    pass.set_buffer(0, W_q.buf, W_q.offset);
    pass.set_buffer(1, X, x_off);
    pass.set_buffer(2, Y, 0);
    pass.set_bytes(3, &M, 4);
    pass.set_bytes(4, &N, 4);
    pass.set_bytes(5, &K, 4);
    pass.set_buffer(6, W_sc.buf, W_sc.offset);
    pass.set_buffer(7, W_bi.buf, W_bi.offset);
    pass.set_tg_memory(0, GEMMS_TG_A);
    uint32_t grid[3] = {(N+63u)/64u, (M+63u)/64u, 1u};
    uint32_t tg[3]   = {128u, 1u, 1u};
    pass.dispatch_threadgroups(grid, tg);
}

// Profile checkpoint: commit, record gpu_ms under label, re-begin.
// Noop when profile_mode=false (single boolean check, zero overhead).
static void prof_ckpt(QieSession& sess, const char* label) {
    if (!sess.profile_mode) return;
    auto res = sess.pass->commit();
    if (res.ok) {
        auto& e = sess.prof_data[label];
        e.count  += 1;
        e.gpu_ms += res.gpu_ms;
    }
    std::string err;
    if (!sess.pass->begin(err))
        throw std::runtime_error(std::string("prof_ckpt begin (") + label + "): " + err);
}

// Fast forward chunk — T>1 prefill (hybrid: v0 GDN+GEMM, fast attention)
// ---------------------------------------------------------------------------

static void forward_chunk_fast_prefill(QieSession& sess, const int32_t* ids, int T,
                                        int chunk_offset, bool is_last_chunk) {
    /* Reuses v0 flow for GDN layers and GEMM projections.
     * For attention: replaces attention_prefill+sigmoid_gate_mul with attnf_prefill. */
    setup_pos_ids(sess, T, chunk_offset);
    stage_token_ids(sess, ids, T);

    std::string err;
    if (!sess.pass->begin(err))
        throw std::runtime_error("forward_chunk_fast_prefill begin: " + err);

    uint32_t n_full = (uint32_t)(T * D);
    const int gmode = sess.prefill_gemm_mode; /* 0=fp32, 1=split, 2=bf16 */

    dispatch_embedding(sess, T);
    prof_ckpt(sess, "embedding");

    if (sess.capture_hidden) {
        size_t src_off = (size_t)(T - 1) * D * sizeof(float);
        if (!sess.pass->blit_copy(sess.h_buf.get(), src_off,
                                   sess.debug_buf.get(), 0, D * sizeof(float), err))
            throw std::runtime_error("blit pffast slot 0: " + err);
    }

    for (int i = 0; i < NUM_LAYERS; ++i) {
        QieSession::LayerWeights& lw = sess.layer_w[i];

        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), lw.input_ln_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);
        prof_ckpt(sess, "rms_norm");

        if (sess.is_attn[i]) {
            /* q/k/v projections (steel-tiled GEMM for T>1) */
            dispatch_gemms_bf16a(*sess.pass, lw.q_proj_w, sess.x_buf.get(),
                                  sess.q_proj_buf.get(),
                                  (uint32_t)T, (uint32_t)(Hq*hd*2), (uint32_t)D,
                                  false, gmode);
            dispatch_gemms_bf16a(*sess.pass, lw.k_proj_w, sess.x_buf.get(),
                                  sess.k_proj_buf.get(),
                                  (uint32_t)T, (uint32_t)(Hk*hd), (uint32_t)D,
                                  false, gmode);
            dispatch_gemms_bf16a(*sess.pass, lw.v_proj_w, sess.x_buf.get(),
                                  sess.v_proj_buf.get(),
                                  (uint32_t)T, (uint32_t)(Hk*hd), (uint32_t)D,
                                  false, gmode);
            prof_ckpt(sess, "qkv_proj");
            if (sess.dupe_class == "qkv_proj") {
                /* Dupe: same 3 GEMMs → scratch buffers; gdn_all_buf [T,8224] for q,
                 * attnf_qkv_buf [T,5120] for k and v (k and v share scratch, ok). */
                dispatch_gemms_bf16a(*sess.pass, lw.q_proj_w, sess.x_buf.get(),
                                      sess.gdn_all_buf.get(),
                                      (uint32_t)T, (uint32_t)(Hq*hd*2), (uint32_t)D,
                                      false, gmode);
                dispatch_gemms_bf16a(*sess.pass, lw.k_proj_w, sess.x_buf.get(),
                                      sess.attnf_qkv_buf.get(),
                                      (uint32_t)T, (uint32_t)(Hk*hd), (uint32_t)D,
                                      false, gmode);
                dispatch_gemms_bf16a(*sess.pass, lw.v_proj_w, sess.x_buf.get(),
                                      sess.attnf_qkv_buf.get(),
                                      (uint32_t)T, (uint32_t)(Hk*hd), (uint32_t)D,
                                      false, gmode);
            }

            /* qk_norm_rope (v0).
             * Steel path (kv_bf16): write Q and gate directly in head-first
             * [HQ, T, hd] into attnf_qkv_buf, casting Q to bf16 for plain mode.
             * Legacy path (fp32 KV): write token-first to q_norm_buf / gate_buf. */
            {
                int ai = sess.attn_idx[i];
                uint32_t T_v = (uint32_t)T;
                bool use_steel = sess.kv_bf16;
                bool split_mode = (gmode == 1);
                /* byte offset in attnf_qkv_buf where gate head-first starts */
                size_t q_elem_bytes  = split_mode ? 4u : 2u;
                size_t q_hf_bytes    = (size_t)T * Hq * hd * q_elem_bytes;

                std::vector<QIEConstantDescriptor> qknr_fcs = {
                    QIEConstantDescriptor::from_int32(10, Hq),
                    QIEConstantDescriptor::from_int32(11, Hk),
                    QIEConstantDescriptor::from_int32(12, hd),
                    QIEConstantDescriptor::from_int32(13, rot_dim),
                    QIEConstantDescriptor::from_float32(15, RMS_EPS),
                };
                if (use_steel) {
                    /* FC29=QKN_HF_OUT, FC30=QKN_Q_BF16 (plain mode → bf16 Q) */
                    qknr_fcs.push_back(QIEConstantDescriptor::from_bool(29, true));
                    qknr_fcs.push_back(QIEConstantDescriptor::from_bool(30, !split_mode));
                }
                if (!sess.pass->set_pipeline("qk_norm_rope", qknr_fcs, err))
                    throw std::runtime_error("qk_norm_rope: " + err);
                sess.pass->set_buffer(0, sess.q_proj_buf.get(), 0);
                sess.pass->set_buffer(1, sess.k_proj_buf.get(), 0);
                sess.pass->set_buffer(2, lw.q_norm_w.buf, lw.q_norm_w.offset);
                sess.pass->set_buffer(3, lw.k_norm_w.buf, lw.k_norm_w.offset);
                sess.pass->set_buffer(4, sess.pos_ids_buf.get(), 0);
                /* Q output: head-first into attnf_qkv_buf (steel) or token-first */
                if (use_steel)
                    sess.pass->set_buffer(5, sess.attnf_qkv_buf.get(), 0);
                else
                    sess.pass->set_buffer(5, sess.q_norm_buf.get(), 0);
                sess.pass->set_buffer(6, sess.k_norm_buf.get(), 0);  /* k: always token-first */
                /* gate output: head-first into attnf_qkv_buf+offset (steel) or token-first */
                if (use_steel)
                    sess.pass->set_buffer(7, sess.attnf_qkv_buf.get(), q_hf_bytes);
                else
                    sess.pass->set_buffer(7, sess.gate_buf.get(), 0);
                sess.pass->set_bytes(8, &T_v, 4);
                sess.pass->set_buffer(9, sess.inv_freq_buf.get(), 0);
                uint32_t grid[3] = {T_v, (uint32_t)(Hq + Hk), 1};
                uint32_t tg[3]   = {32, 1, 1};
                sess.pass->dispatch_threadgroups(grid, tg);

                /* kv_append (v0) */
                {
                    std::vector<QIEConstantDescriptor> attn_fcs = {
                        QIEConstantDescriptor::from_int32(0, Hk),
                        QIEConstantDescriptor::from_int32(1, Hq),
                        QIEConstantDescriptor::from_int32(2, Hq / Hk),
                        QIEConstantDescriptor::from_int32(3, hd),
                        QIEConstantDescriptor::from_bool(4, sess.kv_bf16),  // KV_BF16
                    };
                    size_t kv_elem2 = (size_t)(sess.kv_bf16 ? 2 : 4);
                    size_t k_off  = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem2;
                    uint32_t pos0 = (uint32_t)chunk_offset;
                    uint32_t cap  = (uint32_t)sess.kv_capacity;
                    if (!sess.pass->set_pipeline("kv_append", attn_fcs, err))
                        throw std::runtime_error("kv_append: " + err);
                    sess.pass->set_buffer(0, sess.k_norm_buf.get(), 0);
                    sess.pass->set_buffer(1, sess.v_proj_buf.get(), 0);
                    sess.pass->set_buffer(2, sess.kv_cache_k.get(), k_off);
                    sess.pass->set_buffer(3, sess.kv_cache_v.get(), k_off);
                    sess.pass->set_bytes(4, &pos0, 4);
                    sess.pass->set_bytes(5, &T_v, 4);
                    sess.pass->set_bytes(6, &cap, 4);
                    uint32_t grid2[3] = {T_v * (uint32_t)Hk, 1, 1};
                    uint32_t tg2[3]   = {(uint32_t)hd, 1, 1};
                    sess.pass->dispatch_threadgroups(grid2, tg2);
                }

                /* Attention + fused gate.
                 * bf16 KV: use attns_steel_prefill (plain or split mode).
                 * fp32 KV: use legacy attnf_prefill split path. */
                if (sess.kv_bf16) {
                    dispatch_steel_prefill(sess, T, i, chunk_offset,
                                           /*split_mode=*/(gmode == 1));
                } else {
                    dispatch_attnf_prefill(sess, T, i, chunk_offset);
                }
                prof_ckpt(sess, "qkv_norm_attn");
                if (sess.dupe_class == "qkv_norm_attn" && sess.kv_bf16) {
                    /* Dupe: re-run qk_norm_rope writing Q/gate to gdn_all_buf,
                     * then re-run steel_prefill reading from gdn_all_buf and
                     * writing O to attnf_qkv_buf (scratch; kv_append skipped). */
                    int ai2 = sess.attn_idx[i];
                    uint32_t T_v2 = (uint32_t)T;
                    bool split_mode2 = (gmode == 1);
                    size_t q_elem2   = split_mode2 ? 4u : 2u;
                    size_t q_hf2     = (size_t)T * Hq * hd * q_elem2;
                    std::vector<QIEConstantDescriptor> qknr2 = {
                        QIEConstantDescriptor::from_int32(10, Hq),
                        QIEConstantDescriptor::from_int32(11, Hk),
                        QIEConstantDescriptor::from_int32(12, hd),
                        QIEConstantDescriptor::from_int32(13, rot_dim),
                        QIEConstantDescriptor::from_float32(15, RMS_EPS),
                        QIEConstantDescriptor::from_bool(29, true),
                        QIEConstantDescriptor::from_bool(30, !split_mode2),
                    };
                    if (!sess.pass->set_pipeline("qk_norm_rope", qknr2, err))
                        throw std::runtime_error("qk_norm_rope dupe: " + err);
                    sess.pass->set_buffer(0, sess.q_proj_buf.get(), 0);
                    sess.pass->set_buffer(1, sess.k_proj_buf.get(), 0);
                    sess.pass->set_buffer(2, lw.q_norm_w.buf, lw.q_norm_w.offset);
                    sess.pass->set_buffer(3, lw.k_norm_w.buf, lw.k_norm_w.offset);
                    sess.pass->set_buffer(4, sess.pos_ids_buf.get(), 0);
                    sess.pass->set_buffer(5, sess.gdn_all_buf.get(), 0);
                    sess.pass->set_buffer(6, sess.k_norm_buf.get(), 0);
                    sess.pass->set_buffer(7, sess.gdn_all_buf.get(), q_hf2);
                    sess.pass->set_bytes(8, &T_v2, 4);
                    sess.pass->set_buffer(9, sess.inv_freq_buf.get(), 0);
                    { uint32_t gr[3]={T_v2,(uint32_t)(Hq+Hk),1}; uint32_t tg[3]={32,1,1};
                      sess.pass->dispatch_threadgroups(gr, tg); }
                    /* steel_prefill dupe: Q from gdn_all_buf[0], gate from gdn_all_buf[q_hf2],
                     * O to attnf_qkv_buf (scratch). */
                    size_t kv_off2 = (size_t)ai2 * Hk * sess.kv_capacity * hd * 2u;
                    uint32_t pos02    = (uint32_t)chunk_offset;
                    uint32_t cap2     = (uint32_t)sess.kv_capacity;
                    uint32_t gqa2     = (uint32_t)(Hq / Hk);
                    uint32_t hq_tot2  = (uint32_t)Hq;
                    bool aq2 = (T % 32 == 0);
                    bool ak2 = ((chunk_offset + T) % 16 == 0);
                    std::vector<QIEConstantDescriptor> sf2 = {
                        QIEConstantDescriptor::from_bool(27, true),
                        QIEConstantDescriptor::from_bool(28, split_mode2),
                        QIEConstantDescriptor::from_bool(29, true),
                        QIEConstantDescriptor::from_bool(200, aq2),
                        QIEConstantDescriptor::from_bool(201, ak2),
                    };
                    if (!sess.pass->set_pipeline("attns_steel_prefill", sf2, err))
                        throw std::runtime_error("attns_steel_prefill dupe: " + err);
                    sess.pass->set_buffer(0, sess.gdn_all_buf.get(), 0);
                    sess.pass->set_buffer(1, sess.kv_cache_k.get(), kv_off2);
                    sess.pass->set_buffer(2, sess.kv_cache_v.get(), kv_off2);
                    sess.pass->set_buffer(3, sess.gdn_all_buf.get(), q_hf2);
                    sess.pass->set_buffer(4, sess.attnf_qkv_buf.get(), 0);
                    sess.pass->set_bytes(5, &T_v2, 4);
                    sess.pass->set_bytes(6, &pos02, 4);
                    sess.pass->set_bytes(7, &cap2, 4);
                    sess.pass->set_bytes(8, &gqa2, 4);
                    sess.pass->set_bytes(9, &hq_tot2, 4);
                    { uint32_t sg[3]={((uint32_t)T+31u)/32u,(uint32_t)Hq,1u};
                      uint32_t st[3]={128u,1u,1u};
                      sess.pass->dispatch_threadgroups(sg, st); }
                }
            }
            /* o_proj: steel-tiled GEMM (attn_out [T,2048] → x_buf [T,1024]) */
            dispatch_gemms_bf16a_xoff(*sess.pass, lw.o_proj_w,
                                       sess.attn_out.get(), 0,
                                       sess.x_buf.get(),
                                       (uint32_t)T, (uint32_t)D, (uint32_t)(Hq*hd),
                                       false, gmode);
            prof_ckpt(sess, "o_proj");
        } else {
            /* GDN: use fast GEMM for the two large input projections (qkv, z) */
            {
                int gi = sess.gdn_idx[i];
                /* qkv [T, CONV_C=6144] */
                dispatch_gemms_bf16a(*sess.pass, lw.in_proj_qkv_w, sess.x_buf.get(),
                                      sess.gdn_qkv.get(),
                                      (uint32_t)T, (uint32_t)CONV_C, (uint32_t)D,
                                      false, gmode);
                /* z [T, GDN_H*DV=2048] */
                dispatch_gemms_bf16a(*sess.pass, lw.in_proj_z_w, sess.x_buf.get(),
                                      sess.gdn_z.get(),
                                      (uint32_t)T, (uint32_t)(GDN_H*GDN_DV), (uint32_t)D,
                                      false, gmode);
                /* b, a [T, GDN_H=16]: tiny — keep v0 */
                dispatch_linear(*sess.pass, lw.in_proj_b_w, sess.x_buf.get(),
                                sess.gdn_b.get(), T, (uint32_t)GDN_H, (uint32_t)D);
                dispatch_linear(*sess.pass, lw.in_proj_a_w, sess.x_buf.get(),
                                sess.gdn_a.get(), T, (uint32_t)GDN_H, (uint32_t)D);
                prof_ckpt(sess, "gdn_proj");
                if (sess.dupe_class == "gdn_proj") {
                    /* Dupe: qkv → gdn_all_buf [T,8224] (CONV_C=6144 < 8224 ok),
                     * z / b / a → attnf_qkv_buf (scratch; share offset ok for tiny). */
                    dispatch_gemms_bf16a(*sess.pass, lw.in_proj_qkv_w, sess.x_buf.get(),
                                          sess.gdn_all_buf.get(),
                                          (uint32_t)T, (uint32_t)CONV_C, (uint32_t)D,
                                          false, gmode);
                    dispatch_gemms_bf16a(*sess.pass, lw.in_proj_z_w, sess.x_buf.get(),
                                          sess.attnf_qkv_buf.get(),
                                          (uint32_t)T, (uint32_t)(GDN_H*GDN_DV), (uint32_t)D,
                                          false, gmode);
                    dispatch_linear(*sess.pass, lw.in_proj_b_w, sess.x_buf.get(),
                                    sess.attnf_qkv_buf.get(), T, (uint32_t)GDN_H, (uint32_t)D);
                    dispatch_linear(*sess.pass, lw.in_proj_a_w, sess.x_buf.get(),
                                    sess.attnf_qkv_buf.get(), T, (uint32_t)GDN_H, (uint32_t)D);
                }

                /* gdn_conv1d in-place over gdn_qkv */
                {
                    uint32_t T_v = (uint32_t)T;
                    size_t state_off = (size_t)gi * CONV_C * 3 * sizeof(float);
                    if (!sess.pass->set_pipeline("gdn_conv1d", {}, err))
                        throw std::runtime_error("gdn_conv1d: " + err);
                    sess.pass->set_buffer(0, sess.gdn_qkv.get(), 0);
                    sess.pass->set_buffer(1, lw.conv1d_w.buf, lw.conv1d_w.offset);
                    sess.pass->set_buffer(2, sess.conv_states.get(), state_off);
                    sess.pass->set_buffer(3, sess.gdn_qkv.get(), 0);
                    sess.pass->set_bytes(4, &T_v, 4);
                    uint32_t g2[3] = {(uint32_t)CONV_C,1,1};
                    uint32_t t2[3] = {64,1,1};
                    sess.pass->dispatch_threads(g2, t2);
                    prof_ckpt(sess, "gdn_conv1d");
                }
                /* gdn_gating, gdnf_prefill_v2, gdn_gated_norm, out_proj */
                {
                    uint32_t T_v = (uint32_t)T;
                    if (!sess.pass->set_pipeline("gdn_gating",
                            {QIEConstantDescriptor::from_int32(0, GDN_H)}, err))
                        throw std::runtime_error("gdn_gating: " + err);
                    sess.pass->set_buffer(0, sess.gdn_a.get(), 0);
                    sess.pass->set_buffer(1, sess.gdn_b.get(), 0);
                    sess.pass->set_buffer(2, lw.A_log.buf,  lw.A_log.offset);
                    sess.pass->set_buffer(3, lw.dt_bias.buf, lw.dt_bias.offset);
                    sess.pass->set_buffer(4, sess.gdn_g.get(), 0);
                    sess.pass->set_buffer(5, sess.gdn_beta.get(), 0);
                    sess.pass->set_bytes(6, &T_v, 4);
                    uint32_t g3[3]={(uint32_t)(T*GDN_H),1,1}; uint32_t t3[3]={64,1,1};
                    sess.pass->dispatch_threads(g3, t3);
                    prof_ckpt(sess, "gdn_gating");
                }
                {
                    /* gdnf_prefill_v2: sequential T-loop, parallel (H,DV).
                     * grid=(DV/32, H, 1)=(4,16,1), TG=(32,4,1), no TG memory.
                     * Chunk-boundary independent: bitwise equal to full prefill
                     * regardless of external chunk_size. */
                    uint32_t T_v = (uint32_t)T;
                    size_t state_off = (size_t)sess.gdn_idx[i] * GDN_H * GDN_DK * GDN_DV * sizeof(float);
                    if (!sess.pass->set_pipeline("gdnf_prefill_v2", {
                            QIEConstantDescriptor::from_int32(0, GDN_H),
                            QIEConstantDescriptor::from_int32(1, GDN_DK),
                            QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
                        throw std::runtime_error("gdnf_prefill_v2: " + err);
                    sess.pass->set_buffer(0, sess.gdn_qkv.get(), 0);
                    sess.pass->set_buffer(1, sess.gdn_g.get(), 0);
                    sess.pass->set_buffer(2, sess.gdn_beta.get(), 0);
                    sess.pass->set_buffer(3, sess.gdn_states.get(), state_off);
                    sess.pass->set_buffer(4, sess.gdn_out.get(), 0);
                    sess.pass->set_bytes(5, &T_v, 4);
                    uint32_t g4[3] = {(uint32_t)(GDN_DV/32), (uint32_t)GDN_H, 1u};
                    uint32_t t4[3] = {32u, 4u, 1u};
                    sess.pass->dispatch_threadgroups(g4, t4);
                    prof_ckpt(sess, "gdnf_prefill");
                }
                {
                    uint32_t rows = (uint32_t)(T * GDN_H);
                    if (!sess.pass->set_pipeline("gdn_gated_norm",
                            {QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
                        throw std::runtime_error("gdn_gated_norm: " + err);
                    sess.pass->set_buffer(0, sess.gdn_out.get(), 0);
                    sess.pass->set_buffer(1, sess.gdn_z.get(), 0);
                    sess.pass->set_buffer(2, lw.norm_w.buf, lw.norm_w.offset);
                    sess.pass->set_buffer(3, sess.gdn_out.get(), 0);
                    sess.pass->set_tg_memory(0, (size_t)GDN_DV * 4);
                    uint32_t g5[3]={rows,1,1}; uint32_t t5[3]={(uint32_t)GDN_DV,1,1};
                    sess.pass->dispatch_threadgroups(g5, t5);
                    prof_ckpt(sess, "gdn_gated_norm");
                    if (sess.dupe_class == "gdn_gated_norm") {
                        /* Dupe: same reads, write to attnf_qkv_buf [T*GDN_H*GDN_DV fp32
                         * = T*2048]. attnf_qkv_buf has T*5120 slots → fits. */
                        if (!sess.pass->set_pipeline("gdn_gated_norm",
                                {QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
                            throw std::runtime_error("gdn_gated_norm dupe: " + err);
                        sess.pass->set_buffer(0, sess.gdn_out.get(), 0);
                        sess.pass->set_buffer(1, sess.gdn_z.get(), 0);
                        sess.pass->set_buffer(2, lw.norm_w.buf, lw.norm_w.offset);
                        sess.pass->set_buffer(3, sess.attnf_qkv_buf.get(), 0);
                        sess.pass->set_tg_memory(0, (size_t)GDN_DV * 4);
                        uint32_t dg[3]={rows,1,1}; uint32_t dt[3]={(uint32_t)GDN_DV,1,1};
                        sess.pass->dispatch_threadgroups(dg, dt);
                    }
                }
                /* out_proj: steel-tiled GEMM (gdn_out [T,2048] → x_buf [T,1024]) */
                dispatch_gemms_bf16a(*sess.pass, lw.out_proj_w, sess.gdn_out.get(),
                                      sess.x_buf.get(),
                                      (uint32_t)T, (uint32_t)D, (uint32_t)(GDN_H*GDN_DV),
                                      false, gmode);
                prof_ckpt(sess, "gdn_out_proj");
            }
        }

        dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                          sess.h_buf.get(), n_full);
        prof_ckpt(sess, "residual");
        if (sess.dupe_class == "residual") {
            dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                              sess.attnf_qkv_buf.get(), n_full);
        }

        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), lw.post_attn_ln_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);
        prof_ckpt(sess, "rms_norm");

        /* MLP gate+up: separate GEMMs + standalone swiglu for all three modes.
         * The fused gemms_swiglu loads both W_gate and W_up per TG (15360B vs
         * 10240B), which halves occupancy on M3 Pro and is 3-4× slower than
         * 2 × gemms_bf16a + standalone swiglu. Never use gemms_swiglu here.
         * gdn_all_buf [T,8224] used as gate temp (8224 > Im=3584; free here). */
        dispatch_gemms_bf16a(*sess.pass, lw.gate_proj_w, sess.x_buf.get(),
                              sess.gdn_all_buf.get(),
                              (uint32_t)T, (uint32_t)Im, (uint32_t)D,
                              false, gmode);
        dispatch_gemms_bf16a(*sess.pass, lw.up_proj_w, sess.x_buf.get(),
                              sess.mlp_gate.get(),
                              (uint32_t)T, (uint32_t)Im, (uint32_t)D,
                              false, gmode);
        dispatch_swiglu(*sess.pass, sess.gdn_all_buf.get(), sess.mlp_gate.get(),
                         sess.mlp_gate.get(), (uint32_t)(T * Im));
        prof_ckpt(sess, "mlp_up");
        if (sess.dupe_class == "mlp_up") {
            /* Dupe: gate → attnf_qkv_buf [T*Im fits: T*3584 < T*5120],
             * up → gdn_all_buf (gdn_all_buf[T*8224] ≥ T*3584),
             * swiglu → attnf_qkv_buf (overwrite). */
            dispatch_gemms_bf16a(*sess.pass, lw.gate_proj_w, sess.x_buf.get(),
                                  sess.attnf_qkv_buf.get(),
                                  (uint32_t)T, (uint32_t)Im, (uint32_t)D,
                                  false, gmode);
            dispatch_gemms_bf16a(*sess.pass, lw.up_proj_w, sess.x_buf.get(),
                                  sess.gdn_all_buf.get(),
                                  (uint32_t)T, (uint32_t)Im, (uint32_t)D,
                                  false, gmode);
            dispatch_swiglu(*sess.pass, sess.attnf_qkv_buf.get(), sess.gdn_all_buf.get(),
                             sess.attnf_qkv_buf.get(), (uint32_t)(T * Im));
        }
        /* MLP down_proj */
        dispatch_gemms_bf16a(*sess.pass, lw.down_proj_w, sess.mlp_gate.get(),
                              sess.x_buf.get(),
                              (uint32_t)T, (uint32_t)D, (uint32_t)Im,
                              false, gmode);
        prof_ckpt(sess, "mlp_down");
        if (sess.dupe_class == "mlp_down") {
            /* Dupe: down_proj → attnf_qkv_buf [T*D = T*1024; fits]. */
            dispatch_gemms_bf16a(*sess.pass, lw.down_proj_w, sess.mlp_gate.get(),
                                  sess.attnf_qkv_buf.get(),
                                  (uint32_t)T, (uint32_t)D, (uint32_t)Im,
                                  false, gmode);
        }

        dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                          sess.h_buf.get(), n_full);
        prof_ckpt(sess, "residual");
        if (sess.dupe_class == "residual") {
            dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                              sess.attnf_qkv_buf.get(), n_full);
        }

        if (sess.capture_hidden && i < NUM_LAYERS - 1) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            size_t dst_off = (size_t)(i + 1) * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.h_buf.get(), src_off,
                                       sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit pffast slot " + std::to_string(i+1) + ": " + err);
        }
    }

    if (is_last_chunk) {
        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        if (sess.capture_hidden) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            size_t dst_off = (size_t)24 * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.x_buf.get(), src_off,
                                       sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit pffast slot 24: " + err);
        }

        /* Save backbone_h_norm = rms_norm(h_last_token) for the first MTP spec_step */
        if (sess.mtp_enabled && sess.backbone_h_norm) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.x_buf.get(), src_off,
                                       sess.backbone_h_norm.get(), 0,
                                       D * sizeof(float), err))
                throw std::runtime_error("blit pffast backbone_h_norm: " + err);
        }

        {
            uint32_t N_lm  = (uint32_t)V;
            uint32_t K_lm  = (uint32_t)D;
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            dispatch_gemv(*sess.pass, sess.embed_w, sess.x_buf.get(),
                          sess.logits_buf.get(), N_lm, K_lm, last_off, 0);
        }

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
        prof_ckpt(sess, "final_norm_lmhead");
    }

    auto res = sess.pass->commit();
    if (!res.ok)
        throw std::runtime_error("forward_chunk_fast_prefill commit: " + res.error);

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
// Q8 prefill: T>1 with int8 GEMM kernels
// ---------------------------------------------------------------------------

/* Mirrors forward_chunk_fast_prefill but replaces every dispatch_gemms_bf16a
 * call with dispatch_gemms_q8 (packed uint8 + fp16 scales/biases → fp32).
 * in_proj_a_w has no Q8 auxiliary and stays BF16 → dispatch_linear.
 * No dupe_class / profile mode support (ablation runs on the BF16 path).
 * split_mode is not used: Q8 GEMM always accumulates in fp32. */
static void forward_chunk_q8_prefill(QieSession& sess, const int32_t* ids, int T,
                                      int chunk_offset, bool is_last_chunk) {
    setup_pos_ids(sess, T, chunk_offset);
    stage_token_ids(sess, ids, T);

    std::string err;
    if (!sess.pass->begin(err))
        throw std::runtime_error("forward_chunk_q8_prefill begin: " + err);

    uint32_t n_full = (uint32_t)(T * D);

    dispatch_embedding(sess, T);

    for (int i = 0; i < NUM_LAYERS; ++i) {
        QieSession::LayerWeights& lw = sess.layer_w[i];

        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), lw.input_ln_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        if (sess.is_attn[i]) {
            dispatch_gemms_q8(*sess.pass,
                lw.q_proj_w, lw.q_proj_sc, lw.q_proj_bi,
                sess.x_buf.get(), 0, sess.q_proj_buf.get(),
                (uint32_t)T, (uint32_t)(Hq*hd*2), (uint32_t)D);
            dispatch_gemms_q8(*sess.pass,
                lw.k_proj_w, lw.k_proj_sc, lw.k_proj_bi,
                sess.x_buf.get(), 0, sess.k_proj_buf.get(),
                (uint32_t)T, (uint32_t)(Hk*hd), (uint32_t)D);
            dispatch_gemms_q8(*sess.pass,
                lw.v_proj_w, lw.v_proj_sc, lw.v_proj_bi,
                sess.x_buf.get(), 0, sess.v_proj_buf.get(),
                (uint32_t)T, (uint32_t)(Hk*hd), (uint32_t)D);

            /* qk_norm_rope: same kernel as BF16 fast prefill.
             * Q8 projections yield fp32 output; Q→bf16 narrowing (FC30=true)
             * when kv_bf16 so attns_steel_prefill gets bf16 Q/gate. */
            {
                int ai = sess.attn_idx[i];
                uint32_t T_v = (uint32_t)T;
                bool use_steel = sess.kv_bf16;
                size_t q_hf_bytes = (size_t)T * Hq * hd * 2u; /* bf16 head-first */

                std::vector<QIEConstantDescriptor> qknr_fcs = {
                    QIEConstantDescriptor::from_int32(10, Hq),
                    QIEConstantDescriptor::from_int32(11, Hk),
                    QIEConstantDescriptor::from_int32(12, hd),
                    QIEConstantDescriptor::from_int32(13, rot_dim),
                    QIEConstantDescriptor::from_float32(15, RMS_EPS),
                };
                if (use_steel) {
                    qknr_fcs.push_back(QIEConstantDescriptor::from_bool(29, true));
                    qknr_fcs.push_back(QIEConstantDescriptor::from_bool(30, true));
                }
                if (!sess.pass->set_pipeline("qk_norm_rope", qknr_fcs, err))
                    throw std::runtime_error("q8pf qk_norm_rope: " + err);
                sess.pass->set_buffer(0, sess.q_proj_buf.get(), 0);
                sess.pass->set_buffer(1, sess.k_proj_buf.get(), 0);
                sess.pass->set_buffer(2, lw.q_norm_w.buf, lw.q_norm_w.offset);
                sess.pass->set_buffer(3, lw.k_norm_w.buf, lw.k_norm_w.offset);
                sess.pass->set_buffer(4, sess.pos_ids_buf.get(), 0);
                sess.pass->set_buffer(5, use_steel ? sess.attnf_qkv_buf.get()
                                                   : sess.q_norm_buf.get(), 0);
                sess.pass->set_buffer(6, sess.k_norm_buf.get(), 0);
                if (use_steel)
                    sess.pass->set_buffer(7, sess.attnf_qkv_buf.get(), q_hf_bytes);
                else
                    sess.pass->set_buffer(7, sess.gate_buf.get(), 0);
                sess.pass->set_bytes(8, &T_v, 4);
                sess.pass->set_buffer(9, sess.inv_freq_buf.get(), 0);
                uint32_t gr[3] = {T_v, (uint32_t)(Hq + Hk), 1};
                uint32_t tg[3] = {32, 1, 1};
                sess.pass->dispatch_threadgroups(gr, tg);

                /* kv_append */
                {
                    std::vector<QIEConstantDescriptor> kva_fcs = {
                        QIEConstantDescriptor::from_int32(0, Hk),
                        QIEConstantDescriptor::from_int32(1, Hq),
                        QIEConstantDescriptor::from_int32(2, Hq / Hk),
                        QIEConstantDescriptor::from_int32(3, hd),
                        QIEConstantDescriptor::from_bool(4, sess.kv_bf16),
                    };
                    size_t kv_elem2 = (size_t)(sess.kv_bf16 ? 2 : 4);
                    size_t k_off  = (size_t)ai * Hk * sess.kv_capacity * hd * kv_elem2;
                    uint32_t pos0 = (uint32_t)chunk_offset;
                    uint32_t cap  = (uint32_t)sess.kv_capacity;
                    if (!sess.pass->set_pipeline("kv_append", kva_fcs, err))
                        throw std::runtime_error("q8pf kv_append: " + err);
                    sess.pass->set_buffer(0, sess.k_norm_buf.get(), 0);
                    sess.pass->set_buffer(1, sess.v_proj_buf.get(), 0);
                    sess.pass->set_buffer(2, sess.kv_cache_k.get(), k_off);
                    sess.pass->set_buffer(3, sess.kv_cache_v.get(), k_off);
                    sess.pass->set_bytes(4, &pos0, 4);
                    sess.pass->set_bytes(5, &T_v, 4);
                    sess.pass->set_bytes(6, &cap, 4);
                    uint32_t gr2[3] = {T_v * (uint32_t)Hk, 1, 1};
                    uint32_t tg2[3] = {(uint32_t)hd, 1, 1};
                    sess.pass->dispatch_threadgroups(gr2, tg2);
                }

                if (use_steel)
                    dispatch_steel_prefill(sess, T, i, chunk_offset, /*split_mode=*/false);
                else
                    dispatch_attnf_prefill(sess, T, i, chunk_offset);
            }
            dispatch_gemms_q8(*sess.pass,
                lw.o_proj_w, lw.o_proj_sc, lw.o_proj_bi,
                sess.attn_out.get(), 0, sess.x_buf.get(),
                (uint32_t)T, (uint32_t)D, (uint32_t)(Hq*hd));
        } else {
            /* GDN layer */
            int gi = sess.gdn_idx[i];
            dispatch_gemms_q8(*sess.pass,
                lw.in_proj_qkv_w, lw.in_proj_qkv_sc, lw.in_proj_qkv_bi,
                sess.x_buf.get(), 0, sess.gdn_qkv.get(),
                (uint32_t)T, (uint32_t)CONV_C, (uint32_t)D);
            dispatch_gemms_q8(*sess.pass,
                lw.in_proj_z_w, lw.in_proj_z_sc, lw.in_proj_z_bi,
                sess.x_buf.get(), 0, sess.gdn_z.get(),
                (uint32_t)T, (uint32_t)(GDN_H*GDN_DV), (uint32_t)D);
            /* in_proj_b_w: packed uint8 in Q8 mode → gemms_q8 */
            dispatch_gemms_q8(*sess.pass,
                lw.in_proj_b_w, lw.in_proj_b_sc, lw.in_proj_b_bi,
                sess.x_buf.get(), 0, sess.gdn_b.get(),
                (uint32_t)T, (uint32_t)GDN_H, (uint32_t)D);
            /* in_proj_a_w: BF16 (no Q8 auxiliary) → dispatch_linear */
            dispatch_linear(*sess.pass, lw.in_proj_a_w, sess.x_buf.get(),
                             sess.gdn_a.get(), T, (uint32_t)GDN_H, (uint32_t)D);

            /* gdn_conv1d in-place over gdn_qkv */
            {
                uint32_t T_v = (uint32_t)T;
                size_t state_off = (size_t)gi * CONV_C * 3 * sizeof(float);
                if (!sess.pass->set_pipeline("gdn_conv1d", {}, err))
                    throw std::runtime_error("q8pf gdn_conv1d: " + err);
                sess.pass->set_buffer(0, sess.gdn_qkv.get(), 0);
                sess.pass->set_buffer(1, lw.conv1d_w.buf, lw.conv1d_w.offset);
                sess.pass->set_buffer(2, sess.conv_states.get(), state_off);
                sess.pass->set_buffer(3, sess.gdn_qkv.get(), 0);
                sess.pass->set_bytes(4, &T_v, 4);
                uint32_t g2[3] = {(uint32_t)CONV_C, 1, 1};
                uint32_t t2[3] = {64, 1, 1};
                sess.pass->dispatch_threads(g2, t2);
            }
            /* gdn_gating */
            {
                uint32_t T_v = (uint32_t)T;
                if (!sess.pass->set_pipeline("gdn_gating",
                        {QIEConstantDescriptor::from_int32(0, GDN_H)}, err))
                    throw std::runtime_error("q8pf gdn_gating: " + err);
                sess.pass->set_buffer(0, sess.gdn_a.get(), 0);
                sess.pass->set_buffer(1, sess.gdn_b.get(), 0);
                sess.pass->set_buffer(2, lw.A_log.buf, lw.A_log.offset);
                sess.pass->set_buffer(3, lw.dt_bias.buf, lw.dt_bias.offset);
                sess.pass->set_buffer(4, sess.gdn_g.get(), 0);
                sess.pass->set_buffer(5, sess.gdn_beta.get(), 0);
                sess.pass->set_bytes(6, &T_v, 4);
                uint32_t g3[3] = {(uint32_t)(T*GDN_H), 1, 1};
                uint32_t t3[3] = {64, 1, 1};
                sess.pass->dispatch_threads(g3, t3);
            }
            /* gdnf_prefill_v2 */
            {
                uint32_t T_v = (uint32_t)T;
                size_t state_off = (size_t)gi * GDN_H * GDN_DK * GDN_DV * sizeof(float);
                if (!sess.pass->set_pipeline("gdnf_prefill_v2", {
                        QIEConstantDescriptor::from_int32(0, GDN_H),
                        QIEConstantDescriptor::from_int32(1, GDN_DK),
                        QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
                    throw std::runtime_error("q8pf gdnf_prefill_v2: " + err);
                sess.pass->set_buffer(0, sess.gdn_qkv.get(), 0);
                sess.pass->set_buffer(1, sess.gdn_g.get(), 0);
                sess.pass->set_buffer(2, sess.gdn_beta.get(), 0);
                sess.pass->set_buffer(3, sess.gdn_states.get(), state_off);
                sess.pass->set_buffer(4, sess.gdn_out.get(), 0);
                sess.pass->set_bytes(5, &T_v, 4);
                uint32_t g4[3] = {(uint32_t)(GDN_DV/32), (uint32_t)GDN_H, 1u};
                uint32_t t4[3] = {32u, 4u, 1u};
                sess.pass->dispatch_threadgroups(g4, t4);
            }
            /* gdn_gated_norm */
            {
                uint32_t rows = (uint32_t)(T * GDN_H);
                if (!sess.pass->set_pipeline("gdn_gated_norm",
                        {QIEConstantDescriptor::from_int32(2, GDN_DV)}, err))
                    throw std::runtime_error("q8pf gdn_gated_norm: " + err);
                sess.pass->set_buffer(0, sess.gdn_out.get(), 0);
                sess.pass->set_buffer(1, sess.gdn_z.get(), 0);
                sess.pass->set_buffer(2, lw.norm_w.buf, lw.norm_w.offset);
                sess.pass->set_buffer(3, sess.gdn_out.get(), 0);
                sess.pass->set_tg_memory(0, (size_t)GDN_DV * 4);
                uint32_t g5[3] = {rows, 1, 1};
                uint32_t t5[3] = {(uint32_t)GDN_DV, 1, 1};
                sess.pass->dispatch_threadgroups(g5, t5);
            }
            dispatch_gemms_q8(*sess.pass,
                lw.out_proj_w, lw.out_proj_sc, lw.out_proj_bi,
                sess.gdn_out.get(), 0, sess.x_buf.get(),
                (uint32_t)T, (uint32_t)D, (uint32_t)(GDN_H*GDN_DV));
        }

        dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                          sess.h_buf.get(), n_full);

        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), lw.post_attn_ln_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        dispatch_gemms_q8(*sess.pass,
            lw.gate_proj_w, lw.gate_proj_sc, lw.gate_proj_bi,
            sess.x_buf.get(), 0, sess.gdn_all_buf.get(),
            (uint32_t)T, (uint32_t)Im, (uint32_t)D);
        dispatch_gemms_q8(*sess.pass,
            lw.up_proj_w, lw.up_proj_sc, lw.up_proj_bi,
            sess.x_buf.get(), 0, sess.mlp_gate.get(),
            (uint32_t)T, (uint32_t)Im, (uint32_t)D);
        dispatch_swiglu(*sess.pass, sess.gdn_all_buf.get(), sess.mlp_gate.get(),
                         sess.mlp_gate.get(), (uint32_t)(T * Im));
        dispatch_gemms_q8(*sess.pass,
            lw.down_proj_w, lw.down_proj_sc, lw.down_proj_bi,
            sess.mlp_gate.get(), 0, sess.x_buf.get(),
            (uint32_t)T, (uint32_t)D, (uint32_t)Im);

        dispatch_add_f32(*sess.pass, sess.x_buf.get(), sess.h_buf.get(),
                          sess.h_buf.get(), n_full);
    }

    if (is_last_chunk) {
        dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                           sess.x_buf.get(), sess.h_buf.get(), T, D);

        if (sess.capture_hidden) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            size_t dst_off = (size_t)24 * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.x_buf.get(), src_off,
                                       sess.debug_buf.get(), dst_off,
                                       D * sizeof(float), err))
                throw std::runtime_error("q8pf blit slot 24: " + err);
        }

        if (sess.mtp_enabled && sess.backbone_h_norm) {
            size_t src_off = (size_t)(T - 1) * D * sizeof(float);
            if (!sess.pass->blit_copy(sess.x_buf.get(), src_off,
                                       sess.backbone_h_norm.get(), 0,
                                       D * sizeof(float), err))
                throw std::runtime_error("q8pf blit backbone_h_norm: " + err);
        }

        {
            uint32_t N_lm  = (uint32_t)V;
            uint32_t K_lm  = (uint32_t)D;
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            dispatch_gemv(*sess.pass, sess.embed_w, sess.x_buf.get(),
                          sess.logits_buf.get(), N_lm, K_lm, last_off, 0);
        }

        {
            uint32_t V_v = (uint32_t)V;
            if (!sess.pass->set_pipeline("argmax_f32", {}, err))
                throw std::runtime_error("q8pf argmax_f32: " + err);
            sess.pass->set_buffer(0, sess.logits_buf.get(), 0);
            sess.pass->set_buffer(1, sess.argmax_buf.get(), 0);
            sess.pass->set_bytes(2, &V_v, 4);
            sess.pass->set_tg_memory(0, 2048);
            uint32_t grid[3] = {1, 1, 1};
            uint32_t tg[3]   = {256, 1, 1};
            sess.pass->dispatch_threadgroups(grid, tg);
        }
    }

    auto res = sess.pass->commit();
    if (!res.ok)
        throw std::runtime_error("forward_chunk_q8_prefill commit: " + res.error);
}

// ---------------------------------------------------------------------------
// T=2 verify pass + MTP helpers
// ---------------------------------------------------------------------------

/* Dispatch a single lmhead + argmax for one row of h_buf at byte offset h_off.
 * Result argmax is written to dst_argmax_buf.                                    */
static void dispatch_lmhead_argmax_row(QieSession& sess, size_t h_off,
                                        QIEBuffer* dst_argmax_buf) {
    static constexpr uint32_t LMHEAD_RPT      = 8u;
    static constexpr uint32_t LMHEAD_N_TG     = ((uint32_t)V + LMHEAD_RPT - 1u) / LMHEAD_RPT;
    /* GEMVQ2L_RPS=8 → 16 rows/TG → half as many TGs for Q8 path. */
    static constexpr uint32_t LMHEAD_N_TG_Q8  = ((uint32_t)V + 15u) / 16u;  /* 15520 */
    static constexpr uint32_t LMHEAD_REDUCE_TG = 1024u;
    std::string err;
    /* actual_N_TG is set in each branch and used by the shared reduce block. */
    uint32_t actual_N_TG = sess.is_q8 ? LMHEAD_N_TG_Q8 : LMHEAD_N_TG;

    if (sess.is_q8) {
        /* Q8 path: gemvq2_lmhead_argmax over quantized lm_head weight.
         * ABI: W_q[0], x[1], norm_w[2], part_vals[3], part_idxs[4], logits[5],
         *      N_vocab[6], K[7], N_TG[8], W_scales[9], W_biases[10].
         * FC 46 = GEMVQ2_EMIT_LOGITS; TG=(64,1,1), grid=(ceil(V/16),1,1). */
        uint32_t N_v = (uint32_t)V, K_v = (uint32_t)D, N_TG = LMHEAD_N_TG_Q8;
        std::vector<QIEConstantDescriptor> fcs = {
            QIEConstantDescriptor::from_bool(46, false),   /* GEMVQ2_EMIT_LOGITS */
        };
        if (!sess.pass->set_pipeline("gemvq2_lmhead_argmax", fcs, err))
            throw std::runtime_error("gemvq2_lmhead_argmax: " + err);
        sess.pass->set_buffer(0, sess.lm_head_q_w.buf, sess.lm_head_q_w.offset);
        sess.pass->set_buffer(1, sess.h_buf.get(), h_off);
        sess.pass->set_buffer(2, sess.final_norm_w.buf, sess.final_norm_w.offset);
        sess.pass->set_buffer(3, sess.lmhead_part_vals.get(), 0);
        sess.pass->set_buffer(4, sess.lmhead_part_idxs.get(), 0);
        sess.pass->set_buffer(5, sess.logits_buf.get(), 0);   /* unused, EMIT=false */
        sess.pass->set_bytes(6, &N_v, 4);
        sess.pass->set_bytes(7, &K_v, 4);
        sess.pass->set_bytes(8, &N_TG, 4);
        sess.pass->set_buffer(9,  sess.lm_head_q_scales.buf, sess.lm_head_q_scales.offset);
        sess.pass->set_buffer(10, sess.lm_head_q_biases.buf, sess.lm_head_q_biases.offset);
        /* TG memory: tg_xn[K] + 7 scratch floats per gemvq2 kernel ABI */
        sess.pass->set_tg_memory(0, (size_t)(D + 7u) * 4u);
        uint32_t grid[3] = {LMHEAD_N_TG_Q8, 1, 1};  /* ceil(V/16) = 15520 */
        uint32_t tg[3]   = {64u, 1u, 1u};
        sess.pass->dispatch_threadgroups(grid, tg);
    } else {
        /* BF16 path: gemvf_lmhead_argmax */
        uint32_t N_v = (uint32_t)V, K_v = (uint32_t)D, N_TG = LMHEAD_N_TG;
        std::vector<QIEConstantDescriptor> fcs = {
            QIEConstantDescriptor::from_int32(23, (int)LMHEAD_RPT),
            QIEConstantDescriptor::from_bool (24, false),  /* EMIT_LOGITS=false */
        };
        if (!sess.pass->set_pipeline("gemvf_lmhead_argmax", fcs, err))
            throw std::runtime_error("lmhead_argmax: " + err);
        sess.pass->set_buffer(0, sess.embed_w.buf, sess.embed_w.offset);
        sess.pass->set_buffer(1, sess.h_buf.get(), h_off);
        sess.pass->set_buffer(2, sess.final_norm_w.buf, sess.final_norm_w.offset);
        sess.pass->set_buffer(3, sess.lmhead_part_vals.get(), 0);
        sess.pass->set_buffer(4, sess.lmhead_part_idxs.get(), 0);
        sess.pass->set_buffer(5, sess.logits_buf.get(), 0);  /* unused when !EMIT */
        sess.pass->set_bytes(6, &N_v, 4);
        sess.pass->set_bytes(7, &K_v, 4);
        sess.pass->set_bytes(8, &N_TG, 4);
        sess.pass->set_tg_memory(0, (size_t)(D + 3u * LMHEAD_RPT + 1u) * 4u);
        uint32_t grid[3] = {LMHEAD_N_TG, 1, 1};
        uint32_t tg[3]   = {LMHEAD_RPT * 32u, 1, 1};
        sess.pass->dispatch_threadgroups(grid, tg);
    }
    {
        if (!sess.pass->set_pipeline("gemvf_argmax_reduce", {}, err))
            throw std::runtime_error("gemvf_argmax_reduce: " + err);
        sess.pass->set_buffer(0, sess.lmhead_part_vals.get(), 0);
        sess.pass->set_buffer(1, sess.lmhead_part_idxs.get(), 0);
        sess.pass->set_buffer(2, dst_argmax_buf, 0);
        sess.pass->set_bytes(3, &actual_N_TG, 4);
        sess.pass->set_tg_memory(0, LMHEAD_REDUCE_TG * 2u * 4u);
        uint32_t grid[3] = {1, 1, 1};
        uint32_t tg[3]   = {LMHEAD_REDUCE_TG, 1, 1};
        sess.pass->dispatch_threadgroups(grid, tg);
    }
}

/* LM-head + argmax for T=2 tokens in one pass.
 *
 * Uses GEMVF_BATCH_IN_TG=true so each threadgroup loads W once and computes
 * dot products for both tokens.  Reads h_buf[0..2D-1] (token-0 at [0] and
 * token-1 at [D]).  Writes argmax_buf (tok-0) and argmax1_buf (tok-1).
 *
 * partial_vals/idxs layout: [B=2][N_TG], i.e. tok-0 uses [0..N_TG) and
 * tok-1 uses [N_TG..2*N_TG). Two argmax_reduce passes consume these.
 */
static void dispatch_lmhead_argmax_t2(QieSession& sess) {
    static constexpr uint32_t LMHEAD_RPT      = 8u;
    static constexpr uint32_t LMHEAD_N_TG     = ((uint32_t)V + LMHEAD_RPT - 1u) / LMHEAD_RPT;
    /* GEMVQ2L_RPS=8 → 16 rows/TG → half as many TGs for Q8 path. */
    static constexpr uint32_t LMHEAD_N_TG_Q8  = ((uint32_t)V + 15u) / 16u;  /* 15520 */
    static constexpr uint32_t LMHEAD_REDUCE_TG = 1024u;
    std::string err;
    const uint32_t actual_N_TG = sess.is_q8 ? LMHEAD_N_TG_Q8 : LMHEAD_N_TG;

    /* ── Pass 1: lmhead for both tokens ─────────────────────────────────── */
    if (sess.is_q8) {
        /* Q8 path: gemvq2_lmhead_argmax; dispatch twice for two tokens.
         * Token-0 partials → [0..N_TG_Q8), token-1 → [N_TG_Q8..2*N_TG_Q8).
         * argmax_reduce passes below use actual_N_TG to consume them. */
        uint32_t N_v = (uint32_t)V, K_v = (uint32_t)D, N_TG = LMHEAD_N_TG_Q8;
        std::vector<QIEConstantDescriptor> fcs = {
            QIEConstantDescriptor::from_bool(46, false),   /* GEMVQ2_EMIT_LOGITS */
        };
        for (int tok = 0; tok < 2; ++tok) {
            size_t h_off_tok = (size_t)tok * D * sizeof(float);
            size_t p_off_tok = (size_t)tok * LMHEAD_N_TG_Q8;
            if (!sess.pass->set_pipeline("gemvq2_lmhead_argmax", fcs, err))
                throw std::runtime_error("gemvq2_lmhead_argmax(t2): " + err);
            sess.pass->set_buffer(0, sess.lm_head_q_w.buf, sess.lm_head_q_w.offset);
            sess.pass->set_buffer(1, sess.h_buf.get(), h_off_tok);
            sess.pass->set_buffer(2, sess.final_norm_w.buf, sess.final_norm_w.offset);
            sess.pass->set_buffer(3, sess.lmhead_part_vals.get(),
                                   p_off_tok * sizeof(float));
            sess.pass->set_buffer(4, sess.lmhead_part_idxs.get(),
                                   p_off_tok * sizeof(uint32_t));
            sess.pass->set_buffer(5, sess.logits_buf.get(), 0);
            sess.pass->set_bytes(6, &N_v, 4);
            sess.pass->set_bytes(7, &K_v, 4);
            sess.pass->set_bytes(8, &N_TG, 4);
            sess.pass->set_buffer(9,  sess.lm_head_q_scales.buf,
                                       sess.lm_head_q_scales.offset);
            sess.pass->set_buffer(10, sess.lm_head_q_biases.buf,
                                       sess.lm_head_q_biases.offset);
            /* TG memory: tg_xn[K] + 7 scratch floats per gemvq2 kernel ABI */
            sess.pass->set_tg_memory(0, (size_t)(D + 7u) * 4u);
            uint32_t grid[3] = {LMHEAD_N_TG_Q8, 1, 1};
            uint32_t tg[3]   = {64u, 1u, 1u};
            sess.pass->dispatch_threadgroups(grid, tg);
        }
    } else {
        /* BF16 path: single BATCH_IN_TG=true pass */
        uint32_t N_v = (uint32_t)V, K_v = (uint32_t)D;
        uint32_t N_TG = LMHEAD_N_TG, B_v = 2u;
        std::vector<QIEConstantDescriptor> fcs = {
            QIEConstantDescriptor::from_int32(23, (int)LMHEAD_RPT),
            QIEConstantDescriptor::from_bool (24, false),   /* EMIT_LOGITS=false */
            QIEConstantDescriptor::from_bool (27, true),    /* BATCH_IN_TG=true  */
        };
        if (!sess.pass->set_pipeline("gemvf_lmhead_argmax", fcs, err))
            throw std::runtime_error("lmhead_argmax_t2: " + err);
        sess.pass->set_buffer(0, sess.embed_w.buf, sess.embed_w.offset);
        sess.pass->set_buffer(1, sess.h_buf.get(), 0);    /* [2*D] both tokens */
        sess.pass->set_buffer(2, sess.final_norm_w.buf, sess.final_norm_w.offset);
        sess.pass->set_buffer(3, sess.lmhead_part_vals.get(), 0);
        sess.pass->set_buffer(4, sess.lmhead_part_idxs.get(), 0);
        sess.pass->set_buffer(5, sess.logits_buf.get(), 0);  /* unused */
        sess.pass->set_bytes(6, &N_v,  4);
        sess.pass->set_bytes(7, &K_v,  4);
        sess.pass->set_bytes(8, &N_TG, 4);
        sess.pass->set_bytes(9, &B_v,  4);    /* B for BATCH_IN_TG */
        /* TG memory: (B*K + rpt + 1 + 2*B*rpt) * 4 for BATCH_IN_TG=true */
        sess.pass->set_tg_memory(0,
            (size_t)(2u * D + LMHEAD_RPT + 1u + 2u * 2u * LMHEAD_RPT) * 4u);
        uint32_t grid[3] = {LMHEAD_N_TG, 1, 1};
        uint32_t tg[3]   = {LMHEAD_RPT * 32u, 1, 1};
        sess.pass->dispatch_threadgroups(grid, tg);
    }

    /* ── Pass 2a: argmax_reduce for token-0 (partial_vals[0..actual_N_TG)) ─── */
    {
        if (!sess.pass->set_pipeline("gemvf_argmax_reduce", {}, err))
            throw std::runtime_error("gemvf_argmax_reduce(t2-tok0): " + err);
        sess.pass->set_buffer(0, sess.lmhead_part_vals.get(), 0);
        sess.pass->set_buffer(1, sess.lmhead_part_idxs.get(), 0);
        sess.pass->set_buffer(2, sess.argmax_buf.get(), 0);
        sess.pass->set_bytes(3, &actual_N_TG, 4);
        sess.pass->set_tg_memory(0, LMHEAD_REDUCE_TG * 2u * 4u);
        uint32_t grid[3] = {1, 1, 1};
        uint32_t tg[3]   = {LMHEAD_REDUCE_TG, 1, 1};
        sess.pass->dispatch_threadgroups(grid, tg);
    }

    /* ── Pass 2b: argmax_reduce for token-1 (partial_vals[actual_N_TG..2*actual_N_TG)) */
    if (sess.argmax1_buf) {
        if (!sess.pass->set_pipeline("gemvf_argmax_reduce", {}, err))
            throw std::runtime_error("gemvf_argmax_reduce(t2-tok1): " + err);
        /* offset by actual_N_TG elements (4 bytes each) for the second token's partials */
        sess.pass->set_buffer(0, sess.lmhead_part_vals.get(),
                               (size_t)actual_N_TG * sizeof(float));
        sess.pass->set_buffer(1, sess.lmhead_part_idxs.get(),
                               (size_t)actual_N_TG * sizeof(uint32_t));
        sess.pass->set_buffer(2, sess.argmax1_buf.get(), 0);
        sess.pass->set_bytes(3, &actual_N_TG, 4);
        sess.pass->set_tg_memory(0, LMHEAD_REDUCE_TG * 2u * 4u);
        uint32_t grid[3] = {1, 1, 1};
        uint32_t tg[3]   = {LMHEAD_REDUCE_TG, 1, 1};
        sess.pass->dispatch_threadgroups(grid, tg);
    }
}

/* Reference verify path: two sequential T=1 passes (kept for test comparison only).
 * Does NOT update sess.past_tokens. */
static void forward_verify_t2_ref(QieSession& sess, int32_t tok0, int32_t tok1, int pos0) {
    std::string err;

    /* ---- Pass 1: tok0 at pos0 ---- */
    {
        int32_t ids0[1] = {tok0};
        setup_pos_ids(sess, 1, pos0);
        stage_token_ids(sess, ids0, 1);

        if (!sess.pass->begin(err))
            throw std::runtime_error("verify_t2_ref pass1 begin: " + err);

        dispatch_embedding(sess, 1);
        for (int i = 0; i < NUM_LAYERS; ++i) {
            if (sess.is_attn[i])
                dispatch_fast_attn_layer(sess, 1, i, pos0);
            else
                dispatch_fast_gdn_layer(sess, 1, i, /*save_step=*/false);
        }

        if (sess.backbone_h_norm) {
            dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                               sess.x_buf.get(), sess.h_buf.get(), 1, D);
            if (!sess.pass->blit_copy(sess.x_buf.get(), 0,
                                       sess.backbone_h_norm.get(), 0,
                                       D * sizeof(float), err))
                throw std::runtime_error("verify_t2_ref blit h_norm0: " + err);
        }
        dispatch_lmhead_argmax_row(sess, 0, sess.argmax_buf.get());

        if (sess.gdn_step_states && sess.gdn_step_conv) {
            if (!sess.pass->blit_copy(sess.gdn_states.get(), 0,
                                       sess.gdn_step_states.get(), 0,
                                       sess.gdn_states->size(), err))
                throw std::runtime_error("verify_t2_ref blit gdn_step: " + err);
            if (!sess.pass->blit_copy(sess.conv_states.get(), 0,
                                       sess.gdn_step_conv.get(), 0,
                                       sess.conv_states->size(), err))
                throw std::runtime_error("verify_t2_ref blit conv_step: " + err);
        }

        auto res = sess.pass->commit();
        if (!res.ok)
            throw std::runtime_error("verify_t2_ref pass1 commit: " + res.error);
    }

    /* ---- Pass 2: tok1 at pos0+1 ---- */
    {
        int32_t ids1[1] = {tok1};
        setup_pos_ids(sess, 1, pos0 + 1);
        stage_token_ids(sess, ids1, 1);

        if (!sess.pass->begin(err))
            throw std::runtime_error("verify_t2_ref pass2 begin: " + err);

        dispatch_embedding(sess, 1);
        for (int i = 0; i < NUM_LAYERS; ++i) {
            if (sess.is_attn[i])
                dispatch_fast_attn_layer(sess, 1, i, pos0 + 1);
            else
                dispatch_fast_gdn_layer(sess, 1, i, /*save_step=*/false);
        }

        if (sess.backbone_h1_norm) {
            dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                               sess.x_buf.get(), sess.h_buf.get(), 1, D);
            if (!sess.pass->blit_copy(sess.x_buf.get(), 0,
                                       sess.backbone_h1_norm.get(), 0,
                                       D * sizeof(float), err))
                throw std::runtime_error("verify_t2_ref blit h_norm1: " + err);
        }

        if (sess.argmax1_buf)
            dispatch_lmhead_argmax_row(sess, 0, sess.argmax1_buf.get());

        auto res = sess.pass->commit();
        if (!res.ok)
            throw std::runtime_error("verify_t2_ref pass2 commit: " + res.error);
    }
}

/* Backbone verify pass for two tokens [tok0, tok1] at positions [pos0, pos0+1].
 *
 * Single T=2 command buffer. All 24 layers run once with rows=2.
 * gdnf_decode_v2 T=2 + SAVE_STEP_STATES=true: processes both tokens sequentially,
 * saves GDN state after tok0 to gdn_step_states for rollback on rejection.
 *
 * After commit:
 *   gdn_states     = state after tok1  (advance on accept)
 *   gdn_step_states= state after tok0  (restore on reject via rollback_gdn_state)
 *   kv_cache       = K,V appended at positions pos0 and pos0+1
 *   argmax_buf     = argmax of token at pos0
 *   argmax1_buf    = argmax of token at pos0+1
 *   backbone_h_norm, backbone_h1_norm = final-normed h for pos0 and pos0+1
 *
 * Does NOT update sess.past_tokens.                                           */
static void forward_verify_t2(QieSession& sess, int32_t tok0, int32_t tok1, int pos0) {
    static constexpr int T = 2;
    std::string err;

    int32_t ids2[2] = {tok0, tok1};
    setup_pos_ids(sess, T, pos0);
    stage_token_ids(sess, ids2, T);

    if (!sess.pass->begin(err))
        throw std::runtime_error("verify_t2 begin: " + err);

    dispatch_embedding(sess, T);
    for (int i = 0; i < NUM_LAYERS; ++i) {
        if (sess.is_attn[i])
            dispatch_fast_attn_layer(sess, T, i, pos0);
        else
            dispatch_fast_gdn_layer(sess, T, i, /*save_step=*/true, /*rows=*/T);
    }

    /* Final norm T=2 → x_buf[0..2D-1] for backbone_h_norm blits.
     * h_buf is NOT modified; lmhead_argmax_row re-applies norm from h_buf. */
    dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.final_norm_w,
                       sess.x_buf.get(), sess.h_buf.get(), T, D);

    if (sess.backbone_h_norm) {
        if (!sess.pass->blit_copy(sess.x_buf.get(), 0,
                                   sess.backbone_h_norm.get(), 0,
                                   D * sizeof(float), err))
            throw std::runtime_error("verify_t2 blit h_norm0: " + err);
    }
    if (sess.backbone_h1_norm) {
        if (!sess.pass->blit_copy(sess.x_buf.get(), (size_t)D * sizeof(float),
                                   sess.backbone_h1_norm.get(), 0,
                                   D * sizeof(float), err))
            throw std::runtime_error("verify_t2 blit h_norm1: " + err);
    }

    /* lmhead+argmax: one BATCH_IN_TG=true dispatch for both tokens.
     * Reads h_buf[0..2D-1]; writes argmax_buf (tok-0) and argmax1_buf (tok-1). */
    dispatch_lmhead_argmax_t2(sess);

    auto res = sess.pass->commit();
    if (!res.ok)
        throw std::runtime_error("verify_t2 commit: " + res.error);
}

/* ---------------------------------------------------------------------------
 * MTP forward — one draft token.
 *
 * Preconditions:
 *   sess.backbone_h_norm is fresh (rms_norm backbone h at the token that
 *   produced tok_id as its argmax).  mtp_w.loaded == true.
 *
 * Steps:
 *   1. Stage tok_id; embed → h_buf[0..D-1] (reuse backbone h_buf)
 *   2. rms_norm(h_buf, pre_fc_norm_e_w) → mtp_cat_buf[0..D-1]       (norm_e)
 *   3. rms_norm(backbone_h_norm, pre_fc_norm_h_w) → mtp_cat_buf[D..2D-1] (norm_h)
 *   4. gemv(fc_w [D,2D] × mtp_cat_buf[2D]) → h_buf[0..D-1]
 *   5. MTP attn layer: gemvf_rmsnorm + attnf_{qkv_prep,decode,combine} + o_proj
 *   6. MTP MLP: gemvf_rmsnorm FUSE_SWIGLU + splitk down
 *   7. mtp.norm → x_buf; gemv(embed_w × x_buf) → logits; argmax → mtp_argmax_buf
 * -------------------------------------------------------------------------*/
static void dispatch_rms_norm_offset(QIEComputePass& pass,
                                      QIEBuffer* x, QieWeightRef& w,
                                      QIEBuffer* out, size_t out_byte_off,
                                      QIEBuffer* r_dummy, int T, int H) {
    std::string err;
    if (!pass.set_pipeline("rms_norm", {
            QIEConstantDescriptor::from_int32(0, H),
            QIEConstantDescriptor::from_bool(1, false),
            QIEConstantDescriptor::from_float32(2, RMS_EPS)}, err))
        throw std::runtime_error("rms_norm offset: " + err);
    uint32_t T_v = (uint32_t)T;
    pass.set_buffer(0, x, 0);
    pass.set_buffer(1, w.buf, w.offset);
    pass.set_buffer(2, out, out_byte_off);
    pass.set_buffer(3, r_dummy, 0);
    pass.set_bytes(4, &T_v, 4);
    uint32_t grid[3] = {T_v, 1, 1};
    uint32_t tg[3]   = {32, 1, 1};
    pass.dispatch_threadgroups(grid, tg);
}

static void forward_mtp(QieSession& sess, int32_t tok_id, int pos) {
    static constexpr int ATTNF_QKV_ROW = Hq * hd * 2 + Hk * hd * 2;
    int32_t ids[1] = {tok_id};
    setup_pos_ids(sess, 1, pos);
    stage_token_ids(sess, ids, 1);

    std::string err;
    if (!sess.pass->begin(err))
        throw std::runtime_error("mtp_forward begin: " + err);

    /* 1. embed → h_buf[0] */
    dispatch_embedding(sess, 1);

    /* 2. rms_norm(h_buf, pre_fc_norm_e_w) → mtp_cat_buf[0..D-1] */
    dispatch_rms_norm_offset(*sess.pass, sess.h_buf.get(),
                              sess.mtp_w.pre_fc_norm_e_w,
                              sess.mtp_cat_buf.get(), 0,
                              sess.h_buf.get(), 1, D);

    /* 3. rms_norm(backbone_h_norm, pre_fc_norm_h_w) → mtp_cat_buf[D..2D-1] */
    dispatch_rms_norm_offset(*sess.pass, sess.backbone_h_norm.get(),
                              sess.mtp_w.pre_fc_norm_h_w,
                              sess.mtp_cat_buf.get(), (size_t)D * sizeof(float),
                              sess.h_buf.get(), 1, D);

    /* 4. fc_w [D,2D] × mtp_cat_buf → h_buf[0] */
    if (sess.is_q8) {
        dispatch_gemvq_plain(*sess.pass,
            sess.mtp_w.fc_w, sess.mtp_w.fc_sc, sess.mtp_w.fc_bi,
            sess.mtp_w.input_ln_w,  /* norm_w slot unused in PLAIN mode */
            sess.mtp_cat_buf.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)(2 * D), 8, /*accumulate=*/false, 1);
    } else {
        dispatch_gemv(*sess.pass, sess.mtp_w.fc_w,
                       sess.mtp_cat_buf.get(), sess.h_buf.get(),
                       (uint32_t)D, (uint32_t)(2 * D), 0, 0);
    }

    /* 5. MTP attention decode layer */
    {
        size_t kv_off = 0;  /* MTP has only 1 attn layer */
        auto fcs = make_attnf_fcs(sess.kv_bf16);

        if (sess.is_q8) {
            dispatch_gemvq_rmsnorm(*sess.pass,
                sess.mtp_w.q_proj_w, sess.mtp_w.q_proj_sc, sess.mtp_w.q_proj_bi,
                &sess.mtp_w.k_proj_w, &sess.mtp_w.k_proj_sc, &sess.mtp_w.k_proj_bi,
                &sess.mtp_w.v_proj_w, &sess.mtp_w.v_proj_sc, &sess.mtp_w.v_proj_bi,
                nullptr, nullptr, nullptr,
                sess.mtp_w.input_ln_w,
                sess.h_buf.get(), 0, sess.mtp_qkv_buf.get(), 0,
                (uint32_t)(Hq*hd*2), (uint32_t)(Hk*hd), (uint32_t)(Hk*hd), 0u,
                (uint32_t)ATTNF_QKV_ROW, (uint32_t)D, 8, false);
        } else {
            dispatch_gemvf_rmsnorm(*sess.pass,
                sess.mtp_w.q_proj_w, &sess.mtp_w.k_proj_w, &sess.mtp_w.v_proj_w, nullptr,
                sess.mtp_w.input_ln_w,
                sess.h_buf.get(), 0, sess.mtp_qkv_buf.get(), 0,
                (uint32_t)(Hq*hd*2), (uint32_t)(Hk*hd), (uint32_t)(Hk*hd), 0u,
                (uint32_t)ATTNF_QKV_ROW, (uint32_t)D, 8, false);
        }

        {
            if (!sess.pass->set_pipeline("attnf_qkv_prep", fcs, err))
                throw std::runtime_error("mtp attnf_qkv_prep: " + err);
            uint32_t T1 = 1u, p0 = (uint32_t)pos, cap = (uint32_t)sess.kv_capacity;
            sess.pass->set_buffer(0, sess.mtp_qkv_buf.get(), 0);
            sess.pass->set_buffer(1, sess.mtp_w.q_norm_w.buf, sess.mtp_w.q_norm_w.offset);
            sess.pass->set_buffer(2, sess.mtp_w.k_norm_w.buf, sess.mtp_w.k_norm_w.offset);
            sess.pass->set_buffer(3, sess.pos_ids_buf.get(), 0);
            sess.pass->set_buffer(4, sess.inv_freq_buf.get(), 0);
            sess.pass->set_buffer(5, sess.q_norm_buf.get(), 0);
            sess.pass->set_buffer(6, sess.gate_buf.get(), 0);
            sess.pass->set_buffer(7, sess.mtp_kv_cache_k.get(), kv_off);
            sess.pass->set_buffer(8, sess.mtp_kv_cache_v.get(), kv_off);
            sess.pass->set_bytes(9, &T1, 4); sess.pass->set_bytes(10, &p0, 4);
            sess.pass->set_bytes(11, &cap, 4);
            uint32_t g[3]={1u,(uint32_t)(Hq+Hk),1}; uint32_t t[3]={32u,1u,1u};
            sess.pass->dispatch_threadgroups(g, t);
        }
        {
            if (!sess.pass->set_pipeline("attnf_decode", fcs, err))
                throw std::runtime_error("mtp attnf_decode: " + err);
            uint32_t ql=1u, p0=(uint32_t)pos, cap=(uint32_t)sess.kv_capacity;
            uint32_t ms = std::max(1u, std::min((p0+1u+63u)/64u, 512u));
            sess.pass->set_buffer(0, sess.q_norm_buf.get(), 0);
            sess.pass->set_buffer(1, sess.mtp_kv_cache_k.get(), kv_off);
            sess.pass->set_buffer(2, sess.mtp_kv_cache_v.get(), kv_off);
            sess.pass->set_buffer(3, sess.attnf_part_max.get(), 0);
            sess.pass->set_buffer(4, sess.attnf_part_lse.get(), 0);
            sess.pass->set_buffer(5, sess.attnf_part_out.get(), 0);
            sess.pass->set_bytes(6,&ql,4); sess.pass->set_bytes(7,&p0,4);
            sess.pass->set_bytes(8,&cap,4);
            sess.pass->set_tg_memory(0, 1032u*4u);
            uint32_t g[3]={ms,(uint32_t)Hk,1u}; uint32_t t[3]={128u,1u,1u};
            sess.pass->dispatch_threadgroups(g, t);
        }
        {
            if (!sess.pass->set_pipeline("attnf_decode_combine", fcs, err))
                throw std::runtime_error("mtp attnf_decode_combine: " + err);
            uint32_t ql=1u, p0=(uint32_t)pos;
            sess.pass->set_buffer(0, sess.attnf_part_max.get(), 0);
            sess.pass->set_buffer(1, sess.attnf_part_lse.get(), 0);
            sess.pass->set_buffer(2, sess.attnf_part_out.get(), 0);
            sess.pass->set_buffer(3, sess.gate_buf.get(), 0);
            sess.pass->set_buffer(4, sess.attn_out.get(), 0);
            sess.pass->set_bytes(5,&ql,4); sess.pass->set_bytes(6,&p0,4);
            uint32_t g[3]={(uint32_t)Hq,1u,1u}; uint32_t t[3]={32u,1u,1u};
            sess.pass->dispatch_threadgroups(g, t);
        }
        if (sess.is_q8) {
            dispatch_gemvq_plain(*sess.pass,
                sess.mtp_w.o_proj_w, sess.mtp_w.o_proj_sc, sess.mtp_w.o_proj_bi,
                sess.mtp_w.input_ln_w,
                sess.attn_out.get(), sess.h_buf.get(),
                (uint32_t)D, (uint32_t)(Hq*hd), 8, /*accumulate=*/true, 1);
        } else {
            dispatch_splitk(*sess.pass,
                sess.mtp_w.o_proj_w, sess.attn_out.get(),
                sess.splitk_parts.get(), sess.h_buf.get(),
                (uint32_t)D, (uint32_t)(Hq*hd), 4, 4, true);
        }
    }

    /* 6. MTP MLP */
    if (sess.is_q8) {
        dispatch_gemvq_rmsnorm(*sess.pass,
            sess.mtp_w.gate_proj_w, sess.mtp_w.gate_proj_sc, sess.mtp_w.gate_proj_bi,
            &sess.mtp_w.up_proj_w, &sess.mtp_w.up_proj_sc, &sess.mtp_w.up_proj_bi,
            nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            sess.mtp_w.post_attn_ln_w,
            sess.h_buf.get(), 0, sess.mlp_gate.get(), 0,
            (uint32_t)Im, 0u, 0u, 0u, (uint32_t)Im, (uint32_t)D, 8, true);
        dispatch_gemvq_plain(*sess.pass,
            sess.mtp_w.down_proj_w, sess.mtp_w.down_proj_sc, sess.mtp_w.down_proj_bi,
            sess.mtp_w.input_ln_w,
            sess.mlp_gate.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)Im, 8, /*accumulate=*/true, 1);
    } else {
        dispatch_gemvf_rmsnorm(*sess.pass,
            sess.mtp_w.gate_proj_w, &sess.mtp_w.up_proj_w, nullptr, nullptr,
            sess.mtp_w.post_attn_ln_w,
            sess.h_buf.get(), 0, sess.mlp_gate.get(), 0,
            (uint32_t)Im, 0u, 0u, 0u, (uint32_t)Im, (uint32_t)D, 8, true);
        dispatch_splitk(*sess.pass,
            sess.mtp_w.down_proj_w, sess.mlp_gate.get(),
            sess.splitk_parts.get(), sess.h_buf.get(),
            (uint32_t)D, (uint32_t)Im, 4, 4, true);
    }

    /* 7. mtp.norm → x_buf; LM head + argmax → mtp_argmax_buf.
     *    mtp_draft_vocab > 0: trim argmax to first N rows of embed_w. */
    dispatch_rms_norm(*sess.pass, sess.h_buf.get(), sess.mtp_w.norm_w,
                       sess.x_buf.get(), sess.h_buf.get(), 1, D);
    {
        uint32_t draft_v = (sess.mtp_draft_vocab > 0 && sess.mtp_draft_vocab < (uint32_t)V)
                           ? sess.mtp_draft_vocab : (uint32_t)V;
        uint32_t K_v = (uint32_t)D;
        dispatch_gemv(*sess.pass, sess.embed_w, sess.x_buf.get(),
                       sess.logits_buf.get(), draft_v, K_v, 0, 0);
        if (!sess.pass->set_pipeline("argmax_f32", {}, err))
            throw std::runtime_error("mtp argmax_f32: " + err);
        sess.pass->set_buffer(0, sess.logits_buf.get(), 0);
        sess.pass->set_buffer(1, sess.mtp_argmax_buf.get(), 0);
        sess.pass->set_bytes(2, &draft_v, 4);
        sess.pass->set_tg_memory(0, 2048u);
        uint32_t g[3]={1u,1u,1u}; uint32_t t[3]={256u,1u,1u};
        sess.pass->dispatch_threadgroups(g, t);
    }
    auto res = sess.pass->commit();
    if (!res.ok) throw std::runtime_error("mtp_forward commit: " + res.error);
}

// ---------------------------------------------------------------------------
// Session public methods
// ---------------------------------------------------------------------------

qie_status QieSession::prefill(const int32_t* ids, int n,
                                float* out_logits,
                                int chunk_size) {
    if (!ids || n <= 0)              return QIE_ERR_INVALID_ARG;
    if (past_tokens + n > kv_capacity) return QIE_ERR_INVALID_ARG;

    /* Auto-chunk: each chunk must fit the activation arena (max_prefill_T).
     * If the caller passes chunk_size=0 and n > max_prefill_T, we set
     * chunk_size = max_prefill_T automatically.  Caller-specified sizes
     * are clamped to max_prefill_T.                                         */
    int eff_chunk = chunk_size;
    if (eff_chunk <= 0 || eff_chunk > max_prefill_T) {
        eff_chunk = (n <= max_prefill_T) ? 0 : max_prefill_T;
    }

    if (capture_hidden) captured_states.clear();

    try {
        if (use_fast_path && n == 1) {
            /* Fast decode path: T=1 */
            forward_chunk_fast_decode(*this, ids, past_tokens);
        } else if (is_q8 && use_fast_path && n > 1) {
            /* Q8 batched prefill via gemms_q8 (packed int8 + fp16 sc/bi). */
            if (eff_chunk <= 0 || eff_chunk >= n) {
                forward_chunk_q8_prefill(*this, ids, n, past_tokens, true);
            } else {
                int pos = 0;
                while (pos < n) {
                    int ct   = std::min(eff_chunk, n - pos);
                    bool last = (pos + ct >= n);
                    forward_chunk_q8_prefill(*this, ids + pos, ct,
                                             past_tokens + pos, last);
                    pos += ct;
                }
            }
        } else if (use_fast_path && n > 1) {
            /* Fast prefill path (hybrid: v0 GDN + fast attention) */
            if (eff_chunk <= 0 || eff_chunk >= n) {
                forward_chunk_fast_prefill(*this, ids, n, past_tokens, true);
            } else {
                int pos = 0;
                while (pos < n) {
                    int ct   = std::min(eff_chunk, n - pos);
                    bool last = (pos + ct >= n);
                    forward_chunk_fast_prefill(*this, ids + pos, ct,
                                               past_tokens + pos, last);
                    pos += ct;
                }
            }
        } else {
            /* v0 reference path */
            if (eff_chunk <= 0 || eff_chunk >= n) {
                forward_chunk(*this, ids, n, past_tokens, true);
            } else {
                int pos = 0;
                while (pos < n) {
                    int ct   = std::min(eff_chunk, n - pos);
                    bool last = (pos + ct >= n);
                    forward_chunk(*this, ids + pos, ct, past_tokens + pos, last);
                    pos += ct;
                }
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

/* Debug: embed token + run GDN layer 0 only, then commit.
 * After this returns, gdn_all_buf and gdn_out hold layer-0 outputs. */
qie_status QieSession::debug_forward_layer0(int32_t token_id) {
    std::string err;
    if (!pass->begin(err)) return QIE_ERR_INTERNAL;
    int32_t ids[1] = {token_id};
    stage_token_ids(*this, ids, 1);
    dispatch_embedding(*this, 1);
    dispatch_fast_gdn_layer(*this, 1, 0);
    auto res = pass->commit();
    if (!res.ok) return QIE_ERR_INTERNAL;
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
    return mtp_reset();
}

qie_status QieSession::mtp_reset() {
    mtp_past_tokens   = 0;
    spec_step_count   = 0;
    spec_accept_count = 0;
    std::fill(adapt_win, adapt_win + ADAPT_WINDOW, 0.0f);
    adapt_win_pos      = 0;
    adapt_win_fill     = 0;
    adapt_cooldown_rem = 0;
    adapt_in_fallback  = false;
    adapt_spec_steps   = 0;
    adapt_plain_steps  = 0;
    if (mtp_kv_cache_k) std::memset(mtp_kv_cache_k->contents(), 0, mtp_kv_cache_k->size());
    if (mtp_kv_cache_v) std::memset(mtp_kv_cache_v->contents(), 0, mtp_kv_cache_v->size());
    return QIE_OK;
}

qie_status QieSession::mtp_forward(int32_t tok_id, int pos) {
    if (!mtp_enabled || !mtp_w.loaded) return QIE_ERR_INVALID_ARG;
    try {
        forward_mtp(*this, tok_id, pos);
        mtp_past_tokens++;
    } catch (const std::exception& e) {
        (void)e; return QIE_ERR_INTERNAL;
    }
    return QIE_OK;
}

qie_status QieSession::backbone_verify_t2(int32_t tok0, int32_t tok1, int pos0) {
    if (!use_fast_path) return QIE_ERR_INVALID_ARG;
    if (pos0 + 2 > kv_capacity) return QIE_ERR_INVALID_ARG;
    try {
        forward_verify_t2(*this, tok0, tok1, pos0);
    } catch (const std::exception& e) {
        (void)e; return QIE_ERR_INTERNAL;
    }
    return QIE_OK;
}

qie_status QieSession::rollback_gdn_state() {
    /* Blit step_states → gdn_states, step_conv → conv_states in a new command buffer. */
    if (!gdn_step_states || !gdn_step_conv) return QIE_ERR_INVALID_ARG;
    std::string err;
    if (!pass->begin(err)) return QIE_ERR_INTERNAL;
    if (!pass->blit_copy(gdn_step_states.get(), 0, gdn_states.get(), 0,
                          gdn_step_states->size(), err)) {
        (void)pass->commit(); return QIE_ERR_INTERNAL;
    }
    if (!pass->blit_copy(gdn_step_conv.get(), 0, conv_states.get(), 0,
                          gdn_step_conv->size(), err)) {
        (void)pass->commit(); return QIE_ERR_INTERNAL;
    }
    auto res = pass->commit();
    if (!res.ok) return QIE_ERR_INTERNAL;
    return QIE_OK;
}

/* spec_step — k=1 speculative decode round.
 *
 * Protocol (all positions 0-indexed, past_tokens = N at entry):
 *   - last_tok is the backbone's last confirmed output token (at pos N-1).
 *   - backbone_h_norm must hold rms_norm(h[N-1]).
 *
 * Step:
 *   1. draft: mtp_forward(last_tok, mtp_past_tokens) → mtp_argmax_buf (= draft_N)
 *   2. verify: backbone_verify_t2(last_tok, draft_N, N)   [pos0 = past_tokens = N]
 *      - Processes last_tok at slot N, draft_N at slot N+1 (both fresh)
 *      - argmax_buf  = backbone prediction after last_tok  (= confirmed t_N)
 *      - argmax1_buf = backbone prediction after draft_N   (= confirmed t_{N+1} if accepted)
 *      - backbone_h_norm = rms_norm(h[row 0]) = h at slot N
 *      - backbone_h1_norm = rms_norm(h[row 1]) = h at slot N+1
 *   3. t_N = *(uint32_t*)argmax_buf
 *      out_toks[0] = t_N (always)
 *   4. if draft_N == t_N:
 *        out_toks[1] = *(uint32_t*)argmax1_buf
 *        n_out = 2;  past_tokens += 2;  mtp_past_tokens incremented by mtp_forward
 *        backbone_h_norm = rms_norm(h_buf row 1) already written by verify
 *        GDN state after row 1 is live (save_step captured row 0's state)
 *   5. else:
 *        n_out = 1;  past_tokens += 1
 *        rollback_gdn_state() (restores GDN to after row 0 of verify)
 *        KV cache: stale entry at past_tokens slot is harmless (overwritten next step)
 */
qie_status QieSession::spec_step(int32_t last_tok, int32_t* out_toks, int* n_out) {
    if (!mtp_enabled || !mtp_w.loaded || !use_fast_path) return QIE_ERR_INVALID_ARG;
    if (!out_toks || !n_out)                             return QIE_ERR_INVALID_ARG;
    if (past_tokens < 1 || past_tokens + 2 > kv_capacity) return QIE_ERR_INVALID_ARG;

    /* ── Adaptive switch: fallback to plain decode when rolling rate < threshold ── */
    if (adapt_in_fallback) {
        /* Plain decode: decode(last_tok) increments past_tokens and writes argmax_buf. */
        qie_status s = decode(last_tok, nullptr);
        if (s != QIE_OK) return s;
        const uint32_t* ap = static_cast<const uint32_t*>(argmax_buf->contents());
        out_toks[0] = static_cast<int32_t>(*ap);
        *n_out = 1;
        adapt_plain_steps++;
        if (--adapt_cooldown_rem == 0) adapt_in_fallback = false;
        return QIE_OK;
    }

    int32_t draft_tok = -1;
    int32_t t_N       = -1;

    try {
        /* 1. Draft */
        forward_mtp(*this, last_tok, mtp_past_tokens);
        mtp_past_tokens++;
        const uint32_t* mp = static_cast<const uint32_t*>(mtp_argmax_buf->contents());
        draft_tok = static_cast<int32_t>(*mp);

        /* 2. Verify T=2: [last_tok, draft_tok] at positions [past_tokens, past_tokens+1].
         * past_tokens slots 0..past_tokens-1 are already filled; last_tok goes at past_tokens. */
        forward_verify_t2(*this, last_tok, draft_tok, past_tokens);

        const uint32_t* ap = static_cast<const uint32_t*>(argmax_buf->contents());
        t_N = static_cast<int32_t>(*ap);

    } catch (const std::exception& e) {
        (void)e; return QIE_ERR_INTERNAL;
    }

    out_toks[0] = t_N;
    spec_step_count++;

    if (draft_tok == t_N) {
        spec_accept_count++;
        /* Accepted: blit backbone_h1_norm (row 1 = draft_tok position) → backbone_h_norm.
         * verify_t2 already wrote h1_norm; backbone_h_norm still holds row 0 (last_tok). */
        if (backbone_h1_norm && backbone_h_norm) {
            std::string err;
            if (!pass->begin(err)) return QIE_ERR_INTERNAL;
            if (!pass->blit_copy(backbone_h1_norm.get(), 0, backbone_h_norm.get(), 0,
                                  (size_t)D * sizeof(float), err)) {
                (void)pass->commit(); return QIE_ERR_INTERNAL;
            }
            auto res = pass->commit();
            if (!res.ok) return QIE_ERR_INTERNAL;
        }
        const uint32_t* ap1 = static_cast<const uint32_t*>(argmax1_buf->contents());
        out_toks[1] = static_cast<int32_t>(*ap1);
        *n_out = 2;
        past_tokens += 2;
        /* GDN state is at step N+1 (save_step captured pre-N+1 state in step buffers) */
    } else {
        /* Rejected: roll back GDN to after last_tok (the step buffers hold that state) */
        qie_status rs = rollback_gdn_state();
        if (rs != QIE_OK) return rs;
        /* KV stale slot (past_tokens) is harmless — overwritten in next verify */
        *n_out = 1;
        past_tokens += 1;
        /* backbone_h_norm = rms_norm(h[row 0]) which is last_tok's h — set by verify_t2 */
    }

    /* ── Adaptive switch: update rolling window and check threshold ── */
    {
        bool accepted = (draft_tok == t_N);
        adapt_win[adapt_win_pos] = accepted ? 1.0f : 0.0f;
        adapt_win_pos = (adapt_win_pos + 1) % ADAPT_WINDOW;
        if (adapt_win_fill < ADAPT_WINDOW) adapt_win_fill++;

        float rolling_sum = 0.0f;
        for (int i = 0; i < adapt_win_fill; ++i) rolling_sum += adapt_win[i];
        float rolling_rate = rolling_sum / (float)adapt_win_fill;

        if (adapt_win_fill >= ADAPT_WINDOW && rolling_rate < adapt_threshold) {
            adapt_in_fallback   = true;
            adapt_cooldown_rem  = ADAPT_COOLDOWN;
            /* Reset window so the next spec probe starts fresh */
            adapt_win_fill = 0;
            adapt_win_pos  = 0;
        }
        adapt_spec_steps++;
    }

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
    /* Check env vars early so allocation uses correct element sizes */
    const char* fast_env_e    = std::getenv("QIE_FAST");
    const char* kv_bf16_env_e = std::getenv("QIE_KV_BF16");
    bool kv_bf16_flag = (kv_bf16_env_e && kv_bf16_env_e[0] == '1');

    auto sess = std::make_unique<QieSession>();
    sess->device        = device;
    sess->registry      = registry;
    sess->st_buf        = st_buf_ptr;
    sess->data_start    = data_start;
    sess->max_prefill_T = max_prefill_T;
    sess->kv_capacity   = kv_capacity;
    sess->kv_bf16       = kv_bf16_flag;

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
        /* KV cache: [6, Hk, kv_cap, hd] fp32 or bf16 */
        {
            size_t kv_elem = kv_bf16_flag ? 2u : 4u;
            sess->kv_cache_k = alloc((size_t)6 * Hk * kv_capacity * hd * kv_elem);
            sess->kv_cache_v = alloc((size_t)6 * Hk * kv_capacity * hd * kv_elem);
        }

        std::memset(sess->gdn_states->contents(),  0, sess->gdn_states->size());
        std::memset(sess->conv_states->contents(), 0, sess->conv_states->size());

        sess->logits_buf  = alloc((size_t)V * 4);
        sess->argmax_buf  = alloc(4);
        /* pos_ids: [3*max_T] int32 (positions) + [max_T] uint32 (token id staging) */
        sess->pos_ids_buf = alloc((size_t)(3 * max_prefill_T + max_prefill_T) * 4);
        /* Debug: 25 slots x D floats for per-layer hidden state capture */
        sess->debug_buf   = alloc((size_t)25 * D * 4);

        /* Fast-path extra buffers */
        sess->gdn_all_buf   = alloc((size_t)max_prefill_T * 8224 * 4);
        sess->attnf_qkv_buf = alloc((size_t)max_prefill_T * (Hq * hd * 2 + Hk * hd * 2) * 4);
        sess->splitk_parts  = alloc((size_t)4 * 1024 * 2 * 4);  /* S=4, N_max=1024, B_max=2 */
        /* attnf_decode partials: indexed as [Q][Hq][MAX_SPLITS], MAX_SPLITS=512, Q_max=2 */
        sess->attnf_part_max = alloc((size_t)2 * Hq * 512 * 4);
        sess->attnf_part_lse = alloc((size_t)2 * Hq * 512 * 4);
        sess->attnf_part_out = alloc((size_t)2 * Hq * 512 * hd * 4);
        /* lmhead split: N_TG = ceil(V / 8) = 31040.
         * Allocate 2×N_TG to support the B=2 BATCH_IN_TG dispatch in
         * dispatch_lmhead_argmax_t2; B=1 callers use only the first half. */
        static constexpr uint32_t LMHEAD_N_TG_S = ((uint32_t)V + 7u) / 8u;
        sess->lmhead_part_vals = alloc((size_t)LMHEAD_N_TG_S * 4 * 2);
        sess->lmhead_part_idxs = alloc((size_t)LMHEAD_N_TG_S * 4 * 2);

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
    /* Optional bind — returns null QieWeightRef if tensor absent */
    auto bind_opt = [&](const std::string& name) -> QieWeightRef {
        if (!tensors.find(name)) return QieWeightRef{};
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

        /* Q8 detection: lm_head.scales present means quantized model */
        sess->is_q8 = (tensors.find("lm_head.scales") != nullptr);
        if (sess->is_q8) {
            sess->lm_head_q_w      = bind("lm_head.weight");
            sess->lm_head_q_scales = bind("lm_head.scales");
            sess->lm_head_q_biases = bind("lm_head.biases");
            for (int qi = 0; qi < NUM_LAYERS; ++qi) {
                std::string qp = "model.language_model.layers." + std::to_string(qi) + ".";
                auto& lw = sess->layer_w[qi];
                lw.gate_proj_sc = bind_opt(qp + "mlp.gate_proj.scales");
                lw.gate_proj_bi = bind_opt(qp + "mlp.gate_proj.biases");
                lw.up_proj_sc   = bind_opt(qp + "mlp.up_proj.scales");
                lw.up_proj_bi   = bind_opt(qp + "mlp.up_proj.biases");
                lw.down_proj_sc = bind_opt(qp + "mlp.down_proj.scales");
                lw.down_proj_bi = bind_opt(qp + "mlp.down_proj.biases");
                if (!LAYER_IS_ATTN[qi]) {
                    std::string gq = qp + "linear_attn.";
                    lw.in_proj_qkv_sc = bind_opt(gq + "in_proj_qkv.scales");
                    lw.in_proj_qkv_bi = bind_opt(gq + "in_proj_qkv.biases");
                    lw.in_proj_z_sc   = bind_opt(gq + "in_proj_z.scales");
                    lw.in_proj_z_bi   = bind_opt(gq + "in_proj_z.biases");
                    lw.in_proj_b_sc   = bind_opt(gq + "in_proj_b.scales");
                    lw.in_proj_b_bi   = bind_opt(gq + "in_proj_b.biases");
                    lw.out_proj_sc    = bind_opt(gq + "out_proj.scales");
                    lw.out_proj_bi    = bind_opt(gq + "out_proj.biases");
                } else {
                    std::string aq = qp + "self_attn.";
                    lw.q_proj_sc = bind_opt(aq + "q_proj.scales");
                    lw.q_proj_bi = bind_opt(aq + "q_proj.biases");
                    lw.k_proj_sc = bind_opt(aq + "k_proj.scales");
                    lw.k_proj_bi = bind_opt(aq + "k_proj.biases");
                    lw.v_proj_sc = bind_opt(aq + "v_proj.scales");
                    lw.v_proj_bi = bind_opt(aq + "v_proj.biases");
                    lw.o_proj_sc = bind_opt(aq + "o_proj.scales");
                    lw.o_proj_bi = bind_opt(aq + "o_proj.biases");
                }
            }
        }

        for (auto& b : all_copies)
            sess->conv_w_fp32.push_back(std::move(b));

    } catch (const std::exception& e) {
        out_error = e.what();
        return QIE_ERR_IO;
    }

    /* Runtime path switch: QIE_FAST=0 → v0, anything else (default) → fast */
    sess->use_fast_path = !(fast_env_e && fast_env_e[0] == '0');

    /* Prefill GEMM mode: QIE_PREFILL_GEMM=fp32|split|bf16 (default: split) */
    {
        const char* pg_env = std::getenv("QIE_PREFILL_GEMM");
        if (pg_env && std::string(pg_env) == "bf16")
            sess->prefill_gemm_mode = 2;
        else if (pg_env && std::string(pg_env) == "fp32")
            sess->prefill_gemm_mode = 0;
        else
            sess->prefill_gemm_mode = 1; /* split (gemms_bf16x2) — default */
    }

    /* Always allocate extra buffers needed for MTP / verify rollback */
    {
        std::string ae3;
        auto alloc3 = [&](size_t bytes) -> std::unique_ptr<QIEBuffer> {
            auto b = QIEBuffer::create_shared(device, bytes, ae3);
            if (!b) throw std::runtime_error("alloc " + std::to_string(bytes) + ": " + ae3);
            return b;
        };
        try {
            sess->backbone_h_norm  = alloc3((size_t)D * 4);
            sess->backbone_h1_norm = alloc3((size_t)D * 4);
            sess->gdn_step_states  = alloc3((size_t)18 * GDN_H * GDN_DK * GDN_DV * 4);
            sess->gdn_step_conv    = alloc3((size_t)18 * CONV_C * 3 * 4);
            sess->argmax1_buf      = alloc3(4);
        } catch (const std::exception& e) {
            out_error = e.what(); return QIE_ERR_OOM;
        }
    }

    /* MTP: load weights + alloc MTP-specific buffers */
    const char* mtp_env = std::getenv("QIE_MTP");
    sess->mtp_enabled = (mtp_env && mtp_env[0] == '1');
    if (sess->mtp_enabled) {
        /* Actual MTP tensor names: "mtp.xxx" (no model. prefix) */
        const std::string mp = "mtp.";
        const std::string ml = "mtp.layers.0.";
        const QIETensorInfo* probe = tensors.find(mp + "pre_fc_norm_embedding.weight");
        if (!probe) {
            /* Weights absent — disable MTP silently */
            sess->mtp_enabled = false;
        } else {
            std::string ae4;
            auto alloc4 = [&](size_t bytes) -> std::unique_ptr<QIEBuffer> {
                auto b = QIEBuffer::create_shared(device, bytes, ae4);
                if (!b) throw std::runtime_error("alloc " + std::to_string(bytes) + ": " + ae4);
                return b;
            };
            size_t kv_elem = sess->kv_bf16 ? 2u : 4u;
            try {
                sess->mtp_kv_cache_k = alloc4((size_t)Hk * kv_capacity * hd * kv_elem);
                sess->mtp_kv_cache_v = alloc4((size_t)Hk * kv_capacity * hd * kv_elem);
                sess->mtp_cat_buf    = alloc4((size_t)2 * D * 4);
                /* mtp_qkv_buf: Hq*hd*2 (q with gate) + Hk*hd (k) + Hk*hd (v) */
                sess->mtp_qkv_buf    = alloc4((size_t)(Hq*hd*2 + Hk*hd*2) * 4);
                sess->mtp_argmax_buf = alloc4(4);
            } catch (const std::exception& e) {
                out_error = e.what(); return QIE_ERR_OOM;
            }

            std::vector<std::unique_ptr<QIEBuffer>> mtp_copies;
            auto bind_mtp = [&](const std::string& name) -> QieWeightRef {
                return bind_tensor(st_buf_ptr, data_start, tensors, name, device, mtp_copies);
            };
            try {
                sess->mtp_w.pre_fc_norm_e_w = bind_mtp(mp + "pre_fc_norm_embedding.weight");
                sess->mtp_w.pre_fc_norm_h_w = bind_mtp(mp + "pre_fc_norm_hidden.weight");
                sess->mtp_w.fc_w            = bind_mtp(mp + "fc.weight");
                sess->mtp_w.input_ln_w      = bind_mtp(ml + "input_layernorm.weight");
                sess->mtp_w.q_proj_w        = bind_mtp(ml + "self_attn.q_proj.weight");
                sess->mtp_w.k_proj_w        = bind_mtp(ml + "self_attn.k_proj.weight");
                sess->mtp_w.v_proj_w        = bind_mtp(ml + "self_attn.v_proj.weight");
                sess->mtp_w.q_norm_w        = bind_mtp(ml + "self_attn.q_norm.weight");
                sess->mtp_w.k_norm_w        = bind_mtp(ml + "self_attn.k_norm.weight");
                sess->mtp_w.o_proj_w        = bind_mtp(ml + "self_attn.o_proj.weight");
                sess->mtp_w.gate_proj_w     = bind_mtp(ml + "mlp.gate_proj.weight");
                sess->mtp_w.up_proj_w       = bind_mtp(ml + "mlp.up_proj.weight");
                sess->mtp_w.down_proj_w     = bind_mtp(ml + "mlp.down_proj.weight");
                sess->mtp_w.post_attn_ln_w  = bind_mtp(ml + "post_attention_layernorm.weight");
                sess->mtp_w.norm_w          = bind_mtp(mp + "norm.weight");
                sess->mtp_w.loaded          = true;
                /* MTP q8 scales/biases (optional) */
                auto bind_mtp_opt = [&](const std::string& name) -> QieWeightRef {
                    if (!tensors.find(name)) return QieWeightRef{};
                    return bind_tensor(st_buf_ptr, data_start, tensors, name, device, mtp_copies);
                };
                if (sess->is_q8) {
                    sess->mtp_w.fc_sc        = bind_mtp_opt(mp + "fc.scales");
                    sess->mtp_w.fc_bi        = bind_mtp_opt(mp + "fc.biases");
                    sess->mtp_w.q_proj_sc    = bind_mtp_opt(ml + "self_attn.q_proj.scales");
                    sess->mtp_w.q_proj_bi    = bind_mtp_opt(ml + "self_attn.q_proj.biases");
                    sess->mtp_w.k_proj_sc    = bind_mtp_opt(ml + "self_attn.k_proj.scales");
                    sess->mtp_w.k_proj_bi    = bind_mtp_opt(ml + "self_attn.k_proj.biases");
                    sess->mtp_w.v_proj_sc    = bind_mtp_opt(ml + "self_attn.v_proj.scales");
                    sess->mtp_w.v_proj_bi    = bind_mtp_opt(ml + "self_attn.v_proj.biases");
                    sess->mtp_w.o_proj_sc    = bind_mtp_opt(ml + "self_attn.o_proj.scales");
                    sess->mtp_w.o_proj_bi    = bind_mtp_opt(ml + "self_attn.o_proj.biases");
                    sess->mtp_w.gate_proj_sc = bind_mtp_opt(ml + "mlp.gate_proj.scales");
                    sess->mtp_w.gate_proj_bi = bind_mtp_opt(ml + "mlp.gate_proj.biases");
                    sess->mtp_w.up_proj_sc   = bind_mtp_opt(ml + "mlp.up_proj.scales");
                    sess->mtp_w.up_proj_bi   = bind_mtp_opt(ml + "mlp.up_proj.biases");
                    sess->mtp_w.down_proj_sc = bind_mtp_opt(ml + "mlp.down_proj.scales");
                    sess->mtp_w.down_proj_bi = bind_mtp_opt(ml + "mlp.down_proj.biases");
                }
                for (auto& b : mtp_copies)
                    sess->conv_w_fp32.push_back(std::move(b));
            } catch (const std::exception& e) {
                out_error = e.what(); return QIE_ERR_IO;
            }
        }
    }

    out_session = std::move(sess);
    return QIE_OK;
}
