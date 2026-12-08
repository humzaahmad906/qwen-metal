#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QIE_ABI_VERSION_MAJOR 0
#define QIE_ABI_VERSION_MINOR 2

typedef enum qie_status {
    QIE_OK                        = 0,
    QIE_ERR_INVALID_ARG           = 1,
    QIE_ERR_NO_DEVICE             = 2,
    QIE_ERR_NO_KERNEL             = 3,
    QIE_ERR_COMPILE_FAILED        = 4,
    QIE_ERR_COMMAND_BUFFER_FAILED = 5,
    QIE_ERR_IO                    = 6,
    QIE_ERR_PARSE                 = 7,
    QIE_ERR_UNSUPPORTED           = 8,
    QIE_ERR_OOM                   = 9,
    QIE_ERR_INTERNAL              = 10,
} qie_status;

const char* qie_status_string(qie_status s);

/* Opaque handles */
typedef struct qie_context_* qie_context_t;
typedef struct qie_model_*   qie_model_t;

qie_status qie_context_create(qie_context_t* out_ctx);
void       qie_context_destroy(qie_context_t ctx);

qie_status qie_model_open(qie_context_t ctx,
                           const char*   model_dir,
                           qie_model_t*  out_model);
void       qie_model_close(qie_model_t model);

typedef struct {
    int    num_layers;
    int    hidden_size;
    int    vocab_size;
    int    tensor_count;
    size_t bytes_mapped;
} qie_model_info_t;

qie_status qie_model_info(qie_model_t model, qie_model_info_t* out_info);

/* ------------------------------------------------------------------ */
/*  Session v0.2                                                        */
/* ------------------------------------------------------------------ */

typedef struct qie_session_* qie_session_t;

/*
 * qie_session_create — allocate a Qwen3.5 inference session.
 *   model         : open model (must outlive the session)
 *   metallib_path : path to qie.metallib (NULL → next to this binary)
 *   max_prefill_T : activation arena length (tokens)
 *   kv_capacity   : maximum tokens the KV cache can hold
 *   out_session   : written on success
 */
qie_status qie_session_create(qie_model_t    model,
                               const char*    metallib_path,
                               int            max_prefill_T,
                               int            kv_capacity,
                               qie_session_t* out_session);

void qie_session_destroy(qie_session_t session);

/*
 * qie_session_prefill — process n tokens; writes last-token logits to out_logits.
 *   ids        : [n] int32 token ids
 *   n          : number of tokens (must fit in max_prefill_T)
 *   out_logits : [vocab_size] fp32; may be NULL
 *   chunk_size : chunked prefill size (0 = no chunking)
 */
qie_status qie_session_prefill(qie_session_t session,
                                const int32_t* ids, int n,
                                float* out_logits,
                                int chunk_size);

/*
 * qie_session_decode — decode one token; equivalent to prefill(&id, 1, ..., 0).
 *   out_logits : [vocab_size] fp32; may be NULL
 */
qie_status qie_session_decode(qie_session_t session,
                               int32_t id,
                               float* out_logits);

/*
 * qie_session_argmax — read the last GPU-computed argmax token id.
 *   out_id : written on success
 */
qie_status qie_session_argmax(qie_session_t session, int32_t* out_id);

/* qie_session_reset — clear KV cache and GDN state; re-enables fresh prefill. */
qie_status qie_session_reset(qie_session_t session);

#ifdef __cplusplus
}
#endif
