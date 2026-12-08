#include "../include/qie.h"
#include "metal/Device.h"
#include "metal/KernelRegistry.h"
#include "metal/Buffer.h"
#include "model/safetensors.h"
#include "model/model_descriptor.h"
#include "model/qwen35.h"
#include <string>
#include <filesystem>

/* ------------------------------------------------------------------ */
/*  Status string                                                       */
/* ------------------------------------------------------------------ */

const char* qie_status_string(qie_status s) {
    switch (s) {
        case QIE_OK:                        return "OK";
        case QIE_ERR_INVALID_ARG:           return "Invalid argument";
        case QIE_ERR_NO_DEVICE:             return "No Metal device";
        case QIE_ERR_NO_KERNEL:             return "Kernel not found";
        case QIE_ERR_COMPILE_FAILED:        return "Shader compile failed";
        case QIE_ERR_COMMAND_BUFFER_FAILED: return "Command buffer failed";
        case QIE_ERR_IO:                    return "I/O error";
        case QIE_ERR_PARSE:                 return "Parse error";
        case QIE_ERR_UNSUPPORTED:           return "Unsupported operation";
        case QIE_ERR_OOM:                   return "Out of memory";
        case QIE_ERR_INTERNAL:              return "Internal error";
    }
    return "Unknown status";
}

/* ------------------------------------------------------------------ */
/*  Context                                                             */
/* ------------------------------------------------------------------ */

struct qie_context_ {
    std::unique_ptr<QIEDevice> device;
};

qie_status qie_context_create(qie_context_t* out_ctx) {
    if (!out_ctx) { return QIE_ERR_INVALID_ARG; }
    auto ctx = new (std::nothrow) qie_context_;
    if (!ctx) { return QIE_ERR_OOM; }
    std::string err;
    ctx->device = QIEDevice::create(err);
    if (!ctx->device) {
        delete ctx;
        return QIE_ERR_NO_DEVICE;
    }
    *out_ctx = ctx;
    return QIE_OK;
}

void qie_context_destroy(qie_context_t ctx) {
    delete ctx;
}

/* ------------------------------------------------------------------ */
/*  Model                                                               */
/* ------------------------------------------------------------------ */

struct qie_model_ {
    qie_context_t                    context;    /* non-owning */
    std::unique_ptr<ModelDescriptor> descriptor;
    std::unique_ptr<QIESafeTensors>  tensors;
    std::unique_ptr<QIEKernelRegistry> registry;
    /* shared MTLBuffer over the safetensors mmap (Metal no-copy) */
    std::unique_ptr<QIEBuffer>       st_buf;
};

qie_status qie_model_open(qie_context_t ctx,
                           const char*   model_dir,
                           qie_model_t*  out_model) {
    if (!ctx || !model_dir || !out_model) { return QIE_ERR_INVALID_ARG; }

    std::filesystem::path dir(model_dir);
    std::string err;

    /* Parse config.json */
    auto cfg_path = (dir / "config.json").string();
    auto desc = ModelDescriptor::from_file(cfg_path, err);
    if (!desc) { return QIE_ERR_PARSE; }

    /* Find the safetensors file */
    std::string st_path;
    for (auto& entry : std::filesystem::directory_iterator(dir)) {
        auto p = entry.path();
        if (p.extension() == ".safetensors") {
            st_path = p.string();
            break;
        }
    }
    if (st_path.empty()) { return QIE_ERR_IO; }

    void* dev_ptr = ctx->device ? ctx->device->mtl_device_ptr() : nullptr;
    auto st = QIESafeTensors::open(st_path, err, dev_ptr);
    if (!st) { return QIE_ERR_IO; }

    auto model       = new (std::nothrow) qie_model_;
    if (!model)      { return QIE_ERR_OOM; }
    model->context   = ctx;
    model->descriptor= std::move(desc);
    model->tensors   = std::move(st);
    *out_model       = model;
    return QIE_OK;
}

void qie_model_close(qie_model_t model) {
    delete model;
}

/* ------------------------------------------------------------------ */
/*  Session                                                             */
/* ------------------------------------------------------------------ */

struct qie_session_ {
    std::unique_ptr<QIEKernelRegistry> registry;  /* owned */
    std::unique_ptr<QieSession>        session;
    qie_model_t                        model;     /* non-owning */
};

qie_status qie_session_create(qie_model_t model,
                               const char* metallib_path,
                               int         max_prefill_T,
                               int         kv_capacity,
                               qie_session_t* out_session) {
    if (!model || !out_session) return QIE_ERR_INVALID_ARG;
    if (max_prefill_T <= 0 || kv_capacity <= 0) return QIE_ERR_INVALID_ARG;

    QIEDevice* dev = model->context->device.get();
    std::string err;

    /* Resolve metallib path */
    std::string ml_path;
    if (metallib_path && metallib_path[0]) {
        ml_path = metallib_path;
    } else {
        /* Look next to the executable */
        ml_path = "qie.metallib";
    }

    auto sess_obj = new (std::nothrow) qie_session_;
    if (!sess_obj) return QIE_ERR_OOM;

    sess_obj->registry = QIEKernelRegistry::create(dev, ml_path, err);
    if (!sess_obj->registry) {
        delete sess_obj;
        return QIE_ERR_COMPILE_FAILED;
    }
    sess_obj->model = model;

    /* Build the no-copy MTLBuffer over the safetensors mmap if not cached */
    QIEBuffer* st_buf = model->st_buf.get();
    if (!st_buf) {
        void* mmap_base = model->tensors->mmap_ptr();
        size_t mmap_sz  = model->tensors->mmap_size();
        model->st_buf = QIEBuffer::create_no_copy(dev, mmap_base, mmap_sz, err);
        if (!model->st_buf) { delete sess_obj; return QIE_ERR_OOM; }
        st_buf = model->st_buf.get();
    }

    qie_status s = qie_session_alloc(
        dev, sess_obj->registry.get(),
        *model->tensors, st_buf,
        model->tensors->data_start_offset(),
        max_prefill_T, kv_capacity,
        err, sess_obj->session);

    if (s != QIE_OK) { delete sess_obj; return s; }

    *out_session = sess_obj;
    return QIE_OK;
}

void qie_session_destroy(qie_session_t session) {
    delete session;
}

qie_status qie_session_prefill(qie_session_t session,
                                const int32_t* ids, int n,
                                float* out_logits,
                                int chunk_size) {
    if (!session) return QIE_ERR_INVALID_ARG;
    return session->session->prefill(ids, n, out_logits, chunk_size);
}

qie_status qie_session_decode(qie_session_t session,
                               int32_t id,
                               float* out_logits) {
    if (!session) return QIE_ERR_INVALID_ARG;
    return session->session->decode(id, out_logits);
}

qie_status qie_session_argmax(qie_session_t session, int32_t* out_id) {
    if (!session || !out_id) return QIE_ERR_INVALID_ARG;
    const uint32_t* p = static_cast<const uint32_t*>(
        session->session->argmax_buf->contents());
    *out_id = static_cast<int32_t>(*p);
    return QIE_OK;
}

qie_status qie_session_reset(qie_session_t session) {
    if (!session) return QIE_ERR_INVALID_ARG;
    return session->session->reset();
}

/* ------------------------------------------------------------------ */
/*  Model info                                                          */
/* ------------------------------------------------------------------ */

qie_status qie_model_info(qie_model_t model, qie_model_info_t* out_info) {
    if (!model || !out_info) { return QIE_ERR_INVALID_ARG; }
    out_info->num_layers   = model->descriptor->text.num_hidden_layers;
    out_info->hidden_size  = model->descriptor->text.hidden_size;
    out_info->vocab_size   = model->descriptor->text.vocab_size;
    out_info->tensor_count = static_cast<int>(model->tensors->tensors().size());
    out_info->bytes_mapped = model->tensors->mmap_size();
    return QIE_OK;
}
