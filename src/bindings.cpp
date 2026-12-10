#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/optional.h>
#include <TargetConditionals.h>

/* Platform-specific default prefill chunk size.
 * 2048 on macOS (high unified memory, large activation arena benefits throughput).
 * 512  on iOS  (tighter memory budget). */
#if TARGET_OS_IPHONE
static constexpr int DEFAULT_PREFILL_T = 512;
#else
static constexpr int DEFAULT_PREFILL_T = 2048;
#endif

#include "metal/Device.h"
#include "metal/KernelRegistry.h"
#include "metal/Stream.h"
#include "metal/Buffer.h"
#include "metal/CommandBuffer.h"
#include "model/safetensors.h"
#include "model/model_descriptor.h"
#include "model/qwen35.h"
#include "../include/qie.h"

#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <filesystem>

namespace nb = nanobind;
using namespace nb::literals;

/* ------------------------------------------------------------------ */
/*  Helpers                                                             */
/* ------------------------------------------------------------------ */

/* Extract metallib path: if None, look next to this .so file. */
static std::string resolve_metallib_path(nb::object path_obj) {
    if (!path_obj.is_none()) {
        return nb::cast<std::string>(path_obj);
    }
    /* Locate qie.metallib next to the _qie extension module. */
    nb::module_ this_mod = nb::module_::import_("_qie");
    nb::object  file_obj = this_mod.attr("__file__");
    std::string so_path  = nb::cast<std::string>(file_obj);
    /* Get directory of the .so */
    std::filesystem::path so_dir = std::filesystem::path(so_path).parent_path();
    return (so_dir / "qie.metallib").string();
}

/* Build a list of QIEConstantDescriptor from a Python dict[int, int|float|bool]. */
static std::vector<QIEConstantDescriptor>
parse_constants(nb::dict constants_dict) {
    std::vector<QIEConstantDescriptor> out;
    for (auto [k, v] : constants_dict) {
        uint32_t idx = nb::cast<uint32_t>(k);
        /* Check bool first (nb::bool_ is a subtype of nb::int_). */
        if (nb::isinstance<nb::bool_>(v)) {
            out.push_back(QIEConstantDescriptor::from_bool(idx, nb::cast<bool>(v)));
        } else if (nb::isinstance<nb::float_>(v)) {
            out.push_back(QIEConstantDescriptor::from_float32(idx, nb::cast<float>(v)));
        } else if (nb::isinstance<nb::int_>(v)) {
            out.push_back(QIEConstantDescriptor::from_int32(idx, nb::cast<int32_t>(v)));
        }
    }
    return out;
}

/* ------------------------------------------------------------------ */
/*  PyDevice: wraps Device + KernelRegistry + Stream                   */
/* ------------------------------------------------------------------ */

struct PyDevice {
    std::unique_ptr<QIEDevice>         device;
    std::unique_ptr<QIEKernelRegistry> registry;
    std::unique_ptr<QIEStream>         stream;

    explicit PyDevice(nb::object metallib_path_obj) {
        std::string ml_path = resolve_metallib_path(metallib_path_obj);
        std::string err;

        device = QIEDevice::create(err);
        if (!device) {
            throw std::runtime_error("QIEDevice::create failed: " + err);
        }

        registry = QIEKernelRegistry::create(device.get(), ml_path, err);
        if (!registry) {
            throw std::runtime_error("KernelRegistry::create failed: " + err);
        }

        stream = QIEStream::create(device.get(), err);
        if (!stream) {
            throw std::runtime_error("QIEStream::create failed: " + err);
        }
    }

    const std::string& name() const { return device->name(); }
    uint64_t recommended_working_set() const {
        return device->recommended_working_set_size();
    }

    double dispatch_impl(const std::string&                 kernel_name,
                         nb::list                           buf_list,
                         nb::tuple                          grid_tup,
                         nb::tuple                          tg_tup,
                         nb::dict                           constants_dict,
                         nb::list                           tg_mem_list,
                         nb::object                         outputs_obj,
                         bool                               dispatch_threadgroups) {
        /* ---- Build buffer refs (keep numpy arrays alive in scope). ---- */
        using NpArr = nb::ndarray<nb::numpy, nb::c_contig>;
        std::vector<NpArr>         np_arrays;
        std::vector<QIEBufferRef>  buf_refs;

        for (size_t i = 0; i < buf_list.size(); ++i) {
            NpArr arr = nb::cast<NpArr>(buf_list[i]);
            QIEBufferRef ref{};
            ref.data      = arr.data();
            ref.byte_size = arr.nbytes();
            np_arrays.push_back(arr);
            buf_refs.push_back(ref);
        }

        /* ---- Parse grid / threadgroup. ---- */
        uint32_t grid[3] = {1, 1, 1};
        uint32_t tg[3]   = {1, 1, 1};
        for (size_t i = 0; i < 3 && i < grid_tup.size(); ++i) {
            grid[i] = nb::cast<uint32_t>(grid_tup[i]);
        }
        for (size_t i = 0; i < 3 && i < tg_tup.size(); ++i) {
            tg[i] = nb::cast<uint32_t>(tg_tup[i]);
        }

        /* ---- Parse constants. ---- */
        auto constants = parse_constants(constants_dict);

        /* ---- Threadgroup memory sizes. ---- */
        std::vector<size_t> tg_mem;
        for (size_t i = 0; i < tg_mem_list.size(); ++i) {
            tg_mem.push_back(nb::cast<size_t>(tg_mem_list[i]));
        }

        /* ---- Parse output indices. ---- */
        std::vector<int> output_indices;
        if (!outputs_obj.is_none()) {
            nb::list out_list = nb::cast<nb::list>(outputs_obj);
            for (size_t i = 0; i < out_list.size(); ++i) {
                output_indices.push_back(nb::cast<int>(out_list[i]));
            }
        }
        /* empty output_indices → copy ALL (handled in Stream) */

        /* ---- Get pipeline. ---- */
        std::string err;
        void* pipeline = registry->get_pipeline(kernel_name, constants, err);
        if (!pipeline) {
            throw std::runtime_error("Kernel pipeline error: " + err);
        }

        /* ---- Dispatch. ---- */
        QIEDispatchResult res = stream->dispatch(pipeline, buf_refs,
                                                  grid, tg,
                                                  tg_mem, output_indices,
                                                  dispatch_threadgroups);
        if (!res.ok) {
            throw std::runtime_error("Dispatch failed: " + res.error);
        }

        /* ---- Copy outputs back into the numpy arrays. ---- */
        bool copy_all = output_indices.empty();
        for (size_t i = 0; i < np_arrays.size(); ++i) {
            bool do_copy = copy_all;
            if (!copy_all) {
                for (int idx : output_indices) {
                    if (idx >= 0 && static_cast<size_t>(idx) == i) {
                        do_copy = true;
                        break;
                    }
                }
            }
            if (do_copy) {
                memcpy(np_arrays[i].data(), buf_refs[i].data, buf_refs[i].byte_size);
            }
        }

        return res.gpu_ms;
    }
};

/* ------------------------------------------------------------------ */
/*  PySafeTensors: wraps QIESafeTensors                                */
/* ------------------------------------------------------------------ */

struct PySafeTensors {
    std::unique_ptr<QIESafeTensors> st;

    explicit PySafeTensors(const std::string& path) {
        std::string err;
        st = QIESafeTensors::open(path, err, nullptr);
        if (!st) {
            throw std::runtime_error("Cannot open safetensors file '" + path + "': " + err);
        }
    }

    nb::list names() const {
        nb::list out;
        for (auto& t : st->tensors()) {
            out.append(t.name);
        }
        return out;
    }

    nb::tuple info(const std::string& name) const {
        const QIETensorInfo* ti = st->find(name);
        if (!ti) {
            throw std::runtime_error("Tensor '" + name + "' not found");
        }
        nb::list shape_list;
        for (auto d : ti->shape) { shape_list.append(d); }
        return nb::make_tuple(ti->dtype, shape_list,
                               static_cast<uint64_t>(ti->data_offset));
    }

    nb::object numpy(const std::string& name) const {
        const QIETensorInfo* ti = st->find(name);
        if (!ti) {
            throw std::runtime_error("Tensor '" + name + "' not found");
        }

        const uint8_t* base = static_cast<const uint8_t*>(st->mmap_ptr())
                              + st->data_start_offset()
                              + ti->data_offset;
        size_t byte_count = static_cast<size_t>(ti->data_end - ti->data_offset);

        /* Map safetensors dtype to numpy dtype string.
         * BF16 and F16 are returned as uint16 (raw bit patterns) since numpy
         * has no native bfloat16 dtype.                                        */
        std::string np_dtype;
        const std::string& dt = ti->dtype;
        if      (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") { np_dtype = "uint16";  }
        else if (dt == "F32")                                                 { np_dtype = "float32"; }
        else if (dt == "F64")                                                 { np_dtype = "float64"; }
        else if (dt == "I32")                                                 { np_dtype = "int32";   }
        else if (dt == "I64")                                                 { np_dtype = "int64";   }
        else if (dt == "I8")                                                  { np_dtype = "int8";    }
        else if (dt == "U8")                                                  { np_dtype = "uint8";   }
        else if (dt == "I1")                                                  { np_dtype = "bool";    }
        else                                                                  { np_dtype = "uint8";   }

        /* Copy the raw bytes, then use numpy.frombuffer to interpret them. */
        nb::module_ np = nb::module_::import_("numpy");
        /* Pass raw data as bytes and let numpy handle dtype/shape. */
        nb::bytes raw_bytes(reinterpret_cast<const char*>(base), byte_count);
        nb::object arr = np.attr("frombuffer")(raw_bytes, np_dtype);

        /* Reshape to the tensor's shape if non-scalar. */
        if (!ti->shape.empty()) {
            nb::list shp;
            for (auto d : ti->shape) { shp.append(d); }
            arr = arr.attr("reshape")(shp);
        }

        return arr;
    }
};

/* ------------------------------------------------------------------ */
/*  PyModel: wraps qie_model_t                                         */
/* ------------------------------------------------------------------ */

struct PyModel {
    qie_context_t ctx   = nullptr;
    qie_model_t   model = nullptr;

    explicit PyModel(const std::string& model_dir) {
        std::string err;
        qie_status s = qie_context_create(&ctx);
        if (s != QIE_OK) {
            throw std::runtime_error(std::string("qie_context_create: ") + qie_status_string(s));
        }
        s = qie_model_open(ctx, model_dir.c_str(), &model);
        if (s != QIE_OK) {
            qie_context_destroy(ctx);
            throw std::runtime_error(std::string("qie_model_open: ") + qie_status_string(s));
        }
    }

    ~PyModel() {
        qie_model_close(model);
        qie_context_destroy(ctx);
    }

    nb::dict info() const {
        qie_model_info_t mi{};
        qie_model_info(model, &mi);
        nb::dict d;
        d["num_layers"]   = mi.num_layers;
        d["hidden_size"]  = mi.hidden_size;
        d["vocab_size"]   = mi.vocab_size;
        d["tensor_count"] = mi.tensor_count;
        d["bytes_mapped"] = static_cast<uint64_t>(mi.bytes_mapped);
        return d;
    }
};

/* ------------------------------------------------------------------ */
/*  PySession: wraps QieSession for Qwen3.5 inference                  */
/* ------------------------------------------------------------------ */

struct PySession {
    std::unique_ptr<QIEDevice>         device;
    std::unique_ptr<QIEKernelRegistry> registry;
    /* no-copy MTLBuffer over the safetensors mmap */
    std::unique_ptr<QIEBuffer>         st_buf;
    /* keep SafeTensors alive (holds the mmap fd) */
    std::unique_ptr<QIESafeTensors>    tensors;
    std::unique_ptr<QieSession>        session;

    PySession(const std::string& model_dir,
              nb::object metallib_path_obj,
              int max_prefill_T,
              int kv_capacity,
              nb::object use_fast_obj) {
        std::string ml_path = resolve_metallib_path(metallib_path_obj);
        std::string err;

        device = QIEDevice::create(err);
        if (!device) throw std::runtime_error("QIEDevice: " + err);

        registry = QIEKernelRegistry::create(device.get(), ml_path, err);
        if (!registry) throw std::runtime_error("KernelRegistry: " + err);

        /* Locate safetensors file */
        std::filesystem::path dir(model_dir);
        std::string st_path;
        for (auto& entry : std::filesystem::directory_iterator(dir)) {
            if (entry.path().extension() == ".safetensors") {
                st_path = entry.path().string();
                break;
            }
        }
        if (st_path.empty())
            throw std::runtime_error("No .safetensors file in: " + model_dir);

        tensors = QIESafeTensors::open(st_path, err, device->mtl_device_ptr());
        if (!tensors) throw std::runtime_error("SafeTensors open: " + err);

        /* No-copy MTLBuffer over the mmap */
        st_buf = QIEBuffer::create_no_copy(device.get(),
                                           tensors->mmap_ptr(),
                                           tensors->mmap_size(), err);
        if (!st_buf) throw std::runtime_error("st_buf no-copy: " + err);

        qie_status s = qie_session_alloc(
            device.get(), registry.get(),
            *tensors, st_buf.get(),
            tensors->data_start_offset(),
            max_prefill_T, kv_capacity,
            err, session);
        if (s != QIE_OK)
            throw std::runtime_error("qie_session_alloc: " + err);

        /* Override use_fast_path if caller specified explicitly */
        if (!use_fast_obj.is_none()) {
            session->use_fast_path = nb::cast<bool>(use_fast_obj);
        }
    }

    nb::object prefill(nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                       int chunk_size = 0) {
        int n = static_cast<int>(ids.shape(0));
        std::vector<float> logits((size_t)248320);
        qie_status s = session->prefill(
            static_cast<const int32_t*>(ids.data()), n,
            logits.data(), chunk_size);
        if (s != QIE_OK)
            throw std::runtime_error(std::string("prefill: ") + qie_status_string(s));
        nb::module_ np = nb::module_::import_("numpy");
        nb::bytes raw(reinterpret_cast<const char*>(logits.data()),
                      logits.size() * sizeof(float));
        return np.attr("frombuffer")(raw, "float32").attr("copy")();
    }

    nb::object decode(int32_t id) {
        std::vector<float> logits((size_t)248320);
        qie_status s = session->decode(id, logits.data());
        if (s != QIE_OK)
            throw std::runtime_error(std::string("decode: ") + qie_status_string(s));
        nb::module_ np = nb::module_::import_("numpy");
        nb::bytes raw(reinterpret_cast<const char*>(logits.data()),
                      logits.size() * sizeof(float));
        return np.attr("frombuffer")(raw, "float32").attr("copy")();
    }

    nb::object greedy(nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                      int max_new_tokens,
                      int chunk_size = 0) {
        int n = static_cast<int>(ids.shape(0));
        std::vector<int32_t> generated;
        generated.reserve((size_t)max_new_tokens);

        /* Prefill */
        qie_status s = session->prefill(
            static_cast<const int32_t*>(ids.data()), n,
            nullptr, chunk_size);
        if (s != QIE_OK)
            throw std::runtime_error(std::string("greedy prefill: ") + qie_status_string(s));

        /* Read first token */
        const uint32_t* am = static_cast<const uint32_t*>(session->argmax_buf->contents());
        int32_t tok = static_cast<int32_t>(*am);
        generated.push_back(tok);

        /* Decode loop */
        for (int i = 1; i < max_new_tokens; ++i) {
            s = session->decode(tok, nullptr);
            if (s != QIE_OK)
                throw std::runtime_error(std::string("greedy decode: ") + qie_status_string(s));
            tok = static_cast<int32_t>(*am);
            generated.push_back(tok);
        }

        nb::module_ np = nb::module_::import_("numpy");
        nb::bytes raw(reinterpret_cast<const char*>(generated.data()),
                      generated.size() * sizeof(int32_t));
        return np.attr("frombuffer")(raw, "int32").attr("copy")();
    }

    nb::list capture_hidden_states(
            nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
            int chunk_size = 0) {
        session->capture_hidden = true;
        int n = static_cast<int>(ids.shape(0));
        qie_status s = session->prefill(
            static_cast<const int32_t*>(ids.data()), n,
            nullptr, chunk_size);
        session->capture_hidden = false;
        if (s != QIE_OK)
            throw std::runtime_error(std::string("capture_hidden: ") + qie_status_string(s));

        nb::module_ np = nb::module_::import_("numpy");
        nb::list out;
        for (auto& slot : session->captured_states) {
            nb::bytes raw(reinterpret_cast<const char*>(slot.data()),
                          slot.size() * sizeof(float));
            out.append(np.attr("frombuffer")(raw, "float32").attr("copy")());
        }
        return out;
    }

    void reset() { session->reset(); }

    /* Temporary debug: read gdn_out buffer (last-written layer) as float32. */
    nb::object debug_gdn_out() const {
        if (!session->gdn_out)
            throw std::runtime_error("gdn_out not allocated");
        nb::module_ np = nb::module_::import_("numpy");
        nb::bytes raw(reinterpret_cast<const char*>(session->gdn_out->contents()),
                      session->gdn_out->size());
        return np.attr("frombuffer")(raw, "float32").attr("copy")();
    }

    /* Temporary debug: read first n_elem floats of gdn_all_buf. */
    nb::object debug_gdn_all_buf(int n_elem) const {
        if (!session->gdn_all_buf)
            throw std::runtime_error("gdn_all_buf not allocated");
        size_t bytes = static_cast<size_t>(n_elem) * sizeof(float);
        if (bytes > session->gdn_all_buf->size())
            bytes = session->gdn_all_buf->size();
        nb::module_ np = nb::module_::import_("numpy");
        nb::bytes raw(reinterpret_cast<const char*>(session->gdn_all_buf->contents()),
                      bytes);
        return np.attr("frombuffer")(raw, "float32").attr("copy")();
    }

    int  past_tokens()      const { return session->past_tokens; }
    bool kv_bf16()          const { return session->kv_bf16; }
    bool is_q8()            const { return session->is_q8; }
    bool mtp_enabled()      const { return session->mtp_enabled; }
    std::string prefill_gemm() const {
        switch (session->prefill_gemm_mode) {
            case 1:  return "split";
            case 2:  return "bf16";
            default: return "fp32";
        }
    }
    void set_prefill_gemm(const std::string& mode) {
        if (mode == "bf16")       session->prefill_gemm_mode = 2;
        else if (mode == "split") session->prefill_gemm_mode = 1;
        else                      session->prefill_gemm_mode = 0;
    }

    void mtp_reset() { session->mtp_reset(); }

    uint32_t mtp_draft_vocab() const { return session->mtp_draft_vocab; }
    void set_mtp_draft_vocab(uint32_t v) { session->mtp_draft_vocab = v; }

    int spec_step_count()   const { return session->spec_step_count; }
    int spec_accept_count() const { return session->spec_accept_count; }

    /* Adaptive switch counters */
    int  adapt_spec_steps()  const { return session->adapt_spec_steps; }
    int  adapt_plain_steps() const { return session->adapt_plain_steps; }
    float adapt_threshold() const { return session->adapt_threshold; }
    void set_adapt_threshold(float v) { session->adapt_threshold = v; }

    bool profile_mode() const { return session->profile_mode; }
    void set_profile_mode(bool v) {
        session->profile_mode = v;
        if (!v) session->prof_data.clear();
    }
    nb::dict profile_data() const {
        nb::dict d;
        for (auto& kv : session->prof_data) {
            nb::dict entry;
            entry["count"]   = kv.second.count;
            entry["gpu_ms"]  = kv.second.gpu_ms;
            d[kv.first.c_str()] = entry;
        }
        return d;
    }
    void clear_profile_data() { session->prof_data.clear(); }

    std::string dupe_class() const { return session->dupe_class; }
    void set_dupe_class(const std::string& v) { session->dupe_class = v; }

    /* spec_greedy: prefill ids, then run MTP speculative decode for max_new_tokens.
     * Returns int32 numpy array of generated token ids.
     * Falls back to plain greedy if !mtp_enabled.                               */
    nb::object spec_greedy(nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                           int max_new_tokens,
                           int chunk_size = 0) {
        int n = static_cast<int>(ids.shape(0));
        std::vector<int32_t> generated;
        generated.reserve((size_t)max_new_tokens);

        qie_status s = session->prefill(
            static_cast<const int32_t*>(ids.data()), n,
            nullptr, chunk_size);
        if (s != QIE_OK)
            throw std::runtime_error(std::string("spec_greedy prefill: ") + qie_status_string(s));

        const uint32_t* am = static_cast<const uint32_t*>(session->argmax_buf->contents());
        int32_t tok = static_cast<int32_t>(*am);
        generated.push_back(tok);

        if (!session->mtp_enabled || !session->mtp_w.loaded) {
            /* Plain greedy fallback */
            for (int i = 1; i < max_new_tokens; ++i) {
                s = session->decode(tok, nullptr);
                if (s != QIE_OK)
                    throw std::runtime_error(std::string("spec_greedy decode: ") + qie_status_string(s));
                tok = static_cast<int32_t>(*am);
                generated.push_back(tok);
            }
        } else {
            /* Speculative decode loop */
            while (static_cast<int>(generated.size()) < max_new_tokens) {
                int remaining = max_new_tokens - static_cast<int>(generated.size());
                int32_t out_toks[2] = {-1, -1};
                int n_out = 0;
                s = session->spec_step(tok, out_toks, &n_out);
                if (s != QIE_OK)
                    throw std::runtime_error(std::string("spec_greedy spec_step: ") + qie_status_string(s));
                for (int j = 0; j < n_out && static_cast<int>(generated.size()) < max_new_tokens; ++j)
                    generated.push_back(out_toks[j]);
                tok = out_toks[n_out - 1];
                (void)remaining;
            }
        }

        nb::module_ np = nb::module_::import_("numpy");
        nb::bytes raw(reinterpret_cast<const char*>(generated.data()),
                      generated.size() * sizeof(int32_t));
        return np.attr("frombuffer")(raw, "int32").attr("copy")();
    }
};

/* ------------------------------------------------------------------ */
/*  Module definition                                                   */
/* ------------------------------------------------------------------ */

NB_MODULE(_qie, m) {
    m.doc() = "QIE Metal inference engine — dev bindings";

    /* ----- Device ----- */
    nb::class_<PyDevice>(m, "Device")
        .def(nb::init<nb::object>(),
             "metallib_path"_a = nb::none(),
             "Create a Metal device and load the kernel library.\n"
             "If metallib_path is None, auto-locates build/qie.metallib.")
        .def_prop_ro("name",
            [](const PyDevice& d) { return d.name(); })
        .def_prop_ro("recommended_working_set",
            [](const PyDevice& d) { return d.recommended_working_set(); })
        .def("dispatch",
            [](PyDevice& d,
               const std::string& kernel,
               nb::list   buffers,
               nb::tuple  grid,
               nb::tuple  threadgroup,
               nb::dict   constants,
               nb::list   threadgroup_memory,
               nb::object outputs,
               bool       dispatch_threadgroups) -> double {
                return d.dispatch_impl(kernel, buffers, grid, threadgroup,
                                       constants, threadgroup_memory,
                                       outputs, dispatch_threadgroups);
            },
            "kernel"_a,
            "buffers"_a,
            "grid"_a,
            "threadgroup"_a,
            "constants"_a           = nb::dict(),
            "threadgroup_memory"_a  = nb::list(),
            "outputs"_a             = nb::none(),
            "dispatch_threadgroups"_a = false,
            R"(Dispatch a compute kernel and return GPU time in ms.

Parameters
----------
kernel            : function name in qie.metallib
buffers           : list of numpy arrays (contiguous); each bound to buffer index i
grid              : (x,y,z) total threads (or threadgroup count if dispatch_threadgroups)
threadgroup       : (x,y,z) threads per threadgroup
constants         : dict[int, int|float|bool] — Metal function constants by index
threadgroup_memory: list[int] — threadgroup memory sizes in bytes, bound at index i
outputs           : list[int] | None — buffer indices to copy back; None means all
dispatch_threadgroups: use dispatchThreadgroups instead of dispatchThreads
)")
        ;

    /* ----- SafeTensors ----- */
    nb::class_<PySafeTensors>(m, "SafeTensors")
        .def(nb::init<const std::string&>(), "path"_a)
        .def("names", &PySafeTensors::names,
             "Return list of all tensor names (excluding __metadata__).")
        .def("info",  &PySafeTensors::info,  "name"_a,
             "Return (dtype_str, shape_list, data_region_offset) for a tensor.")
        .def("numpy", &PySafeTensors::numpy, "name"_a,
             "Return tensor data as a numpy array.\n"
             "BF16 tensors are returned as uint16 (raw bit patterns).")
        ;

    /* ----- Model ----- */
    nb::class_<PyModel>(m, "Model")
        .def(nb::init<const std::string&>(), "model_dir"_a)
        .def("info", &PyModel::info,
             "Return dict with num_layers, hidden_size, vocab_size, "
             "tensor_count, bytes_mapped.")
        ;

    /* ----- Session ----- */
    nb::class_<PySession>(m, "Session")
        .def(nb::init<const std::string&, nb::object, int, int, nb::object>(),
             "model_dir"_a,
             "metallib_path"_a = nb::none(),
             "max_prefill_T"_a = DEFAULT_PREFILL_T,
             "kv_capacity"_a   = 8192,
             "use_fast"_a      = nb::none(),
             "Create a Qwen3.5 inference session.\n"
             "model_dir      : directory containing config.json + .safetensors\n"
             "metallib_path  : path to qie.metallib; None → auto-locate\n"
             "max_prefill_T  : token arena size; default 2048 on macOS, 512 on iOS\n"
             "kv_capacity    : max total tokens in KV cache")
        .def("prefill",
             [](PySession& s,
                nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                int chunk_size) { return s.prefill(ids, chunk_size); },
             "ids"_a, "chunk_size"_a = 0,
             "Run prefill; returns [vocab_size] fp32 logits for the last token.")
        .def("decode",
             [](PySession& s, int32_t id) { return s.decode(id); },
             "id"_a,
             "Decode one token; returns [vocab_size] fp32 logits.")
        .def("greedy",
             [](PySession& s,
                nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                int max_new_tokens,
                int chunk_size) { return s.greedy(ids, max_new_tokens, chunk_size); },
             "ids"_a, "max_new_tokens"_a, "chunk_size"_a = 0,
             "Greedy decode: prefill ids then decode max_new_tokens steps.\n"
             "Returns [max_new_tokens] int32 generated token ids.")
        .def("capture_hidden_states",
             [](PySession& s,
                nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                int chunk_size) { return s.capture_hidden_states(ids, chunk_size); },
             "ids"_a, "chunk_size"_a = 0,
             "Run prefill with debug capture enabled.\n"
             "Returns list of 25 numpy arrays [D] fp32:\n"
             "  [0] embedding output, [1..24] after each layer's residual update.")
        .def("debug_gdn_out", &PySession::debug_gdn_out,
             "Return gdn_out buffer contents as float32 array (temporary debug).")
        .def("debug_gdn_all_buf", &PySession::debug_gdn_all_buf,
             "n_elem"_a,
             "Return first n_elem floats of gdn_all_buf (temporary debug).")
        .def("debug_forward_layer0",
             [](PySession& s, int32_t tok) {
                 auto st = s.session->debug_forward_layer0(tok);
                 if (st != QIE_OK)
                     throw std::runtime_error("debug_forward_layer0 failed");
             },
             "token_id"_a,
             "Embed token + run GDN layer 0 only. Read gdn_all_buf/gdn_out after.")
        .def("reset", &PySession::reset,
             "Clear KV cache and GDN state for a fresh conversation.")
        .def("mtp_reset", &PySession::mtp_reset,
             "Clear MTP KV cache and reset mtp_past_tokens.")
        .def("spec_greedy",
             [](PySession& s,
                nb::ndarray<nb::numpy, int32_t, nb::c_contig> ids,
                int max_new_tokens,
                int chunk_size) { return s.spec_greedy(ids, max_new_tokens, chunk_size); },
             "ids"_a, "max_new_tokens"_a, "chunk_size"_a = 0,
             "MTP speculative greedy decode.\n"
             "Falls back to plain greedy if MTP is not enabled.\n"
             "Returns [max_new_tokens] int32 generated token ids.\n"
             "Enable by launching with QIE_MTP=1 (and optionally QIE_KV_BF16=1).")
        .def_prop_ro("past_tokens", &PySession::past_tokens,
                     "Number of tokens processed since last reset.")
        .def_prop_ro("kv_bf16", &PySession::kv_bf16,
                     "True if KV cache is stored in bf16.")
        .def_prop_ro("is_q8", &PySession::is_q8,
                     "True if weights are int8-quantized (scales/biases tensors present).")
        .def_prop_ro("mtp_enabled", &PySession::mtp_enabled,
                     "True if MTP speculative decode is enabled.")
        .def_prop_rw("prefill_gemm", &PySession::prefill_gemm, &PySession::set_prefill_gemm,
                     "Prefill GEMM precision: 'split' (default, gemms_bf16x2, ~2e-5 rel err), "
                     "'fp32' (gemms_bf16b, no X narrow), "
                     "'bf16' (gemms_bf16a, fastest, 10 parity failures). "
                     "Set via QIE_PREFILL_GEMM env var or this property.")
        .def_prop_ro("spec_step_count", &PySession::spec_step_count,
                     "Total spec_step calls since last mtp_reset().")
        .def_prop_ro("spec_accept_count", &PySession::spec_accept_count,
                     "Accepted spec steps (draft == backbone) since last mtp_reset().")
        .def_prop_ro("adapt_spec_steps", &PySession::adapt_spec_steps,
                     "Spec steps taken since last mtp_reset() (excludes fallback plain steps).")
        .def_prop_ro("adapt_plain_steps", &PySession::adapt_plain_steps,
                     "Fallback plain steps taken since last mtp_reset().")
        .def_prop_rw("adapt_threshold", &PySession::adapt_threshold, &PySession::set_adapt_threshold,
                     "Adaptive switch acceptance threshold (default 0.6). "
                     "When rolling acceptance over last 8 steps drops below this, "
                     "fall back to plain decode for 8 steps, then resume spec.")
        .def_prop_rw("mtp_draft_vocab", &PySession::mtp_draft_vocab, &PySession::set_mtp_draft_vocab,
                     "MTP draft LM head vocab size (0 = full 248320). "
                     "Set to e.g. 32768 to trim the draft argmax to the first N token IDs; "
                     "verification always uses full vocab so output is exact greedy.")
        .def_prop_rw("profile_mode", &PySession::profile_mode, &PySession::set_profile_mode,
                     "Enable GPU profiling (commit per op group, read GPUStartTime/GPUEndTime).")
        .def("profile_data", &PySession::profile_data,
             "Return dict of {label: {count, gpu_ms}} from last profiled run.")
        .def("clear_profile_data", &PySession::clear_profile_data,
             "Clear accumulated profile data.")
        .def_prop_rw("dupe_class", &PySession::dupe_class, &PySession::set_dupe_class,
                     "Op class to encode twice per CB for duplicate-dispatch ablation. "
                     "Empty string disables. Classes: residual, gdn_gated_norm, mlp_up, "
                     "mlp_down, qkv_proj, qkv_norm_attn, gdn_proj.")
        ;
}
