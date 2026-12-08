#include "safetensors.h"
#include "json_parser.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct QIESafeTensors::Impl {
    int      fd          = -1;
    void*    mmap_base   = MAP_FAILED;
    size_t   mmap_len    = 0;
    uint64_t data_start  = 0;
    void*    mtl_buf_ptr = nullptr;  /* id<MTLBuffer> as void* (nullable) */
    std::vector<QIETensorInfo> tensor_list;
    std::unordered_map<std::string, size_t> name_index;  /* name -> index in tensor_list */
};

QIESafeTensors::QIESafeTensors(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

QIESafeTensors::~QIESafeTensors() {
    if (impl_->mmap_base != MAP_FAILED) {
        munmap(impl_->mmap_base, impl_->mmap_len);
    }
    if (impl_->fd != -1) {
        close(impl_->fd);
    }
}

QIESafeTensors::QIESafeTensors(QIESafeTensors&&) noexcept = default;

std::unique_ptr<QIESafeTensors> QIESafeTensors::open(const std::string& path,
                                                       std::string&       out_error,
                                                       void*              mtl_device_ptr) {
    auto impl = std::make_unique<Impl>();

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        out_error = "Cannot open '" + path + "': " + strerror(errno);
        return nullptr;
    }
    impl->fd = fd;

    struct stat st{};
    if (fstat(fd, &st) != 0) {
        out_error = "fstat failed: " + std::string(strerror(errno));
        return nullptr;
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 8) {
        out_error = "File too small to be a safetensors file";
        return nullptr;
    }

    /* Round up to page boundary for newBufferWithBytesNoCopy requirements. */
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) { page = 16384; }  /* Apple Silicon default: 16 KB */
    size_t page_sz = static_cast<size_t>(page);
    size_t mmap_len = (file_size + page_sz - 1) & ~(page_sz - 1);

    void* base = mmap(nullptr, mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        out_error = "mmap failed: " + std::string(strerror(errno));
        return nullptr;
    }
    impl->mmap_base = base;
    impl->mmap_len  = mmap_len;

    /* Read 8-byte little-endian header length. */
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base, 8);

    if (8 + hdr_len > file_size) {
        out_error = "Safetensors header length exceeds file size";
        return nullptr;
    }

    impl->data_start = 8 + hdr_len;

    /* Parse JSON header. */
    const char* json_start = static_cast<const char*>(base) + 8;
    std::string parse_err;
    auto root = JsonNode::parse(json_start, static_cast<size_t>(hdr_len), parse_err);
    if (!root || !root->is_object()) {
        out_error = "Failed to parse safetensors header JSON: " + parse_err;
        return nullptr;
    }

    /* Collect tensor metadata (skip __metadata__). */
    for (auto& [name, node] : root->obj_val) {
        if (name == "__metadata__") { continue; }
        if (!node || !node->is_object()) { continue; }

        const JsonNode* dtype_n  = node->get("dtype");
        const JsonNode* shape_n  = node->get("shape");
        const JsonNode* offs_n   = node->get("data_offsets");
        if (!dtype_n || !shape_n || !offs_n) { continue; }
        if (!dtype_n->is_string() || !shape_n->is_array() || !offs_n->is_array()) { continue; }
        if (offs_n->size() < 2) { continue; }

        QIETensorInfo ti;
        ti.name        = name;
        ti.dtype       = dtype_n->get_string();
        ti.data_offset = static_cast<uint64_t>(offs_n->at(0)->get_int());
        ti.data_end    = static_cast<uint64_t>(offs_n->at(1)->get_int());
        for (size_t k = 0; k < shape_n->size(); ++k) {
            ti.shape.push_back(shape_n->at(k)->get_int());
        }
        impl->tensor_list.push_back(std::move(ti));
    }

    /* Sort by data offset for deterministic order. */
    std::sort(impl->tensor_list.begin(), impl->tensor_list.end(),
              [](const QIETensorInfo& a, const QIETensorInfo& b) {
                  return a.data_offset < b.data_offset;
              });

    for (size_t i = 0; i < impl->tensor_list.size(); ++i) {
        impl->name_index[impl->tensor_list[i].name] = i;
    }

    /* Create Metal no-copy buffer if device provided. */
    if (mtl_device_ptr) {
#if defined(__OBJC__) || defined(__APPLE__)
        /* Avoid including Metal headers here; go through the ObjC++ path in
         * Buffer.mm instead.  We store the pointer for later retrieval.
         * The actual MTLBuffer is created by the caller (api.cpp / bindings.cpp)
         * using QIEBuffer::create_no_copy.                                        */
#endif
        impl->mtl_buf_ptr = nullptr;  /* callers create the buffer via Buffer.h */
    }

    return std::unique_ptr<QIESafeTensors>(new QIESafeTensors(std::move(impl)));
}

const std::vector<QIETensorInfo>& QIESafeTensors::tensors() const {
    return impl_->tensor_list;
}

const QIETensorInfo* QIESafeTensors::find(const std::string& name) const {
    auto it = impl_->name_index.find(name);
    if (it == impl_->name_index.end()) { return nullptr; }
    return &impl_->tensor_list[it->second];
}

void* QIESafeTensors::mmap_ptr() const {
    return impl_->mmap_base;
}

size_t QIESafeTensors::mmap_size() const {
    return impl_->mmap_len;
}

uint64_t QIESafeTensors::data_start_offset() const {
    return impl_->data_start;
}

void* QIESafeTensors::mtl_buffer_ptr() const {
    return impl_->mtl_buf_ptr;
}
