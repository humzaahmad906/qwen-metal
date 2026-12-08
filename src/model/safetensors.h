#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <memory>
#include <unordered_map>

struct QIETensorInfo {
    std::string              name;
    std::string              dtype;        /* "BF16", "F32", "F16", etc. */
    std::vector<int64_t>     shape;
    uint64_t                 data_offset;  /* bytes from start of data region */
    uint64_t                 data_end;     /* exclusive end offset */
};

class QIESafeTensors {
public:
    struct Impl;

    ~QIESafeTensors();
    QIESafeTensors(QIESafeTensors&&) noexcept;

    /*
     * Open a safetensors file; mmap the whole file and expose the data
     * region through a no-copy MTLBuffer (via the provided device handle)
     * when device_ptr is non-null.  Passing device_ptr=nullptr skips the
     * Metal buffer creation (useful for CPU-only use).
     */
    static std::unique_ptr<QIESafeTensors> open(const std::string& path,
                                                  std::string&       out_error,
                                                  void*              mtl_device_ptr = nullptr);

    /* Returns all tensor names (excluding __metadata__), sorted by data offset. */
    const std::vector<QIETensorInfo>& tensors() const;

    /* Find by name; returns nullptr if not found. */
    const QIETensorInfo* find(const std::string& name) const;

    /* Pointer to the start of the mmap'd file. */
    void*  mmap_ptr()  const;

    /* Total mmap length (rounded up to page size). */
    size_t mmap_size() const;

    /* Byte offset within the mmap'd region where tensor data starts. */
    uint64_t data_start_offset() const;  /* = 8 + header_len */

    /* id<MTLBuffer> as void* covering the whole mmap; nullptr if not created. */
    void* mtl_buffer_ptr() const;

private:
    explicit QIESafeTensors(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};
