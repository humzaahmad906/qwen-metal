#pragma once
#include <cstddef>
#include <memory>
#include <string>

class QIEDevice;

class QIEBuffer {
public:
    struct Impl;

    ~QIEBuffer();
    QIEBuffer(QIEBuffer&&) noexcept;
    QIEBuffer& operator=(QIEBuffer&&) noexcept;

    /* Allocate a shared-storage (CPU+GPU visible) buffer of the given byte count. */
    static std::unique_ptr<QIEBuffer> create_shared(QIEDevice* device,
                                                      size_t      byte_count,
                                                      std::string& out_error);

    /*
     * Zero-copy buffer over a page-aligned mmap region.
     * ptr must be page-aligned and byte_count must be a multiple of the page size.
     * The caller owns the mapping; QIEBuffer does not munmap it.
     */
    static std::unique_ptr<QIEBuffer> create_no_copy(QIEDevice*   device,
                                                       void*        ptr,
                                                       size_t       byte_count,
                                                       std::string& out_error);

    /* CPU-accessible pointer to the buffer's contents (valid for shared storage). */
    void*  contents() const;
    size_t size()     const;

    /* Returns id<MTLBuffer> as void* for use inside .mm translation units. */
    void* mtl_buffer_ptr() const;

private:
    explicit QIEBuffer(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};
