#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Buffer.h"
#include "Device.h"

struct QIEBuffer::Impl {
    id<MTLBuffer> buffer    = nil;
    size_t        byte_size = 0;
};

QIEBuffer::QIEBuffer(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

QIEBuffer::~QIEBuffer() = default;
QIEBuffer::QIEBuffer(QIEBuffer&&) noexcept = default;
QIEBuffer& QIEBuffer::operator=(QIEBuffer&&) noexcept = default;

std::unique_ptr<QIEBuffer> QIEBuffer::create_shared(QIEDevice*   device,
                                                      size_t       byte_count,
                                                      std::string& out_error) {
    if (!device || byte_count == 0) {
        out_error = "Invalid argument to QIEBuffer::create_shared";
        return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device->mtl_device_ptr();
    id<MTLBuffer> buf = [dev newBufferWithLength:byte_count
                                         options:MTLResourceStorageModeShared];
    if (!buf) {
        out_error = "newBufferWithLength failed (OOM?)";
        return nullptr;
    }
    auto impl       = std::make_unique<Impl>();
    impl->buffer    = buf;
    impl->byte_size = byte_count;
    return std::unique_ptr<QIEBuffer>(new QIEBuffer(std::move(impl)));
}

std::unique_ptr<QIEBuffer> QIEBuffer::create_no_copy(QIEDevice*   device,
                                                       void*        ptr,
                                                       size_t       byte_count,
                                                       std::string& out_error) {
    if (!device || !ptr || byte_count == 0) {
        out_error = "Invalid argument to QIEBuffer::create_no_copy";
        return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device->mtl_device_ptr();
    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                               length:byte_count
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (!buf) {
        out_error = "newBufferWithBytesNoCopy failed";
        return nullptr;
    }
    auto impl       = std::make_unique<Impl>();
    impl->buffer    = buf;
    impl->byte_size = byte_count;
    return std::unique_ptr<QIEBuffer>(new QIEBuffer(std::move(impl)));
}

void* QIEBuffer::contents() const {
    return [impl_->buffer contents];
}

size_t QIEBuffer::size() const {
    return impl_->byte_size;
}

void* QIEBuffer::mtl_buffer_ptr() const {
    return (__bridge void*)impl_->buffer;
}
