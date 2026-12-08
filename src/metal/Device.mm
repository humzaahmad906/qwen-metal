#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Device.h"

struct QIEDevice::Impl {
    id<MTLDevice> device     = nil;
    std::string   name;
    uint64_t      recommended_max_working_set = 0;
    bool          supports_bf16               = false;
};

QIEDevice::QIEDevice(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

QIEDevice::~QIEDevice() = default;
QIEDevice::QIEDevice(QIEDevice&&) noexcept = default;
QIEDevice& QIEDevice::operator=(QIEDevice&&) noexcept = default;

std::unique_ptr<QIEDevice> QIEDevice::create(std::string& out_error) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        out_error = "No Metal device found";
        return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    impl->device                    = dev;
    impl->name                      = std::string(dev.name.UTF8String);
    impl->recommended_max_working_set = dev.recommendedMaxWorkingSetSize;
    impl->supports_bf16             = [dev supportsFamily:MTLGPUFamilyApple7];

    return std::unique_ptr<QIEDevice>(new QIEDevice(std::move(impl)));
}

const std::string& QIEDevice::name() const {
    return impl_->name;
}

uint64_t QIEDevice::recommended_working_set_size() const {
    return impl_->recommended_max_working_set;
}

bool QIEDevice::supports_bf16() const {
    return impl_->supports_bf16;
}

void* QIEDevice::mtl_device_ptr() const {
    return (__bridge void*)impl_->device;
}
