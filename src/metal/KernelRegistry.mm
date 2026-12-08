#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unordered_map>
#include <algorithm>
#include <sstream>
#include "KernelRegistry.h"
#include "Device.h"

/* ------------------------------------------------------------------ */
/*  QIEConstantDescriptor helpers                                       */
/* ------------------------------------------------------------------ */

QIEConstantDescriptor QIEConstantDescriptor::from_int32(uint32_t idx, int32_t v) {
    QIEConstantDescriptor d{};
    d.index = idx;
    d.type  = Type::INT32;
    d.i32   = v;
    return d;
}

QIEConstantDescriptor QIEConstantDescriptor::from_uint32(uint32_t idx, uint32_t v) {
    QIEConstantDescriptor d{};
    d.index = idx;
    d.type  = Type::UINT32;
    d.u32   = v;
    return d;
}

QIEConstantDescriptor QIEConstantDescriptor::from_float32(uint32_t idx, float v) {
    QIEConstantDescriptor d{};
    d.index = idx;
    d.type  = Type::FLOAT32;
    d.f32   = v;
    return d;
}

QIEConstantDescriptor QIEConstantDescriptor::from_bool(uint32_t idx, bool v) {
    QIEConstantDescriptor d{};
    d.index = idx;
    d.type  = Type::BOOL;
    d.b     = v;
    return d;
}

std::string QIEConstantDescriptor::cache_key_part() const {
    std::ostringstream oss;
    oss << index << ':';
    switch (type) {
        case Type::INT32:   oss << 'i' << i32; break;
        case Type::UINT32:  oss << 'u' << u32; break;
        case Type::FLOAT32: oss << 'f' << f32; break;
        case Type::BOOL:    oss << 'b' << (b ? '1' : '0'); break;
    }
    return oss.str();
}

static std::string make_cache_key(const std::string&                        name,
                                   const std::vector<QIEConstantDescriptor>& constants) {
    auto sorted = constants;
    std::sort(sorted.begin(), sorted.end(),
              [](const QIEConstantDescriptor& a, const QIEConstantDescriptor& b) {
                  return a.index < b.index;
              });
    std::string key = name;
    for (auto& c : sorted) {
        key += '|';
        key += c.cache_key_part();
    }
    return key;
}

/* ------------------------------------------------------------------ */
/*  Impl                                                                */
/* ------------------------------------------------------------------ */

struct QIEKernelRegistry::Impl {
    id<MTLDevice>  device  = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
};

QIEKernelRegistry::QIEKernelRegistry(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

QIEKernelRegistry::~QIEKernelRegistry() = default;
QIEKernelRegistry::QIEKernelRegistry(QIEKernelRegistry&&) noexcept = default;

std::unique_ptr<QIEKernelRegistry> QIEKernelRegistry::create(QIEDevice*         device,
                                                              const std::string& metallib_path,
                                                              std::string&       out_error) {
    if (!device) {
        out_error = "Null device passed to KernelRegistry::create";
        return nullptr;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)device->mtl_device_ptr();
    NSString* path    = [NSString stringWithUTF8String:metallib_path.c_str()];
    NSError*  err     = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
    if (!lib) {
        out_error = "Failed to load metallib '";
        out_error += metallib_path;
        out_error += "': ";
        out_error += (err ? err.localizedDescription.UTF8String : "unknown error");
        return nullptr;
    }

    auto impl      = std::make_unique<Impl>();
    impl->device   = dev;
    impl->library  = lib;
    return std::unique_ptr<QIEKernelRegistry>(new QIEKernelRegistry(std::move(impl)));
}

void* QIEKernelRegistry::get_pipeline(const std::string&                        kernel_name,
                                       const std::vector<QIEConstantDescriptor>& constants,
                                       std::string&                              out_error) {
    std::string key = make_cache_key(kernel_name, constants);

    auto it = impl_->cache.find(key);
    if (it != impl_->cache.end()) {
        return (__bridge void*)it->second;
    }

    NSString* fname = [NSString stringWithUTF8String:kernel_name.c_str()];
    NSError*  err   = nil;
    id<MTLFunction> func = nil;

    if (constants.empty()) {
        func = [impl_->library newFunctionWithName:fname];
    } else {
        MTLFunctionConstantValues* vals = [[MTLFunctionConstantValues alloc] init];
        for (auto& c : constants) {
            switch (c.type) {
                case QIEConstantDescriptor::Type::INT32: {
                    int32_t v = c.i32;
                    [vals setConstantValue:&v type:MTLDataTypeInt atIndex:c.index];
                    break;
                }
                case QIEConstantDescriptor::Type::UINT32: {
                    uint32_t v = c.u32;
                    [vals setConstantValue:&v type:MTLDataTypeUInt atIndex:c.index];
                    break;
                }
                case QIEConstantDescriptor::Type::FLOAT32: {
                    float v = c.f32;
                    [vals setConstantValue:&v type:MTLDataTypeFloat atIndex:c.index];
                    break;
                }
                case QIEConstantDescriptor::Type::BOOL: {
                    bool v = c.b;
                    [vals setConstantValue:&v type:MTLDataTypeBool atIndex:c.index];
                    break;
                }
            }
        }
        func = [impl_->library newFunctionWithName:fname constantValues:vals error:&err];
    }

    if (!func) {
        out_error = "Kernel '";
        out_error += kernel_name;
        out_error += "' not found in metallib";
        if (err) {
            out_error += ": ";
            out_error += err.localizedDescription.UTF8String;
        }
        return nullptr;
    }

    err = nil;
    id<MTLComputePipelineState> pso =
        [impl_->device newComputePipelineStateWithFunction:func error:&err];
    if (!pso) {
        out_error = "Pipeline compilation failed for '";
        out_error += kernel_name;
        out_error += "'";
        if (err) {
            out_error += ": ";
            out_error += err.localizedDescription.UTF8String;
        }
        return nullptr;
    }

    impl_->cache[key] = pso;
    return (__bridge void*)pso;
}
