#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vector>
#include "Stream.h"
#include "Device.h"

struct QIEStream::Impl {
    id<MTLCommandQueue> queue = nil;
    id<MTLDevice>       device = nil;
};

QIEStream::QIEStream(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

QIEStream::~QIEStream() = default;
QIEStream::QIEStream(QIEStream&&) noexcept = default;

std::unique_ptr<QIEStream> QIEStream::create(QIEDevice* device, std::string& out_error) {
    if (!device) {
        out_error = "Null device passed to QIEStream::create";
        return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device->mtl_device_ptr();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!q) {
        out_error = "newCommandQueue failed";
        return nullptr;
    }
    auto impl    = std::make_unique<Impl>();
    impl->queue  = q;
    impl->device = dev;
    return std::unique_ptr<QIEStream>(new QIEStream(std::move(impl)));
}

QIEDispatchResult QIEStream::dispatch(void*                        pipeline_handle,
                                       std::vector<QIEBufferRef>&   buffers,
                                       const uint32_t               grid[3],
                                       const uint32_t               threadgroup[3],
                                       const std::vector<size_t>&   threadgroup_mem,
                                       const std::vector<int>&      output_indices,
                                       bool                         dispatch_threadgroups) {
    QIEDispatchResult result;

    if (!pipeline_handle) {
        result.error = "Null pipeline handle";
        return result;
    }

    id<MTLComputePipelineState> pso =
        (__bridge id<MTLComputePipelineState>)pipeline_handle;

    /* Allocate shared MTLBuffers and copy input data in. */
    NSMutableArray<id<MTLBuffer>>* mtl_bufs =
        [NSMutableArray arrayWithCapacity:(NSUInteger)buffers.size()];
    for (auto& bref : buffers) {
        id<MTLBuffer> buf = [impl_->device newBufferWithBytes:bref.data
                                                       length:bref.byte_size
                                                      options:MTLResourceStorageModeShared];
        if (!buf) {
            result.error = "Failed to allocate temporary MTLBuffer";
            return result;
        }
        [mtl_bufs addObject:buf];
    }

    id<MTLCommandBuffer> cmdbuf = [impl_->queue commandBuffer];
    if (!cmdbuf) {
        result.error = "commandBuffer failed";
        return result;
    }

    id<MTLComputeCommandEncoder> enc = [cmdbuf computeCommandEncoder];
    if (!enc) {
        result.error = "computeCommandEncoder failed";
        return result;
    }

    [enc setComputePipelineState:pso];

    for (NSUInteger i = 0; i < mtl_bufs.count; ++i) {
        [enc setBuffer:mtl_bufs[i] offset:0 atIndex:i];
    }

    for (NSUInteger i = 0; i < (NSUInteger)threadgroup_mem.size(); ++i) {
        [enc setThreadgroupMemoryLength:threadgroup_mem[i] atIndex:i];
    }

    MTLSize grid_sz = MTLSizeMake(grid[0], grid[1], grid[2]);
    MTLSize tg_sz   = MTLSizeMake(threadgroup[0], threadgroup[1], threadgroup[2]);

    if (dispatch_threadgroups) {
        [enc dispatchThreadgroups:grid_sz threadsPerThreadgroup:tg_sz];
    } else {
        [enc dispatchThreads:grid_sz threadsPerThreadgroup:tg_sz];
    }

    [enc endEncoding];
    [cmdbuf commit];
    [cmdbuf waitUntilCompleted];

    if (cmdbuf.status == MTLCommandBufferStatusError) {
        result.error = "Command buffer error";
        if (cmdbuf.error) {
            result.error += ": ";
            result.error += cmdbuf.error.localizedDescription.UTF8String;
        }
        return result;
    }

    /* GPU timestamps (seconds -> ms). */
    result.gpu_ms = (cmdbuf.GPUEndTime - cmdbuf.GPUStartTime) * 1000.0;
    result.ok     = true;

    /* Copy outputs back. */
    bool copy_all = output_indices.empty();
    for (size_t i = 0; i < buffers.size(); ++i) {
        bool copy_this = copy_all;
        if (!copy_all) {
            for (int idx : output_indices) {
                if (idx >= 0 && static_cast<size_t>(idx) == i) {
                    copy_this = true;
                    break;
                }
            }
        }
        if (copy_this) {
            void* contents = [mtl_bufs[i] contents];
            if (contents) {
                memcpy(buffers[i].data, contents, buffers[i].byte_size);
            }
        }
    }

    return result;
}
