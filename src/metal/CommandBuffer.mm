#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "CommandBuffer.h"
#include "Buffer.h"
#include "Device.h"
#include "KernelRegistry.h"

struct QIEComputePass::Impl {
    id<MTLCommandQueue>          queue    = nil;
    id<MTLDevice>                device   = nil;
    QIEKernelRegistry*           registry = nullptr;
    id<MTLCommandBuffer>         cmdbuf   = nil;
    id<MTLComputeCommandEncoder> encoder  = nil;
};

QIEComputePass::QIEComputePass(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

QIEComputePass::~QIEComputePass() = default;
QIEComputePass::QIEComputePass(QIEComputePass&&) noexcept = default;

std::unique_ptr<QIEComputePass> QIEComputePass::create(QIEDevice*         device,
                                                        QIEKernelRegistry* registry,
                                                        std::string&       out_error) {
    if (!device || !registry) {
        out_error = "QIEComputePass::create: null device or registry";
        return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device->mtl_device_ptr();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!q) {
        out_error = "QIEComputePass::create: newCommandQueue failed";
        return nullptr;
    }
    auto impl       = std::make_unique<Impl>();
    impl->queue     = q;
    impl->device    = dev;
    impl->registry  = registry;
    return std::unique_ptr<QIEComputePass>(new QIEComputePass(std::move(impl)));
}

bool QIEComputePass::begin(std::string& out_error) {
    impl_->cmdbuf = [impl_->queue commandBuffer];
    if (!impl_->cmdbuf) {
        out_error = "QIEComputePass::begin: commandBuffer failed";
        return false;
    }
    impl_->encoder =
        [impl_->cmdbuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (!impl_->encoder) {
        out_error = "QIEComputePass::begin: computeCommandEncoder failed";
        impl_->cmdbuf = nil;
        return false;
    }
    return true;
}

bool QIEComputePass::set_pipeline(const std::string&                       kernel_name,
                                   const std::vector<QIEConstantDescriptor>& constants,
                                   std::string&                             out_error) {
    void* pso = impl_->registry->get_pipeline(kernel_name, constants, out_error);
    if (!pso) { return false; }
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)pso;
    [impl_->encoder setComputePipelineState:pipeline];
    return true;
}

void QIEComputePass::set_buffer(uint32_t index, QIEBuffer* buf, size_t offset) {
    id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>)buf->mtl_buffer_ptr();
    [impl_->encoder setBuffer:mtl_buf offset:offset atIndex:index];
}

void QIEComputePass::set_bytes(uint32_t index, const void* data, size_t size) {
    [impl_->encoder setBytes:data length:size atIndex:index];
}

void QIEComputePass::set_tg_memory(uint32_t index, size_t bytes) {
    [impl_->encoder setThreadgroupMemoryLength:bytes atIndex:index];
}

void QIEComputePass::dispatch_threads(const uint32_t grid[3], const uint32_t tg[3]) {
    MTLSize g = MTLSizeMake(grid[0], grid[1], grid[2]);
    MTLSize t = MTLSizeMake(tg[0],   tg[1],   tg[2]);
    [impl_->encoder dispatchThreads:g threadsPerThreadgroup:t];
}

void QIEComputePass::dispatch_threadgroups(const uint32_t grid[3], const uint32_t tg[3]) {
    MTLSize g = MTLSizeMake(grid[0], grid[1], grid[2]);
    MTLSize t = MTLSizeMake(tg[0],   tg[1],   tg[2]);
    [impl_->encoder dispatchThreadgroups:g threadsPerThreadgroup:t];
}

bool QIEComputePass::blit_copy(QIEBuffer* src, size_t src_off,
                                QIEBuffer* dst, size_t dst_off,
                                size_t     size,
                                std::string& out_error) {
    if (!impl_->encoder || !impl_->cmdbuf) {
        out_error = "blit_copy: not inside begin()";
        return false;
    }
    /* End active compute encoder. */
    [impl_->encoder endEncoding];
    impl_->encoder = nil;

    /* Blit encoder for the copy. */
    id<MTLBlitCommandEncoder> blit = [impl_->cmdbuf blitCommandEncoder];
    if (!blit) {
        out_error = "blit_copy: blitCommandEncoder failed";
        return false;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src->mtl_buffer_ptr();
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst->mtl_buffer_ptr();
    [blit copyFromBuffer:src_buf sourceOffset:src_off
              toBuffer:dst_buf destinationOffset:dst_off
                  size:size];
    [blit endEncoding];

    /* Restart compute encoder so subsequent dispatches continue. */
    impl_->encoder =
        [impl_->cmdbuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (!impl_->encoder) {
        out_error = "blit_copy: restart computeCommandEncoder failed";
        return false;
    }
    return true;
}

QIEDispatchResult QIEComputePass::commit() {
    QIEDispatchResult result;
    if (!impl_->encoder || !impl_->cmdbuf) {
        result.error = "commit() called without begin()";
        return result;
    }
    [impl_->encoder endEncoding];
    impl_->encoder = nil;
    [impl_->cmdbuf commit];
    [impl_->cmdbuf waitUntilCompleted];

    if (impl_->cmdbuf.status == MTLCommandBufferStatusError) {
        result.error = "Command buffer error";
        if (impl_->cmdbuf.error) {
            result.error += ": ";
            result.error += impl_->cmdbuf.error.localizedDescription.UTF8String;
        }
        impl_->cmdbuf = nil;
        return result;
    }
    result.gpu_ms = (impl_->cmdbuf.GPUEndTime - impl_->cmdbuf.GPUStartTime) * 1000.0;
    result.ok     = true;
    impl_->cmdbuf = nil;
    return result;
}
