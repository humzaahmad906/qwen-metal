#pragma once
#include "Stream.h"      /* QIEDispatchResult */
#include "KernelRegistry.h" /* QIEConstantDescriptor */
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

class QIEDevice;
class QIEKernelRegistry;
class QIEBuffer;

/*
 * QIEComputePass — record many dispatches into ONE MTLCommandBuffer over
 * persistent GPU buffers (MTLResourceStorageModeShared).
 *
 * Usage pattern (call in order):
 *   auto pass = QIEComputePass::create(device, registry, err);
 *   if (!pass) { return; }  // handle error
 *   if (!pass->begin(err)) { return; }  // handle
 *   // For each dispatch:
 *   if (!pass->set_pipeline("kernel_name", constants, err)) { return; }  // handle
 *   pass->set_buffer(0, buf_ptr, offset_bytes);
 *   pass->set_bytes(1, &T, sizeof(uint32_t));
 *   pass->set_tg_memory(0, 512);
 *   pass->dispatch_threads({N, 1, 1}, {256, 1, 1});        // or dispatch_threadgroups
 *   // Repeat set_pipeline / set_buffer / dispatch as needed
 *   auto result = pass->commit();
 *
 * The encoder uses MTLDispatchTypeSerial so consecutive dispatches are ordered.
 * After commit() the pass may be reused by calling begin() again.
 * GPU buffers are NOT copied in/out; callers write to QIEBuffer::contents()
 * before begin() and read back after commit() returns.
 */
class QIEComputePass {
public:
    struct Impl;

    ~QIEComputePass();
    QIEComputePass(QIEComputePass&&) noexcept;

    static std::unique_ptr<QIEComputePass> create(QIEDevice*         device,
                                                   QIEKernelRegistry* registry,
                                                   std::string&       out_error);

    /* Start recording; returns false and sets out_error on failure. */
    bool begin(std::string& out_error);

    /* Look up pipeline and call setComputePipelineState. */
    bool set_pipeline(const std::string&                       kernel_name,
                      const std::vector<QIEConstantDescriptor>& constants,
                      std::string&                             out_error);

    /* Bind a persistent GPU buffer (no copy). offset must respect element alignment. */
    void set_buffer(uint32_t index, QIEBuffer* buf, size_t offset = 0);

    /* setBytes — for small scalars (≤ 4 KB). Data is copied into the command. */
    void set_bytes(uint32_t index, const void* data, size_t size);

    /* Allocate threadgroup memory at the given index. */
    void set_tg_memory(uint32_t index, size_t bytes);

    /* dispatchThreads — grid = total threads (Metal clips to buffer bounds). */
    void dispatch_threads(const uint32_t grid[3], const uint32_t tg[3]);

    /* dispatchThreadgroups — grid = threadgroup count. */
    void dispatch_threadgroups(const uint32_t grid[3], const uint32_t tg[3]);

    /*
     * blit_copy — copy size bytes between GPU buffers inside the current command buffer.
     * Temporarily ends the active compute encoder, runs a blit encoder, then restarts a
     * new compute encoder with MTLDispatchTypeSerial so subsequent set_pipeline/dispatch
     * calls continue as normal.  Used for per-layer debug-state capture.
     * Returns false and sets out_error on failure.
     */
    bool blit_copy(QIEBuffer* src, size_t src_off,
                   QIEBuffer* dst, size_t dst_off,
                   size_t     size,
                   std::string& out_error);

    /*
     * endEncoding → commit → waitUntilCompleted.
     * Returns status and GPU elapsed time in ms.
     * After this returns, begin() may be called again.
     */
    QIEDispatchResult commit();

private:
    explicit QIEComputePass(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};
