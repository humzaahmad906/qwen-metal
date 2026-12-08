#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

class QIEDevice;

struct QIEBufferRef {
    void*  data;      /* CPU pointer; also written back for output buffers */
    size_t byte_size;
};

struct QIEDispatchResult {
    bool        ok     = false;
    double      gpu_ms = 0.0;
    std::string error;
};

class QIEStream {
public:
    struct Impl;

    ~QIEStream();
    QIEStream(QIEStream&&) noexcept;

    static std::unique_ptr<QIEStream> create(QIEDevice* device, std::string& out_error);

    /*
     * Encode a single compute dispatch, commit, and wait for completion.
     *
     * pipeline_handle  : id<MTLComputePipelineState> as void* from KernelRegistry.
     * buffers          : input/output data; for output_indices, data is written back.
     * grid             : {x, y, z} — total threads (dispatch_threadgroups=false)
     *                    or threadgroup count (dispatch_threadgroups=true).
     * threadgroup      : {x, y, z} threads per threadgroup.
     * threadgroup_mem  : threadgroup memory sizes (bytes) at consecutive indices.
     * output_indices   : buffer indices to copy back after completion.
     *                    Empty means copy ALL buffers back.
     * dispatch_threadgroups : if true use dispatchThreadgroups, else dispatchThreads.
     */
    QIEDispatchResult dispatch(void*                         pipeline_handle,
                               std::vector<QIEBufferRef>&    buffers,
                               const uint32_t                grid[3],
                               const uint32_t                threadgroup[3],
                               const std::vector<size_t>&    threadgroup_mem,
                               const std::vector<int>&       output_indices,
                               bool                          dispatch_threadgroups);

private:
    explicit QIEStream(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};
