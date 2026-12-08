#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

class QIEDevice;

/* Describes one Metal function-constant value. */
struct QIEConstantDescriptor {
    uint32_t index;
    enum class Type : uint8_t { INT32, UINT32, FLOAT32, BOOL } type;
    union {
        int32_t  i32;
        uint32_t u32;
        float    f32;
        bool     b;
    };

    static QIEConstantDescriptor from_int32  (uint32_t idx, int32_t  v);
    static QIEConstantDescriptor from_uint32 (uint32_t idx, uint32_t v);
    static QIEConstantDescriptor from_float32(uint32_t idx, float    v);
    static QIEConstantDescriptor from_bool   (uint32_t idx, bool     v);

    /* Produces a stable string key fragment for cache lookup. */
    std::string cache_key_part() const;
};

class QIEKernelRegistry {
public:
    struct Impl;

    ~QIEKernelRegistry();
    QIEKernelRegistry(QIEKernelRegistry&&) noexcept;

    static std::unique_ptr<QIEKernelRegistry> create(QIEDevice*         device,
                                                      const std::string& metallib_path,
                                                      std::string&       out_error);

    /*
     * Returns a retained id<MTLComputePipelineState> (as void*) for the given
     * kernel name and function constants.  The registry owns the pipeline state
     * for its lifetime; the caller must NOT release or delete the pointer.
     * Returns nullptr and sets out_error on failure.
     */
    void* get_pipeline(const std::string&                       kernel_name,
                       const std::vector<QIEConstantDescriptor>& constants,
                       std::string&                             out_error);

private:
    explicit QIEKernelRegistry(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};
