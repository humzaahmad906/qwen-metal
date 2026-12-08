#pragma once
#include <string>
#include <cstdint>
#include <memory>

class QIEDevice {
public:
    struct Impl;

    ~QIEDevice();
    QIEDevice(QIEDevice&&) noexcept;
    QIEDevice& operator=(QIEDevice&&) noexcept;

    static std::unique_ptr<QIEDevice> create(std::string& out_error);

    const std::string& name() const;
    uint64_t           recommended_working_set_size() const;
    bool               supports_bf16() const;

    /* Returns id<MTLDevice> as void* for use inside .mm translation units. */
    void* mtl_device_ptr() const;

private:
    explicit QIEDevice(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};
