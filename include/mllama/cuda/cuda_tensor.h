#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "mllama/cuda/cuda_runtime.h"
#include "mllama/tensor.h"

namespace mllama {
class CudaTensor {
public:
    CudaTensor() = default;
    explicit CudaTensor(const std::vector<int>& shape, int device_id = 0);
    ~CudaTensor() = default;
    CudaTensor(const CudaTensor&) = delete;
    CudaTensor& operator=(const CudaTensor&) = delete;

    CudaTensor(CudaTensor&&) noexcept = default;
    CudaTensor& operator=(CudaTensor&&) noexcept = default;

    void reset();
    void reset(const std::vector<int>& shape, int device_id = 0);
    void uploadFrom(const Tensor& src);
    Tensor download() const;
    void downloadTo(Tensor& dst) const;
    void* data();
    const void* data() const;

    const std::vector<int>& shape() const { return shape_; }
    int numDims() const { return static_cast<int>(shape_.size()); }
    size_t size() const { return numel_; }
    size_t bytes() const { return buffer_.bytes(); }
    int deviceId() const { return device_id_; }
    bool empty() const { return buffer_.empty(); }
    std::string shapeStringShort() const;

private:
    std::vector<int> shape_;
    size_t numel_ = 0;
    int device_id_ = 0;
    CudaDeviceBuffer buffer_; // 管理的 tensor data 实体
};

CudaTensor cudaTensorFromHost(const Tensor& src, int device_id);
}  // namespace mllama