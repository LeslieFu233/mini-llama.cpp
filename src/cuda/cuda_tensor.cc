#include "mllama/cuda/cuda_tensor.h"

#include <stdexcept>

#include "mllama/utils.h"
namespace mllama {

CudaTensor::CudaTensor(const std::vector<int>& shape, int device_id) {
    reset(shape, device_id);
}

void CudaTensor::reset() {
    buffer_.reset();
    shape_.clear();
    numel_ = 0;
    device_id_ = 0;
}

void CudaTensor::reset(const std::vector<int>& shape, int device_id) {
    size_t num_elements = detail::checkedNumel(shape, "CudaTensor");
    shape_ = shape;
    numel_ = num_elements;
    device_id_ = device_id;
    buffer_.reset(num_elements * sizeof(float), device_id);
}

void CudaTensor::uploadFrom(const Tensor& src) {
    if (src.shape != shape_) {
        throw std::runtime_error("CudaTensor::UploadFrom shape mismatch: device=" + detail::shapeToString(shape_) +
                                 ", host=" + detail::shapeToString(src.shape));
    }
    buffer_.upload(src.data.data(), src.totalShapeNum() * sizeof(float));
}

Tensor CudaTensor::download() const {
    if (shape_.empty()) {
        return Tensor();
    }
    Tensor dst(shape_, 0.0f);
    downloadTo(dst);
    return dst;
}

void CudaTensor::downloadTo(Tensor& dst) const {
    if (dst.shape != shape_) {
        throw std::runtime_error("CudaTensor::DownloadTo shape mismatch: device=" + detail::shapeToString(shape_) +
                                 " host=" + detail::shapeToString(dst.shape));
    }
    buffer_.download(dst.data.data(), dst.totalShapeNum() * sizeof(float));
}

void* CudaTensor::data() {
    return buffer_.data();
}

const void* CudaTensor::data() const {
    return buffer_.data();
}

std::string CudaTensor::shapeStringShort() const {
    return detail::shapeToString(shape_);
}

CudaTensor cudaTensorFromHost(const Tensor& src, int device_id) {
    CudaTensor dst(src.shape, device_id);
    dst.uploadFrom(src);
    return dst;
}

}  // namespace mllama