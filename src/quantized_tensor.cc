#include "mllama/quantized_tensor.h"

#include <stdexcept>

namespace mllama {

Tensor toTensor(const QuantizedTensor& q) {
    if (q.type != QuantType::kF32) {
        throw std::runtime_error("ToTensor: expected F32 QuantizedTensor, got quantized type");
    }
    Tensor t(q.shape, 0.0f);
    if (q.f32_data.size() == t.data.size()) {
        t.data = q.f32_data;
    }
    return t;
}

QuantizedTensor toQuantizedTensor(const Tensor& t) {
    QuantizedTensor q;
    q.type = QuantType::kF32;
    q.shape = t.shape;
    q.f32_data = t.data;
    return q;
}

}  // namespace mllama