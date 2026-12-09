#pragma once

#include <cmath>

#include "mllama/tensor.h"
#include "mllama/quantized_tensor.h"
#include "mllama/thread_pool.h"
namespace mllama {

// Matrix multiplication: c = a * b
// a: [m, k], b: [k, n], c: [m, n]
Tensor matmul(const Tensor& a, const Tensor& b);
// Matrix linear: c = x * w^T
// x: [batch, in_feature], w: [out_feature, in_feature], c: [batch, out_feature]
Tensor linear(const Tensor& x, const Tensor& w);
// 量化张量的重载
Tensor linear(const Tensor& x, const QuantizedTensor& w);
// reduce ops
/**
 * rms_norm = x ⊙ w / sqrt(mean(x^2)+eps)
 */
Tensor rmsNorm(const Tensor& x, const Tensor& w, float eps);
Tensor softmax(const Tensor& x);
int argMax(const Tensor& x);

// swiglu是逐元素操作的算子
Tensor swiGlu(const Tensor& gate, const Tensor& up);
void add(Tensor& dst, const Tensor& src);

enum class RopeType {
    kNormal,
    kNeoX,
};
void rope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type = RopeType::kNormal);

}  // namespace mllama