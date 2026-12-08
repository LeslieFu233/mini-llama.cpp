#pragma once

#include <cmath>

#include "mllama/tensor.h"
#include "mllama/quantized_tensor.h"
namespace mllama {
enum class OpsMode {
    kNaive,
    kThreaded,
    kSimd,
    kThreadedSimd,
};

OpsMode defaultOpsMode();
// Matrix multiplication: c = a * b
// a: [m, k], b: [k, n], c: [m, n]
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor matmulDispatch(const Tensor& a, const Tensor& b, OpsMode mode);

// Matrix linear: c = x * w^T
// x: [batch, in_feature], w: [out_feature, in_feature], c: [batch, out_feature]
Tensor linear(const Tensor& x, const Tensor& w);
Tensor linearDispatch(const Tensor& x, const Tensor& w, OpsMode mode);
// 量化张量的重载，目前的实现是原地展开成f32 tensor再计算
Tensor linear(const Tensor& x, const QuantizedTensor& w);
Tensor linearQ80Dispatch(const Tensor& x, const QuantizedTensor& w, OpsMode mode);
// reduce ops
/**
 * rms_norm = x ⊙ w / sqrt(mean(x^2)+eps)
 */
Tensor rmsNorm(const Tensor& x, const Tensor& w, float eps);
Tensor rmsNormDispatch(const Tensor& x, const Tensor& w, float eps, OpsMode mode);

Tensor softmax(const Tensor& x);
Tensor softmaxDispatch(const Tensor& x, OpsMode mode);

int argMax(const Tensor& x);
int argMaxDispatch(const Tensor& x, OpsMode mode);

// swiglu是逐元素操作的算子
Tensor swiGlu(const Tensor& gate, const Tensor& up);
Tensor swiGluDispatch(const Tensor& gate, const Tensor& up, OpsMode mode);

void add(Tensor& dst, const Tensor& src);
void addDispatch(Tensor& dst, const Tensor& src, OpsMode mode);

enum class RopeType {
    kNormal,
    kNeoX,
};
void rope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type = RopeType::kNormal);
void ropeDispatch(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type, OpsMode mode);


}  // namespace mllama