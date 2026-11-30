#pragma once

#include <cmath>

#include "mllama/tensor.h"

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

Tensor rmsNorm(const Tensor& x, const Tensor& w, float eps);
Tensor rmsNormDispatch(const Tensor& x, const Tensor& w, float eps, OpsMode mode);

Tensor softmax(const Tensor& x);
Tensor softmaxDispatch(const Tensor& x, OpsMode mode);

// swiglu是逐元素操作的算子
Tensor swiGlu(const Tensor& gate, const Tensor& up);
Tensor swiGluDispatch(const Tensor& gate, const Tensor& up, OpsMode mode);

enum class RopeType {
    kNormal,
    kNoeX,
};


}  // namespace mllama