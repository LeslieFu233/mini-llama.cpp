#pragma once
#include "mllama/ops.h"
// 供*impl.cc内部使用
namespace mllama {

namespace detail {

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
constexpr bool armNeonEnabled = true;
#else
constexpr bool armNeonEnabled = false;
#endif

}  // namespace detail

enum class OpsMode {
    kNaive,
    kThreaded,
    kSimd,
    kThreadedSimd,
};

OpsMode defaultOpsMode();
Tensor matmulDispatch(const Tensor& a, const Tensor& b, OpsMode mode);
Tensor linearDispatch(const Tensor& x, const Tensor& w, OpsMode mode);
Tensor linearQ80Dispatch(const Tensor& x, const QuantizedTensor& w, OpsMode mode);
Tensor rmsNormDispatch(const Tensor& x, const Tensor& w, float eps, OpsMode mode);
Tensor softmaxDispatch(const Tensor& x, OpsMode mode);
int argMaxDispatch(const Tensor& x, OpsMode mode);
Tensor swiGluDispatch(const Tensor& gate, const Tensor& up, OpsMode mode);
void addDispatch(Tensor& dst, const Tensor& src, OpsMode mode);
void ropeDispatch(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type, OpsMode mode);
float dotSimd(const float* a, const float* b, int n);
}  // namespace mllama