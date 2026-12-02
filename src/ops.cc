#include "mllama/ops.h"
namespace mllama {

OpsMode defaultOpsMode()
{
  return OpsMode::kNaive;
};
Tensor matmul(const Tensor& a, const Tensor& b) {
    return matmulDispatch(a, b, defaultOpsMode());
}
Tensor linear(const Tensor& x, const Tensor& w) {
    return linearDispatch(x, w, defaultOpsMode());
}
Tensor rmsNorm(const Tensor& x, const Tensor& w, float eps) {
    return rmsNormDispatch(x, w, eps, defaultOpsMode());
}
Tensor softmax(const Tensor& x) {
    return softmaxDispatch(x, defaultOpsMode());
}
Tensor swiGlu(const Tensor& gate, const Tensor& up) {
    return swiGluDispatch(gate, up, defaultOpsMode());
}
void rope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type){
    return ropeDispatch(q, k, pos, theta, rope_type, defaultOpsMode());
}
}  // namespace mllama
