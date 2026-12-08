#include "mllama/ops.h"
#include "mllama/quant.h"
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
Tensor linear(const Tensor& x, const QuantizedTensor& w) {
    switch(w.type){
        case QuantType::kF32:
            return linearDispatch(x, toTensor(w), defaultOpsMode());
        case QuantType::kQ80:
            return linearDispatch(x, dequantizeFromQ80(w.q8_0_data,w.shape), defaultOpsMode());
        default:
            throw std::runtime_error("No supported quantized tensor.");
        }
}
Tensor rmsNorm(const Tensor& x, const Tensor& w, float eps) {
    return rmsNormDispatch(x, w, eps, defaultOpsMode());
}
Tensor softmax(const Tensor& x) {
    return softmaxDispatch(x, defaultOpsMode());
}
int argMax(const Tensor& x) {
    return argMaxDispatch(x, defaultOpsMode());
}

Tensor swiGlu(const Tensor& gate, const Tensor& up) {
    return swiGluDispatch(gate, up, defaultOpsMode());
}
void add(Tensor &dst, const Tensor &src) {
    return addDispatch(dst, src, defaultOpsMode());
}
void rope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type){
    return ropeDispatch(q, k, pos, theta, rope_type, defaultOpsMode());
}
}  // namespace mllama
