#include <stdexcept>

#include "ops_impl.h"

namespace mllama {
namespace detail {
Tensor swiGlu(const Tensor& gate, const Tensor& up) {
    Tensor swi_glu(gate.shape, 0.0f);
    for (size_t i = 0; i < gate.data.size(); i++) {
        float sigmoid = 1.0f / (1.0f + std::exp(-gate.data[i]));
        swi_glu.data[i] = sigmoid * gate.data[i] * up.data[i];
    }
    return swi_glu;
}

void addNaive(Tensor &dst, const Tensor &src){
    for (size_t i = 0; i < dst.data.size(); i++) {        
        dst.data[i] += src.data[i];
    }
}

void addThreaded(Tensor &dst, const Tensor &src){
    parallelFor(static_cast<int>(src.totalShapeNum()), [&](int begin, int end){
        for (int i = begin; i < end; i++) {        
            dst.data[i] += src.data[i];
        }
    });
}

}  // namespace detail
Tensor swiGluDispatch(const Tensor& gate, const Tensor& up, OpsMode mode) {
    if (gate.shape != up.shape) {
        throw std::runtime_error("gate and up mat must be the same size.");
    }
    // TODO: 这里先实现naive版本的
    return detail::swiGlu(gate, up);
}
void addDispatch(Tensor &dst, const Tensor &src, OpsMode mode)
{
    if (dst.shape != src.shape)
    {
        throw std::runtime_error("add's dst and src mat must be the same size.");
    }
    // TODO: 这里先实现naive版本的
    return detail::addThreaded(dst, src);
}
}  // namespace mllama