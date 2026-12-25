#include "mllama/cuda/cuda_forward.h"

#ifndef MLLAMA_WITH_CUDA

#include "mllama/cuda/cuda_runtime.h"

namespace mllama {

CudaForwardState::~CudaForwardState() = default;

namespace detail {

Tensor forwardTokenCuda(MllamaContext& ctx, const MllamaModel& model, int token) {
    (void)ctx;
    (void)model;
    (void)token;
    throw cudaNotBuiltError();
}

}  // namespace detail
}  // namespace mllama

#endif
