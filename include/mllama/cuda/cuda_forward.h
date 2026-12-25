#pragma once

#include "mllama/context.h"
#include "mllama/model.h"
#include "mllama/tensor.h"

namespace mllama {
namespace detail {

// CUDA 设备驻留前向：权重/KV/中间激活都在显存，稳态每 token 仅一次 logits D2H。
Tensor forwardTokenCuda(MllamaContext& ctx, const MllamaModel& model, int token);

}  // namespace detail
}  // namespace mllama
