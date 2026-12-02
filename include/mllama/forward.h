#pragma once

#include "mllama/context.h"

namespace mllama {
enum class BackendImpl { kCpu, kCuda };
// 在模型上下文环境中，处理给定token输出logits
Tensor forwardToken(MllamaContext& ctx, const MllamaModel& model, int token);
}  // namespace mllama