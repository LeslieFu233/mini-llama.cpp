#pragma once

#include <memory>
#include <vector>

#include "mllama/cuda/cuda_forward_state.h"
#include "mllama/kv_cache.h"
#include "mllama/model.h"

namespace mllama {
struct MllamaContext {
    const MllamaModel* model = nullptr;
    KvCache kv_cache;
    // CUDA 设备状态（GPU KV cache + arena/workspace + 计时事件池），有 CUDA 权重时懒初始化
    std::unique_ptr<CudaForwardState> cuda_state;
    int pos = 0;
    std::vector<int> token_history;
    // Stats
    int n_prefill_tokens = 0;
    int n_decode_tokens = 0;

    MllamaContext() = default;
    MllamaContext(const MllamaContext&) = delete;
    MllamaContext& operator=(const MllamaContext&) = delete;
    MllamaContext(MllamaContext&&) noexcept = default;
    MllamaContext& operator=(MllamaContext&&) noexcept = default;
    explicit MllamaContext(const MllamaModel* model);
};
}  // namespace mllama