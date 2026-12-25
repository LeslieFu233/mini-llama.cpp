#pragma once

#include <cstddef>
#include <vector>

#include "mllama/cuda/cuda_kv_cache.h"
#include "mllama/cuda/cuda_profile.h"
#include "mllama/cuda/cuda_runtime.h"

namespace mllama {

// 每个 MllamaContext 持有的 CUDA 前向显存状态：
// arena 内按偏移复用所有中间激活，避免每 token 反复 cudaMalloc。
// 事件池/待聚合记录只在开启 profiling 时使用，void* 实际保存 cudaEvent_t
// （头文件不暴露 CUDA 运行时类型，便于非 CUDA 构建包含）。
struct CudaForwardState {
    int device_id = 0;
    const void* weights_owner = nullptr;  // 绑定到哪个 CudaModelWeights，用于检测重建

    int n_layers = 0;
    int dim = 0;
    int hidden_dim = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int max_seq_len = 0;

    CudaKvCache kv_cache;
    CudaDeviceBuffer arena;
    CudaDeviceBuffer attn_workspace;
    CudaDeviceBuffer rope_cos;
    CudaDeviceBuffer rope_sin;

    // arena 内偏移（单位：float）
    size_t off_res_a = 0;
    size_t off_res_b = 0;
    size_t off_attn_proj = 0;
    size_t off_h = 0;
    size_t off_q = 0;
    size_t off_k = 0;
    size_t off_v = 0;
    size_t off_attn_out = 0;
    size_t off_gate = 0;
    size_t off_up = 0;
    size_t off_logits = 0;
    size_t arena_floats = 0;

    float* arenaPtr(size_t offset_floats) { return static_cast<float*>(arena.data()) + offset_floats; }
    const float* arenaPtr(size_t offset_floats) const {
        return static_cast<const float*>(arena.data()) + offset_floats;
    }

    struct PendingStage {
        int stage = 0;
        void* start_event = nullptr;
        void* stop_event = nullptr;
        double host_ms = 0.0;
    };
    std::vector<void*> free_events;
    std::vector<PendingStage> pending_stages;

    ~CudaForwardState();
};

}  // namespace mllama
