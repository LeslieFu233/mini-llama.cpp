#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace mllama {

// CUDA 前向按 stage 聚合的耗时统计（CUDA Event + host 计时）。
// gpu_ms 来自同一 stream 上 event 对的 elapsed 时间；
// host_ms 来自 host 侧发起该 stage 的 steady_clock 耗时（CPU fallback 时包含真实 host 计算）。
enum class CudaStage {
    kEmbedding = 0,
    kRmsNorm,
    kLinearQkv,
    kBiasAdd,
    kRope,
    kKvWrite,
    kAttention,
    kLinearWo,
    kResidual,
    kFfnNorm,
    kLinearGateUp,
    kSwiGlu,
    kLinearDown,
    kLmHead,
    kLogitsCopy,
    kCount,
};

constexpr size_t kCudaStageCount = static_cast<size_t>(CudaStage::kCount);

struct CudaStageStat {
    double gpu_ms = 0.0;
    double host_ms = 0.0;
    size_t calls = 0;
};

struct CudaProfile {
    bool enabled = false;
    std::array<CudaStageStat, kCudaStageCount> stages{};
};

const char* cudaStageName(CudaStage stage);
void resetCudaProfile(CudaProfile& profile);
void addCudaStageStat(CudaProfile& profile, CudaStage stage, double gpu_ms, double host_ms);
std::string formatCudaProfile(const CudaProfile& profile);

}  // namespace mllama
