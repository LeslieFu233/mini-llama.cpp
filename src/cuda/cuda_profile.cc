#include "mllama/cuda/cuda_profile.h"

#include <iomanip>
#include <sstream>

namespace mllama {

const char* cudaStageName(CudaStage stage) {
    switch (stage) {
        case CudaStage::kEmbedding:
            return "embedding";
        case CudaStage::kRmsNorm:
            return "rms_norm";
        case CudaStage::kLinearQkv:
            return "linear_qkv";
        case CudaStage::kBiasAdd:
            return "bias_add";
        case CudaStage::kRope:
            return "rope";
        case CudaStage::kKvWrite:
            return "kv_write";
        case CudaStage::kAttention:
            return "attention";
        case CudaStage::kLinearWo:
            return "linear_wo";
        case CudaStage::kResidual:
            return "residual";
        case CudaStage::kFfnNorm:
            return "ffn_norm";
        case CudaStage::kLinearGateUp:
            return "linear_gate_up";
        case CudaStage::kSwiGlu:
            return "swiglu";
        case CudaStage::kLinearDown:
            return "linear_down";
        case CudaStage::kLmHead:
            return "lm_head";
        case CudaStage::kLogitsCopy:
            return "logits_copy";
        case CudaStage::kCount:
            break;
    }
    return "unknown";
}

void resetCudaProfile(CudaProfile& profile) {
    for (auto& stat : profile.stages) {
        stat = CudaStageStat{};
    }
}

void addCudaStageStat(CudaProfile& profile, CudaStage stage, double gpu_ms, double host_ms) {
    const size_t idx = static_cast<size_t>(stage);
    if (idx >= profile.stages.size()) {
        return;
    }
    CudaStageStat& stat = profile.stages[idx];
    stat.gpu_ms += gpu_ms;
    stat.host_ms += host_ms;
    stat.calls += 1;
}

std::string formatCudaProfile(const CudaProfile& profile) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3);
    out << "cuda profile: enabled=" << (profile.enabled ? "true" : "false");
    for (size_t i = 0; i < profile.stages.size(); ++i) {
        const CudaStageStat& stat = profile.stages[i];
        if (stat.calls == 0) {
            continue;
        }
        const double avg_gpu = stat.gpu_ms / static_cast<double>(stat.calls);
        const double avg_host = stat.host_ms / static_cast<double>(stat.calls);
        out << "\ncuda stage: stage=" << cudaStageName(static_cast<CudaStage>(i)) << " calls=" << stat.calls
            << " gpu_ms=" << stat.gpu_ms << " avg_gpu_ms=" << avg_gpu << " host_ms=" << stat.host_ms
            << " avg_host_ms=" << avg_host;
    }
    return out.str();
}

}  // namespace mllama
