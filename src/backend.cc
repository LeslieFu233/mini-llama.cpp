#include "mllama/backend.h"

#include <stdexcept>

#include "mllama/cuda/cuda_runtime.h"
namespace mllama {

namespace detail {
std::unique_ptr<InferenceBackend> createCpuBackend(const MllamaModel&) {}
std::unique_ptr<InferenceBackend> createCudaBackend(const MllamaModel&, int device_id) {}
}  // namespace detail

bool parseBackendKind(const std::string& text, BackendKind& kind) {
    if (text == "cpu") {
        kind = BackendKind::kCpu;
        return true;
    }
    if (text == "cuda") {
        kind = BackendKind::kCuda;
        return true;
    }
    return false;
}

std::string backendKindName(BackendKind kind) {
    switch (kind) {
        case BackendKind::kCpu:
            return "cpu";
        case BackendKind::kCuda:
            return "cuda";
    }
    return "unknown";
}

void validateBackend(const BackendConfig& config) {
    if (config.kind == BackendKind::kCpu) {
        if (config.device_id_set) {
            throw std::runtime_error("--device can only be used with --backend cuda.");
        }
        return;
    }
}

std::string backendExecutionNote(const BackendConfig& config) {
    if (config.kind == BackendKind::kCpu) {
        return "compute: cpu";
    }
    return "compute: cuda Linear (F32/Q8_0/Q4_0/Q4_1 where uploaded) + CUDA "
           "attention over GPU KV cache + device-resident Decode path; CPU "
           "sampler";
}

std::unique_ptr<InferenceBackend> createBackend(const BackendConfig& cfg) {
    switch (cfg.kind) {
        case BackendKind::kCpu:
            // return detail::createCpuBackend(...);        // ← 见下方注释
        case BackendKind::kCuda:
            if (!cudaRuntimeBuilt()) {  // 编译期事实：文案/快速拒绝
                throw std::runtime_error("this build lacks CUDA backend; available: [cpu]");
            }
            // return detail::createCudaBackend(..., cfg.device_id);   // 链接期由 stub 或真现顶上
    }
    throw std::runtime_error("unknown backend");
}
}  // namespace mllama