#include "mllama/backend.h"

#include <stdexcept>
namespace mllama {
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
}  // namespace mllama