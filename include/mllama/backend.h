#pragma once
#include <string>
namespace mllama {
enum class BackendKind {
    kCpu,
    kCuda,
};
struct BackendConfig {
  BackendKind kind = BackendKind::kCpu;
  int device_id = 0;
  bool device_id_set = false;
};
bool parseBackendKind(const std::string& text, BackendKind& kind);
std::string backendKindName(BackendKind kind);
void validateBackend(const BackendConfig& config);
std::string backendExecutionNote(const BackendConfig& config);
}