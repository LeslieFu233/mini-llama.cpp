#pragma once
#include <string>

#include "mllama/model.h"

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

// 虚接口可以在运行时进行实现的选择，通过BackendConfig指定
class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    virtual BackendKind kind() const = 0;

    // 权重常驻化：CPU 实现 = 直接引用 host 权重（零操作）；CUDA 实现 = 上传显存
    virtual void loadModel(const MllamaModel& host) = 0;

    // 前向的两个入口，都返回 host 上的 logits [vocab]
    virtual Tensor prefill(const std::vector<int>& tokens, int start_pos) = 0;
    virtual Tensor decode(int token, int pos) = 0;

    // radix 前缀复用 / 溢出截断要操作 KV，从这拿
    // virtual KvView& kv() = 0;
};

std::unique_ptr<InferenceBackend> createBackend(const BackendConfig&, const MllamaModel&);

}  // namespace mllama