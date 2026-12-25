#include "mllama/model.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "mllama/quant.h"

namespace mllama {
namespace detail {

// 上传f32 tensor权重到cuda显存
void uploadF32TensorWeight(CudaModelWeights& storage, const Tensor& weight, const std::string& name, int device_id) {
    if (weight.data.empty()) {
        return;
    }
    const size_t kExpectedNumel = weight.totalShapeNum();
    if (weight.data.size() != kExpectedNumel) {
        throw std::runtime_error("CUDA weight upload: tensor data size mismatch for " + name + ", expected " +
                                 std::to_string(kExpectedNumel) + ", got " + std::to_string(weight.data.size()));
    }
    const size_t kBytesNum = weight.data.size() * sizeof(float);
    CudaUploadedWeight uploaded;
    uploaded.name = name;
    uploaded.type = QuantType::kF32;
    uploaded.linear = false;
    uploaded.shape = weight.shape;
    uploaded.block_count = 0;
    uploaded.buffer.reset(kBytesNum, device_id);
    uploaded.buffer.upload(weight.data.data(), kBytesNum);

    storage.uploaded_weight_count += 1;
    storage.uploaded_bytes += kBytesNum;
    storage.weight_index[name] = storage.weights.size();
    storage.weights.push_back(std::move(uploaded));
}

void uploadQuantizedTensorWeight(CudaModelWeights& storage, const QuantizedTensor& weight, const std::string& name,
                                 int device_id) {
    // 用来判空
    if (weight.numBlocks() == 0) {
        return;
    }
    weight.assertDataShape(name.c_str());
    const size_t kBytesNum = weight.numBytes();
    CudaUploadedWeight uploaded;
    uploaded.name = name;
    uploaded.type = weight.type;
    uploaded.linear = true;
    uploaded.shape = weight.shape;
    uploaded.block_count = weight.numBlocks();
    uploaded.buffer.reset(kBytesNum, device_id);
    uploaded.buffer.upload(weight.getDataPtr(), kBytesNum);

    storage.uploaded_weight_count += 1;
    storage.uploaded_bytes += kBytesNum;
    storage.weight_index[name] = storage.weights.size();
    storage.weights.push_back(std::move(uploaded));
}

}  // namespace detail

void uploadModelWeightsToCuda(MllamaModel& model, int device_id) {
    if (!model.loaded) {
        throw std::runtime_error("CUDA weight upload requires a loaded model");
    }
    cudaSetDevice(device_id);
    auto storage = std::make_shared<CudaModelWeights>();
    storage->device_id = device_id;
    detail::uploadF32TensorWeight(*storage, model.token_embedding, "token_embedding", device_id);
    detail::uploadF32TensorWeight(*storage, model.final_norm, "final_norm", device_id);
    detail::uploadQuantizedTensorWeight(*storage, model.lm_head, "lm_head", device_id);
    for (size_t layer = 0; layer < model.layers.size(); ++layer){
      const LayerWeights& lw = model.layers[layer];
      const std::string prefix = "layers." + std::to_string(layer) + ".";
      detail::uploadF32TensorWeight(*storage, lw.attention_norm,
                         prefix + "attention_norm", device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.wq, prefix + "wq", device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.wk, prefix + "wk", device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.wv, prefix + "wv", device_id);
      detail::uploadF32TensorWeight(*storage, lw.bq, prefix + "bq", device_id);
      detail::uploadF32TensorWeight(*storage, lw.bk, prefix + "bk", device_id);
      detail::uploadF32TensorWeight(*storage, lw.bv, prefix + "bv", device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.wo, prefix + "wo", device_id);
      detail::uploadF32TensorWeight(*storage, lw.ffn_norm, prefix + "ffn_norm",
                           device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.w_gate, prefix + "w_gate", device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.w_up, prefix + "w_up", device_id);
      detail::uploadQuantizedTensorWeight(*storage, lw.w_down, prefix + "w_down", device_id);
      }
      model.cuda_weights = std::move(storage);
}

bool modelHasCudaWeights(const MllamaModel& model) {
    return model.cuda_weights != nullptr;
}

size_t modelCudaUploadedWeightCount(const MllamaModel& model) {
    if (!modelHasCudaWeights(model)) {
        return 0;
    }
    return model.cuda_weights->uploaded_weight_count;
}

size_t modelCudaMemoryBytes(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->uploaded_bytes;
}

void clearModelCudaWeights(MllamaModel& model) {
    model.cuda_weights.reset();
}
void resetModelCudaRuntimeStats(MllamaModel& model) {
    if (!model.cuda_weights) {
        return;
    }
    model.cuda_weights->linear_calls = 0;
    model.cuda_weights->activation_calls = 0;
    model.cuda_weights->attention_calls = 0;
    model.cuda_weights->attention_cpu_fallbacks = 0;
    model.cuda_weights->linear_cpu_fallbacks = 0;
    model.cuda_weights->kv_cache_write_bytes = 0;
    model.cuda_weights->kv_cache_read_bytes = 0;
    model.cuda_weights->host_to_device_copies = 0;
    model.cuda_weights->device_to_host_copies = 0;
    model.cuda_weights->host_to_device_bytes = 0;
    model.cuda_weights->device_to_host_bytes = 0;
}

size_t modelCudaLinearCalls(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->linear_calls;
}

size_t modelCudaActivationCalls(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->activation_calls;
}

size_t modelCudaAttentionCalls(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->attention_calls;
}

size_t modelCudaAttentionCpuFallbacks(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->attention_cpu_fallbacks;
}

size_t modelCudaLinearCpuFallbacks(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->linear_cpu_fallbacks;
}

size_t modelCudaKvCacheWriteBytes(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->kv_cache_write_bytes;
}

size_t modelCudaKvCacheReadBytes(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->kv_cache_read_bytes;
}

size_t modelCudaHostToDeviceCopies(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->host_to_device_copies;
}

size_t modelCudaDeviceToHostCopies(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->device_to_host_copies;
}

size_t modelCudaHostToDeviceBytes(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->host_to_device_bytes;
}

size_t modelCudaDeviceToHostBytes(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return 0;
    }
    return model.cuda_weights->device_to_host_bytes;
}

const CudaUploadedWeight* findModelCudaWeight(const MllamaModel& model, const std::string& name) {
    if (!model.cuda_weights) {
        return nullptr;
    }
    const auto& index = model.cuda_weights->weight_index;
    auto it = index.find(name);
    if (it == index.end()) {
        return nullptr;
    }
    const auto& weights = model.cuda_weights->weights;
    if (it->second >= weights.size()) {
        return nullptr;
    }
    return &weights[it->second];
}

void setModelCudaProfileEnabled(MllamaModel& model, bool enabled) {
    if (!model.cuda_weights) {
        return;
    }
    model.cuda_weights->profile_enabled = enabled;
    model.cuda_weights->profile.enabled = enabled;
}

bool modelCudaProfileEnabled(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return false;
    }
    return model.cuda_weights->profile_enabled;
}

void resetModelCudaProfile(MllamaModel& model) {
    if (!model.cuda_weights) {
        return;
    }
    resetCudaProfile(model.cuda_weights->profile);
}

const CudaProfile* modelCudaProfile(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return nullptr;
    }
    return &model.cuda_weights->profile;
}

std::string formatModelCudaProfile(const MllamaModel& model) {
    if (!model.cuda_weights) {
        return "cuda profile: no cuda weights";
    }
    return formatCudaProfile(model.cuda_weights->profile);
}

}  // namespace mllama