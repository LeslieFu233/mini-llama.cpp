#pragma once

#include "mllama/cuda/cuda_runtime.h"
#include "mllama/quantized_tensor.h"
#include "mllama/model.h"

namespace mllama {

// cuda中的权重张量，但是以模型层的形式进行封装
struct CudaUploadedWeight {
    std::string name;                  // 权重张量的唯一名称
    QuantType type = QuantType::kF32;  // 权重量化数据类型
    bool linear = true;                // 是否服务线性投影层
    std::vector<int> shape;
    size_t block_count = 0;   // 量化块数
    CudaDeviceBuffer buffer;  // 实际物理显存
};

struct CudaModelWeights {
  int device_id = 0;
  size_t uploaded_weight_count = 0;
  size_t uploaded_bytes = 0;
  size_t linear_calls = 0;
  size_t activation_calls = 0;
  size_t attention_calls = 0;
  size_t attention_cpu_fallbacks = 0;
  size_t kv_cache_write_bytes = 0;
  size_t kv_cache_read_bytes = 0;
  size_t host_to_device_copies = 0;
  size_t device_to_host_copies = 0;
  size_t host_to_device_bytes = 0;
  size_t device_to_host_bytes = 0;
  std::vector<CudaUploadedWeight> weights;
};

// Upload CUDA-supported resident weights and keep CPU weights intact.
void uploadModelWeightsToCuda(MllamaModel& model, int device_id = 0);
}  // namespace mllama