#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include "mllama/ops.h"
#include "mllama/quantized_tensor.h"
#include "mllama/cuda/cuda_profile.h"
#include "mllama/cuda/cuda_runtime.h"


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

// 全局的cuda model参数
struct CudaModelWeights {
  int device_id = 0;
  size_t uploaded_weight_count = 0;
  size_t uploaded_bytes = 0;
  size_t linear_calls = 0;
  size_t activation_calls = 0;
  size_t attention_calls = 0;
  size_t attention_cpu_fallbacks = 0;
  size_t linear_cpu_fallbacks = 0;
  size_t kv_cache_write_bytes = 0;
  size_t kv_cache_read_bytes = 0;
  size_t host_to_device_copies = 0;
  size_t device_to_host_copies = 0;
  size_t host_to_device_bytes = 0;
  size_t device_to_host_bytes = 0;
  bool profile_enabled = false;
  CudaProfile profile;
  std::unordered_map<std::string, size_t> weight_index;
  std::vector<CudaUploadedWeight> weights;
};

struct ModelConfig {
    int vocab_size = 128;  //词表长度
    int dim = 32;          // token特征维度，dim = n_heads * head_dim
    int hidden_dim = 86;    // ffn层的隐藏层，attention_out会被拉到隐藏层大小，最后的w_down线性层拉回dim大小
    int n_layers = 2;
    int n_heads = 4;
    int n_kv_heads = 4;
    int head_dim = 8;             //单头维度
    int max_seq_len = 128;        //最大序列长度
    float rope_theta = 10000.0f;  // rope旋转基
    float rms_norm_eps = 1e-5f;
    RopeType rope_type = RopeType::kNormal;
};

// TODO(LeslieFu): 量化改造
struct LayerWeights {
    Tensor attention_norm;  // [dim] F32
    QuantizedTensor wq;      // [n_heads * head_dim, dim]  F32/Q8_0/Q4_0
    QuantizedTensor wk;      // [n_kv_heads * head_dim, dim]
    QuantizedTensor wv;      // [n_kv_heads * head_dim, dim]
    // Tensor wq;  // [n_heads * head_dim, dim]
    // Tensor wk;  // [n_kv_heads * head_dim, dim]
    // Tensor wv;  // [n_kv_heads * head_dim, dim]

    // 以下是q,k,v计算的偏置项
    Tensor bq;  // optional [n_heads * head_dim] F32
    Tensor bk;  // optional [n_kv_heads * head_dim] F32
    Tensor bv;  // optional [n_kv_heads * head_dim] F32

    QuantizedTensor wo;      // [dim, n_heads * head_dim]
    // Tensor wo;  // [dim, n_heads * head_dim]

    Tensor ffn_norm;  // [dim] F32
    QuantizedTensor w_gate;  // [hidden_dim, dim]
    QuantizedTensor w_up;    // [hidden_dim, dim]
    QuantizedTensor w_down;  // [dim, hidden_dim]
    // Tensor w_gate;  // [hidden_dim, dim]
    // Tensor w_up;    // [hidden_dim, dim]
    // Tensor w_down;  // [dim, hidden_dim]
};

struct MllamaModel {
    ModelConfig config;
    bool loaded = false;
    std::string load_error;
    Tensor token_embedding;
    std::vector<LayerWeights> layers;
    QuantizedTensor lm_head;
    Tensor final_norm;
    std::shared_ptr<CudaModelWeights> cuda_weights; // 持有CudaModelWeights的共享指针，如为空，可默认走cpu路径
};

// Upload CUDA-supported resident weights and keep CPU weights intact.
void uploadModelWeightsToCuda(MllamaModel& model, int device_id = 0);
void clearModelCudaWeights(MllamaModel& model);
// model 是否有cuda权重
bool modelHasCudaWeights(const MllamaModel& model);
size_t modelCudaUploadedWeightCount(const MllamaModel& model);
size_t modelCudaUploadedF32WeightCount(const MllamaModel& model);
size_t modelCudaUploadedQ80WeightCount(const MllamaModel& model);
size_t modelCudaUploadedQ40WeightCount(const MllamaModel& model);
size_t modelCudaUploadedQ41WeightCount(const MllamaModel& model);
size_t modelCudaMemoryBytes(const MllamaModel& model);
void resetModelCudaRuntimeStats(MllamaModel& model);
size_t modelCudaLinearCalls(const MllamaModel& model);
size_t modelCudaActivationCalls(const MllamaModel& model);
size_t modelCudaAttentionCalls(const MllamaModel& model);
size_t modelCudaAttentionCpuFallbacks(const MllamaModel& model);
size_t modelCudaLinearCpuFallbacks(const MllamaModel& model);
size_t modelCudaKvCacheWriteBytes(const MllamaModel& model);
size_t modelCudaKvCacheReadBytes(const MllamaModel& model);
size_t modelCudaHostToDeviceCopies(const MllamaModel& model);
size_t modelCudaDeviceToHostCopies(const MllamaModel& model);
size_t modelCudaHostToDeviceBytes(const MllamaModel& model);
size_t modelCudaDeviceToHostBytes(const MllamaModel& model);
// 按名字查找已上传的 CUDA 权重（不存在返回 nullptr）
const CudaUploadedWeight* findModelCudaWeight(const MllamaModel& model, const std::string& name);
// 分阶段耗时统计开关/读取/重置
void setModelCudaProfileEnabled(MllamaModel& model, bool enabled);
bool modelCudaProfileEnabled(const MllamaModel& model);
void resetModelCudaProfile(MllamaModel& model);
const CudaProfile* modelCudaProfile(const MllamaModel& model);
std::string formatModelCudaProfile(const MllamaModel& model);
}  // namespace mllama