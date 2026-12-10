#pragma once
#include "mllama/ops.h"
#include "mllama/quantized_tensor.h"

#include "mllama/cuda/cuda_runtime.h"

namespace mllama {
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
    bool cuda_weights = false;
    std::string load_error;
    Tensor token_embedding;
    std::vector<LayerWeights> layers;
    QuantizedTensor lm_head;
    Tensor final_norm;
};

}  // namespace mllama