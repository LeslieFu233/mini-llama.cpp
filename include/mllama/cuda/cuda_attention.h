#pragma once

#include "mllama/cuda/cuda_kv_cache.h"
#include "mllama/cuda/cuda_tensor.h"
#include "mllama/tensor.h"

namespace mllama {
// 按 max_seq_len 预分配 decode attention workspace 所需字节数
size_t cudaAttentionDecodeWorkspaceSize(int max_seq_len, int n_heads, int head_dim);

Tensor cudaAttentionDecode(
    const Tensor& q,
    const CudaKvCache& kv_cache,
    int layer,
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int device_id = 0);

CudaTensor cudaAttentionDecodeDeviceInput(
    const CudaTensor& q,
    const CudaKvCache& kv_cache,
    CudaDeviceBuffer& workspace,
    int layer,
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int device_id = 0);
}  // namespace mllama