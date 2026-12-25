#include "mllama/cuda/cuda_attention.h"

#ifndef MLLAMA_WITH_CUDA

namespace mllama {

size_t cudaAttentionDecodeWorkspaceSize(
    int max_seq_len,
    int n_heads,
    int head_dim)
{
    (void)max_seq_len;
    (void)n_heads;
    (void)head_dim;
    throw cudaNotBuiltError();
}

Tensor cudaAttentionDecode(
    const Tensor& q,
    const CudaKvCache& kv_cache,
    int layer,
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int device_id)
{
    (void)q;
    (void)kv_cache;
    (void)layer;
    (void)pos;
    (void)n_heads;
    (void)n_kv_heads;
    (void)head_dim;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaAttentionDecodeDeviceInput(
    const CudaTensor& q,
    const CudaKvCache& kv_cache,
    CudaDeviceBuffer& workspace,
    int layer,
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int device_id)
{
    (void)q;
    (void)kv_cache;
    (void)workspace;
    (void)layer;
    (void)pos;
    (void)n_heads;
    (void)n_kv_heads;
    (void)head_dim;
    (void)device_id;
    throw cudaNotBuiltError();
}

}  // namespace mllama

#endif