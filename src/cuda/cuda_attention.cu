#include "mllama/cuda/cuda_attention.h"
#include "mllama/utils.h"

#ifdef MLLAMA_WITH_CUDA

#include <cuda_runtime_api.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllama/cuda/cuda_runtime.h"
namespace mllama {
namespace detail {

void validateAttentionInputs(
    const Tensor& q, 
    const CudaKvCache& kv_cache, 
    int layer, 
    int pos, 
    int n_heads, 
    int n_kv_heads, 
    int head_dim)
{
    if (q.shape != std::vector<int>{n_heads, head_dim}) {
        throw std::runtime_error(
            "CudaAttentionDecode: expected q shape [" + std::to_string(n_heads) + ", " + std::to_string(head_dim) +
            "], got " + detail::shapeToString(q.shape));
    }
    if (kv_cache.empty()) {
        throw std::runtime_error("CudaAttentionDecode: CUDA KV cache is empty");
    }
    if (layer < 0 || layer >= kv_cache.nLayers()) {
        throw std::out_of_range("CudaAttentionDecode: layer out of range");
    }
    if (pos < 0 || pos >= kv_cache.maxSeqLen()) {
        throw std::out_of_range("CudaAttentionDecode: position out of range");
    }
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        throw std::runtime_error("CudaAttentionDecode: head counts and head_dim must be positive");
    }
    if (n_heads % n_kv_heads != 0) {
        throw std::runtime_error("CudaAttentionDecode: n_heads must be divisible by n_kv_heads");
    }
    if (kv_cache.nKvHeads() != n_kv_heads || kv_cache.headDim() != head_dim) {
        throw std::runtime_error("CudaAttentionDecode: KV cache shape does not match attention shape");
    }
}

void validateAttentionDeviceInputs(
    const CudaTensor& q,
    const CudaKvCache& kv_cache,
    int layer,
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int device_id)
{
    if (q.deviceId() != device_id) {
        throw std::runtime_error(
            "CudaAttentionDecodeDeviceInput: q tensor is on a different CUDA "
            "device");
    }
    if (q.size() != static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim)) {
        throw std::runtime_error("CudaAttentionDecodeDeviceInput: q shape mismatch");
    }
    if (kv_cache.empty()) {
        throw std::runtime_error("CudaAttentionDecodeDeviceInput: CUDA KV cache is empty");
    }
    if (layer < 0 || layer >= kv_cache.nLayers()) {
        throw std::out_of_range("CudaAttentionDecodeDeviceInput: layer out of range");
    }
    if (pos < 0 || pos >= kv_cache.maxSeqLen()) {
        throw std::out_of_range("CudaAttentionDecodeDeviceInput: position out of range");
    }
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        throw std::runtime_error(
            "CudaAttentionDecodeDeviceInput: head counts and head_dim must be "
            "positive");
    }
    if (n_heads % n_kv_heads != 0) {
        throw std::runtime_error(
            "CudaAttentionDecodeDeviceInput: n_heads must be divisible by "
            "n_kv_heads");
    }
    if (kv_cache.nKvHeads() != n_kv_heads || kv_cache.headDim() != head_dim || kv_cache.deviceId() != device_id) {
        throw std::runtime_error(
            "CudaAttentionDecodeDeviceInput: KV cache shape or device does not "
            "match attention shape");
    }
}

}  // namespace detail

}  // namespace mllama

#endif