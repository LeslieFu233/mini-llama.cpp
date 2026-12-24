#include <cassert>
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

// warp内部规约
template<typename T>
__device__ __forceinline__ T warpReduceSum(T v, unsigned mask = 0xffffffffu) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

template<typename T>
__device__ __forceinline__ T warpReduceMax(T v, unsigned mask = 0xffffffffu) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    return v;
}

__device__ __forceinline__
float blockReduceSum(float v)
{
    __shared__ float w[32];

    const int kWarp = threadIdx.x >> 5;
    const int kLane = threadIdx.x & 31;

    const int n_warps = blockDim.x >> 5;

    // Warp 内规约
    v = warpReduceSum(v);

    if (kLane == 0)
    {
        w[kWarp] = v;
    }

    __syncthreads();

    // 第一个 Warp 负责合并其他 Warp 的结果
    if (kWarp == 0)
    {
        v = kLane < n_warps ? w[kLane] : 0.0f;

        v = warpReduceSum(v);

        if (kLane == 0)
        {
            w[0] = v;
        }
    }

    __syncthreads();

    float result = w[0];

    __syncthreads();

    return result;
}

__device__ __forceinline__ float blockReduceMax(float v)
{
    __shared__ float w[32];

    const int kWarp = threadIdx.x >> 5;
    const int kLane = threadIdx.x & 31;

    const int n_warps = blockDim.x >> 5;

    v = warpReduceMax(v);

    // 每个warp的最大值写到共享内存，让第一个warp去处理
    if (kLane == 0) {
        w[kWarp] = v;
    }

    __syncthreads();

    if (kWarp == 0) {
        v = kLane < n_warps ? w[kLane] : -CUDART_INF_F;

        v = warpReduceMax(v);

        if (kLane == 0) {
            w[0] = v;
        }
    }

    __syncthreads();

    float result = w[0];

    __syncthreads();

    return result;
}

/**
 * 单 Token Decode Attention - Split KV
 *
 * q          : [n_heads, head_dim]
 * k_cache    : [max_seq_len, n_kv_heads, head_dim]
 * v_cache    : [max_seq_len, n_kv_heads, head_dim]
 *
 * m_partial  : [n_heads, n_splits]
 * l_partial  : [n_heads, n_splits]
 * u_partial  : [n_heads, n_splits, head_dim]
 *
 * grid  = (n_heads, n_splits)
 * block = (128)
 */
template<int CHUNK_SIZE>
__global__ void decodeAttentionSplitKernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ m_partial,
    float* __restrict__ l_partial,
    float* __restrict__ u_partial,
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale)
{
    const int q_head = blockIdx.x;
    const int split = blockIdx.y;

    const int tid = threadIdx.x;
    // warp 序号
    const int kWarp = tid >> 5;
    // warp lane 槽位
    const int kLane = tid & 31;

    const int n_warps = blockDim.x >> 5;
    const int n_splits = gridDim.y;

    const int kvGroup = n_heads / n_kv_heads;
    const int kv_head = q_head / kvGroup;

    const int seq_len = pos + 1;
    const int seq_start = split * CHUNK_SIZE;
    const int chunk_len = min(CHUNK_SIZE, seq_len - seq_start);

    if (chunk_len <= 0) {
        return;
    }

    // 当前 Block 的中间结果偏移，实际上是 blockIdx.x * blockDim.y + blockIdx.y
    const int64_t partial_idx = (int64_t)q_head * n_splits + split;

    // 当前 Query Head
    const float* q_base = q + (int64_t)q_head * head_dim;

    // 当前 Chunk 的局部 Attention Score
    __shared__ float scores[CHUNK_SIZE];

    for (int i = kWarp; i < chunk_len; i += n_warps) {
        const int seq = seq_start + i;
        const float* k_base = k_cache + ((int64_t)seq * n_kv_heads + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = kLane; d < head_dim; d += 32) {
            acc = fmaf(q_base[d], k_base[d], acc);
        }
        acc = warpReduceSum(acc);
        if (kLane == 0) {
            scores[i] = acc * scale;
        }
    }

    // 保证所有 Warp 都已经写完 scores
    __syncthreads();

    // 这是每个线程的本地max
    float local_max = -CUDART_INF_F;

    for (int i = tid; i < chunk_len; i += blockDim.x) {
        local_max = fmaxf(local_max, scores[i]);
    }
    // 计算块内局部最大值
    const float m = blockReduceMax(local_max);
    float local_sum = 0.0f;
    for (int i = tid; i < chunk_len; i += blockDim.x) {
        const float weight = expf(scores[i] - m);
        // 原地复用 Shared Memory
        scores[i] = weight;
        local_sum += weight;
    }
    const float l = blockReduceSum(local_sum);

    if (tid == 0) {
        m_partial[partial_idx] = m;
        l_partial[partial_idx] = l;
    }

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < chunk_len; ++i) {
            const int seq = seq_start + i;
            const float* v_base = v_cache + ((int64_t)seq * n_kv_heads + kv_head) * head_dim;
            acc = fmaf(scores[i], v_base[d], acc);
        }
        u_partial[partial_idx * head_dim + d] = acc;
    }
}

/**
 * m_partial : [n_heads, n_splits]
 * l_partial : [n_heads, n_splits]
 * u_partial : [n_heads, n_splits, head_dim]
 *
 * out       : [n_heads, head_dim]
 *
 * grid  = (n_heads)
 * block = (128)
 *
 * dynamic shared memory:
 *     n_splits * sizeof(float)
 */
__global__ void decodeAttentionMergeKernel(
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    const float* __restrict__ u_partial,
    float* __restrict__ out,
    int n_splits,
    int head_dim)
{
    const int q_head = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t base = (int64_t)q_head * n_splits;
    // 保存每个 Split 的修正系数
    extern __shared__ float alpha[];
    float local_max = -CUDART_INF_F;
    for (int i = tid; i < n_splits; i += blockDim.x)
    {
        local_max = fmaxf(local_max, m_partial[base + i]);
    }
    const float M = blockReduceMax(local_max);
    float local_sum = 0.0f;
    for (int i = tid; i < n_splits; i += blockDim.x) {
        const float weight = expf(m_partial[base + i] - M);
        alpha[i] = weight;
        local_sum = fmaf(weight, l_partial[base + i], local_sum);
    }
    const float L = blockReduceSum(local_sum);
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < n_splits; ++i) {
            const float* u_base = u_partial + (base + i) * head_dim;
            acc = fmaf(alpha[i], u_base[d], acc);
        }
        // 全局 Softmax 归一化
        out[(int64_t)q_head * head_dim + d] = acc / L;
    }
}


size_t getDecodeAttentionWorkspaceSize(int max_seq_len, int n_heads, int head_dim, int attention_chunk_size)
{
    const int maxSplits = CEIL(max_seq_len, attention_chunk_size);
    const size_t count = static_cast<size_t>(n_heads) * maxSplits;
    return count * (static_cast<size_t>(head_dim) + 2) * sizeof(float);
}

constexpr int kAttentionChunkSize = 256;
constexpr int kAttentionBlockSize = 128;

static_assert(kAttentionBlockSize % 32 == 0);
static_assert(kAttentionBlockSize <= 1024);

}  // namespace detail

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
    if (q.deviceId() != device_id) {
        throw std::runtime_error("CudaAttention: input q is on a different CUDA device");
    }
    if (kv_cache.deviceId() != device_id) {
        throw std::runtime_error("CudaAttention: kv cache is on a different CUDA device");
    }
    if (q.empty()) {
        throw std::runtime_error("CudaAttention: input q pointer is null");
    }
    if (pos < 0 ||
        pos >= kv_cache.maxSeqLen() || 
        n_heads <= 0 ||
        n_kv_heads <= 0 ||
        head_dim <= 0 ||
        n_heads % n_kv_heads != 0)
    {
        throw std::runtime_error("CudaAttention: invalidValue");
    }

    const int seqLen = pos + 1;
    const int nSplits = CEIL(seqLen, detail::kAttentionChunkSize);
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    const void* k_cache_base = kv_cache.keysData() + layer * kv_cache.maxSeqLen()*
}

}  // namespace mllama

#endif