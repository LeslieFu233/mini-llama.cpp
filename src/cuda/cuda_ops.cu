// Primary header for the CUDA implementation.
// clang-format off
#include "mllama/cuda/cuda_ops.h"
// clang-format on

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <math_constants.h>
#include "mllama/utils.h"

namespace mllama{
namespace detail{

// device 函数
// wrap内部规约
template<typename T>
__device__ __forceinline__ T warpReduceSum(T v, unsigned mask = 0xffffffffu) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

template<typename T>
__device__ __forceinline__ T warpMaxMask(T v, unsigned mask = 0xffffffffu) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    return v;
}

// 强制内联的低精度快速计算版本
__device__ __forceinline__ float siluFast(float v) {
    return v / (1.0f + __expf(-v));
}

// global 函数

__global__ void siluKernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 总线程数
    int stride = gridDim.x * blockDim.x;
    int vec_n = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    // 将计算均衡负载给stride个线程
    for (int i = tid; i < vec_n; i += stride) {
        float4 v = x4[i];
        float4 r;
        r.x = siluFast(v.x);
        r.y = siluFast(v.y);
        r.z = siluFast(v.z);
        r.w = siluFast(v.w);
        y4[i] = r;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        y[i] = siluFast(x[i]);
    }
}

__global__ void elementAddKernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 总线程数
    int stride = gridDim.x * blockDim.x;
    int vec_n = n / 4;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* y4 = reinterpret_cast<float4*>(y);
    // 将计算均衡负载给stride个线程
    for (int i = tid; i < vec_n; i += stride) {
        float4 lv = a4[i];
        float4 rv = b4[i];
        float4 r;
        r.x = lv.x + rv.x;
        r.y = lv.y + rv.y;
        r.z = lv.z + rv.z;
        r.w = lv.w + rv.w;
        y4[i] = r;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        y[i] = a[i] + b[i];
    }
}

__global__ void elementMulKernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 总线程数
    int stride = gridDim.x * blockDim.x;
    int vec_n = n / 4;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* y4 = reinterpret_cast<float4*>(y);
    // 将计算均衡负载给stride个线程
    for (int i = tid; i < vec_n; i += stride) {
        float4 lv = a4[i];
        float4 rv = b4[i];
        float4 r;
        r.x = lv.x * rv.x;
        r.y = lv.y * rv.y;
        r.z = lv.z * rv.z;
        r.w = lv.w * rv.w;
        y4[i] = r;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        y[i] = a[i] * b[i];
    }
}

// 一个block代表x一行输入，即batch_size
__global__ void rmsNormKernel(const float* x, const float* weight, float* y, int n, float eps) {
    int row = blockIdx.x;
    const float* xr = x + (size_t)row * n;
    float* yr = y + (size_t)row * n;
    int tid = threadIdx.x, stride = blockDim.x;
    float acc = 0.f;
    int vec_n = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int i = tid; i < vec_n; i += stride) {
        float4 v = x4[i];
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        acc += xr[i] * xr[i];
    }

    acc = warpReduceSum(acc);
    __shared__ float s[32];
    __shared__ float scale;
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) {
        s[wid] = acc;
    }
    __syncthreads();
    if (wid == 0) {
        acc = (lane < (blockDim.x >> 5)) ? s[lane] : 0.0f;
        acc = warpReduceSum(acc);
        if (lane == 0) {
            scale = rsqrtf(acc / (float)n + eps);
        }
    }
    __syncthreads();
    float local_scale = scale;

    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* y4 = reinterpret_cast<float4*>(yr);
    for (int i = tid; i < vec_n; i += stride) {
        float4 xv = x4[i], wv = w4[i], r;
        r.x = xv.x * wv.x * local_scale;
        r.y = xv.y * wv.y * local_scale;
        r.z = xv.z * wv.z * local_scale;
        r.w = xv.w * wv.w * local_scale;
        y4[i] = r;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        yr[i] = xr[i] * weight[i] * local_scale;
    }
}

__global__ void embeddingLookupKernel(const float* __restrict__ embedding, float* __restrict__ y, int token_id, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        y[i] = embedding[token_id * dim + i];
    }
}

__global__ void embeddingLookupBatchKernel(
    const float* __restrict__ embedding,
    float* __restrict__ y,
    const int* __restrict__ token_ids,
    int num_tokens, 
    int dim
) 
{
    int row = blockIdx.y;                           // 第几个 token
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // dim 内第几个元素
    if (row >= num_tokens || i >= dim) {
        return;
    }
    int tok = token_ids[row];  // 从数组里取本行 token id
    y[(size_t)row * dim + i] = embedding[(size_t)tok * dim + i];
}

__global__ void reduceSumKernel(const float* __restrict__ x, float* __restrict__ sum, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float acc = 0.f;
    int vec_n = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < vec_n; i += stride) {
        float4 v = x4[i];
        acc += v.x + v.y + v.z + v.w;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        acc += x[i];
    }
    // 先开始wrap内部规约
    acc = warpReduceSum(acc);
    // 规约block里的所有sum，cuda里的block线程数上限就是1024，所以32大小的共享内存够了
    __shared__ float s[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    // 被写入的 wid 对应的threadIdx = 0,32,64...
    // 对应的 wid = 0,1,2...
    if (lane == 0) {
        s[wid] = acc;
    }
    __syncthreads();
    // wid == 0 是每个块里的第一个wrap
    if (wid == 0) {
        // blockDim >> 5代表实际wrap数，避免越界
        acc = (lane < (blockDim.x >> 5)) ? s[lane] : 0.0f;
        // 规约当前块的所有和
        acc = warpReduceSum(acc);
        if (lane == 0) {
            atomicAdd(sum, acc);
        }
    }
}

__global__ void reduceSquareSumKernel(const float* __restrict__ x, float* __restrict__ sum, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float acc = 0.f;
    int vec_n = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < vec_n; i += stride) {
        float4 v = x4[i];
        acc += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        acc += x[i]*x[i];
    }
    // 先开始wrap内部规约
    acc = warpReduceSum(acc);
    // 规约block里的所有sum，cuda里的block线程数上限就是1024，所以32大小的共享内存够了
    __shared__ float s[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    // 被写入的 wid 对应的threadIdx = 0,32,64...
    // 对应的 wid = 0,1,2...
    if (lane == 0) {
        s[wid] = acc;
    }
    __syncthreads();
    // wid == 0 是每个块里的第一个wrap
    if (wid == 0) {
        // blockDim >> 5代表实际wrap数，避免越界
        acc = (lane < (blockDim.x >> 5)) ? s[lane] : 0.0f;
        // 规约当前块的所有和
        acc = warpReduceSum(acc);
        if (lane == 0) {
            atomicAdd(sum, acc);
        }
    }
}

/**
* 只执行一次，根据 max_seq 和 base, head_dim提前计算出所有pos和维度的角度.所以性能相对要求没那么高
* 正弦与余弦表分别占用 : float(4B) * max_seq * head_num/2
* gridDim.x = max_seq
* blockDim.x = head_dim/2
*/
__global__ void generateRopeTableKernel(float* cos_table, float* sin_table, int max_seq, int head_dim, float base) 
{
    int pos = blockIdx.x;
    int i = threadIdx.x;
    int half = head_dim >> 1;
    if (pos >= max_seq || i >= half) {
        return;
    }

    float theta = powf(base, -2.0f * (float)i / (float)head_dim);
    float ang = (float)pos * theta;
    cos_table[pos * half + i] = cosf(ang);
    sin_table[pos * half + i] = sinf(ang);
}

/**
* gridDim = (seq_len, n_heads)
* blockDim = (head_dim/2)
* x_pos_offset     : blockIdx.x 对应的 x 内序列位置偏移（decode 为 0）
* table_pos_offset : blockIdx.x 对应的 cos/sin 表行号偏移（decode 为 pos）
*/
__global__ void ropeNormalKernel(
    float* __restrict__ x, // [x_seq_len, n_heads, head_dim]
    const float* __restrict__ cos_table,   // [max_seq, head_dim/2]
    const float* __restrict__ sin_table,   // [max_seq, head_dim/2]
    int x_pos_offset,
    int table_pos_offset,
    int n_heads,
    int head_dim
)
{
    int seq_idx = blockIdx.x;
    int head = blockIdx.y;
    int i = threadIdx.x;
    int half = head_dim >> 1;
    if (i >= half) {
        return;
    }

    int table_pos = table_pos_offset + seq_idx;
    int x_pos = x_pos_offset + seq_idx;
    float c = cos_table[(int64_t)table_pos * half + i];
    float s = sin_table[(int64_t)table_pos * half + i];

    int64_t x_i = ((int64_t)x_pos * n_heads + (int64_t)head) * head_dim + 2 * (int64_t)i;
    float x0 = x[x_i];
    float x1 = x[x_i + 1];
    x[x_i] = x0 * c - x1 * s;
    x[x_i + 1] = x0 * s + x1 * c;
}

/**
* gridDim = (seq_len, n_heads)
* blockDim = (head_dim/2)
*/
__global__ void ropeNeoxKernel(
    float* __restrict__ x, // [x_seq_len, n_heads, head_dim]
    const float* __restrict__ cos_table,   // [max_seq, head_dim/2]
    const float* __restrict__ sin_table,   // [max_seq, head_dim/2]
    int x_pos_offset,
    int table_pos_offset,
    int n_heads,
    int head_dim
)
{
    int seq_idx = blockIdx.x;
    int head = blockIdx.y;
    int i = threadIdx.x;
    int half = head_dim >> 1;
    if (i >= half) {
        return;
    }

    int table_pos = table_pos_offset + seq_idx;
    int x_pos = x_pos_offset + seq_idx;
    float c = cos_table[(int64_t)table_pos * half + i];
    float s = sin_table[(int64_t)table_pos * half + i];

    int64_t x_i = ((int64_t)x_pos * n_heads + (int64_t)head) * head_dim + (int64_t)i;
    float x0 = x[x_i];
    float x1 = x[x_i + half];
    x[x_i] = x0 * c - x1 * s;
    x[x_i + half] = x0 * s + x1 * c;
}

// in-place 版本：a 与 b 不重叠，结果写回 a
__global__ void elementAddInPlaceKernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec_n = n / 4;
    float4* a4 = reinterpret_cast<float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    for (int i = tid; i < vec_n; i += stride) {
        float4 av = a4[i];
        float4 bv = b4[i];
        av.x += bv.x;
        av.y += bv.y;
        av.z += bv.z;
        av.w += bv.w;
        a4[i] = av;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        a[i] += b[i];
    }
}

__global__ void elementMulInPlaceKernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec_n = n / 4;
    float4* a4 = reinterpret_cast<float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    for (int i = tid; i < vec_n; i += stride) {
        float4 av = a4[i];
        float4 bv = b4[i];
        av.x *= bv.x;
        av.y *= bv.y;
        av.z *= bv.z;
        av.w *= bv.w;
        a4[i] = av;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        a[i] *= b[i];
    }
}

__global__ void siluInPlaceKernel(float* __restrict__ x, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec_n = n / 4;
    float4* x4 = reinterpret_cast<float4*>(x);
    for (int i = tid; i < vec_n; i += stride) {
        float4 v = x4[i];
        v.x = siluFast(v.x);
        v.y = siluFast(v.y);
        v.z = siluFast(v.z);
        v.w = siluFast(v.w);
        x4[i] = v;
    }
    for (int i = vec_n * 4 + tid; i < n; i += stride) {
        x[i] = siluFast(x[i]);
    }
}

// 单行 softmax（x 为 1D 向量）
__global__ void softmaxKernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = blockDim.x >> 5;
    __shared__ float s[32];

    float local_max = -CUDART_INF_F;
    for (int i = tid; i < n; i += stride) {
        local_max = fmaxf(local_max, x[i]);
    }
    local_max = warpMaxMask(local_max);
    if (lane == 0) {
        s[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < n_warps) ? s[lane] : -CUDART_INF_F;
        v = warpMaxMask(v);
        if (lane == 0) {
            s[0] = v;
        }
    }
    __syncthreads();
    float m = s[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        local_sum += __expf(x[i] - m);
    }
    local_sum = warpReduceSum(local_sum);
    if (lane == 0) {
        s[wid] = local_sum;
    }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < n_warps) ? s[lane] : 0.0f;
        v = warpReduceSum(v);
        if (lane == 0) {
            s[0] = v;
        }
    }
    __syncthreads();
    float inv_sum = 1.0f / s[0];

    for (int i = tid; i < n; i += stride) {
        y[i] = __expf(x[i] - m) * inv_sum;
    }
}
// -------------------- raw-pointer launch 层 --------------------

constexpr int kElementwiseBlock = 256;
constexpr int kElementwiseMaxGrid = 4096;

int elementwiseGrid(int n) {
    int blocks = (n + kElementwiseBlock - 1) / kElementwiseBlock;
    if (blocks <= 0) {
        blocks = 1;
    }
    if (blocks > kElementwiseMaxGrid) {
        blocks = kElementwiseMaxGrid;
    }
    return blocks;
}

void launchRmsNorm(const float* x, const float* w, float* y, int rows, int n, float eps) {
    if (x == nullptr || w == nullptr || y == nullptr) {
        throw std::runtime_error("CudaRmsNorm: null pointer");
    }
    if (rows <= 0 || n <= 0) {
        throw std::runtime_error("CudaRmsNorm: rows and n must be positive");
    }
    dim3 grid(rows);
    dim3 block(kElementwiseBlock);
    rmsNormKernel<<<grid, block>>>(x, w, y, n, eps);
}

void launchSilu(const float* x, float* y, int n) {
    if (x == nullptr || y == nullptr) {
        throw std::runtime_error("CudaSilu: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaSilu: n must be positive");
    }
    siluKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(x, y, n);
}

void launchSiluInPlace(float* x, int n) {
    if (x == nullptr) {
        throw std::runtime_error("CudaSilu: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaSilu: n must be positive");
    }
    siluInPlaceKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(x, n);
}

void launchElementwiseAdd(const float* a, const float* b, float* y, int n) {
    if (a == nullptr || b == nullptr || y == nullptr) {
        throw std::runtime_error("CudaElementwiseAdd: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaElementwiseAdd: n must be positive");
    }
    elementAddKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(a, b, y, n);
}

void launchElementwiseAddInPlace(float* a, const float* b, int n) {
    if (a == nullptr || b == nullptr) {
        throw std::runtime_error("CudaElementwiseAdd: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaElementwiseAdd: n must be positive");
    }
    elementAddInPlaceKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(a, b, n);
}

void launchElementwiseMul(const float* a, const float* b, float* y, int n) {
    if (a == nullptr || b == nullptr || y == nullptr) {
        throw std::runtime_error("CudaElementwiseMul: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaElementwiseMul: n must be positive");
    }
    elementMulKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(a, b, y, n);
}

void launchElementwiseMulInPlace(float* a, const float* b, int n) {
    if (a == nullptr || b == nullptr) {
        throw std::runtime_error("CudaElementwiseMul: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaElementwiseMul: n must be positive");
    }
    elementMulInPlaceKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(a, b, n);
}

void launchAddBiasInPlace(float* y, const float* bias, int n) {
    if (y == nullptr || bias == nullptr) {
        throw std::runtime_error("CudaAddBias: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaAddBias: n must be positive");
    }
    elementAddInPlaceKernel<<<elementwiseGrid(n), kElementwiseBlock>>>(y, bias, n);
}

void launchEmbeddingLookup(const float* embedding, float* y, int token_id, int dim) {
    if (embedding == nullptr || y == nullptr) {
        throw std::runtime_error("CudaEmbeddingLookup: null pointer");
    }
    if (token_id < 0 || dim <= 0) {
        throw std::runtime_error("CudaEmbeddingLookup: invalid token_id or dim");
    }
    dim3 grid(static_cast<unsigned>((dim + kElementwiseBlock - 1) / kElementwiseBlock));
    dim3 block(kElementwiseBlock);
    embeddingLookupKernel<<<grid, block>>>(embedding, y, token_id, dim);
}

void launchGenerateRopeTable(float* cos_table, float* sin_table, int max_seq_len, int head_dim, float base) {
    if (cos_table == nullptr || sin_table == nullptr) {
        throw std::runtime_error("CudaRope: null table pointer");
    }
    if (max_seq_len <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        throw std::runtime_error("CudaRope: invalid max_seq_len or head_dim");
    }
    const int half = head_dim >> 1;
    if (half > 1024) {
        throw std::runtime_error("CudaRope: head_dim / 2 exceeds block size limit");
    }
    dim3 grid(static_cast<unsigned>(max_seq_len));
    dim3 block(static_cast<unsigned>(half));
    generateRopeTableKernel<<<grid, block>>>(cos_table, sin_table, max_seq_len, head_dim, base);
}

void launchRope(float* x, const float* cos_table, const float* sin_table, int x_pos_offset, int table_pos_offset,
                int seq_len, int heads, int head_dim, RopeType rope_type) {
    if (x == nullptr || cos_table == nullptr || sin_table == nullptr) {
        throw std::runtime_error("CudaRope: null pointer");
    }
    if (seq_len <= 0 || heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        throw std::runtime_error("CudaRope: invalid rope shape");
    }
    if (x_pos_offset < 0 || table_pos_offset < 0) {
        throw std::runtime_error("CudaRope: negative position offset");
    }
    const int half = head_dim >> 1;
    if (half > 1024) {
        throw std::runtime_error("CudaRope: head_dim / 2 exceeds block size limit");
    }
    dim3 grid(static_cast<unsigned>(seq_len), static_cast<unsigned>(heads));
    dim3 block(static_cast<unsigned>(half));
    if (rope_type == RopeType::kNormal) {
        ropeNormalKernel<<<grid, block>>>(x, cos_table, sin_table, x_pos_offset, table_pos_offset, heads, head_dim);
    } else {
        ropeNeoxKernel<<<grid, block>>>(x, cos_table, sin_table, x_pos_offset, table_pos_offset, heads, head_dim);
    }
}

void launchSoftmax(const float* x, float* y, int n) {
    if (x == nullptr || y == nullptr) {
        throw std::runtime_error("CudaSoftmax: null pointer");
    }
    if (n <= 0) {
        throw std::runtime_error("CudaSoftmax: n must be positive");
    }
    softmaxKernel<<<1, kElementwiseBlock>>>(x, y, n);
}

} // namespace detail

namespace {
void ensureNonEmpty(const CudaTensor& t, const char* name, int device_id) {
    if (t.empty()) {
        throw std::runtime_error(std::string(name) + " is empty");
    }
    if (t.deviceId() != device_id) {
        throw std::runtime_error(std::string(name) + " is on a different CUDA device");
    }
}

void ensureSameTensorShape(const CudaTensor& a, const CudaTensor& b, const char* caller) {
    if (a.shape() != b.shape()) {
        throw std::runtime_error(std::string(caller) + ": tensor shape mismatch");
    }
}

int positiveSizeFromShape(const std::vector<int>& shape, const char* caller) {
    if (shape.size() != 1 || shape[0] <= 0) {
        throw std::runtime_error(std::string(caller) + ": expected 1D positive shape");
    }
    return shape[0];
}
}  // namespace

CudaTensor cudaEmbeddingLookupDeviceWeight(const void* embedding_data, const std::vector<int>& embedding_shape,
                                           int token_id, int device_id) {
    if (embedding_data == nullptr) {
        throw std::runtime_error("CudaEmbeddingLookup: device embedding pointer is null");
    }
    if (embedding_shape.size() != 2 || embedding_shape[0] <= 0 || embedding_shape[1] <= 0) {
        throw std::runtime_error("CudaEmbeddingLookup: expected embedding shape [vocab, dim]");
    }
    if (token_id < 0 || token_id >= embedding_shape[0]) {
        throw std::out_of_range("CudaEmbeddingLookup: token_id out of range");
    }
    const int dim = embedding_shape[1];
    CudaTensor y({dim}, device_id);
    cudaSetDevice(device_id);
    detail::launchEmbeddingLookup(static_cast<const float*>(embedding_data), static_cast<float*>(y.data()), token_id,
                                  dim);
    cuda::checkLastKernel("embeddingLookupKernel");
    return y;
}

CudaTensor cudaRmsNormDeviceInput(const CudaTensor& x, const Tensor& weight, float eps, int device_id) {
    ensureNonEmpty(x, "cudaRmsNormDeviceWeight x", device_id);
    if (weight.data.empty()) {
        throw std::runtime_error("CudaRmsNorm: weight is empty");
    }
    const size_t bytes = weight.data.size() * sizeof(float);
    CudaDeviceBuffer w_dev(bytes, device_id);
    w_dev.upload(weight.data.data(), bytes);
    return cudaRmsNormDeviceWeight(x, w_dev.data(), weight.shape, eps, device_id);
}

CudaTensor cudaRmsNormDeviceWeight(const CudaTensor& x, const void* weight_data, const std::vector<int>& weight_shape,
                                   float eps, int device_id) {
    ensureNonEmpty(x, "cudaRmsNormDeviceWeight x", device_id);
    if (weight_data == nullptr) {
        throw std::runtime_error("CudaRmsNorm: device weight pointer is null");
    }
    const int n = positiveSizeFromShape(weight_shape, "CudaRmsNorm");
    if (x.size() % static_cast<size_t>(n) != 0) {
        throw std::runtime_error("CudaRmsNorm: x size is not divisible by weight size");
    }
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(n));
    CudaTensor y(x.shape(), device_id);
    cudaSetDevice(device_id);
    detail::launchRmsNorm(static_cast<const float*>(x.data()), static_cast<const float*>(weight_data),
                          static_cast<float*>(y.data()), rows, n, eps);
    cuda::checkLastKernel("rmsNormKernel");
    return y;
}

CudaTensor cudaSiluDeviceInput(const CudaTensor& x, int device_id) {
    ensureNonEmpty(x, "cudaSiluDeviceInput x", device_id);
    const int n = static_cast<int>(x.size());
    CudaTensor y(x.shape(), device_id);
    cudaSetDevice(device_id);
    detail::launchSilu(static_cast<const float*>(x.data()), static_cast<float*>(y.data()), n);
    cuda::checkLastKernel("siluKernel");
    return y;
}

CudaTensor cudaElementwiseMulDeviceInput(const CudaTensor& a, const CudaTensor& b, int device_id) {
    ensureNonEmpty(a, "cudaElementwiseMulDeviceInput a", device_id);
    ensureNonEmpty(b, "cudaElementwiseMulDeviceInput b", device_id);
    ensureSameTensorShape(a, b, "CudaElementwiseMul");
    const int n = static_cast<int>(a.size());
    CudaTensor y(a.shape(), device_id);
    cudaSetDevice(device_id);
    detail::launchElementwiseMul(static_cast<const float*>(a.data()), static_cast<const float*>(b.data()),
                                 static_cast<float*>(y.data()), n);
    cuda::checkLastKernel("elementMulKernel");
    return y;
}

CudaTensor cudaElementwiseAddDeviceInput(const CudaTensor& a, const CudaTensor& b, int device_id) {
    ensureNonEmpty(a, "cudaElementwiseAddDeviceInput a", device_id);
    ensureNonEmpty(b, "cudaElementwiseAddDeviceInput b", device_id);
    ensureSameTensorShape(a, b, "CudaElementwiseAdd");
    const int n = static_cast<int>(a.size());
    CudaTensor y(a.shape(), device_id);
    cudaSetDevice(device_id);
    detail::launchElementwiseAdd(static_cast<const float*>(a.data()), static_cast<const float*>(b.data()),
                                 static_cast<float*>(y.data()), n);
    cuda::checkLastKernel("elementAddKernel");
    return y;
}

CudaTensor cudaElementwiseAddDeviceWeight(const CudaTensor& a, const void* b_data, const std::vector<int>& b_shape,
                                          int device_id) {
    ensureNonEmpty(a, "cudaElementwiseAddDeviceWeight a", device_id);
    if (b_data == nullptr) {
        throw std::runtime_error("CudaElementwiseAdd: device weight pointer is null");
    }
    size_t b_numel = 1;
    for (int d : b_shape) {
        if (d <= 0) {
            throw std::runtime_error("CudaElementwiseAdd: invalid b shape");
        }
        b_numel *= static_cast<size_t>(d);
    }
    if (b_numel != a.size()) {
        throw std::runtime_error("CudaElementwiseAdd: a and device weight numel mismatch");
    }
    const int n = static_cast<int>(a.size());
    CudaTensor y(a.shape(), device_id);
    cudaSetDevice(device_id);
    detail::launchElementwiseAdd(static_cast<const float*>(a.data()), static_cast<const float*>(b_data),
                                 static_cast<float*>(y.data()), n);
    cuda::checkLastKernel("elementAddKernel");
    return y;
}

Tensor cudaRmsNorm(const Tensor& x, const Tensor& weight, float eps, int device_id) {
    CudaTensor x_dev = cudaTensorFromHost(x, device_id);
    CudaTensor y_dev = cudaRmsNormDeviceInput(x_dev, weight, eps, device_id);
    return y_dev.download();
}

Tensor cudaSilu(const Tensor& x, int device_id) {
    CudaTensor x_dev = cudaTensorFromHost(x, device_id);
    CudaTensor y_dev = cudaSiluDeviceInput(x_dev, device_id);
    return y_dev.download();
}

Tensor cudaElementwiseMul(const Tensor& a, const Tensor& b, int device_id) {
    CudaTensor a_dev = cudaTensorFromHost(a, device_id);
    CudaTensor b_dev = cudaTensorFromHost(b, device_id);
    CudaTensor y_dev = cudaElementwiseMulDeviceInput(a_dev, b_dev, device_id);
    return y_dev.download();
}

Tensor cudaElementwiseAdd(const Tensor& a, const Tensor& b, int device_id) {
    CudaTensor a_dev = cudaTensorFromHost(a, device_id);
    CudaTensor b_dev = cudaTensorFromHost(b, device_id);
    CudaTensor y_dev = cudaElementwiseAddDeviceInput(a_dev, b_dev, device_id);
    return y_dev.download();
}

Tensor cudaSoftmax(const Tensor& x, int device_id) {
    if (x.dimsNum() != 1 || x.shape[0] <= 0) {
        throw std::runtime_error("CudaSoftmax: expected 1D non-empty tensor");
    }
    const int n = x.shape[0];
    CudaTensor x_dev = cudaTensorFromHost(x, device_id);
    CudaTensor y_dev({n}, device_id);
    cudaSetDevice(device_id);
    detail::launchSoftmax(static_cast<const float*>(x_dev.data()), static_cast<float*>(y_dev.data()), n);
    cuda::checkLastKernel("softmaxKernel");
    return y_dev.download();
}

void cudaRopeGenerateTables(void* cos_table, void* sin_table, int max_seq_len, int head_dim, float theta,
                            int device_id) {
    if (cos_table == nullptr || sin_table == nullptr) {
        throw std::runtime_error("CudaRope: table pointer is null");
    }
    cudaSetDevice(device_id);
    detail::launchGenerateRopeTable(static_cast<float*>(cos_table), static_cast<float*>(sin_table), max_seq_len,
                                    head_dim, theta);
    cuda::checkLastKernel("generateRopeTableKernel");
}

void cudaRopeDeviceInputWithTable(CudaTensor& q, CudaTensor& k, const void* cos_table, const void* sin_table, int pos,
                                  int n_heads, int n_kv_heads, int head_dim, RopeType rope_type, int device_id) {
    ensureNonEmpty(q, "cudaRope q", device_id);
    ensureNonEmpty(k, "cudaRope k", device_id);
    if (cos_table == nullptr || sin_table == nullptr) {
        throw std::runtime_error("CudaRope: table pointer is null");
    }
    if (pos < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        throw std::runtime_error("CudaRope: invalid rope shape or position");
    }
    if (q.size() != static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim)) {
        throw std::runtime_error("CudaRope: q size does not match n_heads * head_dim");
    }
    if (k.size() != static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim)) {
        throw std::runtime_error("CudaRope: k size does not match n_kv_heads * head_dim");
    }
    cudaSetDevice(device_id);
    detail::launchRope(static_cast<float*>(q.data()), static_cast<const float*>(cos_table),
                       static_cast<const float*>(sin_table), 0, pos, 1, n_heads, head_dim, rope_type);
    detail::launchRope(static_cast<float*>(k.data()), static_cast<const float*>(cos_table),
                       static_cast<const float*>(sin_table), 0, pos, 1, n_kv_heads, head_dim, rope_type);
    cuda::checkLastKernel(rope_type == RopeType::kNormal ? "ropeNormalKernel" : "ropeNeoxKernel");
}

void cudaRopeDeviceInput(CudaTensor& q, CudaTensor& k, int n_heads, int n_kv_heads, int head_dim, int pos, float theta,
                         RopeType rope_type, int device_id) {
    if (pos < 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        throw std::runtime_error("CudaRope: invalid position or head_dim");
    }
    // 兼容接口：每次调用现场生成 [pos + 1, head_dim / 2] 的表；热路径请用 WithTable 预生成
    const size_t table_elems = static_cast<size_t>(pos + 1) * static_cast<size_t>(head_dim / 2);
    const size_t table_bytes = table_elems * sizeof(float);
    CudaDeviceBuffer cos_dev(table_bytes, device_id);
    CudaDeviceBuffer sin_dev(table_bytes, device_id);
    cudaRopeGenerateTables(cos_dev.data(), sin_dev.data(), pos + 1, head_dim, theta, device_id);
    cudaRopeDeviceInputWithTable(q, k, cos_dev.data(), sin_dev.data(), pos, n_heads, n_kv_heads, head_dim, rope_type,
                                 device_id);
}

void cudaRope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type, int device_id) {
    if (q.dimsNum() != 2 || k.dimsNum() != 2) {
        throw std::runtime_error("CudaRope: expected q/k shape [heads, head_dim]");
    }
    const int n_heads = q.shape[0];
    const int n_kv_heads = k.shape[0];
    if (n_heads <= 0 || n_kv_heads <= 0 || q.shape[1] <= 0 || k.shape[1] != q.shape[1]) {
        throw std::runtime_error("CudaRope: q/k shape mismatch");
    }
    CudaTensor q_dev = cudaTensorFromHost(q, device_id);
    CudaTensor k_dev = cudaTensorFromHost(k, device_id);
    cudaRopeDeviceInput(q_dev, k_dev, n_heads, n_kv_heads, q.shape[1], pos, theta, rope_type, device_id);
    q = q_dev.download();
    k = k_dev.download();
}

} // namespace mllama