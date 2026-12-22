// Primary header for the CUDA implementation.
// clang-format off
#include "mllama/cuda/cuda_ops.h"
// clang-format on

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
* gridDim = (n_seq, n_heads)
* blockDim = (head_dim/2)
*/
__global__ void ropeNormalKernel(
    float* __restrict__ x, // [n_seq, n_heads, head_dim]
    const float* __restrict__ cos_table,   // [max_seq, head_dim/2]
    const float* __restrict__ sin_table,   // [max_seq, head_dim/2]
    int seq_len, 
    int n_heads, 
    int head_dim
)
{
    int pos = blockIdx.x;   // token 位置
    int head = blockIdx.y;  // 第几个 head
    int i = threadIdx.x;    // 第几对 (0..head_dim/2-1)

    if (pos >= seq_len) {
        return;
    }
    int half = head_dim >> 1;
    if (i >= half) {
        return;
    }

    float c = cos_table[pos * half + i];
    float s = sin_table[pos * half + i];

    // 处理 q 和 k 对应位置（q/k 形状 [head_dim]）
    int64_t x_i = (int64_t)pos * n_heads * head_dim + (int64_t)head * head_dim + 2 * (int64_t)i;
    float x0 = x[x_i];
    float x1 = x[x_i + 1];
    x[x_i] = x0 * c - x1 * s;
    x[x_i + 1] = x0 * s + x1 * c;
}

/**
* gridDim = (n_seq, n_heads)
* blockDim = (head_dim/2)
*/
__global__ void ropeNeoxKernel(
    float* __restrict__ x, // [n_seq, n_heads, head_dim]
    const float* __restrict__ cos_table,   // [max_seq, head_dim/2]
    const float* __restrict__ sin_table,   // [max_seq, head_dim/2]
    int seq_len, 
    int n_heads, 
    int head_dim
)
{
    int pos = blockIdx.x;   // token 位置
    int head = blockIdx.y;  // 第几个 head
    int i = threadIdx.x;    // 第几对 (0..head_dim/2-1)

    if (pos >= seq_len) {
        return;
    }
    int half = head_dim >> 1;
    if (i >= half) {
        return;
    }

    float c = cos_table[pos * half + i];
    float s = sin_table[pos * half + i];

    // 处理 q 和 k 对应位置（q/k 形状 [head_dim]）
    int64_t x_i = (int64_t)pos * n_heads * head_dim + (int64_t)head * head_dim + (int64_t)i;
    float x0 = x[x_i];
    float x1 = x[x_i + half];
    x[x_i] = x0 * c - x1 * s;
    x[x_i + half] = x0 * s + x1 * c;
}
} // namespace detail
} // namespace mllama