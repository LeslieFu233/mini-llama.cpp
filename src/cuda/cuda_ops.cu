// Primary header for the CUDA implementation.
// clang-format off
#include "mllama/cuda/cuda_ops.h"
// clang-format on

namespace mllama{
namespace detail{

// device 函数
// wrap内部规约
template<typename T>
__device__ __forceinline__ T warpReduceSum(T v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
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
    if (lane == 0)
        s[wid] = acc;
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
} // namespace detail
} // namespace mllama