// Primary header for the CUDA implementation.
// clang-format off
#include "mllama/cuda/cuda_quant.h"
// clang-format on

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "mllama/cuda/cuda_runtime.h"
#include "mllama/ops.h"

#include "cuda_internal.h"
namespace mllama {
namespace detail {
constexpr unsigned int kThreadsPerBlock = 256;

__device__ float halfBitsToFloat(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(raw);
}

// kernels
template <unsigned int BlockThreads>
// __restrict__ 声明
__global__ void q80LinearKernel(
    const float* __restrict__ x, 
    const BlockQ80* __restrict__ weight, 
    float* __restrict__ y,
    int rows, 
    int in_features, 
    int out_features, 
    int blocks_per_row
) 
{
    const int batch = blockIdx.y;
    const int kOutId = blockIdx.x;
    if (batch >= rows || kOutId >= out_features) {
        return;
    }
    const int kLane = threadIdx.x & 31;
    const int kWarp = threadIdx.x >> 5;
    
    static_assert(BlockThreads % 32 == 0 && BlockThreads <= 1024);
    constexpr int kWarpsPerBlock = BlockThreads / 32;
    static_assert((kWarpsPerBlock & (kWarpsPerBlock - 1)) == 0, "warps must be power of 2");
    
    const float* xr = x + (size_t)batch * in_features;
    const BlockQ80* wrow = weight + (size_t)kOutId * blocks_per_row;
    float* yw = y + (size_t)batch * out_features;
    float acc = 0.f;
    for (int b = kWarp; b < blocks_per_row; b += kWarpsPerBlock) {
        const BlockQ80* w = wrow + b;
        int col = (b << 5) + kLane;
        // __ldg 声明 read only
        float v = (col < in_features) ? __ldg(xr + col) : 0.f;
        float s = v * (float)__ldg(w->qs+kLane);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            // 同wrap规约，按offset求和
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        acc += (kLane == 0 ? halfBitsToFloat(w->d) * s : 0.f);
    }
    __shared__ float warp_sum[kWarpsPerBlock];
    if (kLane == 0) {
        warp_sum[kWarp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < kWarpsPerBlock) {
        float v = warp_sum[threadIdx.x];
        const unsigned mask = (1u << kWarpsPerBlock) - 1;
#pragma unroll
        for (int off = kWarpsPerBlock >> 1; off > 0; off >>= 1) {
            v += __shfl_xor_sync(mask, v, off);
        }
        if (threadIdx.x == 0) {
            yw[kOutId] = v;
        }
    }
}

// check
int inputFeaturesFromShape(
    const std::vector<int>& x_shape, 
    const std::string& x_shape_str)
{
    if (x_shape.size() == 1) {
        return x_shape[0];
    }
    if (x_shape.size() == 2) {
        return x_shape[1];
    }
    throw std::runtime_error(
        "Linear: expected x shape [in_features] or [batch, in_features], "
        "got " +
        x_shape_str);
}

template<int kQBlockSize>
void validateLinearShape(const std::vector<int>& x_shape, const std::string& x_shape_str,
                            const std::vector<int>& weight_shape, size_t block_count) {
    if (weight_shape.size() != 2) {
        throw std::runtime_error("Linear: expected weight shape [out_features, in_features]");
    }
    int in_features = inputFeaturesFromShape(x_shape, x_shape_str);
    if (in_features <= 0 || weight_shape[0] <= 0 || weight_shape[1] <= 0) {
        throw std::runtime_error("Linear: empty tensors are not supported");
    }
    if (weight_shape[1] != in_features) {
        throw std::runtime_error("Linear: dimension mismatch x=" + x_shape_str + " weight=[" +
                                 std::to_string(weight_shape[0]) + ", " + std::to_string(weight_shape[1]) + "]");
    }
    int blocks_per_row = ceilSize(in_features, kQBlockSize);
    size_t expected_blocks = static_cast<size_t>(weight_shape[0]) * blocks_per_row;
    if (block_count != expected_blocks) {
        throw std::runtime_error("Linear: block count mismatch: expected " + std::to_string(expected_blocks) +
                                 ", got " + std::to_string(block_count));
    }
}

void validateQ80LinearInputs(const Tensor& x, const std::vector<int>& weight_shape, size_t block_count) {
    validateLinearShape<kQ80BlockSize>(x.shape, shapeToString(x.shape), weight_shape, block_count);
}

// 供 forward 复用的 raw-pointer launch：x [rows, in_features], w [out_features, in_features] Q8_0, y [rows, out_features]
void launchQ80Linear(const float* x, const void* weight, float* y, int rows, int in_features, int out_features) {
    if (x == nullptr || weight == nullptr || y == nullptr) {
        throw std::runtime_error("CudaQ80Linear: null pointer");
    }
    if (rows <= 0 || in_features <= 0 || out_features <= 0) {
        throw std::runtime_error("CudaQ80Linear: invalid dimensions");
    }
    int blocks_per_row = ceilSize(in_features, kQ80BlockSize);
    dim3 grid(out_features, rows);
    dim3 block(kThreadsPerBlock);
    q80LinearKernel<kThreadsPerBlock><<<grid, block>>>(
        x,
        static_cast<const BlockQ80*>(weight),
        y,
        rows,
        in_features,
        out_features,
        blocks_per_row);
}

// callers
CudaTensor cudaQ80LinearWithDeviceInput(
    const CudaTensor& x,                                        
    const void* q8_0_device,                                    
    size_t q8_0_block_count,                                
    const std::vector<int>& weight_shape,                        
    int device_id
)
{
    if (q8_0_device == nullptr) {
        throw std::runtime_error("CudaQ80Linear: device weight pointer is null");
    }
    if (x.deviceId() != device_id) {
        throw std::runtime_error("CudaQ80Linear: input tensor is on a different CUDA device");
    }
    validateLinearShape<kQ80BlockSize>(x.shape(), shapeToString(x.shape()), weight_shape, q8_0_block_count);
    bool input_is_1d = x.numDims() == 1;
    int rows = input_is_1d ? 1 : x.shape()[0];
    int in_features = input_is_1d ? x.shape()[0] : x.shape()[1];
    int out_features = weight_shape[0];
    int blocks_per_row = ceilSize(in_features, kQ80BlockSize);

    CudaTensor y(input_is_1d ? std::vector<int>{out_features} : std::vector<int>{rows, out_features}, device_id);
    dim3 grid(out_features, rows);
    dim3 block(kThreadsPerBlock);
    q80LinearKernel<kThreadsPerBlock><<<grid, block>>>(
        static_cast<const float*>(x.data()), 
        static_cast<const BlockQ80*>(q8_0_device), 
        static_cast<float*>(y.data()), 
        rows, 
        in_features, 
        out_features, 
        blocks_per_row
    );
    cuda::checkLastKernel("q80LinearKernel");
    return y;
}

Tensor cudaQ80LinearWithDevicePointer(
    const Tensor& x, 
    const void* q8_0_device, 
    size_t q8_0_block_count,
    const std::vector<int>& weight_shape, 
    const Tensor* bias, 
    int device_id
) 
{
    if (q8_0_device == nullptr) {
        throw std::runtime_error("CudaQ80Linear: device weight pointer is null");
    }
    validateLinearShape<kQ80BlockSize>(x.shape, shapeToString(x.shape), weight_shape, q8_0_block_count);

    bool input_is_1d = x.dimsNum() == 1;
    int rows = input_is_1d ? 1 : x.shape[0];
    int in_features = input_is_1d ? x.shape[0] : x.shape[1];
    int out_features = weight_shape[0];
    int blocks_per_row = (in_features + kQ80BlockSize - 1) / kQ80BlockSize;

    Tensor y(input_is_1d ? std::vector<int>{out_features} : std::vector<int>{rows, out_features}, 0.0f);
    CudaDeviceBuffer x_dev(x.totalShapeNum() * sizeof(float), device_id);
    CudaDeviceBuffer y_dev(y.totalShapeNum() * sizeof(float), device_id);
    x_dev.upload(x.data.data(), x.totalShapeNum() * sizeof(float));

    dim3 block(kThreadsPerBlock);
    dim3 grid(out_features, rows);
    q80LinearKernel<kThreadsPerBlock><<<grid, block>>>(
        static_cast<const float*>(x_dev.data()), 
        static_cast<const BlockQ80*>(q8_0_device),
        static_cast<float*>(y_dev.data()), 
        rows, in_features, 
        out_features, 
        blocks_per_row
    );
    cuda::checkLastKernel("q80LinearKernel");

    y_dev.download(y.data.data(), y.totalShapeNum() * sizeof(float));
    if (bias != nullptr) {
        add(y, *bias);
    }
    return y;
}

}  // namespace detail

Tensor cudaQ80Linear(
    const Tensor& x, 
    const std::vector<BlockQ80>& weight, 
    const std::vector<int>& weight_shape,
    const Tensor* bias, 
    int device_id
) 
{
    detail::validateLinearShape<kQ80BlockSize>(x.shape, detail::shapeToString(x.shape), weight_shape, weight.size());
    CudaDeviceBuffer w_dev(weight.size() * sizeof(BlockQ80), device_id);
    w_dev.upload(weight.data(), weight.size() * sizeof(BlockQ80));
    return detail::cudaQ80LinearWithDevicePointer(x, w_dev.data(), weight.size(), weight_shape, bias, device_id);
}

Tensor cudaQ80LinearDeviceWeight(
    const Tensor& x, 
    const void* q8_0_device,
    size_t q8_0_block_count,
    const std::vector<int>& weight_shape,
    const Tensor* bias, 
    int device_id
) 
{
    return detail::cudaQ80LinearWithDevicePointer(x, q8_0_device, q8_0_block_count, weight_shape, bias, device_id);
}

CudaTensor cudaQ80LinearDeviceInput(
    const CudaTensor& x,
    const void* q8_0_device,
    size_t q8_0_block_count,
    const std::vector<int>& weight_shape,
    int device_id
) 
{
    return detail::cudaQ80LinearWithDeviceInput(x, q8_0_device, q8_0_block_count, weight_shape, device_id);
}

Tensor cudaQ40Linear(
    const Tensor& x, 
    const std::vector<BlockQ40>& weight, 
    const std::vector<int>& weight_shape,
    const Tensor* bias, 
    int device_id
)
{
    return {};
}

Tensor cudaQ40LinearDeviceWeight(
    const Tensor& x, 
    const void* q4_0_device, 
    size_t q4_0_block_count,
    const std::vector<int>& weight_shape, 
    const Tensor* bias, 
    int device_id
)
{
    return {};
}

CudaTensor cudaQ40LinearDeviceInput(
    const CudaTensor& x, 
    const void* q4_0_device, 
    size_t q4_0_block_count,
    const std::vector<int>& weight_shape, 
    int device_id
)
{
    return {};
}

Tensor cudaQ41Linear(
    const Tensor& x, 
    const std::vector<BlockQ41>& weight, 
    const std::vector<int>& weight_shape,
    const Tensor* bias, 
    int device_id
)
{
    return {};
}

Tensor cudaQ41LinearDeviceWeight(
    const Tensor& x, 
    const void* q4_1_device, 
    size_t q4_1_block_count,
    const std::vector<int>& weight_shape, 
    const Tensor* bias, 
    int device_id
)
{
    return {};
}

CudaTensor cudaQ41LinearDeviceInput(
    const CudaTensor& x, 
    const void* q4_1_device, 
    size_t q4_1_block_count,
    const std::vector<int>& weight_shape, 
    int device_id
)
{
    return {};
}

}  // namespace mllama