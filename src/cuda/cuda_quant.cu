// Primary header for the CUDA implementation.
// clang-format off
#include "mllama/cuda/cuda_quant.h"
// clang-format on

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "mllama/cuda/cuda_runtime.h"

namespace mllama {
namespace detail {
__device__ float halfBitsToFloat(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(raw);
}

__global__ void q80LinearKernel(const float* x, const BlockQ80* weight, float* y, int rows, int in_features,
                                int out_features, int blocks_per_row) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int block_id = tid >> Q80_BLOCK_SIZE_BIT;  // 一个 warp 处理一个 BlockQ80
    unsigned int lane = tid & Q80_BLOCK_SIZE_MASK;      // 0..31，取 block 内第 lane 个元素

    unsigned int out_id = blockIdx.y;
    if (out_id >= out_features || block_id >= blocks_per_row) {
        return;
    }

    unsigned int in_begin = tid;
    if (in_begin >= in_features) {
        return;
    }

    const BlockQ80* w = weight + (size_t)out_id * blocks_per_row + block_id;
    const float* xb = x + in_begin;

    float d = halfBitsToFloat(w->d);

    // 每个 lane 处理 block 内一个元素；越界部分贡献 0
    float sum = 0.0f;
    if (in_begin + lane < in_features) {
        sum = xb[lane] * (float)w->qs[lane];
    }

    // warp 内 32 个 lane 归约（5 步 shuffle）
    for (int offset = 16; offset > 0; offset >>= 1){
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    // 每个 block 算完自己的 sum，乘 d 后累加到 y[out_id]
    if (lane == 0) {
        atomicAdd(&y[out_id], d * sum);
    }
}
}  // namespace detail
}  // namespace mllama