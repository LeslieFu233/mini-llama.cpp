#include "mllama/cuda/cuda_quant.h"

#include "mllama/utils.h"

namespace mllama {
  
#ifndef MLLAMA_WITH_CUDA

Tensor cudaQ80Linear(const Tensor& x, const std::vector<BlockQ80>& weight, const std::vector<int>& weight_shape,
                     const Tensor* bias, int device_id) {
    (void)x;
    (void)weight;
    (void)weight_shape;
    (void)bias;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

Tensor cudaQ80LinearDeviceWeight(const Tensor& x, const void* q8_0_device, size_t q8_0_block_count,
                                 const std::vector<int>& weight_shape, const Tensor* bias, int device_id) {
    (void)x;
    (void)q8_0_device;
    (void)q8_0_block_count;
    (void)weight_shape;
    (void)bias;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

CudaTensor cudaQ80LinearDeviceInput(const CudaTensor& x, const void* q8_0_device, size_t q8_0_block_count,
                                    const std::vector<int>& weight_shape, int device_id) {
    (void)x;
    (void)q8_0_device;
    (void)q8_0_block_count;
    (void)weight_shape;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

Tensor cudaQ40Linear(const Tensor& x, const std::vector<BlockQ40>& weight, const std::vector<int>& weight_shape,
                     const Tensor* bias, int device_id) {
    (void)x;
    (void)weight;
    (void)weight_shape;
    (void)bias;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

Tensor cudaQ40LinearDeviceWeight(const Tensor& x, const void* q4_0_device, size_t q4_0_block_count,
                                 const std::vector<int>& weight_shape, const Tensor* bias, int device_id) {
    (void)x;
    (void)q4_0_device;
    (void)q4_0_block_count;
    (void)weight_shape;
    (void)bias;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

CudaTensor cudaQ40LinearDeviceInput(const CudaTensor& x, const void* q4_0_device, size_t q4_0_block_count,
                                    const std::vector<int>& weight_shape, int device_id) {
    (void)x;
    (void)q4_0_device;
    (void)q4_0_block_count;
    (void)weight_shape;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

Tensor cudaQ41Linear(const Tensor& x, const std::vector<BlockQ41>& weight, const std::vector<int>& weight_shape,
                     const Tensor* bias, int device_id) {
    (void)x;
    (void)weight;
    (void)weight_shape;
    (void)bias;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

Tensor cudaQ41LinearDeviceWeight(const Tensor& x, const void* q4_1_device, size_t q4_1_block_count,
                                 const std::vector<int>& weight_shape, const Tensor* bias, int device_id) {
    (void)x;
    (void)q4_1_device;
    (void)q4_1_block_count;
    (void)weight_shape;
    (void)bias;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

CudaTensor cudaQ41LinearDeviceInput(const CudaTensor& x, const void* q4_1_device, size_t q4_1_block_count,
                                    const std::vector<int>& weight_shape, int device_id) {
    (void)x;
    (void)q4_1_device;
    (void)q4_1_block_count;
    (void)weight_shape;
    (void)device_id;
    throw detail::cudaNotBuiltError();
}

#endif
}  // namespace mllama