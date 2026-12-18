#pragma once
#include "mllama/cuda/cuda_tensor.h"
#include "mllama/quantized_tensor.h"

namespace mllama {

bool cudaQuantBuilt();

Tensor cudaQ80Linear(const Tensor& x, const std::vector<BlockQ80>& weight, const std::vector<int>& weight_shape,
                     const Tensor* bias = nullptr, int device_id = 0);

Tensor cudaQ80LinearDeviceWeight(const Tensor& x, const void* q8_0_device, size_t q8_0_block_count,
                                 const std::vector<int>& weight_shape, const Tensor* bias = nullptr, int device_id = 0);

CudaTensor cudaQ80LinearDeviceInput(const CudaTensor& x, const void* q8_0_device, size_t q8_0_block_count,
                                    const std::vector<int>& weight_shape, int device_id = 0);

Tensor cudaQ40Linear(const Tensor& x, const std::vector<BlockQ40>& weight, const std::vector<int>& weight_shape,
                     const Tensor* bias = nullptr, int device_id = 0);

Tensor cudaQ40LinearDeviceWeight(const Tensor& x, const void* q4_0_device, size_t q4_0_block_count,
                                 const std::vector<int>& weight_shape, const Tensor* bias = nullptr, int device_id = 0);

CudaTensor cudaQ40LinearDeviceInput(const CudaTensor& x, const void* q4_0_device, size_t q4_0_block_count,
                                    const std::vector<int>& weight_shape, int device_id = 0);

Tensor cudaQ41Linear(const Tensor& x, const std::vector<BlockQ41>& weight, const std::vector<int>& weight_shape,
                     const Tensor* bias = nullptr, int device_id = 0);

Tensor cudaQ41LinearDeviceWeight(const Tensor& x, const void* q4_1_device, size_t q4_1_block_count,
                                 const std::vector<int>& weight_shape, const Tensor* bias = nullptr, int device_id = 0);

CudaTensor cudaQ41LinearDeviceInput(const CudaTensor& x, const void* q4_1_device, size_t q4_1_block_count,
                                    const std::vector<int>& weight_shape, int device_id = 0);

}  // namespace mllama