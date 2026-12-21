#pragma once
#include "mllama/cuda/cuda_tensor.h"
#include "mllama/model.h"
#include "mllama/tensor.h"
namespace mllama {

// 面向主机端的调用接口
Tensor cudaRmsNorm(const Tensor& x, const Tensor& weight, float eps, int device_id = 0);

Tensor cudaSilu(const Tensor& x, int device_id = 0);

Tensor cudaElementwiseMul(const Tensor& a, const Tensor& b, int device_id = 0);

Tensor cudaElementwiseAdd(const Tensor& a, const Tensor& b, int device_id = 0);

Tensor cudaSoftmax(const Tensor& x, int device_id = 0);

// 下面是纯设备端接口
CudaTensor cudaEmbeddingLookupDeviceWeight(const void* embedding_data, const std::vector<int>& embedding_shape,
                                           int token_id, int device_id = 0);

CudaTensor cudaRmsNormDeviceInput(const CudaTensor& x, const Tensor& weight, float eps, int device_id = 0);

CudaTensor cudaRmsNormDeviceWeight(const CudaTensor& x, const void* weight_data, const std::vector<int>& weight_shape,
                                   float eps, int device_id = 0);

CudaTensor cudaSiluDeviceInput(const CudaTensor& x, int device_id = 0);

CudaTensor cudaElementwiseMulDeviceInput(const CudaTensor& a, const CudaTensor& b, int device_id = 0);

CudaTensor cudaElementwiseAddDeviceInput(const CudaTensor& a, const CudaTensor& b, int device_id = 0);

CudaTensor cudaElementwiseAddDeviceWeight(const CudaTensor& a, const void* b_data, const std::vector<int>& b_shape,
                                          int device_id = 0);

void cudaRope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type = RopeType::kNormal, int device_id = 0);

void cudaRopeDeviceInput(CudaTensor& q, CudaTensor& k, int n_heads, int n_kv_heads, int head_dim, int pos, float theta,
                         RopeType rope_type = RopeType::kNormal, int device_id = 0);
}  // namespace mllama