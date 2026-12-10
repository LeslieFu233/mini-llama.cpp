#pragma once 

namespace mllama{
  // F32 matrix multiplication on CUDA using cuBLAS.
// a: [m, k], b: [k, n], result: [m, n]
Tensor CudaMatmul(const Tensor& a, const Tensor& b, int device_id = 0)
}