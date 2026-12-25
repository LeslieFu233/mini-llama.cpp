#include "mllama/cuda/cuda_ops.h"

namespace mllama {
#ifndef MLLAMA_WITH_CUDA

Tensor cudaRmsNorm(const Tensor& x, const Tensor& weight, float eps, int device_id) {
    (void)x;
    (void)weight;
    (void)eps;
    (void)device_id;
    throw cudaNotBuiltError();
}

Tensor cudaSilu(const Tensor& x, int device_id) {
    (void)x;
    (void)device_id;
    throw cudaNotBuiltError();
}

Tensor cudaElementwiseMul(const Tensor& a, const Tensor& b, int device_id) {
    (void)a;
    (void)b;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaEmbeddingLookupDeviceWeight(const void* embedding_data, const std::vector<int>& embedding_shape,
                                           int token_id, int device_id) {
    (void)embedding_data;
    (void)embedding_shape;
    (void)token_id;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaRmsNormDeviceInput(const CudaTensor& x, const Tensor& weight, float eps, int device_id) {
    (void)x;
    (void)weight;
    (void)eps;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaRmsNormDeviceWeight(const CudaTensor& x, const void* weight_data, const std::vector<int>& weight_shape,
                                   float eps, int device_id) {
    (void)x;
    (void)weight_data;
    (void)weight_shape;
    (void)eps;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaSiluDeviceInput(const CudaTensor& x, int device_id) {
    (void)x;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaElementwiseMulDeviceInput(const CudaTensor& a, const CudaTensor& b, int device_id) {
    (void)a;
    (void)b;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaElementwiseAddDeviceInput(const CudaTensor& a, const CudaTensor& b, int device_id) {
    (void)a;
    (void)b;
    (void)device_id;
    throw cudaNotBuiltError();
}

CudaTensor cudaElementwiseAddDeviceWeight(const CudaTensor& a, const void* b_data, const std::vector<int>& b_shape,
                                          int device_id) {
    (void)a;
    (void)b_data;
    (void)b_shape;
    (void)device_id;
    throw cudaNotBuiltError();
}

Tensor cudaElementwiseAdd(const Tensor& a, const Tensor& b, int device_id) {
    (void)a;
    (void)b;
    (void)device_id;
    throw cudaNotBuiltError();
}

Tensor cudaSoftmax(const Tensor& x, int device_id) {
    (void)x;
    (void)device_id;
    throw cudaNotBuiltError();
}

void cudaRope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type, int device_id) {
    (void)q;
    (void)k;
    (void)pos;
    (void)theta;
    (void)rope_type;
    (void)device_id;
    throw cudaNotBuiltError();
}

void cudaRopeDeviceInput(CudaTensor& q, CudaTensor& k, int n_heads, int n_kv_heads, int head_dim, int pos, float theta,
                         RopeType rope_type, int device_id) {
    (void)q;
    (void)k;
    (void)n_heads;
    (void)n_kv_heads;
    (void)head_dim;
    (void)pos;
    (void)theta;
    (void)rope_type;
    (void)device_id;
    throw cudaNotBuiltError();
}

void cudaRopeDeviceInputWithTable(CudaTensor& q, CudaTensor& k, const void* cos_table, const void* sin_table, int pos,
                                  int n_heads, int n_kv_heads, int head_dim, RopeType rope_type, int device_id) {
    (void)q;
    (void)k;
    (void)cos_table;
    (void)sin_table;
    (void)pos;
    (void)n_heads;
    (void)n_kv_heads;
    (void)head_dim;
    (void)rope_type;
    (void)device_id;
    throw cudaNotBuiltError();
}

void cudaRopeGenerateTables(void* cos_table, void* sin_table, int max_seq_len, int head_dim, float theta,
                            int device_id) {
    (void)cos_table;
    (void)sin_table;
    (void)max_seq_len;
    (void)head_dim;
    (void)theta;
    (void)device_id;
    throw cudaNotBuiltError();
}

#endif

}  // namespace mllama
