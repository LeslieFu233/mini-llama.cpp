#pragma once

// CUDA 内部 raw-pointer launch 层：供 forward 直接复用与公共 CudaTensor 接口复用，
// 不对外暴露（位于 src/cuda，仅 CUDA 编译单元包含）。

#include "mllama/cuda/cuda_kv_cache.h"
#include "mllama/cuda/cuda_runtime.h"
#include "mllama/ops.h"

namespace mllama {
namespace detail {

void launchRmsNorm(const float* x, const float* w, float* y, int rows, int n, float eps);
void launchSilu(const float* x, float* y, int n);
void launchSiluInPlace(float* x, int n);
void launchElementwiseAdd(const float* a, const float* b, float* y, int n);
void launchElementwiseAddInPlace(float* a, const float* b, int n);
void launchElementwiseMul(const float* a, const float* b, float* y, int n);
void launchElementwiseMulInPlace(float* a, const float* b, int n);
void launchAddBiasInPlace(float* y, const float* bias, int n);
void launchEmbeddingLookup(const float* embedding, float* y, int token_id, int dim);

void launchGenerateRopeTable(float* cos_table, float* sin_table, int max_seq_len, int head_dim, float base);
// x 形状 [seq_len, heads, head_dim]；cos/sin 表中有效行从 table_pos_offset 开始
void launchRope(float* x, const float* cos_table, const float* sin_table, int x_pos_offset, int table_pos_offset,
                int seq_len, int heads, int head_dim, RopeType rope_type);

void launchQ80Linear(const float* x, const void* weight, float* y, int rows, int in_features, int out_features);

void launchSoftmax(const float* x, float* y, int n);

void launchDecodeAttention(const float* q, const CudaKvCache& kv_cache, float* out, CudaDeviceBuffer& workspace,
                           int layer, int pos, int n_heads, int n_kv_heads, int head_dim, int device_id);

}  // namespace detail
}  // namespace mllama
