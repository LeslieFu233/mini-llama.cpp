#pragma once
#include <vector>

#include "mllama/quantized_tensor.h"
namespace mllama {
namespace detail {
float halfToFloat(uint16_t h);
uint16_t floatToHalf(float f);
}  // namespace detail
// ---------------------------------------------------------------------------
// Quantize / dequantize (Q8_0)
// ---------------------------------------------------------------------------
std::vector<BlockQ80> quantizeToQ80(const Tensor& src);
Tensor dequantizeFromQ80(const std::vector<BlockQ80>& blocks, const std::vector<int>& shape);
void getBlockSizeFromQ80(const QuantizedTensor& q, int& row_size, int& n_rows, int& row_blocks);
// ---------------------------------------------------------------------------
// True quantized Linear (block-level on-the-fly)
// weight is stored in quantized format; input and output are F32.
// No temporary F32 weight array is allocated.
// ---------------------------------------------------------------------------
Tensor linearQ80(const Tensor& x, const std::vector<BlockQ80>& weight, const std::vector<int>& weight_shape);
}  // namespace mllama