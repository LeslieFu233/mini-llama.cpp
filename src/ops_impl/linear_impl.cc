#include <cassert>
#include <cstddef>
#include <stdexcept>

#include "mllama/ops.h"
#include "mllama/quant.h"
#include "mllama/quantized_tensor.h"

namespace mllama {

// 需要在这一层之前解决异常，如果已经到具体的计算层了，必须保证维度是正确匹配的
namespace detail {
Tensor linearNaive(const Tensor& x, const Tensor& w) {
    bool is_1d = (x.dimsNum() == static_cast<size_t>(1));
    int in_feature = is_1d ? x.shape[0] : x.shape[1];
    int out_feature = w.shape[0];
    // 输出的 tensor，先创建好，之后填充
    Tensor out(is_1d ? std::vector<int>({out_feature}) : std::vector<int>({1, out_feature}), 0.0f);
    for (size_t i = 0; i < out_feature; i++) {
        float sum = 0.0f;
        for (size_t j = 0; j < in_feature; j++) {
            sum += x.data[j] * w.data[i * in_feature + j];
        }
        out.data[i] = sum;
    }
    return out;
}

Tensor linearQ80Naive(const Tensor& x, const QuantizedTensor& w) {
    bool is_1d = (x.dimsNum() == static_cast<size_t>(1));
    int in_feature = is_1d ? x.shape[0] : x.shape[1];
    int out_feature = w.shape[0];
    // 输出的 tensor，先创建好，之后填充
    Tensor out(is_1d ? std::vector<int>({out_feature}) : std::vector<int>({1, out_feature}), 0.0f);
    int row_size = 0, n_rows = 0, row_blocks = 0;

    getBlockSizeFromQ80(w, row_size, n_rows, row_blocks);
    assert(n_rows==out_feature);
    size_t block_idx = 0;
    for (int r = 0; r < n_rows; r++) {
        int row_offset = r * row_size;
        size_t x_base = 0;
        float sum = 0.0f;
        for (int rb = 0; rb < row_blocks; rb++) {
            int base = row_offset + kQ80BlockSize * rb;
            int k_end = std::min(base + kQ80BlockSize, row_offset + row_size);
            const BlockQ80& block = w.q8_0_data[block_idx++];
            float d = detail::halfToFloat(block.d);
            for (int k = base; k < k_end; k++) {
                sum += x.data[k-row_offset] * d * static_cast<float>(block.qs[k - base]);
            }
        }
        out.data[r] = sum;
    }
    return out;
}
}  // namespace detail

Tensor linearDispatch(const Tensor& x, const Tensor& w, OpsMode mode) {
    // 首先验证权重矩阵的维度
    if (w.dimsNum() != static_cast<size_t>(2)) {
        throw std::runtime_error("linearDispatch: weight tensor expected 2d tensor.");
    }
    const size_t kXDimsNum = x.dimsNum();
    int in_feature = 0;
    int out_feature = w.shape[0];
    // 验证输入矩阵的维度
    if (kXDimsNum > 2 || kXDimsNum <= 0) {
        throw std::runtime_error("linearDispatch: x input tensor expected 1d or 2d tensor.");
    } else if (kXDimsNum == 2 && x.shape[0] == 1) {
        in_feature = x.shape[1];
    } else if (kXDimsNum == 1) {
        in_feature = x.shape[0];
    } else {
        throw std::runtime_error("linearDispatch: x expect 1d or [1, in_features]");
    }

    if (in_feature != w.shape[1]) {
        throw std::runtime_error("linearDispatch: x.in_feature mismatch weight.in_feature.");
    }

    // TODO(LeslieFu): 先只实现naive版本，后续补充实现其它
    return detail::linearNaive(x, w);
}

Tensor linearQ80Dispatch(const Tensor& x, const QuantizedTensor& w, OpsMode mode) {
    if (w.type != QuantType::kQ80) {
        throw std::runtime_error("linearQ80Dispatch: quantized tensor type is not Q8_0.");
    }
    if (w.shape.size() != static_cast<size_t>(2)) {
        throw std::runtime_error("linearQ80Dispatch: weight tensor expected 2d tensor.");
    }
    const size_t kXDimsNum = x.dimsNum();
    int in_feature = 0;
    int out_feature = w.shape[0];
    // 验证输入矩阵的维度
    if (kXDimsNum > 2 || kXDimsNum <= 0) {
        throw std::runtime_error("linearQ80Dispatch: x input tensor expected 1d or 2d tensor.");
    } else if (kXDimsNum == 2 && x.shape[0] == 1) {
        in_feature = x.shape[1];
    } else if (kXDimsNum == 1) {
        in_feature = x.shape[0];
    } else {
        throw std::runtime_error("linearQ80Dispatch: x expect 1d or [1, in_features]");
    }

    if (in_feature != w.shape[1]) {
        throw std::runtime_error("linearQ80Dispatch: x.in_feature mismatch weight.in_feature.");
    }
    return detail::linearQ80Naive(x, w);
}
}  // namespace mllama