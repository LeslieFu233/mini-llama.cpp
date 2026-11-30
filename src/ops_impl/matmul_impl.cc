#include <stdexcept>

#include "mllama/ops.h"

namespace mllama {

// 需要在这一层之前解决异常，如果已经到具体的计算层了，必须保证维度是正确匹配的
namespace detail {
Tensor matmulNaive(const Tensor& a, const Tensor& b) {
    int out_row = a.shape[0];
    int inner = a.shape[1];
    int out_col = b.shape[1];
    // 输出的 tensor，先创建好，之后填充
    Tensor out({out_row, out_col}, 0.0f);
    // 按输出的行列切分
    for (size_t i = 0; i < out_row; i++) {
        for (size_t j = 0; j < out_col; j++) {
            float sum = 0.0f;
            for (size_t k = 0; k < inner; k++) {
                sum += a.data[i * inner + k] * b.data[k * out_col + j];
            }
            out.data[i * out_col + j] = sum;
        }
    }
    return out;
}
}  // namespace detail

Tensor matmulDispatch(const Tensor& a, const Tensor& b, OpsMode mode) {
    if (a.dimsNum() != static_cast<size_t>(2) || b.dimsNum() != static_cast<size_t>(2)) {
        throw std::runtime_error("matmulDispatch: expected 2d tensors.");
    }
    if (a.shape[1] != b.shape[0]) {
        throw std::runtime_error("matmulDispatch: 2 matrices' shapes mismatch.");
    }

    // TODO(LeslieFu): 先只实现naive版本，后续补充实现其它
    return detail::matmulNaive(a, b);
}
}  // namespace mllama