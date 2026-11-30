#include <stdexcept>

#include "mllama/ops.h"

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
}  // namespace mllama