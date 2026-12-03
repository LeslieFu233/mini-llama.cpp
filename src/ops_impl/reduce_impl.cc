#include <stdexcept>

#include "mllama/ops.h"

namespace mllama {

namespace detail {

Tensor rmsNormNaive(const Tensor& x, const Tensor& w, float eps) {
    int feature_num = x.shape[0];
    float sum_square = 0.0f;
    for (size_t i = 0; i < feature_num; i++) {
        sum_square += x.data[i] * x.data[i];
    }
    sum_square /= static_cast<float>(feature_num);
    float rms = 1 / std::sqrt(sum_square + eps);
    Tensor rms_norm({feature_num}, 0.0f);
    for (size_t i = 0; i < feature_num; i++) {
        rms_norm.data[i] = x.data[i] * rms * w.data[i];
    }
    return rms_norm;
}

Tensor softmaxNaive(const Tensor& x) {
    int feature_num = x.shape[0];
    Tensor softmax_norm({feature_num}, 0.0f);
    float max_num = x.data[0];
    for (size_t i = 1; i < feature_num; i++) {
        if (x.data[i] > max_num) {
            max_num = x.data[i];
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < feature_num; i++) {
        sum += std::exp(x.data[i] - max_num);
    }
    sum = 1 / sum;
    for (size_t i = 0; i < feature_num; i++) {
        softmax_norm.data[i] = std::exp(x.data[i] - max_num) * sum;
    }
    return softmax_norm;
}

int argMaxNaive(const Tensor& x) {
    int best = 0;
    float best_val = x.data[0];
    for (size_t i = 1; i < x.data.size(); ++i) {
        if (x.data[i] > best_val) {
            best_val = x.data[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

}  // namespace detail

Tensor rmsNormDispatch(const Tensor& x, const Tensor& w, float eps, OpsMode mode) {
    if (x.dimsNum() != 1 || w.dimsNum() != 1) {
        throw std::runtime_error("x input and weight must be 1D tensor.");
    }
    if (x.shape[0] != w.shape[0]) {
        throw std::runtime_error("x input and weight's shape must be same.");
    }
    // TODO(LeslieFu): 这里先实现naive版本的
    return detail::rmsNormNaive(x, w, eps);
}

Tensor softmaxDispatch(const Tensor& x, OpsMode mode) {
    if (x.dimsNum() != 1 || x.data.size() == 0) {
        throw std::runtime_error("x inputmust be 1D tensor.");
    }
    // TODO(LeslieFu): 这里先实现naive版本的
    return detail::softmaxNaive(x);
}

int argMaxDispatch(const Tensor& x, OpsMode mode) {
    if (x.totalShapeNum() == 0) {
        throw std::runtime_error("ArgMax: cannot compute ArgMax of empty tensor");
    }
    // TODO(LeslieFu): 这里先实现naive版本的
    return detail::argMaxNaive(x);
}

}  // namespace mllama