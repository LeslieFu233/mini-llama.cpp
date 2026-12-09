#include <cassert>
#include <cstddef>
#include <stdexcept>

#include "mllama/quant.h"
#include "ops_impl.h"

namespace mllama {

// 需要在这一层之前解决异常，如果已经到具体的计算层了，必须保证维度是正确匹配的
namespace detail {

float dotSimdNeon(const float* a, const float* b, int n) {
    // vector duplicate quant number f32 表示广播
    float32x4_t sum_q = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        // va*vb + sum
        sum_q = vfmaq_f32(sum_q, va, vb);
    }

    #if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64)
        float sum = vaddvq_f32(sum_q);
    #else
    float sum =
        vgetq_lane_f32(sum_q, 0) + vgetq_lane_f32(sum_q, 1) + vgetq_lane_f32(sum_q, 2) + vgetq_lane_f32(sum_q, 3);
    #endif

    for (; i < n; i++) {
        sum += (*(a + i)) * (*(b + i));
    }
    return sum;
}

float dotF32Q80(const float *a, const int8_t *w, float d) {
    float32x4_t acc[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < 4; i++) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w + i * 8));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));

        acc[0] = vfmaq_f32(acc[0], vld1q_f32(a + i * 8),     f0);
        acc[1] = vfmaq_f32(acc[1], vld1q_f32(a + i * 8 + 4), f1);
    }

    return vaddvq_f32(vaddq_f32(acc[0], acc[1])) * d;   // d 最后统一乘
}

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

Tensor linearQ80Naive(const Tensor& x, const QuantizedTensor& w, int& row_size, int& n_rows, int& row_blocks) {
    bool is_1d = (x.dimsNum() == static_cast<size_t>(1));
    int in_feature = is_1d ? x.shape[0] : x.shape[1];
    int out_feature = w.shape[0];
    // 输出的 tensor，先创建好，之后填充
    Tensor out(is_1d ? std::vector<int>({out_feature}) : std::vector<int>({1, out_feature}), 0.0f);
    for (int r = 0; r < n_rows; r++) {
        int row_offset = r * row_size;
        size_t x_base = 0;
        float sum = 0.0f;
        for (int rb = 0; rb < row_blocks; rb++) {
            int base = row_offset + kQ80BlockSize * rb;
            int k_end = std::min(base + kQ80BlockSize, row_offset + row_size);
            const BlockQ80& block = w.q8_0_data[r * row_blocks + rb];
            float d = detail::halfToFloat(block.d);
            for (int k = base; k < k_end; k++) {
                sum += x.data[k-row_offset] * d * static_cast<float>(block.qs[k - base]);
            }
        }
        out.data[r] = sum;
    }
    return out;
}

Tensor linearQ80Threaded(const Tensor& x, const QuantizedTensor& w, int& row_size, int& n_rows, int& row_blocks) {
    bool is_1d = (x.dimsNum() == static_cast<size_t>(1));
    int in_feature = is_1d ? x.shape[0] : x.shape[1];
    int out_feature = w.shape[0];
    // 输出的 tensor，先创建好，之后填充
    Tensor out(is_1d ? std::vector<int>({out_feature}) : std::vector<int>({1, out_feature}), 0.0f);

    bool is_w_align32 = (x.totalShapeNum() == row_blocks*static_cast<size_t>(kQ80BlockSize));

    if(is_w_align32){
        parallelFor(out_feature, [&](int begin, int end) {
        // 实际上还是row，out_feature对应w中的row
        for (int r = begin; r < end; r++) {
            int row_offset = r * row_size;
            size_t x_base = 0;
            float sum = 0.0f;
            for (int rb = 0; rb < row_blocks; rb++) {
                int base = row_offset + kQ80BlockSize * rb;
                const BlockQ80& block = w.q8_0_data[r * row_blocks + rb];
                float d = detail::halfToFloat(block.d);
                sum += dotF32Q80(&x.data[static_cast<size_t>(kQ80BlockSize) * rb], block.qs, d);
            }
            out.data[r] = sum;
        }
    });
    }else{
        parallelFor(out_feature, [&](int begin, int end) {
        // 实际上还是row，out_feature对应w中的row
        for (int r = begin; r < end; r++) {
            int row_offset = r * row_size;
            size_t x_base = 0;
            float sum = 0.0f;
            for (int rb = 0; rb < row_blocks; rb++) {
                int base = row_offset + kQ80BlockSize * rb;
                int k_end = std::min(base + kQ80BlockSize, row_offset + row_size);
                const BlockQ80& block = w.q8_0_data[r * row_blocks + rb];
                float d = detail::halfToFloat(block.d);
                for (int k = base; k < k_end; k++) {
                    sum += x.data[k - row_offset] * d * static_cast<float>(block.qs[k - base]);
                }
            }
            out.data[r] = sum;
        }
    });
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

    int row_size = 0, n_rows = 0, row_blocks = 0;
    getBlockSizeFromQ80(w, row_size, n_rows, row_blocks);
    assert(n_rows == out_feature);

    if (mode == OpsMode::kThreaded) {
        return detail::linearQ80Threaded(x, w, row_size, n_rows, row_blocks);
    } else {
        return detail::linearQ80Naive(x, w, row_size, n_rows, row_blocks);
    }
}
}  // namespace mllama