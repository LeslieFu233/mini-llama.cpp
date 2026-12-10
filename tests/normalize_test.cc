// tests/normalize_test.cc —— mllama 归一化算子（rmsNorm / softmax）的 gtest 用例。
//
// 覆盖接口：rmsNorm(x, w, eps)、rmsNormDispatch、softmax(x)、softmaxDispatch、
// defaultOpsMode()、OpsMode 各模式一致性。
//
// 语义契约（标准定义）：
//   rmsNorm: y_i = x_i * w_i / sqrt(mean(x^2) + eps)      （x、w 均为 1D 且同形）
//   softmax: y_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))  （x 为 1D）
//
// 断言原则：
//   1. 手算期望值用精确二进制小数或容差 1e-6；中等尺寸与本文件内独立参考实现
//      （oracle，double 计算）对照，容差 1e-5；
//   2. 异常契约取自实现：非 1D / 形状不匹配 -> std::runtime_error；
//   3. 各 OpsMode 结果逐位一致（当前只有 naive 实现）。
//
// ⚠ 已知接口问题（见报告）：ops.h 声明 rmsNormDispatch(x, w, mode) 少了 eps 形参，
//   实现是 (x, w, eps, mode)。下面补一个 4 参声明以便测试 eps 语义；
//   修好 ops.h 后本声明可删除。另：ops.cc 的 rmsNorm wrapper 调用的 3 参版本目前
//   无定义，会链接失败（undefined reference），需先修复才能构建本测试。
//
// 运行：cmake --build build && ctest --test-dir build --output-on-failure

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/ops.h"
// 白盒依赖：OpsMode / *Dispatch 已移入内部头 src/ops_impl/ops_impl.h。
// 模式一致性用例（为将来的 threaded/SIMD 实现护航）需要它。
#include "../src/ops_impl/ops_impl.h"

namespace mllama {

// 头文件漏了 eps 形参（问题 #1），这里补 4 参声明；修好 ops.h 后可删。
Tensor rmsNormDispatch(const Tensor& x, const Tensor& w, float eps, OpsMode mode);

namespace {

// 生成取值由位置决定的测试张量（含负数），无需随机数，结果可复现。
Tensor makePatterned(const std::vector<int>& shape) {
    Tensor t(shape);
    for (size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = static_cast<float>(static_cast<int>(i * 37 % 23) - 11);
    }
    return t;
}

void expectNearVector(const Tensor& actual, const std::vector<float>& expected, float tol) {
    ASSERT_EQ(actual.data.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual.data[i], expected[i], tol) << "at index " << i;
    }
}

// 独立参考实现（oracle）：y_i = x_i * w_i / sqrt(mean(x^2) + eps)，double 计算。
std::vector<float> referenceRmsNorm(const Tensor& x, const Tensor& w, float eps) {
    const int n = x.shape[0];
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_sq += static_cast<double>(x.at1(i)) * static_cast<double>(x.at1(i));
    }
    const double rms = std::sqrt(sum_sq / n + static_cast<double>(eps));
    std::vector<float> y(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        y[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(x.at1(i)) * w.at1(i) / rms);
    }
    return y;
}

// 独立参考实现（oracle）：稳定 softmax，double 计算。
std::vector<float> referenceSoftmax(const Tensor& x) {
    const int n = x.shape[0];
    double max_v = x.at1(0);
    for (int i = 1; i < n; ++i) {
        max_v = std::max(max_v, static_cast<double>(x.at1(i)));
    }
    std::vector<double> exps(static_cast<size_t>(n));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        exps[static_cast<size_t>(i)] = std::exp(static_cast<double>(x.at1(i)) - max_v);
        sum += exps[static_cast<size_t>(i)];
    }
    std::vector<float> y(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        y[static_cast<size_t>(i)] = static_cast<float>(exps[static_cast<size_t>(i)] / sum);
    }
    return y;
}

// ==================== rmsNorm：手算正确性 ====================

TEST(RmsNormTest, ComputesKnownValues) {
    // mean(x^2) = (1+4+4+16)/4 = 6.25；6.25 + 2.75 = 9；sqrt = 3
    Tensor x = Tensor({4}, 0.0f);
    x.data = {1.0f, 2.0f, 2.0f, 4.0f};
    Tensor w = Tensor({4}, 0.0f);
    w.data = {2.0f, 1.0f, 0.5f, 1.0f};

    const Tensor y = rmsNormDispatch(x, w, 2.75f, OpsMode::kNaive);

    expectNearVector(y, {2.0f / 3.0f, 2.0f / 3.0f, 1.0f / 3.0f, 4.0f / 3.0f}, 1e-6f);
}

TEST(RmsNormTest, UnitWeightIsPlainRmsScaling) {
    // mean(x^2) = 6.25，eps = 0 -> rms = 2.5，y = x / 2.5
    Tensor x = Tensor({4}, 0.0f);
    x.data = {1.0f, 2.0f, 2.0f, 4.0f};
    const Tensor w = Tensor({4}, 1.0f);

    const Tensor y = rmsNormDispatch(x, w, 0.0f, OpsMode::kNaive);

    expectNearVector(y, {0.4f, 0.8f, 0.8f, 1.6f}, 1e-6f);
}

TEST(RmsNormTest, IsInvariantToPositiveScaling) {
    // eps = 0 时 rms(c*x) = c*rms(x)，归一化结果与正数缩放无关
    Tensor x = Tensor({4}, 0.0f);
    x.data = {1.0f, 2.0f, 2.0f, 4.0f};
    Tensor cx = Tensor({4}, 0.0f);
    cx.data = {2.0f, 4.0f, 4.0f, 8.0f};
    const Tensor w = Tensor({4}, 1.0f);

    const Tensor y = rmsNormDispatch(x, w, 0.0f, OpsMode::kNaive);
    const Tensor cy = rmsNormDispatch(cx, w, 0.0f, OpsMode::kNaive);

    expectNearVector(cy, y.data, 1e-6f);
}

TEST(RmsNormTest, AllZeroInputGivesZeroNotNan) {
    const Tensor x = Tensor({4}, 0.0f);
    const Tensor w = Tensor({4}, 3.0f);

    const Tensor y = rmsNormDispatch(x, w, 1e-6f, OpsMode::kNaive);

    for (float value : y.data) {
        EXPECT_FLOAT_EQ(value, 0.0f);  // NaN != 0 会失败
    }
}

TEST(RmsNormTest, OutputShapeMatchesInput) {
    const Tensor x = makePatterned({7});
    const Tensor w = makePatterned({7});

    const Tensor y = rmsNormDispatch(x, w, 1e-5f, OpsMode::kNaive);

    EXPECT_EQ(y.shape, std::vector<int>({7}));
}

// ==================== rmsNorm：对照 oracle ====================

TEST(RmsNormTest, MatchesReferenceOracle) {
    const Tensor x = makePatterned({32});
    const Tensor w = makePatterned({32});

    const Tensor y = rmsNormDispatch(x, w, 1e-5f, OpsMode::kNaive);

    expectNearVector(y, referenceRmsNorm(x, w, 1e-5f), 1e-5f);
}

// ==================== rmsNorm：契约 ====================

TEST(RmsNormContractTest, ThrowsOnNon1D) {
    const Tensor v = makePatterned({4});
    const Tensor m = makePatterned({2, 4});

    EXPECT_THROW(rmsNormDispatch(m, v, 1e-5f, OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(rmsNormDispatch(v, m, 1e-5f, OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(rmsNormDispatch(Tensor(), v, 1e-5f, OpsMode::kNaive), std::runtime_error);
}

TEST(RmsNormContractTest, ThrowsOnShapeMismatch) {
    const Tensor x = makePatterned({3});
    const Tensor w = makePatterned({4});

    EXPECT_THROW(rmsNormDispatch(x, w, 1e-5f, OpsMode::kNaive), std::runtime_error);
}

TEST(RmsNormContractTest, DoesNotModifyInputs) {
    Tensor x = makePatterned({6});
    Tensor w = makePatterned({6});
    const std::vector<float> x_before = x.data;
    const std::vector<float> w_before = w.data;

    rmsNormDispatch(x, w, 1e-5f, OpsMode::kNaive);

    EXPECT_EQ(x.data, x_before);
    EXPECT_EQ(w.data, w_before);
}

TEST(RmsNormModeTest, AllModesProduceSameResult) {
    const Tensor x = makePatterned({8});
    const Tensor w = makePatterned({8});
    const Tensor expected = rmsNormDispatch(x, w, 1e-5f, OpsMode::kNaive);

    for (OpsMode mode : {OpsMode::kNaive, OpsMode::kThreaded, OpsMode::kSimd, OpsMode::kThreadedSimd}) {
        const Tensor y = rmsNormDispatch(x, w, 1e-5f, mode);
        EXPECT_EQ(y.data, expected.data) << "mode mismatch";
    }
}

// ==================== softmax：手算正确性 ====================

TEST(SoftmaxTest, SingleElementIsOne) {
    Tensor x = Tensor({1}, 0.0f);
    x.data = {5.0f};

    const Tensor y = softmaxDispatch(x, OpsMode::kNaive);

    EXPECT_EQ(y.shape, std::vector<int>({1}));
    EXPECT_FLOAT_EQ(y.at1(0), 1.0f);
}

TEST(SoftmaxTest, EqualElementsAreUniform) {
    Tensor x = Tensor({2}, 0.0f);
    x.data = {0.0f, 0.0f};

    const Tensor y = softmaxDispatch(x, OpsMode::kNaive);

    EXPECT_FLOAT_EQ(y.at1(0), 0.5f);  // 精确：exp(0)=1, sum=2
    EXPECT_FLOAT_EQ(y.at1(1), 0.5f);
}

TEST(SoftmaxTest, SumsToOne) {
    const Tensor x = makePatterned({16});

    const Tensor y = softmaxDispatch(x, OpsMode::kNaive);

    float sum = 0.0f;
    for (float value : y.data) {
        sum += value;
    }
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
}

TEST(SoftmaxTest, IsNumericallyStableForLargeValues) {
    Tensor big = Tensor({2}, 0.0f);
    big.data = {1000.0f, 1000.0f};
    const Tensor y1 = softmaxDispatch(big, OpsMode::kNaive);
    EXPECT_FLOAT_EQ(y1.at1(0), 0.5f);  // 朴素 exp(1000) 会溢出成 inf -> NaN
    EXPECT_FLOAT_EQ(y1.at1(1), 0.5f);

    Tensor skew = Tensor({2}, 0.0f);
    skew.data = {1000.0f, 1001.0f};
    const Tensor y2 = softmaxDispatch(skew, OpsMode::kNaive);
    EXPECT_NEAR(y2.at1(0), 0.268941f, 1e-5f);  // e^-1 / (1 + e^-1)
    EXPECT_NEAR(y2.at1(1), 0.731059f, 1e-5f);  // 1 / (1 + e^-1)
}

TEST(SoftmaxTest, IsShiftInvariant) {
    Tensor x = makePatterned({8});
    Tensor shifted = x;
    for (size_t i = 0; i < shifted.data.size(); ++i) {
        shifted.data[i] += 7.25f;
    }

    const Tensor y = softmaxDispatch(x, OpsMode::kNaive);
    const Tensor sy = softmaxDispatch(shifted, OpsMode::kNaive);

    expectNearVector(sy, y.data, 1e-6f);
}

// ==================== softmax：对照 oracle 与契约 ====================

TEST(SoftmaxTest, MatchesReferenceOracle) {
    const Tensor x = makePatterned({16});

    const Tensor y = softmaxDispatch(x, OpsMode::kNaive);

    expectNearVector(y, referenceSoftmax(x), 1e-6f);
}

TEST(SoftmaxContractTest, ThrowsOnNon1D) {
    EXPECT_THROW(softmaxDispatch(makePatterned({2, 4}), OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(softmaxDispatch(Tensor(), OpsMode::kNaive), std::runtime_error);
}

TEST(SoftmaxContractTest, DoesNotModifyInputs) {
    Tensor x = makePatterned({6});
    const std::vector<float> x_before = x.data;

    softmaxDispatch(x, OpsMode::kNaive);

    EXPECT_EQ(x.data, x_before);
}

TEST(SoftmaxModeTest, WrapperMatchesDispatchWithDefaultMode) {
    const Tensor x = makePatterned({5});

    const Tensor via_wrapper = softmax(x);
    const Tensor via_dispatch = softmaxDispatch(x, defaultOpsMode());

    EXPECT_EQ(via_dispatch.data, via_wrapper.data);
}

TEST(SoftmaxModeTest, AllModesProduceSameResult) {
    const Tensor x = makePatterned({8});
    const Tensor expected = softmaxDispatch(x, OpsMode::kNaive);

    for (OpsMode mode : {OpsMode::kNaive, OpsMode::kThreaded, OpsMode::kSimd, OpsMode::kThreadedSimd}) {
        const Tensor y = softmaxDispatch(x, mode);
        EXPECT_EQ(y.data, expected.data) << "mode mismatch";
    }
}

}  // namespace
}  // namespace mllama
