// tests/linear_test.cc —— mllama 线性层（mllama/ops.h）的 gtest 用例。
//
// 覆盖接口：linear(x, w)、linearDispatch(x, w, mode)、defaultOpsMode()、
// OpsMode 各模式一致性。
//
// 线性层约定（来自 ops.h 注释）：c = x * w^T
//   x: [in_feature] 或 [1, in_feature]（实现当前只接受这两种，batch > 1 会抛异常，
//      与 ops.h 注释的 [batch, in_feature] 不一致——见问题清单）；
//   w: [out_feature, in_feature]；
//   c: 1D 输入 -> [out_feature]，2D 输入 -> [1, out_feature]。
//
// 断言原则：
//   1. 值用例只取 out_feature <= in_feature 的尺寸（避开 linearNaive 输出缓冲
//      写越界的风险），手算值精确比较，中等尺寸与本文件内独立参考实现（oracle）
//      对照（double 累加，容差 1e-3）；
//   2. 形状用例按正确语义断言输出形状 = out_feature（当前实现写成了 in_feature，
//      这些用例会失败——失败行即 bug 指向）；
//   3. 异常契约取自实现：w 非 2D / x 秩非法 / batch > 1 / in_feature 不匹配
//      -> std::runtime_error；
//   4. 各 OpsMode 结果逐位一致（当前只有 naive 实现，其余回退 naive）。
//
// 注意：ops.h 声明的 linear(x, w) 已有 wrapper 定义，OpsModeTest 中
//       验证它与 linearDispatch(x, w, defaultOpsMode()) 逐位一致。
//
// 运行：cmake --build build && ctest --test-dir build --output-on-failure

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/ops.h"
// 白盒依赖：OpsMode / *Dispatch 已移入内部头 src/ops_impl/ops_impl.h。
// 模式一致性用例（为将来的 threaded/SIMD 实现护航）需要它。
#include "../src/ops_impl/ops_impl.h"

namespace mllama {
namespace {

// 按行主序填充 2D 张量（测试辅助）。
Tensor makeMatrix(int m, int n, std::vector<float> values) {
    Tensor t({m, n});
    if (values.size() != t.data.size()) {
        throw std::logic_error("makeMatrix: value count does not match shape");
    }
    t.data = std::move(values);
    return t;
}

// 生成取值由位置决定的测试张量（含负数），无需随机数，结果可复现。
Tensor makePatterned(const std::vector<int>& shape) {
    Tensor t(shape);
    for (size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = static_cast<float>(static_cast<int>(i * 37 % 23) - 11);
    }
    return t;
}

// 独立参考实现（oracle）：c[o] = Σ_j x[j] * w[o][j]（batch = 1，即 c = x * w^T）。
// 刻意走 at1/at2 校验路径 + double 累加，与实现的裸 data[] float 累加
// 互为独立计算路径。返回按行主序平铺的期望值（长度 out_feature）。
std::vector<float> referenceLinearValues(const Tensor& x, const Tensor& w) {
    const bool is_1d = (x.dimsNum() == 1);
    const int in = is_1d ? x.shape[0] : x.shape[1];
    const int out = w.shape[0];
    std::vector<float> c(static_cast<size_t>(out));
    for (int o = 0; o < out; ++o) {
        double sum = 0.0;
        for (int j = 0; j < in; ++j) {
            const float xv = is_1d ? x.at1(j) : x.at2(0, j);
            sum += static_cast<double>(xv) * static_cast<double>(w.at2(o, j));
        }
        c[static_cast<size_t>(o)] = static_cast<float>(sum);
    }
    return c;
}

// 只对照值（前 out_feature 个元素），形状契约见 LinearShapeTest。
void expectValuesNear(const Tensor& actual, const std::vector<float>& expected, float tol) {
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_LT(i, actual.data.size()) << "output buffer smaller than out_feature";
        EXPECT_NEAR(actual.data[i], expected[i], tol) << "at out index " << i;
    }
}

// ==================== 值正确性（out_feature <= in_feature，安全尺寸） ====================

TEST(LinearValueTest, Linear1DComputesDotProducts) {
    Tensor x1d = makeTensor1D(3, 0.0f);
    x1d.data = {1.0f, 2.0f, 3.0f};
    const Tensor w = makeMatrix(2, 3, {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});  // 选前两维

    const Tensor c = linearDispatch(x1d, w, OpsMode::kNaive);

    ASSERT_GE(c.data.size(), 2U);
    EXPECT_FLOAT_EQ(c.data[0], 1.0f);  // 1*1 + 2*0 + 3*0
    EXPECT_FLOAT_EQ(c.data[1], 2.0f);  // 1*0 + 2*1 + 3*0
}

TEST(LinearValueTest, Linear2DComputesDotProducts) {
    const Tensor x = makeMatrix(1, 3, {1.0f, 2.0f, 3.0f});                    // [1,3]
    const Tensor w = makeMatrix(2, 3, {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});  // [2,3]

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    ASSERT_GE(c.data.size(), 2U);
    EXPECT_FLOAT_EQ(c.data[0], 1.0f);
    EXPECT_FLOAT_EQ(c.data[1], 2.0f);
}

TEST(LinearValueTest, HandlesNegativeAndFractionalValues) {
    const Tensor x = makeMatrix(1, 2, {-1.5f, 2.0f});              // [1,2]
    const Tensor w = makeMatrix(2, 2, {2.0f, 4.0f, -1.0f, 0.5f});  // [2,2]

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    ASSERT_GE(c.data.size(), 2U);
    EXPECT_FLOAT_EQ(c.data[0], 5.0f);  // -1.5*2 + 2*4（x · w 的第 0 行）
    EXPECT_FLOAT_EQ(c.data[1], 2.5f);  // -1.5*(-1) + 2*0.5（x · w 的第 1 行）
}

TEST(LinearValueTest, ZeroWeightGivesZeroOutput) {
    const Tensor x = makePatterned({1, 4});
    const Tensor w = makeTensor2D(3, 4, 0.0f);

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    for (size_t i = 0; i < 3 && i < c.data.size(); ++i) {
        EXPECT_FLOAT_EQ(c.data[i], 0.0f);
    }
}

TEST(LinearValueTest, ZeroInputGivesZeroOutput) {
    const Tensor x = makeTensor2D(1, 4, 0.0f);
    const Tensor w = makePatterned({3, 4});

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    for (size_t i = 0; i < 3 && i < c.data.size(); ++i) {
        EXPECT_FLOAT_EQ(c.data[i], 0.0f);
    }
}

TEST(LinearOracleTest, MatchesReferenceOn1DInput) {
    const Tensor x = makePatterned({16});     // 1D, in = 16
    const Tensor w = makePatterned({8, 16});  // out = 8 <= in = 16

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    expectValuesNear(c, referenceLinearValues(x, w), 1e-3f);
}

TEST(LinearOracleTest, MatchesReferenceOn2DInput) {
    const Tensor x = makePatterned({1, 32});  // [1, in] in = 32
    const Tensor w = makePatterned({8, 32});  // out = 8 <= in = 32

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    expectValuesNear(c, referenceLinearValues(x, w), 1e-3f);
}

// ==================== 输出形状契约（按正确语义断言） ====================
// 正确形状：1D 输入 -> [out_feature]；2D 输入 -> [1, out_feature]。
// （曾有一版实现把输出建成了 in_feature，这几个用例钉住正确语义。）

TEST(LinearShapeTest, Linear1DOutputShapeIsOutFeature) {
    const Tensor x = makePatterned({3});
    const Tensor w = makePatterned({2, 3});

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    EXPECT_EQ(c.shape, std::vector<int>({2}));
}

TEST(LinearShapeTest, Linear2DOutputShapeIsOneByOutFeature) {
    const Tensor x = makePatterned({1, 3});
    const Tensor w = makePatterned({2, 3});

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    EXPECT_EQ(c.shape, std::vector<int>({1, 2}));
}

TEST(LinearShapeTest, OutputShapeFollowsOutFeatureNotInFeature) {
    const Tensor x = makePatterned({1, 4});  // in = 4
    const Tensor w = makePatterned({3, 4});  // out = 3

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    EXPECT_EQ(c.shape, std::vector<int>({1, 3}));
}

// ==================== 契约：异常 ====================

TEST(LinearContractTest, ThrowsOnNon2DWeight) {
    const Tensor x = makeTensor2D(1, 3, 1.0f);

    EXPECT_THROW(linearDispatch(x, makeTensor1D(3, 1.0f), OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(linearDispatch(x, makeTensor3D(2, 2, 3, 1.0f), OpsMode::kNaive), std::runtime_error);
}

TEST(LinearContractTest, ThrowsOnBadInputRank) {
    const Tensor w = makeTensor2D(2, 3, 1.0f);

    EXPECT_THROW(linearDispatch(makeTensor3D(1, 1, 3, 1.0f), w, OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(linearDispatch(Tensor(), w, OpsMode::kNaive), std::runtime_error);
}

TEST(LinearContractTest, ThrowsOnBatchedInput) {
    // 当前契约：x 只接受 1D 或 [1, in_feature]，batch > 1 抛异常
    // （与 ops.h 注释的 [batch, in_feature] 不一致，见问题清单）
    const Tensor x = makeTensor2D(2, 3, 1.0f);
    const Tensor w = makeTensor2D(2, 3, 1.0f);

    EXPECT_THROW(linearDispatch(x, w, OpsMode::kNaive), std::runtime_error);
}

TEST(LinearContractTest, ThrowsOnInFeatureMismatch) {
    const Tensor x = makeTensor2D(1, 3, 1.0f);
    const Tensor w = makeTensor2D(2, 4, 1.0f);  // in_feature 4 != 3

    EXPECT_THROW(linearDispatch(x, w, OpsMode::kNaive), std::runtime_error);
}

TEST(LinearContractTest, LinearDoesNotModifyInputs) {
    Tensor x = makePatterned({1, 5});
    Tensor w = makePatterned({4, 5});
    const std::vector<float> x_before = x.data;
    const std::vector<float> w_before = w.data;

    linearDispatch(x, w, OpsMode::kNaive);

    EXPECT_EQ(x.data, x_before);
    EXPECT_EQ(w.data, w_before);
}

// ==================== 分发与模式 ====================

TEST(OpsModeTest, DispatchDefaultMatchesNaive) {
    const Tensor x = makePatterned({1, 5});
    const Tensor w = makePatterned({4, 5});

    const Tensor via_default = linearDispatch(x, w, defaultOpsMode());
    const Tensor via_naive = linearDispatch(x, w, OpsMode::kNaive);

    EXPECT_EQ(via_default.shape, via_naive.shape);
    EXPECT_EQ(via_default.data, via_naive.data);
}

TEST(OpsModeTest, LinearMatchesDispatchWithDefaultMode) {
    const Tensor x = makePatterned({1, 5});
    const Tensor w = makePatterned({4, 5});

    const Tensor via_linear = linear(x, w);
    const Tensor via_dispatch = linearDispatch(x, w, defaultOpsMode());

    EXPECT_EQ(via_dispatch.shape, via_linear.shape);
    EXPECT_EQ(via_dispatch.data, via_linear.data);
}

TEST(OpsModeTest, AllModesProduceSameResult) {
    const Tensor x = makePatterned({1, 6});
    const Tensor w = makePatterned({4, 6});
    const Tensor expected = linearDispatch(x, w, OpsMode::kNaive);

    for (OpsMode mode : {OpsMode::kNaive, OpsMode::kThreaded, OpsMode::kSimd, OpsMode::kThreadedSimd}) {
        const Tensor c = linearDispatch(x, w, mode);
        EXPECT_EQ(c.shape, expected.shape) << "mode mismatch";
        EXPECT_EQ(c.data, expected.data) << "mode mismatch";
    }
}

// ==================== out_feature > in_feature ====================
// 该尺寸曾有输出缓冲写越界的风险（输出一度被建成 in_feature 大小）；
// 本用例钉住 out > in 时的正确形状，可放心在此尺寸下继续加值断言。

TEST(LinearShapeTest, OutLargerThanInStillHasCorrectShape) {
    const Tensor x = makePatterned({1, 3});  // in = 3
    const Tensor w = makePatterned({4, 3});  // out = 4 > in = 3

    const Tensor c = linearDispatch(x, w, OpsMode::kNaive);

    EXPECT_EQ(c.shape, std::vector<int>({1, 4}));
}

}  // namespace
}  // namespace mllama
