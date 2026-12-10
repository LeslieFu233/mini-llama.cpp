// tests/element_wise_test.cc —— mllama 逐元素算子（swiGlu）的 gtest 用例。
//
// 覆盖接口：swiGlu(gate, up)、swiGluDispatch(gate, up, mode)、OpsMode 各模式一致性。
//
// 语义契约（SwiGLU 标准定义，LLaMA FFN 中的激活门控）：
//   y_i = Swish(gate_i) * up_i = gate_i * sigmoid(gate_i) * up_i
//   其中 sigmoid(x) = 1 / (1 + exp(-x))
//
// 断言原则：
//   1. 手算期望值取自标准定义（sigma(1)=0.7310586、sigma(2)=0.8807971、
//      sigma(-1)=0.2689414、sigma(10)≈0.9999546）；中等尺寸与本文件内独立参考
//      实现（oracle，double 计算）对照，容差 1e-5；
//   2. 契约：gate.shape != up.shape -> std::runtime_error；输出形状 = gate 形状；
//   3. 各 OpsMode 结果逐位一致（当前只有 naive 实现）。
//
// ⚠ 若 SwiGlu 值类用例失败而形状/异常用例通过，请对照 element_wise.cc 的
//   sigmoid 实现检查符号：标准是 1/(1+exp(-x))，写成 exp(+x) 会得到
//   gate*sigmoid(-gate)*up（在 gate=±1、2、10 等非零点可区分）。
//
// 运行：cmake --build build && ctest --test-dir build --output-on-failure

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/ops.h"
// 白盒依赖：OpsMode / *Dispatch 已移入内部头 src/ops_impl/ops_impl.h。
// 模式一致性用例（为将来的 threaded/SIMD 实现护航）需要它。
#include "../src/ops_impl/ops_impl.h"

namespace mllama {
namespace {

// 生成取值由位置决定的测试张量（含负数），无需随机数，结果可复现。
Tensor makePatterned(const std::vector<int>& shape) {
    Tensor t(shape);
    for (size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = static_cast<float>(static_cast<int>(i * 37 % 23) - 11);
    }
    return t;
}

// 独立参考实现（oracle）：y_i = gate_i * sigmoid(gate_i) * up_i，double 计算。
std::vector<float> referenceSwiGlu(const Tensor& gate, const Tensor& up) {
    std::vector<float> y(gate.data.size());
    for (size_t i = 0; i < gate.data.size(); ++i) {
        const double g = gate.data[i];
        const double sigmoid = 1.0 / (1.0 + std::exp(-g));
        y[i] = static_cast<float>(g * sigmoid * static_cast<double>(up.data[i]));
    }
    return y;
}

void expectNearVector(const Tensor& actual, const std::vector<float>& expected, float tol) {
    ASSERT_EQ(actual.data.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual.data[i], expected[i], tol) << "at index " << i;
    }
}

// ==================== 手算正确性 ====================

TEST(SwiGluTest, ComputesSwishTimesUp) {
    // y_i = gate_i * sigmoid(gate_i) * up_i
    Tensor gate = Tensor({3}, 0.0f);
    gate.data = {1.0f, 2.0f, -1.0f};
    Tensor up = Tensor({3}, 0.0f);
    up.data = {1.0f, 3.0f, 1.0f};

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    expectNearVector(y,
                     {
                         0.731059f,   // 1 * sigmoid(1) * 1 = 0.7310586
                         5.284781f,   // 2 * sigmoid(2) * 3 = 5.2847823
                         -0.268941f,  // -1 * sigmoid(-1) * 1 = -0.2689414
                     },
                     1e-5f);
}

TEST(SwiGluTest, ZeroGateGivesZero) {
    const Tensor gate = Tensor({4}, 0.0f);
    const Tensor up = Tensor({4}, 5.0f);

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    for (float value : y.data) {
        EXPECT_FLOAT_EQ(value, 0.0f);
    }
}

TEST(SwiGluTest, LargeGateApproachesGateTimesUp) {
    // sigmoid(10) ≈ 0.9999546，y ≈ 10 * up
    Tensor gate = Tensor({1}, 0.0f);
    gate.data = {10.0f};
    Tensor up = Tensor({1}, 0.0f);
    up.data = {1.0f};

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    EXPECT_NEAR(y.at1(0), 9.999546f, 1e-4f);
}

TEST(SwiGluTest, NegativeGateMirrorsPositivelyScaled) {
    // sigmoid(-x) = 1 - sigmoid(x)；y(-1) = -1 * 0.2689414 * up
    Tensor gate = Tensor({1}, 0.0f);
    gate.data = {-1.0f};
    Tensor up = Tensor({1}, 0.0f);
    up.data = {2.0f};

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    EXPECT_NEAR(y.at1(0), -0.537883f, 1e-5f);  // -1 * 0.2689414 * 2
}

// ==================== 对照 oracle ====================

TEST(SwiGluTest, MatchesReferenceOracle) {
    const Tensor gate = makePatterned({8});
    const Tensor up = makePatterned({8});

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    expectNearVector(y, referenceSwiGlu(gate, up), 1e-5f);
}

TEST(SwiGluTest, WorksElementwiseOn2D) {
    const Tensor gate = makePatterned({2, 3});
    const Tensor up = makePatterned({2, 3});

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    EXPECT_EQ(y.shape, gate.shape);
    expectNearVector(y, referenceSwiGlu(gate, up), 1e-5f);
}

// ==================== 契约 ====================

TEST(SwiGluContractTest, OutputShapeMatchesGate) {
    const Tensor gate = makePatterned({2, 3});
    const Tensor up = makePatterned({2, 3});

    const Tensor y = swiGluDispatch(gate, up, OpsMode::kNaive);

    EXPECT_EQ(y.shape, std::vector<int>({2, 3}));
}

TEST(SwiGluContractTest, ThrowsOnShapeMismatch) {
    const Tensor a = makePatterned({2, 3});
    const Tensor b = makePatterned({3, 2});
    const Tensor v3 = makePatterned({3});
    const Tensor v2 = makePatterned({2});

    EXPECT_THROW(swiGluDispatch(a, b, OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(swiGluDispatch(v3, v2, OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(swiGluDispatch(a, v3, OpsMode::kNaive), std::runtime_error);
}

TEST(SwiGluContractTest, DoesNotModifyInputs) {
    Tensor gate = makePatterned({6});
    Tensor up = makePatterned({6});
    const std::vector<float> gate_before = gate.data;
    const std::vector<float> up_before = up.data;

    swiGluDispatch(gate, up, OpsMode::kNaive);

    EXPECT_EQ(gate.data, gate_before);
    EXPECT_EQ(up.data, up_before);
}

// ==================== 分发与模式 ====================

TEST(SwiGluModeTest, WrapperMatchesDispatchWithDefaultMode) {
    const Tensor gate = makePatterned({5});
    const Tensor up = makePatterned({5});

    const Tensor via_wrapper = swiGlu(gate, up);
    const Tensor via_dispatch = swiGluDispatch(gate, up, defaultOpsMode());

    EXPECT_EQ(via_dispatch.data, via_wrapper.data);
}

TEST(SwiGluModeTest, AllModesProduceSameResult) {
    const Tensor gate = makePatterned({6});
    const Tensor up = makePatterned({6});
    const Tensor expected = swiGluDispatch(gate, up, OpsMode::kNaive);

    for (OpsMode mode : {OpsMode::kNaive, OpsMode::kThreaded, OpsMode::kSimd, OpsMode::kThreadedSimd}) {
        const Tensor y = swiGluDispatch(gate, up, mode);
        EXPECT_EQ(y.data, expected.data) << "mode mismatch";
    }
}

}  // namespace
}  // namespace mllama
