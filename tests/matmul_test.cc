// tests/matmul_test.cc —— mllama 矩阵乘法（mllama/ops.h）的 gtest 用例。
//
// 覆盖接口：matmul(a, b)、matmulDispatch(a, b, mode)、defaultOpsMode()、
// OpsMode 四种模式的一致性。
//
// 矩阵乘约定（来自 ops.h 注释）：a [m,k] x b [k,n] = c [m,n]，均为行主序。
//
// 断言原则：
//   1. 小矩阵用手算期望值（整数/精确二进制小数，直接精确比较）；
//      中等矩阵与本文件内的独立参考实现（oracle）对照，浮点用容差；
//   2. 异常契约取自实现：非 2D 或内维不匹配 -> std::runtime_error；
//   3. 所有 OpsMode 的结果必须逐位一致（当前只有 naive 真正实现，
//      其它模式在 matmulDispatch 里回退到 naive —— 见实现处 TODO；
//      将来补齐多线程/SIMD 后该用例依然成立，锁住"模式间等价"契约）。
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

// 生成取值由位置决定的测试矩阵（含负数），无需随机数，结果可复现。
Tensor makePatterned(const std::vector<int>& shape) {
    Tensor t(shape);
    for (size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = static_cast<float>(static_cast<int>(i * 37 % 23) - 11);
    }
    return t;
}

// 独立参考实现（oracle）：刻意用 at2 访问（走校验路径），与实现里的裸 data[]
// 扁平下标互为独立计算路径；两边一致才算对。累加用 double 提高参考精度。
Tensor referenceMatmul(const Tensor& a, const Tensor& b) {
    const int m = a.shape[0];
    const int k = a.shape[1];
    const int n = b.shape[1];
    Tensor c({m, n}, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int p = 0; p < k; ++p) {
                sum += static_cast<double>(a.at2(i, p)) * static_cast<double>(b.at2(p, j));
            }
            c.at2(i, j) = static_cast<float>(sum);
        }
    }
    return c;
}

void expectNearMatrix(const Tensor& actual, const Tensor& expected, float tol) {
    ASSERT_EQ(actual.shape, expected.shape);
    for (int i = 0; i < actual.shape[0]; ++i) {
        for (int j = 0; j < actual.shape[1]; ++j) {
            EXPECT_NEAR(actual.at2(i, j), expected.at2(i, j), tol) << "at (" << i << ", " << j << ")";
        }
    }
}

// ==================== 手算正确性 ====================

TEST(MatmulTest, Multiplies2x2By2x2) {
    const Tensor a = makeMatrix(2, 2, {1.0f, 2.0f, 3.0f, 4.0f});
    const Tensor b = makeMatrix(2, 2, {5.0f, 6.0f, 7.0f, 8.0f});

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({2, 2}));
    EXPECT_EQ(c.data.size(), 4U);
    EXPECT_FLOAT_EQ(c.at2(0, 0), 19.0f);  // 1*5 + 2*7
    EXPECT_FLOAT_EQ(c.at2(0, 1), 22.0f);  // 1*6 + 2*8
    EXPECT_FLOAT_EQ(c.at2(1, 0), 43.0f);  // 3*5 + 4*7
    EXPECT_FLOAT_EQ(c.at2(1, 1), 50.0f);  // 3*6 + 4*8
}

TEST(MatmulTest, MultipliesRectangular2x3By3x2) {
    const Tensor a = makeMatrix(2, 3, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    const Tensor b = makeMatrix(3, 2, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({2, 2}));
    EXPECT_FLOAT_EQ(c.at2(0, 0), 58.0f);   // 1*7 + 2*9 + 3*11
    EXPECT_FLOAT_EQ(c.at2(0, 1), 64.0f);   // 1*8 + 2*10 + 3*12
    EXPECT_FLOAT_EQ(c.at2(1, 0), 139.0f);  // 4*7 + 5*9 + 6*11
    EXPECT_FLOAT_EQ(c.at2(1, 1), 154.0f);  // 4*8 + 5*10 + 6*12
}

TEST(MatmulTest, Multiplies1x1Scalars) {
    const Tensor a = makeMatrix(1, 1, {2.0f});
    const Tensor b = makeMatrix(1, 1, {3.0f});

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({1, 1}));
    EXPECT_FLOAT_EQ(c.at2(0, 0), 6.0f);
}

TEST(MatmulTest, MultipliesRowVectorByMatrix) {
    const Tensor a = makeMatrix(1, 3, {1.0f, 2.0f, 3.0f});                       // [1,3]
    const Tensor b = makeMatrix(3, 2, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});  // [3,2]

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({1, 2}));
    EXPECT_FLOAT_EQ(c.at2(0, 0), 58.0f);
    EXPECT_FLOAT_EQ(c.at2(0, 1), 64.0f);
}

TEST(MatmulTest, MultipliesMatrixByColumnVector) {
    const Tensor a = makeMatrix(2, 3, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});  // [2,3]
    const Tensor b = makeMatrix(3, 1, {2.0f, 1.0f, 3.0f});                    // [3,1]

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({2, 1}));
    EXPECT_FLOAT_EQ(c.at2(0, 0), 13.0f);  // 1*2 + 2*1 + 3*3
    EXPECT_FLOAT_EQ(c.at2(1, 0), 31.0f);  // 4*2 + 5*1 + 6*3
}

TEST(MatmulTest, InnerDimOneIsOuterProduct) {
    const Tensor a = makeMatrix(2, 1, {1.0f, 2.0f});  // [2,1]
    const Tensor b = makeMatrix(1, 2, {3.0f, 4.0f});  // [1,2]

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({2, 2}));
    EXPECT_FLOAT_EQ(c.at2(0, 0), 3.0f);
    EXPECT_FLOAT_EQ(c.at2(0, 1), 4.0f);
    EXPECT_FLOAT_EQ(c.at2(1, 0), 6.0f);
    EXPECT_FLOAT_EQ(c.at2(1, 1), 8.0f);
}

TEST(MatmulTest, IdentityMatrixIsNeutral) {
    const Tensor a = makePatterned({3, 3});
    Tensor identity({3, 3}, 0.0f);
    for (int i = 0; i < 3; ++i) {
        identity.at2(i, i) = 1.0f;
    }

    const Tensor left = matmul(identity, a);
    const Tensor right = matmul(a, identity);

    // 乘 1 加 0 在浮点下精确，结果应逐位等于原矩阵
    EXPECT_EQ(left.data, a.data);
    EXPECT_EQ(right.data, a.data);
}

TEST(MatmulTest, ZerosMatrixProductIsZero) {
    const Tensor a = makePatterned({3, 4});

    const Tensor c1 = matmul(makeMatrix(2, 3, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}), makeTensor2D(3, 2, 7.0f));
    const Tensor c2 = matmul(a, makeTensor2D(4, 2, 0.0f));

    for (float value : c1.data) {
        EXPECT_FLOAT_EQ(value, 0.0f);
    }
    for (float value : c2.data) {
        EXPECT_FLOAT_EQ(value, 0.0f);
    }
}

TEST(MatmulTest, HandlesNegativeAndFractionalValues) {
    const Tensor a = makeMatrix(2, 2, {-1.5f, 2.0f, 0.5f, -2.0f});
    const Tensor b = makeMatrix(2, 2, {2.0f, 4.0f, -1.0f, 0.5f});

    const Tensor c = matmul(a, b);

    EXPECT_FLOAT_EQ(c.at2(0, 0), -5.0f);  // -1.5*2 + 2*(-1)
    EXPECT_FLOAT_EQ(c.at2(0, 1), -5.0f);  // -1.5*4 + 2*0.5
    EXPECT_FLOAT_EQ(c.at2(1, 0), 3.0f);   // 0.5*2 + (-2)*(-1)
    EXPECT_FLOAT_EQ(c.at2(1, 1), 1.0f);   // 0.5*4 + (-2)*0.5
}

TEST(MatmulTest, ResultShapeIsMByN) {
    const Tensor a = makePatterned({2, 3});
    const Tensor b = makePatterned({3, 4});

    const Tensor c = matmul(a, b);

    EXPECT_EQ(c.shape, std::vector<int>({2, 4}));
    EXPECT_EQ(c.data.size(), 8U);
}

// ==================== 契约：输入不变 ====================

TEST(MatmulContractTest, MatmulDoesNotModifyInputs) {
    Tensor a = makePatterned({4, 3});
    Tensor b = makePatterned({3, 5});
    const std::vector<float> a_before = a.data;
    const std::vector<float> b_before = b.data;

    matmul(a, b);

    EXPECT_EQ(a.data, a_before);
    EXPECT_EQ(b.data, b_before);
}

// ==================== 契约：异常 ====================

TEST(MatmulContractTest, ThrowsOnNon2dOperands) {
    const Tensor v1 = makeTensor1D(3, 1.0f);
    const Tensor m2 = makeTensor2D(2, 2, 1.0f);
    const Tensor t3 = makeTensor3D(2, 2, 2, 1.0f);
    const Tensor empty;

    EXPECT_THROW(matmul(v1, m2), std::runtime_error);
    EXPECT_THROW(matmul(m2, v1), std::runtime_error);
    EXPECT_THROW(matmul(t3, t3), std::runtime_error);
    EXPECT_THROW(matmul(empty, empty), std::runtime_error);
}

TEST(MatmulContractTest, ThrowsOnInnerDimMismatch) {
    const Tensor a = makeTensor2D(2, 3, 1.0f);

    EXPECT_THROW(matmul(a, makeTensor2D(4, 5, 1.0f)), std::runtime_error);  // 3 != 4
    EXPECT_THROW(matmul(a, makeTensor2D(2, 3, 1.0f)), std::runtime_error);  // 3 != 2
}

// ==================== 对照 oracle（独立参考实现） ====================

TEST(MatmulOracleTest, MatchesReferenceOnPatternedMatrices) {
    const Tensor a = makePatterned({8, 6});
    const Tensor b = makePatterned({6, 9});

    expectNearMatrix(matmul(a, b), referenceMatmul(a, b), 1e-3f);
}

TEST(MatmulOracleTest, MatchesReferenceOnTallAndWide) {
    const Tensor a = makePatterned({3, 32});  // 内维较大：累加项多
    const Tensor b = makePatterned({32, 2});

    expectNearMatrix(matmul(a, b), referenceMatmul(a, b), 1e-3f);
}

// ==================== 分发与模式 ====================

TEST(OpsModeTest, MatmulMatchesDispatchWithDefaultMode) {
    const Tensor a = makePatterned({5, 4});
    const Tensor b = makePatterned({4, 6});

    const Tensor via_matmul = matmul(a, b);
    const Tensor via_dispatch = matmulDispatch(a, b, defaultOpsMode());

    EXPECT_EQ(via_dispatch.shape, via_matmul.shape);
    EXPECT_EQ(via_dispatch.data, via_matmul.data);
}

TEST(OpsModeTest, AllModesProduceSameResult) {
    const Tensor a = makePatterned({6, 4});
    const Tensor b = makePatterned({4, 5});
    const Tensor expected = matmulDispatch(a, b, OpsMode::kNaive);

    for (OpsMode mode : {OpsMode::kNaive, OpsMode::kThreaded, OpsMode::kSimd, OpsMode::kThreadedSimd}) {
        const Tensor c = matmulDispatch(a, b, mode);
        EXPECT_EQ(c.shape, expected.shape) << "mode mismatch";
        EXPECT_EQ(c.data, expected.data) << "mode mismatch";
    }
}

TEST(OpsModeTest, DispatchPerformsSameValidation) {
    const Tensor v = makeTensor1D(3, 1.0f);
    const Tensor m2 = makeTensor2D(2, 2, 1.0f);
    const Tensor m23 = makeTensor2D(2, 3, 1.0f);

    EXPECT_THROW(matmulDispatch(v, m2, OpsMode::kNaive), std::runtime_error);
    EXPECT_THROW(matmulDispatch(m2, v, OpsMode::kSimd), std::runtime_error);
    EXPECT_THROW(matmulDispatch(m23, m23, OpsMode::kThreadedSimd), std::runtime_error);  // 3 != 2
}

}  // namespace
}  // namespace mllama
