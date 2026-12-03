// tests/sampler_test.cc —— mllama 采样器（sampler.h / sampler.cc）的 gtest 用例。
//
// 覆盖接口：MllamaSampler(seed)、MllamaSampler::sampleGreedy（静态）、
// sampleTopK(logits, temperature, top_k)、自由函数 sampleGreedy（legacy wrapper）。
//
// 语义契约：
//   1. greedy = argMax（平手取首个最大下标）；
//   2. top_k == 1 或 temperature < 1e-6 走 greedy；
//   3. 否则取 top-k 候选（top_k > 候选数时钳到候选数），softmax(候选/temperature)
//      轮盘采样；实现应在候选内减最大值再 exp（数值稳定性）；
//   4. 异常（std::runtime_error）：空 logits / logits 含非有限值 /
//      temperature 非有限或 < 0 / top_k <= 0。
//
// 随机性测试原则（防 flaky）：
//   R1 同种子复现：同种子构造的两个采样器出序列逐项相等（完全确定）；
//   R2 集合必然性：结果必属 top-k 集合与 [0, numel)，与种子无关；
//   R3 分布检验：固定种子 + 大样本 + 宽容差（±13σ 量级，跨 stdlib 稳健）；
//   R4 数值稳定性：大 logit 间隔下正确实现以 ~100% 概率返回最大项
//      （朴素 exp 在 gap/T ≳ 88 时溢出成 inf -> NaN -> 退化为任意 fallback）。
//
// 运行：ctest --test-dir build -R Sampler --output-on-failure

#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/sampler.h"

namespace mllama {
namespace {

Tensor makeLogits(std::vector<float> values) {
    Tensor t({static_cast<int>(values.size())}, 0.0f);
    t.data = std::move(values);
    return t;
}

// ==================== greedy 语义 ====================

TEST(SamplerGreedyTest, PicksMaxIndex) {
    const Tensor logits = makeLogits({1.0f, 5.0f, 3.0f});

    EXPECT_EQ(MllamaSampler::sampleGreedy(logits), 1);
}

TEST(SamplerGreedyTest, PicksFirstMaxOnTies) {
    // 当前契约：平手取首个最大（与 argMax 的严格 > 比较一致）
    const Tensor logits = makeLogits({5.0f, 5.0f, 1.0f});

    EXPECT_EQ(MllamaSampler::sampleGreedy(logits), 0);
}

TEST(SamplerGreedyTest, HandlesNegativeLogits) {
    const Tensor logits = makeLogits({-3.0f, -1.0f, -7.0f});

    EXPECT_EQ(MllamaSampler::sampleGreedy(logits), 1);
}

TEST(SamplerGreedyTest, PicksLastElement) {
    const Tensor logits = makeLogits({1.0f, 2.0f, 3.0f});

    EXPECT_EQ(MllamaSampler::sampleGreedy(logits), 2);
}

TEST(SamplerGreedyTest, Flattens2DLogits) {
    // 现状契约：logits 按扁平 data 处理，返回扁平下标（不校验维度）
    Tensor logits = makeTensor2D(2, 3, 0.0f);
    logits.data = {0.0f, 0.0f, 0.0f, 0.0f, 9.0f, 0.0f};

    EXPECT_EQ(MllamaSampler::sampleGreedy(logits), 4);
}

TEST(SamplerGreedyTest, LegacyFreeFunctionMatchesStatic) {
    const Tensor logits = makeLogits({2.0f, 8.0f, 4.0f});

    EXPECT_EQ(sampleGreedy(logits), MllamaSampler::sampleGreedy(logits));
}

TEST(SamplerGreedyTest, ThrowsOnEmptyLogits) {
    EXPECT_THROW(MllamaSampler::sampleGreedy(Tensor()), std::runtime_error);
}

TEST(SamplerGreedyTest, ThrowsOnNonFiniteLogits) {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    EXPECT_THROW(MllamaSampler::sampleGreedy(makeLogits({1.0f, kNan})), std::runtime_error);
    EXPECT_THROW(MllamaSampler::sampleGreedy(makeLogits({kInf, 1.0f})), std::runtime_error);
    EXPECT_THROW(MllamaSampler::sampleGreedy(makeLogits({1.0f, -kInf})), std::runtime_error);
}

// ==================== top-k 退化路径（确定性） ====================

TEST(SamplerTopKTest, TopKOneIsGreedy) {
    MllamaSampler sampler(42);
    const Tensor a = makeLogits({1.0f, 9.0f, 4.0f});
    const Tensor b = makeLogits({-2.0f, -2.0f, -1.0f});

    EXPECT_EQ(sampler.sampleTopK(a, 1.0f, 1), 1);
    EXPECT_EQ(sampler.sampleTopK(b, 5.0f, 1), 2);
}

TEST(SamplerTopKTest, ZeroTemperatureIsGreedy) {
    MllamaSampler sampler(42);
    const Tensor logits = makeLogits({0.0f, 7.0f, 3.0f});

    EXPECT_EQ(sampler.sampleTopK(logits, 0.0f, 3), 1);
}

TEST(SamplerTopKTest, TinyTemperatureIsGreedy) {
    // temperature < 1e-6（kGreedyTemperature）走 greedy 分支
    MllamaSampler sampler(42);
    const Tensor logits = makeLogits({0.0f, 7.0f, 3.0f});

    EXPECT_EQ(sampler.sampleTopK(logits, 1e-7f, 3), 1);
}

TEST(SamplerTopKTest, TopKLargerThanVocabClamps) {
    // top_k(100) > 候选数(2)：钳到 2，只在两支内采样，不崩
    MllamaSampler sampler(7);
    const Tensor logits = makeLogits({0.1f, 0.9f});

    for (int i = 0; i < 16; ++i) {
        const int token = sampler.sampleTopK(logits, 1.0f, 100);
        EXPECT_TRUE(token == 0 || token == 1);
    }
}

TEST(SamplerTopKTest, ResultWithinRange) {
    MllamaSampler sampler(9);
    const Tensor logits = makeLogits({0.0f, 10.0f, -5.0f, 3.0f, 7.0f});

    for (int i = 0; i < 32; ++i) {
        const int token = sampler.sampleTopK(logits, 0.8f, 3);
        EXPECT_GE(token, 0);
        EXPECT_LT(token, 5);
    }
}

// ==================== 契约：异常 ====================

TEST(SamplerContractTest, ThrowsOnEmptyLogits) {
    MllamaSampler sampler(1);

    EXPECT_THROW(sampler.sampleTopK(Tensor(), 1.0f, 3), std::runtime_error);
}

TEST(SamplerContractTest, ThrowsOnNonFiniteLogits) {
    MllamaSampler sampler(1);
    const float kNan = std::numeric_limits<float>::quiet_NaN();

    EXPECT_THROW(sampler.sampleTopK(makeLogits({0.0f, kNan}), 1.0f, 2), std::runtime_error);
}

TEST(SamplerContractTest, ThrowsOnNegativeTemperature) {
    MllamaSampler sampler(1);
    const Tensor logits = makeLogits({1.0f, 2.0f, 3.0f});

    EXPECT_THROW(sampler.sampleTopK(logits, -0.5f, 2), std::runtime_error);
}

TEST(SamplerContractTest, ThrowsOnNonFiniteTemperature) {
    MllamaSampler sampler(1);
    const Tensor logits = makeLogits({1.0f, 2.0f, 3.0f});
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    EXPECT_THROW(sampler.sampleTopK(logits, kNan, 2), std::runtime_error);
    EXPECT_THROW(sampler.sampleTopK(logits, kInf, 2), std::runtime_error);
}

TEST(SamplerContractTest, ThrowsOnNonPositiveTopK) {
    MllamaSampler sampler(1);
    const Tensor logits = makeLogits({1.0f, 2.0f, 3.0f});

    EXPECT_THROW(sampler.sampleTopK(logits, 1.0f, 0), std::runtime_error);
    EXPECT_THROW(sampler.sampleTopK(logits, 1.0f, -3), std::runtime_error);
}

// ==================== 随机契约（R1~R4） ====================

TEST(SamplerRandomTest, SameSeedReproducesSameSequence) {
    // R1：同种子 -> 逐项相同（mt19937 + 同一分布实现，完全确定）
    const Tensor logits = makeLogits({0.0f, 10.0f, -5.0f, 3.0f, 7.0f});
    MllamaSampler a(123);
    MllamaSampler b(123);

    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(a.sampleTopK(logits, 1.0f, 3), b.sampleTopK(logits, 1.0f, 3)) << "draw " << i;
    }
}

TEST(SamplerRandomTest, ResultAlwaysWithinTopKSet) {
    // R2：logits top-3 = {10,7,3} -> 下标集合 {1,4,3}；任何种子的结果都必须在集合内
    const Tensor logits = makeLogits({0.0f, 10.0f, -5.0f, 3.0f, 7.0f});

    for (unsigned int seed = 1; seed <= 8; ++seed) {
        MllamaSampler sampler(seed);
        for (int draw = 0; draw < 4; ++draw) {
            const int token = sampler.sampleTopK(logits, 1.0f, 3);
            EXPECT_TRUE(token == 1 || token == 3 || token == 4) << "seed " << seed << " got " << token;
        }
    }
}

TEST(SamplerRandomTest, UniformLogitsGiveRoughlyUniformDistribution) {
    // R3：等值 logits -> 约 50/50；固定种子 + 2000 样本 + [700,1300] 宽容差（±13σ）
    const Tensor logits = makeLogits({0.0f, 0.0f});
    MllamaSampler sampler(2024);

    int count_first = 0;
    for (int i = 0; i < 2000; ++i) {
        if (sampler.sampleTopK(logits, 1.0f, 2) == 0) {
            ++count_first;
        }
    }
    EXPECT_GT(count_first, 700);
    EXPECT_LT(count_first, 1300);
}

TEST(SamplerRandomTest, TopKSamplingSurvivesLargeLogitGap) {
    // R4：候选含极大间隔（110 ≫ 88，朴素 exp 会溢出成 inf -> NaN -> fallback）。
    // 正确实现（候选内减最大值）下 p(下标1) ≈ 1 - 2e-48，任何种子都应返回 1。
    const Tensor logits = makeLogits({-10.0f, 100.0f, 0.0f, -50.0f});

    for (unsigned int seed = 1; seed <= 8; ++seed) {
        MllamaSampler sampler(seed);
        for (int draw = 0; draw < 3; ++draw) {
            EXPECT_EQ(sampler.sampleTopK(logits, 1.0f, 3), 1) << "seed " << seed << " draw " << draw;
        }
    }
}

}  // namespace
}  // namespace mllama
