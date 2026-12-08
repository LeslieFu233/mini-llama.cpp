// tests/forward_test.cc —— mllama 推理前向（forward.h / forward.cc）的 gtest 用例。
//
// 覆盖接口：forwardToken、forwardBatch（含 MiniBatch::single / fromTokens），
// 以及 MllamaContext/KvCache 在推理中的状态契约。
//
// 测试策略：不依赖真实权重——用小配置 + F32 确定性权重构造"玩具模型"
// （makeToyModel），验证以下契约（结构/等价/确定性），而不是具体数值：
//   1. forwardToken 返回 [vocab_size] 的有限 logits；同输入（全新 ctx）逐位可复现；
//   2. 前向数学正确性由各算子测试（matmul/linear/rmsNorm/softmax/swiGlu/rope）
//      保证，这里验证它们的组合结构：KV cache 被写入、位置影响输出、
//      多 token 逐个处理与 forwardBatch 逐位等价；
//   3. 异常契约：未加载模型 -> std::runtime_error；token/pos 越界 -> std::out_of_range；
//      batch 空或 tokens/positions 长度不一致 -> std::runtime_error；
//   4. 状态契约（现状，见报告问题清单）：forwardToken 不推进 ctx.pos、不记录
//      token_history；forwardBatch 用 batch.positions 推进 pos 并记录历史；
//   5. 可选偏置：bias 全零与无 bias 的模型输出逐位一致（+0.0 精确）。
//
// 运行：ctest --test-dir build -R Forward --output-on-failure

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/forward.h"

namespace mllama {
namespace {

// 确定性图案值：((i+seed)*37 % 23 - 11) * scale，免随机数、可复现。
float patternValue(size_t i, int seed, float scale) {
    return static_cast<float>(static_cast<int>((i + static_cast<size_t>(seed)) * 37 % 23) - 11) * scale;
}

QuantizedTensor makeQuant(const std::vector<int>& shape, int seed) {
    QuantizedTensor w;
    w.type = QuantType::kF32;
    w.shape = shape;
    size_t n = 1;
    for (int d : shape) {
        n *= static_cast<size_t>(d);
    }
    w.f32_data.resize(n);
    for (size_t i = 0; i < n; ++i) {
        w.f32_data[i] = patternValue(i, seed, 0.05f);
    }
    return w;
}

// 小配置玩具模型：vocab=8, dim=4, hidden=6, 2 层, 2 头, head_dim=2。
// 每层权重用不同 seed，避免"层权重全同"掩盖层索引类错误。
MllamaModel makeToyModel(int n_kv_heads = 2) {
    MllamaModel model;
    ModelConfig& c = model.config;
    c.vocab_size = 8;
    c.dim = 4;
    c.hidden_dim = 6;
    c.n_layers = 2;
    c.n_heads = 2;
    c.n_kv_heads = n_kv_heads;
    c.head_dim = 2;
    c.max_seq_len = 8;

    model.token_embedding = Tensor({c.vocab_size, c.dim}, 0.0f);
    for (size_t i = 0; i < model.token_embedding.data.size(); ++i) {
        model.token_embedding.data[i] = patternValue(i, 0, 0.1f);
    }
    for (int layer = 0; layer < c.n_layers; ++layer) {
        LayerWeights lw;
        lw.attention_norm = Tensor({c.dim}, 1.0f);
        lw.wq = makeQuant({c.n_heads * c.head_dim, c.dim}, 100 * layer + 1);
        lw.wk = makeQuant({c.n_kv_heads * c.head_dim, c.dim}, 100 * layer + 2);
        lw.wv = makeQuant({c.n_kv_heads * c.head_dim, c.dim}, 100 * layer + 3);
        lw.wo = makeQuant({c.dim, c.n_heads * c.head_dim}, 100 * layer + 4);
        lw.ffn_norm = Tensor({c.dim}, 1.0f);
        lw.w_gate = makeQuant({c.hidden_dim, c.dim}, 100 * layer + 5);
        lw.w_up = makeQuant({c.hidden_dim, c.dim}, 100 * layer + 6);
        lw.w_down = makeQuant({c.dim, c.hidden_dim}, 100 * layer + 7);
        model.layers.push_back(std::move(lw));
    }
    model.lm_head = makeQuant({c.vocab_size, c.dim}, 999);
    model.final_norm = Tensor({c.dim}, 1.0f);
    model.loaded = true;
    return model;
}

// 与 makeToyModel 完全相同，只是 q/k/v 偏置为全零（而不是缺省为空）。
MllamaModel makeToyModelWithZeroBias() {
    MllamaModel model = makeToyModel();
    for (auto& lw : model.layers) {
        lw.bq = Tensor({model.config.n_heads * model.config.head_dim}, 0.0f);
        lw.bk = Tensor({model.config.n_kv_heads * model.config.head_dim}, 0.0f);
        lw.bv = Tensor({model.config.n_kv_heads * model.config.head_dim}, 0.0f);
    }
    return model;
}

bool allFinite(const Tensor& t) {
    for (float v : t.data) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

// ==================== forwardToken ====================

TEST(ForwardTokenTest, ProducesVocabLogits) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    const Tensor logits = forwardToken(ctx, model, 3);

    EXPECT_EQ(logits.shape, std::vector<int>({model.config.vocab_size}));
    EXPECT_TRUE(allFinite(logits));
}

TEST(ForwardTokenTest, IsDeterministicAcrossFreshContexts) {
    const MllamaModel model = makeToyModel();
    MllamaContext a(&model);
    MllamaContext b(&model);

    const Tensor first = forwardToken(a, model, 5);
    const Tensor second = forwardToken(b, model, 5);

    EXPECT_EQ(first.data, second.data);
}

TEST(ForwardTokenTest, ThrowsOnUnloadedModel) {
    MllamaModel model = makeToyModel();
    model.loaded = false;
    MllamaContext ctx(&model);

    EXPECT_THROW(forwardToken(ctx, model, 0), std::runtime_error);
}

TEST(ForwardTokenTest, ThrowsOnTokenOutOfRange) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    EXPECT_THROW(forwardToken(ctx, model, -1), std::out_of_range);
    EXPECT_THROW(forwardToken(ctx, model, model.config.vocab_size), std::out_of_range);
}

TEST(ForwardTokenTest, ThrowsOnPositionOutOfRange) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    ctx.pos = -1;
    EXPECT_THROW(forwardToken(ctx, model, 0), std::out_of_range);
    ctx.pos = model.config.max_seq_len;
    EXPECT_THROW(forwardToken(ctx, model, 0), std::out_of_range);
}

TEST(ForwardTokenTest, DifferentTokensProduceDifferentLogits) {
    const MllamaModel model = makeToyModel();
    MllamaContext a(&model);
    MllamaContext b(&model);

    const Tensor la = forwardToken(a, model, 1);
    const Tensor lb = forwardToken(b, model, 2);

    EXPECT_NE(la.data, lb.data);
}

TEST(ForwardTokenTest, PositionChangesOutput) {
    // 同一 token 在不同位置：rope 角度与注意力上下文不同 -> 输出不同
    const MllamaModel model = makeToyModel();
    MllamaContext at0(&model);
    MllamaContext at1(&model);
    at1.pos = 1;

    const Tensor l0 = forwardToken(at0, model, 3);
    const Tensor l1 = forwardToken(at1, model, 3);

    EXPECT_NE(l0.data, l1.data);
}

TEST(ForwardTokenTest, WritesKvCache) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    forwardToken(ctx, model, 2);  // pos=0，层 0/1 各写一次 k/v

    double abs_sum = 0.0;
    for (int d = 0; d < model.config.head_dim; ++d) {
        abs_sum += std::fabs(ctx.kv_cache.keyPtr(0, 0, 0)[d]);
        abs_sum += std::fabs(ctx.kv_cache.valuePtr(0, 0, 0)[d]);
    }
    EXPECT_GT(abs_sum, 0.0);  // 至少写入了非零 k/v
}

TEST(ForwardTokenTest, DoesNotAdvancePosOrHistory) {
    // 现状契约：pos 与 token_history 由调用方（或 forwardBatch）维护
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);
    ctx.pos = 3;

    forwardToken(ctx, model, 5);

    EXPECT_EQ(ctx.pos, 3);
    EXPECT_TRUE(ctx.token_history.empty());
}

// ==================== forwardBatch ====================

TEST(ForwardBatchTest, MatchesSequentialSingleTokenCalls) {
    // 强等价契约：逐 token 顺序调用与整批调用产生逐位相同的最终 logits
    const MllamaModel model = makeToyModel();
    const std::vector<int> tokens = {2, 5, 1};

    MllamaContext batch_ctx(&model);
    const Tensor from_batch = forwardBatch(batch_ctx, model, MiniBatch::fromTokens(tokens, 0));

    MllamaContext seq_ctx(&model);
    Tensor from_seq;
    for (size_t i = 0; i < tokens.size(); ++i) {
        seq_ctx.pos = static_cast<int>(i);
        from_seq = forwardToken(seq_ctx, model, tokens[i]);
    }

    EXPECT_EQ(from_batch.data, from_seq.data);
}

TEST(ForwardBatchTest, ReturnsLastTokenLogits) {
    // 现状契约：只返回最后一个 token 的 logits
    const MllamaModel model = makeToyModel();
    MllamaContext batch_ctx(&model);
    MllamaContext ref_ctx(&model);

    const Tensor from_batch = forwardBatch(batch_ctx, model, MiniBatch::fromTokens({2, 5}, 0));

    ref_ctx.pos = 0;
    forwardToken(ref_ctx, model, 2);
    ref_ctx.pos = 1;
    const Tensor last = forwardToken(ref_ctx, model, 5);

    EXPECT_EQ(from_batch.data, last.data);
}

TEST(ForwardBatchTest, FromTokensAssignsConsecutivePositions) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    forwardBatch(ctx, model, MiniBatch::fromTokens({2, 5, 1}, 3));  // positions = 3,4,5

    EXPECT_EQ(ctx.pos, 5);
    EXPECT_EQ(ctx.token_history, std::vector<int>({2, 5, 1}));
}

TEST(ForwardBatchTest, SingleBuildsOneTokenBatch) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    const Tensor logits = forwardBatch(ctx, model, MiniBatch::single(4, 2));

    EXPECT_EQ(logits.shape, std::vector<int>({model.config.vocab_size}));
    EXPECT_EQ(ctx.pos, 2);
    EXPECT_EQ(ctx.token_history, std::vector<int>({4}));
}

TEST(ForwardBatchTest, ThrowsOnEmptyBatch) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    EXPECT_THROW(forwardBatch(ctx, model, MiniBatch{}), std::runtime_error);
}

TEST(ForwardBatchTest, ThrowsOnSizeMismatch) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);
    MiniBatch bad;
    bad.tokens = {1, 2};
    bad.positions = {0};

    EXPECT_THROW(forwardBatch(ctx, model, bad), std::runtime_error);
}

// ==================== 模型级契约 ====================

TEST(ForwardModelTest, SupportsGqaModel) {
    // n_kv_heads(1) < n_heads(2)：验证 GQA 头映射路径可跑通
    const MllamaModel model = makeToyModel(1);
    MllamaContext ctx(&model);

    const Tensor logits = forwardBatch(ctx, model, MiniBatch::fromTokens({2, 5, 1}, 0));

    EXPECT_EQ(logits.shape, std::vector<int>({model.config.vocab_size}));
    EXPECT_TRUE(allFinite(logits));
}

TEST(ForwardModelTest, ZeroBiasMatchesNoBias) {
    // 可选偏置语义：bias 全零应与无 bias 逐位一致（+0.0f 精确）
    const MllamaModel plain = makeToyModel();
    const MllamaModel biased = makeToyModelWithZeroBias();
    MllamaContext plain_ctx(&plain);
    MllamaContext biased_ctx(&biased);

    const Tensor plain_logits = forwardBatch(plain_ctx, plain, MiniBatch::fromTokens({2, 5, 1}, 0));
    const Tensor biased_logits = forwardBatch(biased_ctx, biased, MiniBatch::fromTokens({2, 5, 1}, 0));

    EXPECT_EQ(plain_logits.data, biased_logits.data);
}

TEST(ForwardModelTest, ContextsAreIndependent) {
    // 两个上下文交错推进，互不串扰（与单独跑逐位一致）
    const MllamaModel model = makeToyModel();
    MllamaContext a(&model);
    MllamaContext b(&model);
    MllamaContext ref(&model);

    a.pos = 0;
    forwardToken(a, model, 2);
    b.pos = 0;
    forwardToken(b, model, 7);  // 交错的无关调用
    a.pos = 1;
    const Tensor a_last = forwardToken(a, model, 5);

    ref.pos = 0;
    forwardToken(ref, model, 2);
    ref.pos = 1;
    const Tensor ref_last = forwardToken(ref, model, 5);

    EXPECT_EQ(a_last.data, ref_last.data);
}

TEST(ForwardModelTest, LastPositionInCapacityWorks) {
    // 容量边界：pos = max_seq_len-1 合法
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);
    ctx.pos = model.config.max_seq_len - 1;

    const Tensor logits = forwardToken(ctx, model, 0);

    EXPECT_TRUE(allFinite(logits));
}

TEST(ForwardModelTest, OutputsStayFiniteAcrossLongSequence) {
    const MllamaModel model = makeToyModel();
    MllamaContext ctx(&model);

    const Tensor logits = forwardBatch(ctx, model, MiniBatch::fromTokens({1, 2, 3, 4, 5, 6, 7}, 0));

    EXPECT_TRUE(allFinite(logits));
    EXPECT_EQ(ctx.token_history.size(), 7U);
}

}  // namespace
}  // namespace mllama
