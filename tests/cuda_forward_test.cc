// tests/cuda_forward_test.cc —— CUDA 前向链路（device 驻留 forward + 统计 + 分阶段计时）测试。
//
// 覆盖：
//   1. CPU/CUDA logits 等价（Q8_0 device 路径 & F32 CPU fallback 路径），多 token 验证 KV cache；
//   2. 统计契约（H2D/D2H 次数、linear/attention 调用次数、fallback 次数、KV 读写字节）；
//   3. 计时契约（CUDA Event 按需开启/关闭、stage 调用次数、累计与重置）；
//   4. 校验契约（异常输入）。
//
// 无 GPU 时正向用例 GTEST_SKIP。

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/cuda/cuda_attention.h"
#include "mllama/cuda/cuda_kv_cache.h"
#include "mllama/cuda/cuda_ops.h"
#include "mllama/cuda/cuda_runtime.h"
#include "mllama/forward.h"
#include "mllama/model.h"
#include "mllama/quant.h"

namespace mllama {
namespace {

float pattern(size_t i, unsigned seed) {
    return static_cast<float>(static_cast<int>((i * 37 + seed * 101) % 23) - 11) / 10.0f;
}

Tensor makePatterned(const std::vector<int>& shape, unsigned seed) {
    Tensor t(shape);
    for (size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = pattern(i, seed);
    }
    return t;
}

bool gpuUsable() {
    static const bool usable = [] {
        if (!cudaRuntimeBuilt()) {
            return false;
        }
        try {
            return cudaDeviceCount() > 0;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return usable;
}

std::string skipReason() {
    return gpuUsable() ? "" : "没有可用 GPU（驱动/设备未透传），CUDA 前向用例无法执行";
}

QuantizedTensor makeWeight(int out_features, int in_features, unsigned seed, bool quantized) {
    Tensor f32 = makePatterned({out_features, in_features}, seed);
    QuantizedTensor q;
    q.shape = {out_features, in_features};
    if (quantized) {
        q.type = QuantType::kQ80;
        q.q8_0_data = quantizeToQ80(f32);
    } else {
        q.type = QuantType::kF32;
        q.f32_data = f32.data;
    }
    return q;
}

MllamaModel makeToyModel(bool quantized) {
    MllamaModel model;
    ModelConfig& c = model.config;
    c.vocab_size = 8;
    c.dim = 4;
    c.hidden_dim = 6;
    c.n_layers = 2;
    c.n_heads = 2;
    c.n_kv_heads = 2;
    c.head_dim = 2;
    c.max_seq_len = 8;

    model.token_embedding = makePatterned({c.vocab_size, c.dim}, 3);
    for (int layer = 0; layer < c.n_layers; ++layer) {
        const unsigned base = 100u * static_cast<unsigned>(layer);
        LayerWeights lw;
        lw.attention_norm = makePatterned({c.dim}, base + 1);
        lw.wq = makeWeight(c.n_heads * c.head_dim, c.dim, base + 2, quantized);
        lw.wk = makeWeight(c.n_kv_heads * c.head_dim, c.dim, base + 3, quantized);
        lw.wv = makeWeight(c.n_kv_heads * c.head_dim, c.dim, base + 4, quantized);
        lw.bq = makePatterned({c.n_heads * c.head_dim}, base + 5);
        lw.bk = makePatterned({c.n_kv_heads * c.head_dim}, base + 6);
        lw.bv = makePatterned({c.n_kv_heads * c.head_dim}, base + 7);
        lw.wo = makeWeight(c.dim, c.n_heads * c.head_dim, base + 8, quantized);
        lw.ffn_norm = makePatterned({c.dim}, base + 9);
        lw.w_gate = makeWeight(c.hidden_dim, c.dim, base + 10, quantized);
        lw.w_up = makeWeight(c.hidden_dim, c.dim, base + 11, quantized);
        lw.w_down = makeWeight(c.dim, c.hidden_dim, base + 12, quantized);
        model.layers.push_back(std::move(lw));
    }
    model.lm_head = makeWeight(c.vocab_size, c.dim, 999, quantized);
    model.final_norm = makePatterned({c.dim}, 777);
    model.loaded = true;
    return model;
}

void expectLogitsNear(const Tensor& expected, const Tensor& actual, float tol) {
    ASSERT_EQ(expected.shape, actual.shape);
    ASSERT_EQ(expected.data.size(), actual.data.size());
    for (size_t i = 0; i < expected.data.size(); ++i) {
        EXPECT_NEAR(expected.data[i], actual.data[i], tol) << "index=" << i;
    }
}

void runSequence(std::vector<float>& out_cpu, std::vector<float>& out_cuda, bool quantized, int steps) {
    MllamaModel cpu_model = makeToyModel(quantized);
    MllamaModel cuda_model = makeToyModel(quantized);
    uploadModelWeightsToCuda(cuda_model, 0);
    ASSERT_TRUE(modelHasCudaWeights(cuda_model));

    MllamaContext cpu_ctx(&cpu_model);
    MllamaContext cuda_ctx(&cuda_model);
    resetModelCudaRuntimeStats(cuda_model);

    const float tol = quantized ? 1e-2f : 5e-4f;
    const std::vector<int> tokens{1, 3, 5};
    for (int step = 0; step < steps; ++step) {
        cpu_ctx.pos = step;
        cuda_ctx.pos = step;
        Tensor logits_cpu = forwardToken(cpu_ctx, cpu_model, tokens[step % tokens.size()]);
        Tensor logits_cuda = forwardToken(cuda_ctx, cuda_model, tokens[step % tokens.size()]);
        expectLogitsNear(logits_cpu, logits_cuda, tol);
        out_cpu = logits_cpu.data;
        out_cuda = logits_cuda.data;
    }
}

// ==================== CPU/CUDA 前向等价 ====================

TEST(CudaForwardTest, Q80DevicePathMatchesCpu) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    std::vector<float> cpu_logits;
    std::vector<float> cuda_logits;
    runSequence(cpu_logits, cuda_logits, true, 3);
    EXPECT_EQ(cuda_logits.size(), 8u);
}

TEST(CudaForwardTest, F32FallbackPathMatchesCpu) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    std::vector<float> cpu_logits;
    std::vector<float> cuda_logits;
    runSequence(cpu_logits, cuda_logits, false, 3);
    EXPECT_EQ(cuda_logits.size(), 8u);
}

// ==================== 统计契约 ====================

TEST(CudaForwardStatsTest, Q80DevicePathHasNoH2DAndOneD2HPerToken) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    MllamaModel model = makeToyModel(true);
    uploadModelWeightsToCuda(model, 0);
    resetModelCudaRuntimeStats(model);

    MllamaContext ctx(&model);
    const int tokens = 3;
    for (int step = 0; step < tokens; ++step) {
        ctx.pos = step;
        forwardToken(ctx, model, step + 1);
    }

    const int linears_per_token = model.config.n_layers * 7 + 1;
    const int attention_per_token = model.config.n_layers;
    EXPECT_EQ(modelCudaHostToDeviceCopies(model), 0u);
    EXPECT_EQ(modelCudaDeviceToHostCopies(model), static_cast<size_t>(tokens));
    EXPECT_EQ(modelCudaDeviceToHostBytes(model),
              static_cast<size_t>(tokens) * static_cast<size_t>(model.config.vocab_size) * sizeof(float));
    EXPECT_EQ(modelCudaLinearCalls(model), static_cast<size_t>(tokens * linears_per_token));
    EXPECT_EQ(modelCudaLinearCpuFallbacks(model), 0u);
    EXPECT_EQ(modelCudaAttentionCalls(model), static_cast<size_t>(tokens * attention_per_token));
    EXPECT_EQ(modelCudaAttentionCpuFallbacks(model), 0u);
    EXPECT_GT(modelCudaActivationCalls(model), 0u);
    EXPECT_GT(modelCudaKvCacheWriteBytes(model), 0u);
    EXPECT_GT(modelCudaKvCacheReadBytes(model), 0u);
}

TEST(CudaForwardStatsTest, F32FallbackCountsCopies) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    MllamaModel model = makeToyModel(false);
    uploadModelWeightsToCuda(model, 0);
    resetModelCudaRuntimeStats(model);

    MllamaContext ctx(&model);
    ctx.pos = 0;
    forwardToken(ctx, model, 2);

    const int linears_per_token = model.config.n_layers * 7 + 1;
    EXPECT_EQ(modelCudaLinearCpuFallbacks(model), static_cast<size_t>(linears_per_token));
    EXPECT_EQ(modelCudaLinearCalls(model), static_cast<size_t>(linears_per_token));
    EXPECT_EQ(modelCudaHostToDeviceCopies(model), static_cast<size_t>(linears_per_token));
    EXPECT_EQ(modelCudaDeviceToHostCopies(model), static_cast<size_t>(linears_per_token + 1));
}

// ==================== 计时契约 ====================

TEST(CudaForwardProfileTest, DisabledProfileRecordsNothing) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    MllamaModel model = makeToyModel(true);
    uploadModelWeightsToCuda(model, 0);
    setModelCudaProfileEnabled(model, false);
    resetModelCudaProfile(model);

    MllamaContext ctx(&model);
    ctx.pos = 0;
    forwardToken(ctx, model, 1);

    const CudaProfile* profile = modelCudaProfile(model);
    ASSERT_NE(profile, nullptr);
    for (const auto& stat : profile->stages) {
        EXPECT_EQ(stat.calls, 0u);
    }
}

TEST(CudaForwardProfileTest, EnabledProfileAggregatesPerStage) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    MllamaModel model = makeToyModel(true);
    uploadModelWeightsToCuda(model, 0);
    setModelCudaProfileEnabled(model, true);
    resetModelCudaProfile(model);

    MllamaContext ctx(&model);
    const int tokens = 2;
    for (int step = 0; step < tokens; ++step) {
        ctx.pos = step;
        forwardToken(ctx, model, step + 1);
    }

    const CudaProfile* profile = modelCudaProfile(model);
    ASSERT_NE(profile, nullptr);
    EXPECT_TRUE(profile->enabled);
    const int n_layers = model.config.n_layers;
    auto calls = [&](CudaStage stage) {
        return profile->stages[static_cast<size_t>(stage)].calls;
    };
    EXPECT_EQ(calls(CudaStage::kEmbedding), static_cast<size_t>(tokens));
    EXPECT_EQ(calls(CudaStage::kRmsNorm), static_cast<size_t>(tokens * (n_layers + 1)));
    EXPECT_EQ(calls(CudaStage::kLinearQkv), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kBiasAdd), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kRope), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kKvWrite), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kAttention), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kLinearWo), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kResidual), static_cast<size_t>(tokens * 2 * n_layers));
    EXPECT_EQ(calls(CudaStage::kFfnNorm), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kLinearGateUp), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kSwiGlu), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kLinearDown), static_cast<size_t>(tokens * n_layers));
    EXPECT_EQ(calls(CudaStage::kLmHead), static_cast<size_t>(tokens));
    EXPECT_EQ(calls(CudaStage::kLogitsCopy), static_cast<size_t>(tokens));
    for (const auto& stat : profile->stages) {
        EXPECT_GE(stat.gpu_ms, 0.0);
        EXPECT_GE(stat.host_ms, 0.0);
    }

    const std::string text = formatModelCudaProfile(model);
    EXPECT_NE(text.find("stage=attention"), std::string::npos) << text;
    EXPECT_NE(text.find("stage=logits_copy"), std::string::npos) << text;
}

// ==================== 校验契约 ====================

TEST(CudaForwardContractTest, UploadRequiresLoadedModel) {
    MllamaModel model = makeToyModel(true);
    model.loaded = false;
    if (!cudaRuntimeBuilt()) {
        EXPECT_THROW(uploadModelWeightsToCuda(model, 0), std::runtime_error);
    } else {
        EXPECT_THROW(uploadModelWeightsToCuda(model, 0), std::runtime_error);
    }
}

TEST(CudaForwardContractTest, AttentionWorkspaceSizeRejectsInvalid) {
    EXPECT_THROW(cudaAttentionDecodeWorkspaceSize(0, 2, 4), std::runtime_error);
    EXPECT_THROW(cudaAttentionDecodeWorkspaceSize(8, 0, 4), std::runtime_error);
    EXPECT_THROW(cudaAttentionDecodeWorkspaceSize(8, 2, 0), std::runtime_error);
    if (cudaRuntimeBuilt()) {
        EXPECT_GT(cudaAttentionDecodeWorkspaceSize(8, 2, 4), 0u);
    }
}

TEST(CudaForwardContractTest, RopeRejectsOddHeadDim) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    CudaDeviceBuffer cos(64, 0);
    CudaDeviceBuffer sin(64, 0);
    EXPECT_THROW(cudaRopeGenerateTables(cos.data(), sin.data(), 4, 3, 10000.0f, 0), std::runtime_error);
}

TEST(CudaForwardContractTest, AttentionRejectsInvalidLayerAndPos) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    CudaKvCache cache(1, 8, 2, 4, 0);
    CudaTensor q({2, 4}, 0);
    CudaDeviceBuffer workspace;
    EXPECT_THROW(cudaAttentionDecodeDeviceInput(q, cache, workspace, 1, 0, 2, 2, 4, 0), std::out_of_range);
    EXPECT_THROW(cudaAttentionDecodeDeviceInput(q, cache, workspace, 0, 8, 2, 2, 4, 0), std::out_of_range);
}

}  // namespace
}  // namespace mllama
