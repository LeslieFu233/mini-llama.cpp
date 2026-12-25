#include "mllama/cuda/cuda_forward.h"

#ifdef MLLAMA_WITH_CUDA

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllama/cuda/cuda_attention.h"
#include "mllama/cuda/cuda_forward_state.h"
#include "mllama/cuda/cuda_kv_cache.h"
#include "mllama/cuda/cuda_ops.h"
#include "mllama/cuda/cuda_profile.h"
#include "mllama/cuda/cuda_quant.h"
#include "mllama/cuda/cuda_runtime.h"
#include "mllama/ops.h"
#include "mllama/utils.h"

#include "cuda_internal.h"

namespace mllama {

CudaForwardState::~CudaForwardState() {
    for (void* event : free_events) {
        if (event != nullptr) {
            ::cudaEventDestroy(reinterpret_cast<::cudaEvent_t>(event));
        }
    }
    free_events.clear();
    for (PendingStage& pending : pending_stages) {
        if (pending.start_event != nullptr) {
            ::cudaEventDestroy(reinterpret_cast<::cudaEvent_t>(pending.start_event));
        }
        if (pending.stop_event != nullptr) {
            ::cudaEventDestroy(reinterpret_cast<::cudaEvent_t>(pending.stop_event));
        }
    }
    pending_stages.clear();
}

namespace detail {
namespace {

// nvcc 下 ::cudaError_t 与 mllama::cuda::cudaError_t 不是同一类型，
// 事件相关的错误检查在本地完成，避免跨编译单元符号不匹配。
void checkEventError(::cudaError_t err, const char* label) {
    if (err != ::cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in CudaForward 's ") + label + ": " +
                                 ::cudaGetErrorString(err));
    }
}

size_t alignFloats(size_t floats) {
    constexpr size_t kAlignment = 256;
    const size_t bytes = floats * sizeof(float);
    const size_t aligned = ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
    return aligned / sizeof(float);
}

// -------------------- profiling (CUDA Event + host chrono) --------------------

void* acquireStageEvent(CudaForwardState& state) {
    if (!state.free_events.empty()) {
        void* event = state.free_events.back();
        state.free_events.pop_back();
        return event;
    }
    ::cudaEvent_t event = nullptr;
    checkEventError(::cudaEventCreate(&event), "cudaEventCreate");
    return reinterpret_cast<void*>(event);
}

void releaseStageEvent(CudaForwardState& state, void* event) {
    if (event != nullptr) {
        state.free_events.push_back(event);
    }
}

void clearPendingStages(CudaForwardState& state) {
    for (CudaForwardState::PendingStage& pending : state.pending_stages) {
        releaseStageEvent(state, pending.start_event);
        releaseStageEvent(state, pending.stop_event);
    }
    state.pending_stages.clear();
}

class CudaStageScope {
public:
    CudaStageScope(CudaForwardState& state, CudaStage stage, bool enabled)
        : state_(state), stage_(stage), enabled_(enabled) {
        if (!enabled_) {
            return;
        }
        try {
            start_event_ = acquireStageEvent(state_);
            stop_event_ = acquireStageEvent(state_);
            checkEventError(::cudaEventRecord(reinterpret_cast<::cudaEvent_t>(start_event_), 0), "cudaEventRecord");
        } catch (...) {
            releaseStageEvent(state_, start_event_);
            releaseStageEvent(state_, stop_event_);
            start_event_ = nullptr;
            stop_event_ = nullptr;
            throw;
        }
        host_start_ = std::chrono::steady_clock::now();
    }

    ~CudaStageScope() { finishNoThrow(); }

    void finish() { finishNoThrow(); }

private:
    void finishNoThrow() noexcept {
        if (!enabled_ || finished_) {
            return;
        }
        finished_ = true;
        try {
            checkEventError(::cudaEventRecord(reinterpret_cast<::cudaEvent_t>(stop_event_), 0), "cudaEventRecord");
            const double host_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_start_).count();
            CudaForwardState::PendingStage pending;
            pending.stage = static_cast<int>(stage_);
            pending.start_event = start_event_;
            pending.stop_event = stop_event_;
            pending.host_ms = host_ms;
            state_.pending_stages.push_back(pending);
            start_event_ = nullptr;
            stop_event_ = nullptr;
        } catch (...) {
            releaseStageEvent(state_, start_event_);
            releaseStageEvent(state_, stop_event_);
            start_event_ = nullptr;
            stop_event_ = nullptr;
        }
    }

    CudaForwardState& state_;
    CudaStage stage_;
    bool enabled_ = false;
    bool finished_ = false;
    void* start_event_ = nullptr;
    void* stop_event_ = nullptr;
    std::chrono::steady_clock::time_point host_start_{};
};

void flushProfile(CudaForwardState& state, const MllamaModel& model) {
    if (state.pending_stages.empty()) {
        return;
    }
    CudaModelWeights& weights = *model.cuda_weights;
    for (CudaForwardState::PendingStage& pending : state.pending_stages) {
        float gpu_ms = 0.0f;
        ::cudaEvent_t start = reinterpret_cast<::cudaEvent_t>(pending.start_event);
        ::cudaEvent_t stop = reinterpret_cast<::cudaEvent_t>(pending.stop_event);
        checkEventError(::cudaEventElapsedTime(&gpu_ms, start, stop), "cudaEventElapsedTime");
        addCudaStageStat(weights.profile, static_cast<CudaStage>(pending.stage), static_cast<double>(gpu_ms),
                         pending.host_ms);
        releaseStageEvent(state, pending.start_event);
        releaseStageEvent(state, pending.stop_event);
        pending.start_event = nullptr;
        pending.stop_event = nullptr;
    }
    state.pending_stages.clear();
}

struct PendingStageGuard {
    CudaForwardState& state;
    ~PendingStageGuard() {
        if (!state.pending_stages.empty()) {
            clearPendingStages(state);
        }
    }
};

// -------------------- device state --------------------

void ensureCudaForwardState(MllamaContext& ctx, const MllamaModel& model) {
    if (!model.cuda_weights) {
        throw std::runtime_error("CudaForward: model has no CUDA weights");
    }
    const ModelConfig& c = model.config;
    const int device_id = model.cuda_weights->device_id;
    const CudaForwardState* existing = ctx.cuda_state.get();
    if (existing != nullptr && existing->weights_owner == model.cuda_weights.get() &&
        existing->device_id == device_id && existing->n_layers == c.n_layers && existing->dim == c.dim &&
        existing->hidden_dim == c.hidden_dim && existing->n_heads == c.n_heads &&
        existing->n_kv_heads == c.n_kv_heads && existing->head_dim == c.head_dim &&
        existing->vocab_size == c.vocab_size && existing->max_seq_len == c.max_seq_len) {
        return;
    }

    if (c.n_layers <= 0 || c.dim <= 0 || c.hidden_dim <= 0 || c.n_heads <= 0 || c.n_kv_heads <= 0 ||
        c.head_dim <= 0 || c.vocab_size <= 0 || c.max_seq_len <= 0) {
        throw std::runtime_error("CudaForward: invalid model config");
    }
    if ((c.head_dim % 2) != 0 || (c.head_dim / 2) > 1024) {
        throw std::runtime_error("CudaForward: unsupported head_dim for rope");
    }
    if (c.n_heads % c.n_kv_heads != 0) {
        throw std::runtime_error("CudaForward: n_heads must be divisible by n_kv_heads");
    }

    auto state = std::make_unique<CudaForwardState>();
    state->device_id = device_id;
    state->weights_owner = model.cuda_weights.get();
    state->n_layers = c.n_layers;
    state->dim = c.dim;
    state->hidden_dim = c.hidden_dim;
    state->n_heads = c.n_heads;
    state->n_kv_heads = c.n_kv_heads;
    state->head_dim = c.head_dim;
    state->vocab_size = c.vocab_size;
    state->max_seq_len = c.max_seq_len;

    cudaSetDevice(device_id);
    state->kv_cache.reset(c.n_layers, c.max_seq_len, c.n_kv_heads, c.head_dim, device_id);

    size_t cursor = 0;
    auto take = [&cursor](size_t elements) {
        const size_t offset = cursor;
        cursor += alignFloats(elements);
        return offset;
    };
    state->off_res_a = take(static_cast<size_t>(c.dim));
    state->off_res_b = take(static_cast<size_t>(c.dim));
    state->off_attn_proj = take(static_cast<size_t>(c.dim));
    state->off_h = take(static_cast<size_t>(c.dim));
    state->off_q = take(static_cast<size_t>(c.n_heads) * static_cast<size_t>(c.head_dim));
    state->off_k = take(static_cast<size_t>(c.n_kv_heads) * static_cast<size_t>(c.head_dim));
    state->off_v = take(static_cast<size_t>(c.n_kv_heads) * static_cast<size_t>(c.head_dim));
    state->off_attn_out = take(static_cast<size_t>(c.n_heads) * static_cast<size_t>(c.head_dim));
    state->off_gate = take(static_cast<size_t>(c.hidden_dim));
    state->off_up = take(static_cast<size_t>(c.hidden_dim));
    state->off_logits = take(static_cast<size_t>(c.vocab_size));
    state->arena_floats = cursor;
    state->arena.reset(cursor * sizeof(float), device_id);

    const size_t workspace_bytes = cudaAttentionDecodeWorkspaceSize(c.max_seq_len, c.n_heads, c.head_dim);
    state->attn_workspace.reset(workspace_bytes, device_id);

    const int half = c.head_dim / 2;
    const size_t table_bytes = static_cast<size_t>(c.max_seq_len) * static_cast<size_t>(half) * sizeof(float);
    state->rope_cos.reset(table_bytes, device_id);
    state->rope_sin.reset(table_bytes, device_id);
    // 生成 cos 与 sin 的缓存表
    detail::launchGenerateRopeTable(static_cast<float*>(state->rope_cos.data()),
                                    static_cast<float*>(state->rope_sin.data()), c.max_seq_len, c.head_dim,
                                    c.rope_theta);
    cuda::checkLastKernel("generateRopeTableKernel");

    ctx.cuda_state = std::move(state);
}

// -------------------- weight access & ops --------------------

const float* requireF32Weight(const MllamaModel& model, const std::string& name, size_t expected_numel) {
    const CudaUploadedWeight* weight = findModelCudaWeight(model, name);
    if (weight == nullptr || weight->buffer.empty()) {
        throw std::runtime_error("CudaForward: missing CUDA weight " + name);
    }
    if (weight->type != QuantType::kF32) {
        throw std::runtime_error("CudaForward: expected F32 CUDA weight for " + name);
    }
    size_t numel = 1;
    for (int d : weight->shape) {
        numel *= static_cast<size_t>(d);
    }
    if (numel != expected_numel) {
        throw std::runtime_error("CudaForward: CUDA weight size mismatch for " + name);
    }
    return static_cast<const float*>(weight->buffer.data());
}

void runLinearCuda(const MllamaModel& model, const std::string& name, const QuantizedTensor& host_weight,
                   const float* x, float* y, int in_features, int out_features) {
    CudaModelWeights& stats = *model.cuda_weights;
    stats.linear_calls += 1;

    const CudaUploadedWeight* uploaded = findModelCudaWeight(model, name);
    const std::vector<int> expected_shape{out_features, in_features};
    if (uploaded != nullptr && uploaded->type == QuantType::kQ80 && uploaded->shape == expected_shape) {
        launchQ80Linear(x, uploaded->buffer.data(), y, 1, in_features, out_features);
        cuda::checkLastKernel("q80LinearKernel");
        return;
    }

    // 未实现 device kernel 的类型（F32/Q4_0/Q4_1 等）：回退 CPU linear
    if (host_weight.shape != expected_shape) {
        throw std::runtime_error("CudaForwardLinear: host weight shape mismatch for " + name);
    }
    const size_t x_bytes = static_cast<size_t>(in_features) * sizeof(float);
    Tensor x_host({in_features}, 0.0f);
    cudaMemcpyBytes(x_host.data.data(), x, x_bytes, CudaMemcpyKind::kDeviceToHost);
    stats.device_to_host_copies += 1;
    stats.device_to_host_bytes += x_bytes;

    Tensor y_host = linear(x_host, host_weight);
    if (y_host.totalShapeNum() != static_cast<size_t>(out_features)) {
        throw std::runtime_error("CudaForwardLinear: host linear output size mismatch for " + name);
    }

    const size_t y_bytes = static_cast<size_t>(out_features) * sizeof(float);
    cudaMemcpyBytes(y, y_host.data.data(), y_bytes, CudaMemcpyKind::kHostToDevice);
    stats.host_to_device_copies += 1;
    stats.host_to_device_bytes += y_bytes;
    stats.linear_cpu_fallbacks += 1;
}

void addBiasIfPresent(const MllamaModel& model, const std::string& name, float* y, int n) {
    const CudaUploadedWeight* bias = findModelCudaWeight(model, name);
    if (bias == nullptr || bias->buffer.empty()) {
        return;
    }
    if (bias->type != QuantType::kF32 || bias->shape != std::vector<int>{n}) {
        throw std::runtime_error("CudaForwardBias: shape or type mismatch for " + name);
    }
    launchAddBiasInPlace(y, static_cast<const float*>(bias->buffer.data()), n);
    cuda::checkLastKernel("elementAddInPlaceKernel");
    (*model.cuda_weights).activation_calls += 1;
}

void downloadToHost(const MllamaModel& model, void* dst, const void* src, size_t bytes) {
    cudaMemcpyBytes(dst, src, bytes, CudaMemcpyKind::kDeviceToHost);
    CudaModelWeights& stats = *model.cuda_weights;
    stats.device_to_host_copies += 1;
    stats.device_to_host_bytes += bytes;
}

}  // namespace

Tensor forwardTokenCuda(MllamaContext& ctx, const MllamaModel& model, int token) {
    ensureCudaForwardState(ctx, model);
    CudaForwardState& state = *ctx.cuda_state;
    CudaModelWeights& stats = *model.cuda_weights;
    const ModelConfig& c = model.config;
    const bool profiling = stats.profile_enabled;

    cudaSetDevice(state.device_id);
    PendingStageGuard pending_guard{state};

    const int dim = c.dim;
    const int hidden_dim = c.hidden_dim;
    const int n_heads = c.n_heads;
    const int n_kv_heads = c.n_kv_heads;
    const int head_dim = c.head_dim;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;

    float* const res_a = state.arenaPtr(state.off_res_a);
    float* const res_b = state.arenaPtr(state.off_res_b);
    float* const attn_proj = state.arenaPtr(state.off_attn_proj);
    float* const h = state.arenaPtr(state.off_h);
    float* const q = state.arenaPtr(state.off_q);
    float* const k = state.arenaPtr(state.off_k);
    float* const v = state.arenaPtr(state.off_v);
    float* const attn_out = state.arenaPtr(state.off_attn_out);
    float* const gate = state.arenaPtr(state.off_gate);
    float* const up = state.arenaPtr(state.off_up);
    float* const logits_dev = state.arenaPtr(state.off_logits);
    const float* const rope_cos = static_cast<const float*>(state.rope_cos.data());
    const float* const rope_sin = static_cast<const float*>(state.rope_sin.data());

    // 1. token embedding：直接从 device 权重查表，无 H2D
    const CudaUploadedWeight* embedding = findModelCudaWeight(model, "token_embedding");
    if (embedding == nullptr || embedding->buffer.empty() || embedding->type != QuantType::kF32 ||
        embedding->shape != std::vector<int>{c.vocab_size, dim}) {
        throw std::runtime_error("CudaForward: invalid token_embedding CUDA weight");
    }
    float* cur_res = res_a;
    float* next_res = res_b;
    {
        CudaStageScope scope(state, CudaStage::kEmbedding, profiling);
        launchEmbeddingLookup(static_cast<const float*>(embedding->buffer.data()), cur_res, token, dim);
        cuda::checkLastKernel("embeddingLookupKernel");
        stats.activation_calls += 1;
    }

    // 2. 逐层前向
    for (int layer = 0; layer < c.n_layers; ++layer) {
        const LayerWeights& lw = model.layers[static_cast<size_t>(layer)];
        // 此处传入了 layer 的数值，后续会根据prefix查找 model权重
        const std::string prefix = "layers." + std::to_string(layer) + ".";

        // attention rmsnorm
        {
            CudaStageScope scope(state, CudaStage::kRmsNorm, profiling);
            const float* norm = requireF32Weight(model, prefix + "attention_norm", static_cast<size_t>(dim));
            launchRmsNorm(cur_res, norm, h, 1, dim, c.rms_norm_eps);
            cuda::checkLastKernel("rmsNormKernel");
            stats.activation_calls += 1;
        }

        // qkv 投影
        {
            CudaStageScope scope(state, CudaStage::kLinearQkv, profiling);
            runLinearCuda(model, prefix + "wq", lw.wq, h, q, dim, q_dim);
            runLinearCuda(model, prefix + "wk", lw.wk, h, k, dim, kv_dim);
            runLinearCuda(model, prefix + "wv", lw.wv, h, v, dim, kv_dim);
        }

        // 可选 bias
        {
            CudaStageScope scope(state, CudaStage::kBiasAdd, profiling);
            addBiasIfPresent(model, prefix + "bq", q, q_dim);
            addBiasIfPresent(model, prefix + "bk", k, kv_dim);
            addBiasIfPresent(model, prefix + "bv", v, kv_dim);
        }

        // rope（in-place，使用预生成表）
        {
            CudaStageScope scope(state, CudaStage::kRope, profiling);
            launchRope(q, rope_cos, rope_sin, 0, ctx.pos, 1, n_heads, head_dim, c.rope_type);
            launchRope(k, rope_cos, rope_sin, 0, ctx.pos, 1, n_kv_heads, head_dim, c.rope_type);
            cuda::checkLastKernel(c.rope_type == RopeType::kNormal ? "ropeNormalKernel" : "ropeNeoxKernel");
            stats.activation_calls += 1;
        }

        // 写入 GPU KV cache（D2D）
        {
            CudaStageScope scope(state, CudaStage::kKvWrite, profiling);
            state.kv_cache.writeDeviceRaw(layer, ctx.pos, k, v);
            const size_t write_bytes = static_cast<size_t>(2) * static_cast<size_t>(kv_dim) * sizeof(float);
            stats.kv_cache_write_bytes += write_bytes;
        }

        // split-KV decode attention
        {
            CudaStageScope scope(state, CudaStage::kAttention, profiling);
            launchDecodeAttention(q, state.kv_cache, attn_out, state.attn_workspace, layer, ctx.pos, n_heads,
                                  n_kv_heads, head_dim, state.device_id);
            stats.attention_calls += 1;
            // 逻辑读量：K 和 V 各读 (pos + 1) * n_kv_heads * head_dim 个 float
            const size_t read_bytes = static_cast<size_t>(ctx.pos + 1) * static_cast<size_t>(kv_dim) * sizeof(float) * 2;
            stats.kv_cache_read_bytes += read_bytes;
        }

        // wo 投影 + 残差
        {
            CudaStageScope scope(state, CudaStage::kLinearWo, profiling);
            runLinearCuda(model, prefix + "wo", lw.wo, attn_out, attn_proj, q_dim, dim);
        }
        {
            CudaStageScope scope(state, CudaStage::kResidual, profiling);
            launchElementwiseAddInPlace(attn_proj, cur_res, dim);
            cuda::checkLastKernel("elementAddInPlaceKernel");
            stats.activation_calls += 1;
        }

        // ffn rmsnorm
        {
            CudaStageScope scope(state, CudaStage::kFfnNorm, profiling);
            const float* norm = requireF32Weight(model, prefix + "ffn_norm", static_cast<size_t>(dim));
            launchRmsNorm(attn_proj, norm, h, 1, dim, c.rms_norm_eps);
            cuda::checkLastKernel("rmsNormKernel");
            stats.activation_calls += 1;
        }

        // gate/up 投影
        {
            CudaStageScope scope(state, CudaStage::kLinearGateUp, profiling);
            runLinearCuda(model, prefix + "w_gate", lw.w_gate, h, gate, dim, hidden_dim);
            runLinearCuda(model, prefix + "w_up", lw.w_up, h, up, dim, hidden_dim);
        }

        // swiGLU：silu(gate) * up，原地写回 gate
        {
            CudaStageScope scope(state, CudaStage::kSwiGlu, profiling);
            launchSiluInPlace(gate, hidden_dim);
            launchElementwiseMulInPlace(gate, up, hidden_dim);
            cuda::checkLastKernel("swiGluInPlaceKernel");
            stats.activation_calls += 2;
        }

        // down 投影 + 残差（写入另一块 residual buffer）
        {
            CudaStageScope scope(state, CudaStage::kLinearDown, profiling);
            runLinearCuda(model, prefix + "w_down", lw.w_down, gate, next_res, hidden_dim, dim);
        }
        {
            CudaStageScope scope(state, CudaStage::kResidual, profiling);
            launchElementwiseAddInPlace(next_res, attn_proj, dim);
            cuda::checkLastKernel("elementAddInPlaceKernel");
            stats.activation_calls += 1;
        }

        float* tmp = cur_res;
        cur_res = next_res;
        next_res = tmp;
    }

    // 3. final norm + lm_head
    {
        CudaStageScope scope(state, CudaStage::kRmsNorm, profiling);
        const float* norm = requireF32Weight(model, "final_norm", static_cast<size_t>(dim));
        launchRmsNorm(cur_res, norm, h, 1, dim, c.rms_norm_eps);
        cuda::checkLastKernel("rmsNormKernel");
        stats.activation_calls += 1;
    }
    {
        CudaStageScope scope(state, CudaStage::kLmHead, profiling);
        runLinearCuda(model, "lm_head", model.lm_head, h, logits_dev, dim, c.vocab_size);
    }

    // 4. 唯一一次 logits D2H
    Tensor logits({c.vocab_size}, 0.0f);
    {
        CudaStageScope scope(state, CudaStage::kLogitsCopy, profiling);
        downloadToHost(model, logits.data.data(), logits_dev,
                       static_cast<size_t>(c.vocab_size) * sizeof(float));
    }

    // 5. 同步点（D2H 已完成）后统一聚合所有 event
    if (profiling) {
        flushProfile(state, model);
    }
    return logits;
}

}  // namespace detail
}  // namespace mllama

#endif
