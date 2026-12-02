#include "mllama/forward.h"

#include <stdexcept>
namespace mllama {
namespace detail {
void validateForwardInputs(const MllamaContext& ctx, const MllamaModel& model, int token) {
    const auto& c = model.config;
    if (!model.loaded) {
        throw std::runtime_error("ForwardToken called with an unloaded model");
    }
    if (token < 0 || token >= c.vocab_size) {
        throw std::out_of_range("ForwardToken token id out of range");
    }
    if (ctx.pos < 0 || ctx.pos >= c.max_seq_len) {
        throw std::out_of_range("ForwardToken position out of range");
    }
}

Tensor forwardRmsNorm(const MllamaModel& model, const Tensor& x, const Tensor& w, float eps) {
    if (!model.cuda_weights) {
        return rmsNorm(x, w, eps);
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
}
Tensor forwardLinear(const MllamaModel& model, const std::string& name, const Tensor& x, const Tensor& weight) {
    if (!model.cuda_weights) {
        return linear(x, weight);
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
}
Tensor addOptionalBias(const Tensor& x, const Tensor& bias, const char* caller) {
    // 如果bias为空，直通x，这个偏置本来就是可选项
    if (bias.data.empty()) {
        return x;
    }
    if (x.dimsNum() != 1 || bias.dimsNum() != 1 || x.shape[0] != bias.shape[0]) {
        throw std::runtime_error(std::string(caller) + "x and bias shape mismatch.");
    }

    Tensor y = x;
    for (int i = 0; i < x.shape[0]; ++i) {
        y.data[i] += bias.data[i];
    }
    return y;
}
void forwardQkvProjection(const MllamaModel& model, const std::string& layer_prefix, const Tensor& h,
                          const LayerWeights& lw, Tensor& q_flat, Tensor& k_flat, Tensor& v_flat) {
    const std::string q_name = layer_prefix + "wq";
    const std::string k_name = layer_prefix + "wk";
    const std::string v_name = layer_prefix + "wv";
    q_flat = addOptionalBias(forwardLinear(model, q_name, h, lw.wq), lw.bq, "forward_layer q");
    k_flat = addOptionalBias(forwardLinear(model, k_name, h, lw.wk), lw.bk, "forward_layer k");
    v_flat = addOptionalBias(forwardLinear(model, v_name, h, lw.wv), lw.bv, "forward_layer v");
}
void forwardRope(const MllamaModel& model, Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type) {
    if (!model.cuda_weights) {
        rope(q, k, pos, theta);
        return;
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return;
}
Tensor forwardLayer(MllamaContext& ctx, const MllamaModel& model, const Tensor& x, int layer, const LayerWeights& lw,
                    const ModelConfig& c) {
    int dim = c.dim;
    int n_heads = c.n_heads;
    int n_kv_heads = c.n_kv_heads;
    int head_dim = c.head_dim;
    int pos = ctx.pos;
    const std::string layer_prefix = "layers." + std::to_string(layer) + ".";

    // 进行rms norm归一化
    Tensor h = detail::forwardRmsNorm(model, x, lw.attention_norm, c.rms_norm_eps);

    // 计算当前token的q,k,v, shape = [n_heads * head_dim]
    Tensor q;
    Tensor k;
    Tensor v;
    forwardQkvProjection(model, layer_prefix, h, lw, q, k, v);
    q.reshapeChecked({n_heads, head_dim}, "forward_layer q");
    k.reshapeChecked({n_kv_heads, head_dim}, "forward_layer k");
    v.reshapeChecked({n_kv_heads, head_dim}, "forward_layer v");
    forwardRope(model, q, k, pos, c.rope_theta, c.rope_type);               
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
}
}  // namespace detail
Tensor forwardToken(MllamaContext& ctx, const MllamaModel& model, int token) {
    detail::validateForwardInputs(ctx, model, token);
    const ModelConfig& c = model.config;
    int n_layers = c.n_layers;

    return {};
}
}  // namespace mllama