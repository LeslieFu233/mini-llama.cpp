#include "mllama/forward.h"

#include <stdexcept>

#include "mllama/cuda/cuda_quant.h"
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

// 映射单个token_id到dim维表示向量
Tensor embedToken(const MllamaModel& model, int token_id) {
    int dim = model.config.dim;
    Tensor x({dim}, 0.0f);
    for (int i = 0; i < dim; ++i) {
        x.data[i] = model.token_embedding.data[token_id * dim + i];
    }
    return x;
}

Tensor forwardRmsNorm(const MllamaModel& model, const Tensor& x, const Tensor& w, float eps) {
    if (!model.cuda_weights) {
        return rmsNorm(x, w, eps);
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
}

Tensor forwardLinear(const MllamaModel& model, const std::string& name, const Tensor& x,
                     const QuantizedTensor& weight) {
    if (!model.cuda_weights) {
        // return linear(x, weight);
         if(weight.type==QuantType::kQ80) return cudaQ80Linear(x, weight.q8_0_data, weight.shape);
         else return linear(x, weight);
    }
    return cudaQ80Linear(x, weight.q8_0_data, weight.shape);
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
        rope(q, k, pos, theta, rope_type);
        return;
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return;
}

Tensor forwardSoftmax(const MllamaModel& model, const Tensor& x) {
    if (!model.cuda_weights) {
        return softmax(x);
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
}

Tensor forwardAttention(const MllamaModel& model, const Tensor& q, const Tensor& k, const Tensor& v, int pos, int layer,
                        KvCache& kv_cache, int n_heads, int n_kv_heads, int head_dim) {
    // 此处已经写入了当前位置的k，v到cache
    kv_cache.write(layer, pos, k, v);

    Tensor attn_out({n_heads, head_dim}, 0.0f);
    // softmax计算前的缩放因子
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // head_seq: q的头的序号
    auto compute_head = [&](int head_seq) {
        // 首先计算它对应的kvHeadSeq
        const int kvHeadSeq = head_seq / (n_heads / n_kv_heads);
        const int qHeadBase = head_seq * head_dim;
        std::vector<float> score_head(pos + 1, 0.0f);

        // 计算单个head的 q_head x k_cache_head
        for (int t = 0; t <= pos; t++) {
            const float* k_cache = kv_cache.keyPtr(layer, t, kvHeadSeq);
            float dot = 0.0f;
            for (int d_h = 0; d_h < head_dim; d_h++) {
                dot += q.data[qHeadBase + d_h] * k_cache[d_h];
            }
            score_head[t] = dot * scale;
        }
        Tensor scores({pos + 1}, 0.0f);
        scores.data = std::move(score_head);
        Tensor probs = forwardSoftmax(model, scores);
        for (int t = 0; t <= pos; t++) {
            const float qk = probs.data[t];
            const float* v_cache = kv_cache.valuePtr(layer, t, kvHeadSeq);
            for (int d_h = 0; d_h < head_dim; d_h++) {
                // 虽然我们是取kvcache中的部分头计算，但最终注意力按q拼接
                attn_out.data[qHeadBase + d_h] += v_cache[d_h] * qk;
            }
        }
    };
    for (int h = 0; h < n_heads; h++) {
        compute_head(h);
    }
    return attn_out;
}

Tensor forwardSwiGlu(const MllamaModel& model, const Tensor& gate, const Tensor& up) {
    if (!model.cuda_weights) {
        return swiGlu(gate, up);
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
}

Tensor forwardFFN(const MllamaModel& model, const std::string& layer_prefix, const Tensor& h, const LayerWeights& lw) {
    if (!model.cuda_weights) {
        Tensor gate = forwardLinear(model, layer_prefix + "w_gate", h, lw.w_gate);
        Tensor up = forwardLinear(model, layer_prefix + "w_up", h, lw.w_up);
        Tensor ff = forwardLinear(model, layer_prefix + "w_down", forwardSwiGlu(model, gate, up), lw.w_down);
        return ff;
    }
    // TODO(LeslieFu): 实现cuda逻辑
    return {};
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

    // Compute attention
    Tensor attn_out = forwardAttention(model, q, k, v, pos, layer, ctx.kv_cache, n_heads, n_kv_heads, head_dim);

    // Project and residual
    attn_out.reshapeChecked({1, n_heads * head_dim}, "forward_layer attn_out");
    Tensor attn_proj = forwardLinear(model, layer_prefix + "wo", attn_out, lw.wo);
    attn_proj.reshapeChecked({dim}, "forward_layer attn_proj 1d");
    add(attn_proj, x);

    // FFN Sublayer
    Tensor h2 = forwardRmsNorm(model, attn_proj, lw.ffn_norm, c.rms_norm_eps);
    Tensor ff = forwardFFN(model, layer_prefix, h2, lw);
    add(ff, attn_proj);
    return ff;
    // TODO(LeslieFu): 实现cuda逻辑
    // return {};
}

// 最终层需要做 rmsnorm + lm_head 投影
Tensor computeLogits(const Tensor& x, const MllamaModel& model, const ModelConfig& c) {
    Tensor normed = forwardRmsNorm(model, x, model.final_norm, c.rms_norm_eps);
    Tensor logits_flat = forwardLinear(model, "lm_head", normed, model.lm_head);  // [vocab_size]
    logits_flat.reshapeChecked({c.vocab_size}, "compute_logits");
    return logits_flat;
}

}  // namespace detail

Tensor forwardToken(MllamaContext& ctx, const MllamaModel& model, int token) {
    detail::validateForwardInputs(ctx, model, token);
    const ModelConfig& c = model.config;
    int n_layers = c.n_layers;

    // TODO(LeslieFu): 补充token->embedded向量
    Tensor x = detail::embedToken(model, token);
    // TODO(LeslieFu): 补充逐层计算transformer的细节以及最终的rmsnorm归一化
    for (int layer = 0; layer < n_layers; ++layer) {
        x = detail::forwardLayer(ctx, model, x, layer, model.layers[layer], c);
    }
    Tensor logits = detail::computeLogits(x, model, c);

    return logits;
}

Tensor forwardBatch(MllamaContext& ctx, const MllamaModel& model, const MiniBatch& batch) {
    if (batch.numTokens() == 0) {
        throw std::runtime_error("ForwardBatch: empty batch");
    }
    if (batch.tokens.size() != batch.positions.size()) {
        throw std::runtime_error("ForwardBatch: tokens and positions size mismatch");
    }

    Tensor logits;
    for (int i = 0; i < batch.numTokens(); ++i) {
        ctx.pos = batch.positions[i];
        logits = forwardToken(ctx, model, batch.tokens[i]);
        ctx.token_history.push_back(batch.tokens[i]);
    }
    return logits;
}
}  // namespace mllama