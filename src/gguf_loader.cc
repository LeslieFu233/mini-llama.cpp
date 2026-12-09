#include "mllama/gguf_loader.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_map>
#include <vector>

#include "mllama/gguf.h"
#include "mllama/quant.h"
#include "mllama/quantized_tensor.h"
namespace mllama {
namespace detail {

std::vector<int> mapGgufShape(const std::vector<uint64_t>& gguf_shape) {
    std::vector<int> shape;
    shape.reserve(gguf_shape.size());
    if (gguf_shape.size() == 2) {
        shape.push_back(static_cast<int>(gguf_shape[1]));
        shape.push_back(static_cast<int>(gguf_shape[0]));
        return shape;
    }
    for (auto it = gguf_shape.rbegin(); it != gguf_shape.rend(); ++it) {
        shape.push_back(static_cast<int>(*it));
    }
    return shape;
}

std::string mapTensorName(const std::string& gguf_name) {
    // Embedding
    if (gguf_name == "token_embd.weight") {
        return "token_embedding";
    }
    // Output norm
    if (gguf_name == "output_norm.weight") {
        return "final_norm";
    }
    // Output projection (lm_head) — may be tied with token_embd
    if (gguf_name == "output.weight") {
        return "lm_head";
    }

    // Layer tensors: blk.{L}.{name}.weight
    // Parse "blk.n.xxx.weight"
    if (gguf_name.rfind("blk.", 0) == 0) {
        size_t dot1 = gguf_name.find('.', 4);
        if (dot1 == std::string::npos) {
            return "";
        }
        std::string layer_str = gguf_name.substr(4, dot1 - 4);
        size_t dot2 = gguf_name.find('.', dot1 + 1);
        if (dot2 == std::string::npos) {
            return "";
        }
        std::string op = gguf_name.substr(dot1 + 1, dot2 - dot1 - 1);
        std::string suffix = gguf_name.substr(dot2 + 1);
        std::string mapped_op;
        if (suffix == "bias") {
            if (op == "attn_q") {
                mapped_op = "bq";
            } else if (op == "attn_k") {
                mapped_op = "bk";
            } else if (op == "attn_v") {
                mapped_op = "bv";
            } else {
                return "";
            }
        } else if (suffix != "weight") {
            return "";
        } else if (op == "attn_norm") {
            mapped_op = "attention_norm";
        } else if (op == "attn_q") {
            mapped_op = "wq";
        } else if (op == "attn_k") {
            mapped_op = "wk";
        } else if (op == "attn_v") {
            mapped_op = "wv";
        } else if (op == "attn_output") {
            mapped_op = "wo";
        } else if (op == "ffn_norm") {
            mapped_op = "ffn_norm";
        } else if (op == "ffn_gate") {
            mapped_op = "w_gate";
        } else if (op == "ffn_up") {
            mapped_op = "w_up";
        } else if (op == "ffn_down") {
            mapped_op = "w_down";
        } else {
            return "";
        }

        return "layers." + layer_str + "." + mapped_op;
    }

    return "";
}

ModelConfig buildConfig(const GgufReader& reader) {
    ModelConfig config;

    // 建一次 key -> kv 的索引，后续全部从已解析的元数据里取，不再打开文件重复解析
    std::unordered_map<std::string, const GgufMetadataKv*> meta;
    meta.reserve(reader.metadata.size());
    for (const auto& kv : reader.metadata) {
        meta.emplace(kv.key, &kv);
    }
    auto lookup = [&](const std::string& key) -> const GgufMetadataKv* {
        auto it = meta.find(key);
        return it == meta.end() ? nullptr : it->second;
    };

    auto get_u32 = [&](const std::string& key, int fallback) -> int {
        const GgufMetadataKv* kv = lookup(key);
        if (kv == nullptr) {
            return fallback;
        }
        switch (kv->type) {
            case kGgufTypeUint8:
            case kGgufTypeInt8:
            case kGgufTypeUint16:
            case kGgufTypeInt16:
            case kGgufTypeUint32:
            case kGgufTypeInt32:
            case kGgufTypeUint64:
            case kGgufTypeInt64:
                try {
                    return static_cast<int>(std::stoll(kv->value_str));
                } catch (const std::exception&) {
                    return fallback;
                }
            default:
                return fallback;
        }
    };

    auto get_f32 = [&](const std::string& key, float fallback) -> float {
        const GgufMetadataKv* kv = lookup(key);
        if (kv == nullptr) {
            return fallback;
        }
        if (kv->type != kGgufTypeFloat32 && kv->type != kGgufTypeFloat64) {
            return fallback;
        }
        try {
            return static_cast<float>(std::stod(kv->value_str));
        } catch (const std::exception&) {
            return fallback;
        }
    };

    auto get_str = [&](const std::string& key, std::string& out) -> bool {
        const GgufMetadataKv* kv = lookup(key);
        if (kv == nullptr || kv->type != kGgufTypeString) {
            return false;
        }
        out = kv->value_str;
        return true;
    };

    // 数组长度：value_str 形如 "[N x string]"，取开头的 N
    auto get_array_len = [&](const std::string& key, uint64_t& out) -> bool {
        const GgufMetadataKv* kv = lookup(key);
        if (kv == nullptr || kv->type != kGgufTypeArray || kv->value_str.size() < 2 || kv->value_str[0] != '[') {
            return false;
        }
        try {
            size_t parsed = 0;
            out = std::stoull(kv->value_str.substr(1), &parsed);
            return parsed > 0;
        } catch (const std::exception&) {
            return false;
        }
    };

    // Try qwen2.* keys first, then llama.* keys, then default value as fallback
    std::string arch;
    if (get_str("general.architecture", arch) && arch == "qwen2") {
        config.rope_type = RopeType::kNeoX;
    }
    config.n_layers = get_u32("qwen2.block_count", get_u32("llama.block_count", 0));
    config.dim = get_u32("qwen2.embedding_length", get_u32("llama.embedding_length", 0));
    config.hidden_dim = get_u32("qwen2.feed_forward_length", get_u32("llama.feed_forward_length", 0));
    config.n_heads = get_u32("qwen2.attention.head_count", get_u32("llama.attention.head_count", 0));
    config.n_kv_heads = get_u32("qwen2.attention.head_count_kv", get_u32("llama.attention.head_count_kv", 0));
    config.max_seq_len = get_u32("qwen2.context_length", get_u32("llama.context_length", 0));
    config.rope_theta = get_f32("qwen2.rope.freq_base", get_f32("llama.rope.freq_base", 10000.0f));
    config.rms_norm_eps =
        get_f32("qwen2.attention.layer_norm_rms_epsilon", get_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f));

    // vocab_size from tokenizer.ggml.tokens array length
    uint64_t vocab_size = 0;
    if (get_array_len("tokenizer.ggml.tokens", vocab_size)) {
        config.vocab_size = static_cast<int>(vocab_size);
    }
    // Validate
    if (config.n_layers <= 0 || config.dim <= 0 || config.hidden_dim <= 0 || config.n_heads <= 0 ||
        config.n_kv_heads <= 0 || config.max_seq_len <= 0 || config.vocab_size <= 0) {
        throw std::runtime_error("Invalid model config from GGUF: dim=" + std::to_string(config.dim) + " layers=" +
                                 std::to_string(config.n_layers) + " heads=" + std::to_string(config.n_heads) +
                                 " vocab=" + std::to_string(config.vocab_size));
    }
    if (config.dim % config.n_heads != 0) {
        throw std::runtime_error("dim not divisible by n_heads");
    }
    if (config.n_heads % config.n_kv_heads != 0) {
        throw std::runtime_error("n_heads not divisible by n_kv_heads");
    }

    config.head_dim = config.dim / config.n_heads;
    return config;
}

// 将uint8_t原始数组拷贝到QuantizedTensor中，但不反量化
QuantizedTensor loadQuantizedTensor(const std::vector<uint8_t>& raw, const std::vector<int>& shape, int ggml_type) {
    size_t num_elements = 1;
    for (int d : shape) {
        num_elements *= static_cast<size_t>(d);
    }

    QuantizedTensor q;
    q.shape = shape;

    switch (ggml_type) {
        case kGgmlTypeF32: {
            q.type = QuantType::kF32;
            size_t expected_bytes = num_elements * sizeof(float);
            if (raw.size() != expected_bytes) {
                throw std::runtime_error("F32 tensor size mismatch: expected " + std::to_string(expected_bytes) +
                                         " bytes, got " + std::to_string(raw.size()));
            }
            q.f32_data.resize(num_elements);
            std::memcpy(q.f32_data.data(), raw.data(), expected_bytes);
            break;
        }
        case kGgmlTypeQ80: {
            q.type = QuantType::kQ80;
            size_t n_blocks = (num_elements + kQ80BlockSize - 1) / kQ80BlockSize;
            size_t expected_bytes = n_blocks * sizeof(BlockQ80);
            if (raw.size() != expected_bytes) {
                throw std::runtime_error("Q8_0 tensor size mismatch: expected " + std::to_string(expected_bytes) +
                                         " bytes, got " + std::to_string(raw.size()));
            }
            q.q8_0_data.resize(n_blocks);
            std::memcpy(q.q8_0_data.data(), raw.data(), expected_bytes);
            break;
        }
        case kGgmlTypeQ40: {
            q.type = QuantType::kQ40;
            size_t n_blocks = (num_elements + kQ40BlockSize - 1) / kQ40BlockSize;
            size_t expected_bytes = n_blocks * sizeof(BlockQ40);
            if (raw.size() != expected_bytes) {
                throw std::runtime_error("Q4_0 tensor size mismatch: expected " + std::to_string(expected_bytes) +
                                         " bytes, got " + std::to_string(raw.size()));
            }
            q.q4_0_data.resize(n_blocks);
            std::memcpy(q.q4_0_data.data(), raw.data(), expected_bytes);
            break;
        }
        case kGgmlTypeQ41: {
            q.type = QuantType::kQ41;
            size_t n_blocks = (num_elements + kQ41BlockSize - 1) / kQ41BlockSize;
            size_t expected_bytes = n_blocks * sizeof(BlockQ41);
            if (raw.size() != expected_bytes) {
                throw std::runtime_error("Q4_1 tensor size mismatch: expected " + std::to_string(expected_bytes) +
                                         " bytes, got " + std::to_string(raw.size()));
            }
            q.q4_1_data.resize(n_blocks);
            std::memcpy(q.q4_1_data.data(), raw.data(), expected_bytes);
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGUF tensor type: " + std::to_string(ggml_type));
    }

    return q;
}
// ---------------------------------------------------------------------------
// Shape validation helpers
// ---------------------------------------------------------------------------

void requireShape(const Tensor& tensor, const std::vector<int>& expected, const std::string& name) {
    tensor.assertShape(expected, name.c_str());
}

void requireShape(const QuantizedTensor& tensor, const std::vector<int>& expected, const std::string& name) {
    tensor.assertShape(expected, name.c_str());
}

void requireOptionalShape(const Tensor& tensor, const std::vector<int>& expected, const std::string& name) {
    if (tensor.data.empty()) {
        return;
    }
    requireShape(tensor, expected, name);
}

void validateLoadedShapes(const MllamaModel& model) {
    const ModelConfig& c = model.config;
    const int q_dim = c.n_heads * c.head_dim;
    const int kv_dim = c.n_kv_heads * c.head_dim;

    requireShape(model.token_embedding, {c.vocab_size, c.dim}, "GGUF token_embedding");
    requireShape(model.final_norm, {c.dim}, "GGUF final_norm");
    requireShape(model.lm_head, {c.vocab_size, c.dim}, "GGUF lm_head");

    if (model.layers.size() != static_cast<size_t>(c.n_layers)) {
        throw std::runtime_error("GGUF layer count mismatch: expected " + std::to_string(c.n_layers) + ", got " +
                                 std::to_string(model.layers.size()));
    }

    for (int layer = 0; layer < c.n_layers; ++layer) {
        const LayerWeights& lw = model.layers[layer];
        const std::string prefix = "GGUF layers." + std::to_string(layer) + ".";
        requireShape(lw.attention_norm, {c.dim}, prefix + "attention_norm");
        requireShape(lw.wq, {q_dim, c.dim}, prefix + "wq");
        requireShape(lw.wk, {kv_dim, c.dim}, prefix + "wk");
        requireShape(lw.wv, {kv_dim, c.dim}, prefix + "wv");
        requireOptionalShape(lw.bq, {q_dim}, prefix + "bq");
        requireOptionalShape(lw.bk, {kv_dim}, prefix + "bk");
        requireOptionalShape(lw.bv, {kv_dim}, prefix + "bv");
        requireShape(lw.wo, {c.dim, q_dim}, prefix + "wo");
        requireShape(lw.ffn_norm, {c.dim}, prefix + "ffn_norm");
        requireShape(lw.w_gate, {c.hidden_dim, c.dim}, prefix + "w_gate");
        requireShape(lw.w_up, {c.hidden_dim, c.dim}, prefix + "w_up");
        requireShape(lw.w_down, {c.dim, c.hidden_dim}, prefix + "w_down");
    }
}

}  // namespace detail

MllamaModel loadGgufModel(const std::string& gguf_path) {
    MllamaModel model;
    // Parse header
    GgufReader reader;
    if (!reader.load(gguf_path)) {
        model.load_error = "GGUF parse error: " + reader.load_error;
        return model;
    }

    // Build config
    try {
        model.config = detail::buildConfig(reader);
    } catch (const std::exception& e) {
        model.load_error = std::string("Failed to build config: ") + e.what();
        return model;
    }

    const ModelConfig& c = model.config;
    // clang-format off
    std::cout << "GGUF config: vocab=" << c.vocab_size 
              << " dim=" << c.dim 
              << " layers=" << c.n_layers
              << " heads=" << c.n_heads 
              << " kv_heads=" << c.n_kv_heads 
              << " head_dim=" << c.head_dim
              << " hidden_dim=" << c.hidden_dim 
              << " max_seq_len=" << c.max_seq_len 
              << "\n";
    // clang-format on
    std::map<std::string, const GgufTensorInfo*> tensor_map;
    for (const auto& t : reader.tensors) {
        std::string mapped = detail::mapTensorName(t.name);
        if (mapped.empty()) {
            continue;
        }
        tensor_map[mapped] = &t;
    }
    // Helper to Load a weight tensor (returns QuantizedTensor)
    auto load_weight = [&](const std::string& mapped_name) -> QuantizedTensor {
        auto it = tensor_map.find(mapped_name);
        if (it == tensor_map.end()) {
            throw std::runtime_error("Missing tensor: " + mapped_name);
        }
        const GgufTensorInfo* info = it->second;
        std::vector<int> shape = detail::mapGgufShape(info->shape);

        std::vector<uint8_t> raw = readGgufTensorRaw(gguf_path, *info, reader.data_offset);
        if (raw.empty() && info->type != kGgmlTypeF32) {
            throw std::runtime_error("Failed to read tensor: " + mapped_name);
        }

        return detail::loadQuantizedTensor(raw, shape, info->type);
    };

    auto load_optional_weight = [&](const std::string& mapped_name) -> QuantizedTensor {
        if (tensor_map.find(mapped_name) == tensor_map.end()) {
            return QuantizedTensor();
        }
        return load_weight(mapped_name);
    };

    // Helper to Load an F32 tensor (norm, embedding, bias).
    // If the source is quantized, dequantize to F32 on-the-fly.
    auto load_f32 = [&](const std::string& mapped_name) -> Tensor {
        QuantizedTensor q = load_weight(mapped_name);
        // TODO(LeslieFu): 实现Q40,Q41反量化
        switch (q.type) {
            case QuantType::kF32:
                return toTensor(q);
            case QuantType::kQ80:
                return dequantizeFromQ80(q.q8_0_data, q.shape);
                //   case QuantType::kQ40:
                //     return DequantizeFromQ40(q.q4_0_data, q.shape);
                //   case QuantType::kQ41:
                //     return DequantizeFromQ41(q.q4_1_data, q.shape);
        }
        throw std::runtime_error("Cannot convert tensor to F32: " + mapped_name);
    };

    auto load_optional_f32 = [&](const std::string& mapped_name) -> Tensor {
        if (tensor_map.find(mapped_name) == tensor_map.end()) {
            return Tensor();
        }
        return load_f32(mapped_name);
    };

    try {
        // 导入token_embedding
        model.token_embedding = load_f32("token_embedding");
        // 导入每一层的参数
        model.layers.resize(c.n_layers);
        for (int layer = 0; layer < c.n_layers; ++layer) {
            LayerWeights& lw = model.layers[layer];
            const std::string prefix = "layers." + std::to_string(layer) + ".";
            lw.attention_norm = load_f32(prefix + "attention_norm");
            lw.wq = load_weight(prefix + "wq");
            lw.wk = load_weight(prefix + "wk");
            lw.wv = load_weight(prefix + "wv");
            lw.bq = load_optional_f32(prefix + "bq");
            lw.bk = load_optional_f32(prefix + "bk");
            lw.bv = load_optional_f32(prefix + "bv");
            lw.wo = load_weight(prefix + "wo");
            lw.ffn_norm = load_f32(prefix + "ffn_norm");
            lw.w_gate = load_weight(prefix + "w_gate");
            lw.w_up = load_weight(prefix + "w_up");
            lw.w_down = load_weight(prefix + "w_down");
        }
    } catch (const std::exception& e) {
        model.load_error = std::string("Failed to load GGUF weights: ") + e.what();
        return model;
    }
    // Final norm (F32)
    model.final_norm = load_f32("final_norm");
    // LM head: use output.weight if present, otherwise tie with token_embedding
    // 在decode模式下，输出向量维度为dim，需要投影矩阵映射到[vocab]大小的概率向量
    // 在参数足够时，有单独的lm_head参数，小参数模型通常将embed矩阵作为投影矩阵，在embed过程，进行查表，在最后的投影阶段，做矩阵乘法
    auto it = tensor_map.find("lm_head");
    if (it != tensor_map.end()) {
        model.lm_head = load_weight("lm_head");
    } else {
        // Copy token_embedding for tied weights
        model.lm_head = toQuantizedTensor(model.token_embedding);
    }
    detail::validateLoadedShapes(model);
    model.loaded = true;
    std::cout << "GGUF model loaded successfully from " << gguf_path << std::endl;
    return model;
}
}  // namespace mllama