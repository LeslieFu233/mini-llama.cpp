#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bpe_common.h"
#include "mllama/gguf.h"
#include "mllama/tokenizer.h"

namespace mllama {

bool GgufTokenizer::load(const std::string& gguf_path) {
    vocab_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();
    pre_name_.clear();
    bos_id_ = -1;
    eos_id_ = -1;
    unk_id_ = -1;

    // tokenizer.ggml.tokens：id -> token，顺序即 id
    std::vector<std::string> tokens;
    if (!ggufGetMetadataStringArray(gguf_path, "tokenizer.ggml.tokens", tokens) || tokens.empty()) {
        return false;
    }
    id_to_token_ = tokens;
    vocab_.reserve(tokens.size());
    for (int id = 0; id < static_cast<int>(tokens.size()); ++id) {
        // 某些词表存在重复 token，只保留第一次出现（与 llama.cpp 一致）
        vocab_.emplace(tokens[id], id);
    }

    // tokenizer.ggml.merges：每条形如 "left right"，行号即优先级
    std::vector<std::string> merges;
    if (ggufGetMetadataStringArray(gguf_path, "tokenizer.ggml.merges", merges)) {
        for (int rank = 0; rank < static_cast<int>(merges.size()); ++rank) {
            const std::string& m = merges[rank];
            const std::size_t sp = m.find(' ');
            if (sp == std::string::npos) {
                continue;
            }
            merge_ranks_.emplace(std::make_pair(m.substr(0, sp), m.substr(sp + 1)), rank);
        }
    }

    // tokenizer.ggml.token_type：3=CONTROL、4=USER_DEFINED 作为特殊 token
    std::vector<int32_t> types;
    if (ggufGetMetadataIntArray(gguf_path, "tokenizer.ggml.token_type", types)) {
        const std::size_t n = std::min(types.size(), tokens.size());
        for (std::size_t id = 0; id < n; ++id) {
            if (types[id] == 3 || types[id] == 4) {
                special_tokens_.emplace_back(tokens[id], static_cast<int>(id));
            }
        }
        // 最长优先匹配
        std::stable_sort(special_tokens_.begin(), special_tokens_.end(),
                         [](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
                             return a.first.size() > b.first.size();
                         });
    }

    // tokenizer.ggml.pre：预分词规则名（"gpt2"/"qwen2"…）
    ggufGetMetadataString(gguf_path, "tokenizer.ggml.pre", pre_name_);

    int64_t v = 0;
    if (ggufGetMetadataInt(gguf_path, "tokenizer.ggml.bos_token_id", v)) {
        bos_id_ = static_cast<int>(v);
    }
    if (ggufGetMetadataInt(gguf_path, "tokenizer.ggml.eos_token_id", v)) {
        eos_id_ = static_cast<int>(v);
    }
    if (ggufGetMetadataInt(gguf_path, "tokenizer.ggml.unk_token_id", v)) {
        unk_id_ = static_cast<int>(v);
    }
    return true;
}

std::vector<int> GgufTokenizer::encode(const std::string& text) const {
    const bpe_internal::PreType pre = bpe_internal::preTypeFromName(pre_name_);
    return bpe_internal::bpeEncodeText(text, pre, vocab_, merge_ranks_, special_tokens_);
}

std::string GgufTokenizer::decodeToken(int token) const {
    if (token >= 0 && token < static_cast<int>(id_to_token_.size())) {
        return bpe_internal::mappedToBytes(id_to_token_[token]);
    }
    return "";
}

std::string GgufTokenizer::decode(const std::vector<int>& tokens) const {
    return bpe_internal::bpeDecodeTokens(tokens, id_to_token_);
}

std::unique_ptr<ITokenizer> createGgufTokenizer(const std::string& gguf_path) {
    auto tokenizer = std::make_unique<GgufTokenizer>();
    if (!tokenizer->load(gguf_path)) {
        return nullptr;
    }
    return tokenizer;
}

}  // namespace mllama