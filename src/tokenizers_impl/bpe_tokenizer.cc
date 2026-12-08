#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "bpe_common.h"
#include "mllama/tokenizer.h"

namespace mllama {

std::vector<std::string> BpeTokenizer::preTokenize(const std::string& text) const {
    return bpe_internal::preTokenizeUtf8(text, bpe_internal::PreType::kGpt2);
}

void BpeTokenizer::load(const std::string& tokenizer_path) {
    json::NaiveJsonParser parser;
    auto doc = parser.parseFile(tokenizer_path);
    const json::IJsonValue& root = *doc;
    const json::IJsonValue& model = root["model"];

    vocab_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();

    const json::NaiveJsonValue& vocab = static_cast<const json::NaiveJsonValue&>(model["vocab"]);
    const auto& members = vocab.members();

    int max_id = -1;
    for (const auto& entry : members) {
        max_id = std::max(max_id, static_cast<int>(entry.second->asInt()));
    }
    id_to_token_.assign(static_cast<std::size_t>(max_id) + 1, std::string());
    vocab_.reserve(members.size());
    for (const auto& entry : members) {
        int id = static_cast<int>(entry.second->asInt());
        vocab_.emplace(entry.first, id);
        id_to_token_[id] = entry.first;
    }

    // 构建merge_rank
    const json::IJsonValue& merges = model["merges"];
    for (std::size_t r = 0; r < merges.size(); ++r) {
        const std::string& s = merges.at(r).asString();
        std::size_t sp = s.find(' ');
        std::string left = s.substr(0, sp);
        std::string right = s.substr(sp + 1);
        merge_ranks_.emplace(std::make_pair(std::move(left), std::move(right)), static_cast<int>(r));
    }

    const json::IJsonValue& added = root["added_tokens"];
    for (std::size_t i = 0; i < added.size(); ++i) {
        const json::IJsonValue& t = added.at(i);
        std::string content = t["content"].asString();
        int id = static_cast<int>(t["id"].asInt());
        bool special = t["special"].asBool();
        if (special) {
            special_tokens_.emplace_back(content, id);
        }
    }
}

std::vector<int> BpeTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;

    // 普通片段：预分词 → 字节映射 → BPE 合并 → 查 id
    auto append_plain = [&](const std::string& plain) {
        for (const std::string& piece : preTokenize(plain)) {
            // 1) 字节级映射：UTF-8 每个字节 → 一个可打印字符，作为 BPE 初始符号。
            //    例如空格(0x20) → "Ġ"，'h' → "h"，和词表里的 key 保持一致。
            std::vector<std::string> symbols;
            symbols.reserve(piece.size());
            for (unsigned char b : piece) {
                symbols.emplace_back(bm::kB2U[b].view());
            }

            // 2) BPE 合并：每轮取 rank 最小（优先级最高）的相邻对；并列取最左。
            while (symbols.size() > 1) {
                int best_rank = std::numeric_limits<int>::max();
                std::size_t best_pos = std::string::npos;
                for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                    auto it = merge_ranks_.find({symbols[i], symbols[i + 1]});
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_pos = i;
                    }
                }
                if (best_pos == std::string::npos) {
                    break;  // 没有可合并的相邻对了
                }
                symbols[best_pos] += symbols[best_pos + 1];
                symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pos) + 1);
            }

            // 3) 查表转 id。单字节和每次 merge 的结果都在 vocab_ 里，正常一定能查到。
            for (const std::string& symbol : symbols) {
                auto it = vocab_.find(symbol);
                if (it != vocab_.end()) {
                    ids.push_back(it->second);
                }
            }
        }
    };

    // 特殊 token（如 <|endoftext|>）不参与 BPE：先切出来直接给 id，其余普通片段再走 BPE。
    std::size_t pos = 0;
    std::size_t plain_begin = 0;
    while (pos < text.size()) {
        const std::pair<std::string, int>* hit = nullptr;
        for (const auto& special : special_tokens_) {
            if (special.first.empty()) {
                continue;
            }
            if (text.compare(pos, special.first.size(), special.first) == 0 &&
                (hit == nullptr || special.first.size() > hit->first.size())) {
                hit = &special;  // 同一位置优先匹配最长的特殊 token
            }
        }
        if (hit == nullptr) {
            ++pos;
            continue;
        }
        append_plain(text.substr(plain_begin, pos - plain_begin));
        ids.push_back(hit->second);
        pos += hit->first.size();
        plain_begin = pos;
    }
    append_plain(text.substr(plain_begin));

    return ids;
}

std::string BpeTokenizer::decodeToken(int token) const {
    if (token >= 0 && token < static_cast<int>(id_to_token_.size())) {
        return bpe_internal::mappedToBytes(id_to_token_[token]);
    }
    return "";
}

std::string BpeTokenizer::decode(const std::vector<int>& tokens) const {
    std::string mapped;
    for (int token : tokens) {
        if (token >= 0 && token < static_cast<int>(id_to_token_.size())) {
            mapped += id_to_token_[token];
        }
    }
    return bpe_internal::mappedToBytes(mapped);
}
}  // namespace mllama