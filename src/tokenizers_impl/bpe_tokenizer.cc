#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include "mllama/tokenizer.h"

namespace mllama {

namespace {

// 把 byte-level 映射串还原成原始 UTF-8 字节：即 bm::makeByte2Unicode 的逆。
// 映射字符 = 1~2 字节 UTF-8 码点；可打印字节映射到自身，缺口字节映射到 U+0100 起。
std::string mappedToBytes(const std::string& mapped) {
    std::string out;
    out.reserve(mapped.size());
    for (std::size_t i = 0; i < mapped.size();) {
        const unsigned char lead = static_cast<unsigned char>(mapped[i]);
        std::size_t len = 1;
        if (lead >= 0xF0) {
            len = 4;
        } else if (lead >= 0xE0) {
            len = 3;
        } else if (lead >= 0xC0) {
            len = 2;
        }
        if (i + len > mapped.size()) {
            len = mapped.size() - i;
        }

        uint32_t cp = 0;
        if (len == 1) {
            cp = lead;
        } else if (len == 2) {
            cp = ((lead & 0x1Fu) << 6) | (static_cast<unsigned char>(mapped[i + 1]) & 0x3Fu);
        } else {
            out.append(mapped, i, len);  // 映射字符只可能是 1~2 字节，其它原样保留
            i += len;
            continue;
        }

        if (bm::isPrintableByte(cp)) {            // 可打印字节：映射到自身
            out.push_back(static_cast<char>(cp));
        } else if (cp >= 0x100 && cp <= 0x143) {  // 缺口字节：从 U+0100 起按顺序还原
            const uint32_t n = cp - 0x100;        // 0..67
            if (n < 0x21) {                       // 0x00..0x20
                out.push_back(static_cast<char>(n));
            } else if (n < 0x21 + 0x22) {         // 0x7F..0xA0
                out.push_back(static_cast<char>(0x7F + (n - 0x21)));
            } else {                              // 0xAD
                out.push_back(static_cast<char>(0xAD));
            }
        } else {
            out.append(mapped, i, len);  // 非法码点：原样保留
        }
        i += len;
    }
    return out;
}

}  // namespace


std::vector<std::string> BpeTokenizer::preTokenize(const std::string& text) const {
    // GPT-2 官方分支的纯 ASCII 版本
    // 用自定义分隔符 re，避免内容结尾的 ')' 和默认结束符 ')"' 冲突而被吃掉。
    static const std::regex pat(
        R"re('(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])| ?[a-zA-Z]+| ?[0-9]+| ?[^\s a-zA-Z0-9]+|\s+(?!\S)|\s+)re");

    std::vector<std::string> result;
    result.reserve(text.size() / 4 + 1);

    auto begin = std::sregex_iterator(text.begin(), text.end(), pat);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        result.push_back(it->str());
    }

    return result;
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
        return mappedToBytes(id_to_token_[token]);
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
    return mappedToBytes(mapped);
}
}  // namespace mllama