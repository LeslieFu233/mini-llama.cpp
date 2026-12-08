#pragma once
// BPE 分词器的公共实现：预分词、字节映射、BPE 合并、解码。
// 被 BpeTokenizer(JSON 词表) 和 GgufTokenizer(GGUF 词表) 共用。
//
// 预分词按 Unicode 码点进行，用 utf8proc 判定 L/N/空白 类别，因此支持全部 UTF-8
// 字符（含中文等 CJK，只要词表里有对应的字节/BPE token）。支持两种预分词规则：
//   - kGpt2  : GPT-2 的 `'s|'t|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+`
//   - kQwen2 : Qwen2 的 `...|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|...`
// 差别主要在于：数字是否成段、字母前的可选前缀、换行处理。

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <utf8proc.h>

#include "mllama/tokenizer.h"

namespace mllama {
namespace bpe_internal {

enum class PreType { kGpt2, kQwen2 };

// tokenizer.ggml.pre（或 HF 配置里的名字）-> 预分词规则。无法识别时回退 GPT-2。
inline PreType preTypeFromName(const std::string& name) {
    if (name == "qwen2" || name == "qwen") {
        return PreType::kQwen2;
    }
    return PreType::kGpt2;
}

// ---------------------------------------------------------------------------
// 码点分类（基于 utf8proc 的 Unicode category）
// ---------------------------------------------------------------------------
inline bool isUnicodeLetter(uint32_t cp) {
    switch (utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO:
            return true;
        default:
            return false;
    }
}

inline bool isUnicodeNumber(uint32_t cp) {
    switch (utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO:
            return true;
        default:
            return false;
    }
}

inline bool isUnicodeSpace(uint32_t cp) {
    switch (cp) {
        case ' ':
        case '\t':
        case '\n':
        case '\r':
        case '\f':
        case '\v':
            return true;
        default:
            break;
    }
    switch (utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
        case UTF8PROC_CATEGORY_ZS:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP:
            return true;
        default:
            return false;
    }
}

// [^\s\p{L}\p{N}]：非空白、非字母、非数字（标点、符号、组合符等）
inline bool isOtherChar(uint32_t cp) {
    return !isUnicodeSpace(cp) && !isUnicodeLetter(cp) && !isUnicodeNumber(cp);
}

// ---------------------------------------------------------------------------
// UTF-8 解码：得到码点序列 + 每个码点的字节起始偏移（末尾多一个 text.size()）
// ---------------------------------------------------------------------------
struct Codepoints {
    std::vector<uint32_t> cps;
    std::vector<std::size_t> off;  // size == cps.size() + 1
};

inline Codepoints decodeUtf8(const std::string& text) {
    Codepoints r;
    r.cps.reserve(text.size());
    r.off.reserve(text.size() + 1);
    std::size_t i = 0;
    while (i < text.size()) {
        r.off.push_back(i);
        utf8proc_int32_t cp = 0;
        utf8proc_ssize_t n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data()) + i,
                                              static_cast<utf8proc_ssize_t>(text.size() - i), &cp);
        if (n <= 0) {  // 非法字节：按单字节处理，保证不丢数据
            cp = static_cast<unsigned char>(text[i]);
            n = 1;
        }
        r.cps.push_back(static_cast<uint32_t>(cp));
        i += static_cast<std::size_t>(n);
    }
    r.off.push_back(text.size());
    return r;
}

// ---------------------------------------------------------------------------
// 预分词。返回若干“原始字节子串”（可直接逐字节查 bm::kB2U 做后续 BPE）。
// ---------------------------------------------------------------------------
namespace pretok {

inline int asciiLower(uint32_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<int>(c + 32) : static_cast<int>(c);
}

// 判断 i 处是否为英文缩写（'s 't 'm 'd 're 've 'll），返回消耗的码点数，否则 0。
inline std::size_t matchContraction(const std::vector<uint32_t>& cps, std::size_t i) {
    if (cps[i] != '\'') {
        return 0;
    }
    const std::size_t n = cps.size();
    if (i + 1 >= n) {
        return 0;
    }
    const int c1 = asciiLower(cps[i + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    if (i + 2 < n) {
        const int c2 = asciiLower(cps[i + 2]);
        if (c1 == 'l' && c2 == 'l') {
            return 3;
        }
        if ((c1 == 'r' || c1 == 'v') && c2 == 'e') {
            return 3;
        }
    }
    return 0;
}

}  // namespace pretok

inline std::vector<std::string> preTokenizeUtf8(const std::string& text, PreType pre) {
    const Codepoints cd = decodeUtf8(text);
    const std::vector<uint32_t>& cps = cd.cps;
    const std::vector<std::size_t>& off = cd.off;
    const std::size_t n = cps.size();
    const std::size_t kNone = std::string::npos;

    std::vector<std::string> pieces;
    auto emit = [&](std::size_t b, std::size_t e) {
        if (e > b) {
            pieces.push_back(text.substr(off[b], off[e] - off[b]));
        }
    };

    std::size_t i = 0;
    while (i < n) {
        const std::size_t start = i;

        // 1) 英文缩写
        const std::size_t clen = pretok::matchContraction(cps, i);
        if (clen > 0) {
            i += clen;
            emit(start, i);
            continue;
        }

        if (pre == PreType::kQwen2) {
            // 2) [^\r\n\p{L}\p{N}]?\p{L}+
            if (isUnicodeLetter(cps[i])) {
                while (i < n && isUnicodeLetter(cps[i])) {
                    ++i;
                }
                emit(start, i);
                continue;
            }
            if (cps[i] != '\r' && cps[i] != '\n' && !isUnicodeNumber(cps[i]) && i + 1 < n &&
                isUnicodeLetter(cps[i + 1])) {
                ++i;  // 可选的前缀字符
                while (i < n && isUnicodeLetter(cps[i])) {
                    ++i;
                }
                emit(start, i);
                continue;
            }
            // 3) \p{N}：单个数字成片
            if (isUnicodeNumber(cps[i])) {
                ++i;
                emit(start, i);
                continue;
            }
            // 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
            {
                std::size_t j = i;
                if (cps[j] == ' ' && j + 1 < n) {
                    ++j;
                }
                if (j < n && isOtherChar(cps[j])) {
                    while (j < n && isOtherChar(cps[j])) {
                        ++j;
                    }
                    while (j < n && (cps[j] == '\r' || cps[j] == '\n')) {
                        ++j;
                    }
                    i = j;
                    emit(start, i);
                    continue;
                }
            }
            // 5) \s*[\r\n]+  (空白段里最后一个 \r\n 块之前的部分先切出)
            if (isUnicodeSpace(cps[i])) {
                std::size_t k = i;
                while (k < n && isUnicodeSpace(cps[k])) {
                    ++k;
                }
                std::size_t last_nl_end = kNone;
                for (std::size_t t = i; t < k;) {
                    if (cps[t] == '\r' || cps[t] == '\n') {
                        while (t < k && (cps[t] == '\r' || cps[t] == '\n')) {
                            ++t;
                        }
                        last_nl_end = t;
                    } else {
                        ++t;
                    }
                }
                if (last_nl_end != kNone) {
                    i = last_nl_end;
                    emit(start, i);
                    continue;
                }
                // 6)+7) 不含换行的空白整体成片
                i = k;
                emit(start, i);
                continue;
            }
        } else {  // kGpt2
            std::size_t j = i;
            if (cps[j] == ' ' && j + 1 < n) {
                ++j;  // 可选的一个前导空格
            }
            if (j < n && isUnicodeLetter(cps[j])) {
                while (j < n && isUnicodeLetter(cps[j])) {
                    ++j;
                }
                i = j;
                emit(start, i);
                continue;
            }
            if (j < n && isUnicodeNumber(cps[j])) {
                while (j < n && isUnicodeNumber(cps[j])) {
                    ++j;
                }
                i = j;
                emit(start, i);
                continue;
            }
            if (j < n && isOtherChar(cps[j])) {
                while (j < n && isOtherChar(cps[j])) {
                    ++j;
                }
                i = j;
                emit(start, i);
                continue;
            }
            if (isUnicodeSpace(cps[i])) {
                while (i < n && isUnicodeSpace(cps[i])) {
                    ++i;
                }
                emit(start, i);
                continue;
            }
        }

        // 兜底：单个码点（理论上走不到）
        ++i;
        emit(start, i);
    }
    return pieces;
}

// ---------------------------------------------------------------------------
// 映射串 -> 原始 UTF-8 字节（bm::kU2B 的逆，含非映射字符原样保留）
// ---------------------------------------------------------------------------
inline std::string mappedToBytes(const std::string& mapped) {
    std::string out;
    out.reserve(mapped.size());
    for (std::size_t i = 0; i < mapped.size();) {
        const unsigned char lead = static_cast<unsigned char>(mapped[i]);
        std::size_t len = 1;
        // len == 3或4正常走不到，除非是特殊token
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
        // 映射字符只可能是 1~2 字节，解出码点后直接查逆表
        uint32_t cp = lead;
        if (len == 2) {
            cp = ((lead & 0x1Fu) << 6) | (static_cast<unsigned char>(mapped[i + 1]) & 0x3Fu);
        }
        const int byte = (len <= 2 && cp <= bm::kMaxMappedCodepoint) ? bm::kU2B[cp] : -1;
        if (byte >= 0) {
            out.push_back(static_cast<char>(byte));
        } else {
            out.append(mapped, i, len);  // 非映射字符：原样保留
        }
        i += len;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 完整编码：特殊 token 直接出 id，普通片段走 预分词 -> 字节映射 -> BPE 合并 -> 查表
// ---------------------------------------------------------------------------
inline std::vector<int> bpeEncodeText(const std::string& text, PreType pre,
                                      const std::unordered_map<std::string, int>& vocab,
                                      const std::map<std::pair<std::string, std::string>, int>& merges,
                                      const std::vector<std::pair<std::string, int>>& specials) {
    std::vector<int> ids;

    auto append_plain = [&](const std::string& plain) {
        for (const std::string& piece : preTokenizeUtf8(plain, pre)) {
            // 1) 字节级映射：每个字节 -> 一个可打印字符
            std::vector<std::string> symbols;
            symbols.reserve(piece.size());
            for (unsigned char b : piece) {
                symbols.emplace_back(bm::kB2U[b].view());
            }
            // 2) BPE 合并：每轮取 rank 最小的相邻对，并列取最左
            while (symbols.size() > 1) {
                int best_rank = std::numeric_limits<int>::max();
                std::size_t best_pos = std::string::npos;
                for (std::size_t k = 0; k + 1 < symbols.size(); ++k) {
                    auto it = merges.find({symbols[k], symbols[k + 1]});
                    if (it != merges.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_pos = k;
                    }
                }
                if (best_pos == std::string::npos) {
                    break;
                }
                symbols[best_pos] += symbols[best_pos + 1];
                symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pos) + 1);
            }
            // 3) 查表转 id
            for (const std::string& symbol : symbols) {
                auto it = vocab.find(symbol);
                if (it != vocab.end()) {
                    ids.push_back(it->second);
                }
            }
        }
    };

    // 特殊 token 不参与 BPE：先切出来直接给 id，其余普通片段再走 BPE
    std::size_t pos = 0;
    std::size_t plain_begin = 0;
    while (pos < text.size()) {
        const std::pair<std::string, int>* hit = nullptr;
        for (const auto& special : specials) {
            if (special.first.empty()) {
                continue;
            }
            if (text.compare(pos, special.first.size(), special.first) == 0 &&
                (hit == nullptr || special.first.size() > hit->first.size())) {
                hit = &special;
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

inline std::string bpeDecodeTokens(const std::vector<int>& tokens, const std::vector<std::string>& id_to_token) {
    std::string mapped;
    for (int token : tokens) {
        if (token >= 0 && token < static_cast<int>(id_to_token.size())) {
            mapped += id_to_token[token];
        }
    }
    return mappedToBytes(mapped);
}

}  // namespace bpe_internal
}  // namespace mllama