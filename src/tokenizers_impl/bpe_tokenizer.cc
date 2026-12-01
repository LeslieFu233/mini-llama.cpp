#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mllama/tokenizer.h"

namespace mllama {
namespace {

// GPT-2 的预分词正则：
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// std::regex 不支持 \p{L}/\p{N}，这里把每个分支手写成判断，按从前往后的顺序尝试。

// 把 UTF-8 文本解码成码点序列，同时记录每个码点的字节起始偏移（末尾补 text.size()）。
// 之后用码点做分类/切分，再用偏移把切片还原成原始 UTF-8 子串。
std::vector<char32_t> decodeUtf8(const std::string& text, std::vector<std::size_t>& byte_offset) {
    std::vector<char32_t> codepoints;
    byte_offset.clear();
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        const unsigned char b = static_cast<unsigned char>(text[i]);
        std::size_t len = 0;
        char32_t cp = 0;
        if (b < 0x80) {
            len = 1;
            cp = b;
        } else if ((b & 0xE0) == 0xC0) {
            len = 2;
            cp = b & 0x1F;
        } else if ((b & 0xF0) == 0xE0) {
            len = 3;
            cp = b & 0x0F;
        } else if ((b & 0xF8) == 0xF0) {
            len = 4;
            cp = b & 0x07;
        } else {  // 非法起始字节，用替换字符占位
            byte_offset.push_back(i);
            codepoints.push_back(0xFFFD);
            ++i;
            continue;
        }
        bool ok = (i + len <= n);
        for (std::size_t k = 1; ok && k < len; ++k) {
            const unsigned char cb = static_cast<unsigned char>(text[i + k]);
            if ((cb & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cb & 0x3F);
        }
        byte_offset.push_back(i);
        codepoints.push_back(ok ? cp : 0xFFFD);
        i += ok ? len : 1;
    }
    byte_offset.push_back(n);
    return codepoints;
}

// 近似 Unicode 的字符分类（ASCII 精确，其它文字按常见区间近似 \p{L}/\p{N}/\s）。
bool isUnicodeSpace(char32_t c) {
    if (c == U' ' || (c >= U'\t' && c <= U'\r')) {
        return true;
    }
    switch (c) {
        case 0x00A0:
        case 0x1680:
        case 0x2028:
        case 0x2029:
        case 0x202F:
        case 0x205F:
        case 0x3000:
            return true;
        default:
            return c >= 0x2000 && c <= 0x200A;
    }
}

bool isUnicodeLetter(char32_t c) {
    if ((c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z')) {
        return true;
    }
    if (c < 0x80) {
        return false;
    }
    return (c >= 0x00C0 && c <= 0x024F) || (c >= 0x0370 && c <= 0x03FF) || (c >= 0x0400 && c <= 0x04FF) ||
           (c >= 0x0590 && c <= 0x05FF) || (c >= 0x0600 && c <= 0x06FF) || (c >= 0x0900 && c <= 0x097F) ||
           (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF);
}

bool isUnicodeNumber(char32_t c) {
    if (c >= U'0' && c <= U'9') {
        return true;
    }
    return (c >= 0x0660 && c <= 0x0669) || (c >= 0x06F0 && c <= 0x06F9) || (c >= 0x0966 && c <= 0x096F) ||
           (c >= 0xFF10 && c <= 0xFF19);
}

// 既不是空白也不是字母/数字 → 对应 [^\s\p{L}\p{N}]
bool isOther(char32_t c) { return !isUnicodeSpace(c) && !isUnicodeLetter(c) && !isUnicodeNumber(c); }

// 英语缩写 's|'t|'re|'ve|'m|'ll|'d，返回占用的码点数，0 表示不是缩写。
std::size_t matchContraction(const std::vector<char32_t>& c, std::size_t i) {
    if (c[i] != U'\'') {
        return 0;
    }
    auto at = [&](std::size_t k) -> char32_t { return k < c.size() ? c[k] : 0; };
    if (at(i + 1) == U's') {
        return 2;
    }
    if (at(i + 1) == U't') {
        return 2;
    }
    if (at(i + 1) == U'r' && at(i + 2) == U'e') {
        return 3;
    }
    if (at(i + 1) == U'v' && at(i + 2) == U'e') {
        return 3;
    }
    if (at(i + 1) == U'm') {
        return 2;
    }
    if (at(i + 1) == U'l' && at(i + 2) == U'l') {
        return 3;
    }
    if (at(i + 1) == U'd') {
        return 2;
    }
    return 0;
}

// 匹配 " ?<pred>+"（可选一个 ASCII 空格 + 连续命中 pred 至少一次）。
// 成功返回结束码点下标（左闭右开），失败返回 0。空格后不接 pred 时整体失败，空格不消耗。
template <typename Pred>
std::size_t matchOptionalSpaceRun(const std::vector<char32_t>& c, std::size_t i, Pred pred) {
    std::size_t p = i;
    if (p < c.size() && c[p] == U' ') {
        if (p + 1 < c.size() && pred(c[p + 1])) {
            ++p;  // 吃掉这个空格，让它粘到后面的词
        } else {
            return 0;
        }
    }
    if (p >= c.size() || !pred(c[p])) {
        return 0;
    }
    while (p < c.size() && pred(c[p])) {
        ++p;
    }
    return p;
}

}  // namespace

std::vector<std::string> BpeTokenizer::preTokenize(const std::string& text) const {
    std::vector<std::size_t> byte_offset;
    const std::vector<char32_t> codepoints = decodeUtf8(text, byte_offset);
    std::vector<std::string> pieces;
    const std::size_t n = codepoints.size();

    std::size_t i = 0;
    while (i < n) {
        std::size_t end = 0;
        if (std::size_t contraction = matchContraction(codepoints, i)) {
            end = i + contraction;  // 's|'t|'re|'ve|'m|'ll|'d
        } else if ((end = matchOptionalSpaceRun(codepoints, i, isUnicodeLetter)) != 0 ||
                   (end = matchOptionalSpaceRun(codepoints, i, isUnicodeNumber)) != 0 ||
                   (end = matchOptionalSpaceRun(codepoints, i, isOther)) != 0) {
            // 命中  ?\p{L}+ / ?\p{N}+ / ?[^\s\p{L}\p{N}]+ 之一
        } else {
            // \s+(?!\S) | \s+：空白串要么吃到结尾，要么回退一格把最后一个空格留给后面的词
            std::size_t k = i;
            while (k < n && isUnicodeSpace(codepoints[k])) {
                ++k;
            }
            std::size_t len = 0;
            if (k == n) {
                len = k - i;
            } else {
                len = (k - i) > 1 ? (k - i - 1) : 1;
            }
            end = (k > i) ? i + len : i + 1;  // 理论上不会走到 i+1，兜底防死循环
        }
        pieces.push_back(text.substr(byte_offset[i], byte_offset[end] - byte_offset[i]));
        i = end;
    }
    return pieces;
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
        if(special)
        {
          special_tokens_.emplace_back(content, id);
        }
    }
}
}  // namespace mllama