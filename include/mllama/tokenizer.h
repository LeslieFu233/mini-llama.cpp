#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "mllama/json_helper.h"
namespace mllama {
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    // Encode text to token ids. BOS placement is tokenizer-specific.
    virtual std::vector<int> encode(const std::string& text) const = 0;

    // Decode a single token id to string.
    virtual std::string decodeToken(int token) const = 0;

    // Decode a sequence of tokens.
    virtual std::string decode(const std::vector<int>& tokens) const = 0;

    virtual int vocabSize() const = 0;
    virtual int bosId() const = 0;
    virtual int eosId() const = 0;
    virtual int unkId() const = 0;
};

// 直接将字符转换成ascii码作为token_id
class AsciiTokenizer : public ITokenizer {
public:
    static constexpr int kVocabSize = 128;

    AsciiTokenizer() = default;
    ~AsciiTokenizer() override = default;
    std::vector<int> encode(const std::string& text) const override;
    std::string decodeToken(int token) const override;
    std::string decode(const std::vector<int>& tokens) const override;

    int vocabSize() const override { return kVocabSize; }
    // 自定义begin，end，unknown标识，去非文本字符里选就行
    int bosId() const override { return 1; }
    int eosId() const override { return 2; }
    int unkId() const override { return 0; }
};

// 暂时只解析英文词表，词表按照词的长度从大到小排序，分词器先匹配最长的词，防止拆分
class JsonVocabTokenizer : public ITokenizer {
public:
    explicit JsonVocabTokenizer(const std::string& vocab_path);
    ~JsonVocabTokenizer() override = default;
    std::vector<int> encode(const std::string& text) const override;
    std::string decodeToken(int token) const override;
    std::string decode(const std::vector<int>& tokens) const override;

    int vocabSize() const override { return vocab_size_; }
    int bosId() const override { return bos_id_; }
    int eosId() const override { return eos_id_; }
    int unkId() const override { return unk_id_; }

private:
    int vocab_size_ = 0;
    int bos_id_ = 1;
    int eos_id_ = 2;
    int unk_id_ = 0;

    struct VocabEntry {
        int id = 0;
        std::string content;
        bool special = false;
    };

    std::vector<VocabEntry> id_to_entry_;
    std::vector<std::pair<std::string, int>> content_to_id_;
};

class BpeTokenizer : public ITokenizer {
public:
    BpeTokenizer() = default;
    ~BpeTokenizer() override = default;

    void load(const std::string& tokenizer_path);
    void loadOriginal(const std::string& vocab_path, const std::string& merges_path, const std::string& special_path);

    std::vector<int> encode(const std::string& text) const override;
    std::string decodeToken(int token) const override;
    std::string decode(const std::vector<int>& tokens) const override;

    int vocabSize() const override { return static_cast<int>(id_to_token_.size()); }
    int bosId() const override { return bos_id_; }
    int eosId() const override { return eos_id_; }
    int unkId() const override { return unk_id_; }

private:
    // GPT-2 预分词：按正则把文本切成若干 UTF-8 片段，BPE 在每个片段内部独立进行。
    // 返回的每个元素都是原文本的一个子串（UTF-8 字节），可直接拿去逐字节查 bm::kB2U。
    std::vector<std::string> preTokenize(const std::string& text) const;

    // 编码时的 token -> id
    std::unordered_map<std::string, int> vocab_;
    // 解码时的 id -> token
    std::vector<std::string> id_to_token_;
    // 相邻token -> 优先级的合并优先表
    std::map<std::pair<std::string, std::string>, int> merge_ranks_;

    // bpe里面通常不给bos，注意下，unk是没有的，肯定能拆成字符
    int bos_id_ = -1;
    int eos_id_ = -1;
    int unk_id_ = -1;
    // 特殊token表
    std::vector<std::pair<std::string, int>> special_tokens_;
};

// If vocab_path is non-empty and the file exists, loads JsonVocabTokenizer.
// Otherwise falls back to AsciiTokenizer.
std::unique_ptr<ITokenizer> createTokenizer(const std::string& vocab_path);

// bytemap的编译期常量，用于保存utf码点的映射，在词表里，需要按照可打印字符进行存储，而ascii码的可打印字符是有限的，仅能表示0~127，码点的取值可能是0~255（关于码点，见下方描述）
/**
 * utf-8的编码是用uint32_t存储的:
 * 表示                                  空余槽数        表示范围       覆盖utf范围
 * 0xxxxxxx                              7             0 ~ 127       U+0000 ~ U+007F（ASCII）
 * 110xxxxx 10xxxxxx                     5+6=11        0 ~ 2047      U+0080 ~ U+07FF
 * 1110xxxx 10xxxxxx 10xxxxxx            4+6+6=16      0 ~ 65535     U+0800 ~ U+FFFF
 * 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx   3+6+6+6=21    0 ~ 2097151   U+10000 ~ U+10FFFF
 */
// 因此此处做了一个优化，将 0x00-0xFF 中的不可打印字符映射到 0x0100-0x0143 上（即覆盖范围为U+0080 ~
// U+07FF的），这也揭示了为什么要取低6位，因为要拼成可打印unicode，见 110xxxxx 10xxxxxx
namespace bm {
// 可打印字节：0x21~0x7E、0xA1~0xAC、0xAE~0xFF（GPT-2 bytes_to_unicode 的规则）。
// 正/反向映射共用这一份判断，避免两边各写一遍区间。
constexpr bool isPrintableByte(uint32_t b) {
    return (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
}

struct ByteMap {
    std::array<char, 2> bytes;
    uint8_t len;
    constexpr std::string_view view() const { return std::string_view(bytes.data(), len); }
};

// 字节 -> 码点。可打印字节映射到自身；缺口字节（0x00-0x20、0x7F-0xA0、0xAD）
// 顺次映射到 U+0100 起，n 为 [0, b) 区间内不可打印字节的个数。
constexpr uint32_t byteToCodepoint(uint32_t b) {
    uint32_t n = 0;
    for (uint32_t x = 0; x < b; ++x) {
        if (!isPrintableByte(x)) {
            ++n;
        }
    }
    return isPrintableByte(b) ? b : 256u + n;
}
constexpr uint32_t kMaxMappedByte = 0x100;
inline constexpr std::array<ByteMap, kMaxMappedByte> makeByte2Unicode() {
    std::array<ByteMap, kMaxMappedByte> t{};
    for (uint32_t b = 0; b < kMaxMappedByte; ++b) {
        const uint32_t cp = byteToCodepoint(b);
        if (cp < 0x80) {
            t[b] = {{static_cast<char>(cp), 0}, 1};
        } else {  
            // cp 范围 0x0~0x143，只可能走 2 字节分支
            t[b] = {{static_cast<char>(0xC0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 0x3F))}, 2};
        }
    }
    return t;
}
// 【编码 encode 用】原始字节 b(0..255) -> 词表里的可打印字符（UTF-8 字节序列）。
// 直接按字节下标取值即可：
//   for (unsigned char b : piece)                 // piece 是一段原始 UTF-8 字节
//       symbols.emplace_back(bm::kB2U[b].view()); // " hello" => ["Ġ","h","e","l","l","o"]
// 之后在 merge_ranks_ 上做 BPE 合并、再查 vocab_ 得到 id。kB2U 只用于 encode。
inline constexpr std::array<ByteMap, kMaxMappedByte> kB2U = makeByte2Unicode();

// 映射码点的最大值（256 个字节里，缺口字节有 68 个，映射到 0x100~0x143）
constexpr uint32_t kMaxMappedCodepoint = 0x143;

// 码点 -> 原始字节，是 makeByte2Unicode 的逆：按码点索引，-1 表示该码点不是映射字符。
// 用 int16_t 而非 uint8_t，因为字节 0xFF 也映射到码点 0xFF，不能用 0xFF 当无效哨兵。
inline constexpr std::array<int16_t, kMaxMappedCodepoint + 1> makeCodepointToByte() {
    std::array<int16_t, kMaxMappedCodepoint + 1> t{};
    for (auto& v : t) {
        v = -1;
    }
    for (uint32_t b = 0; b < kMaxMappedByte; ++b) {
        t[byteToCodepoint(b)] = static_cast<int16_t>(b);
    }
    return t;
}
// 【解码 decode 用】kB2U 的逆。注意下标是「码点」而不是「字节」：
// mapped 串里的字符是 1~2 字节 UTF-8，要先把它解成码点再查表。
//   for (size_t i = 0; i < mapped.size();) {
//       unsigned char c = mapped[i];
//       uint32_t cp; size_t adv;
//       if (c < 0x80) { cp = c; adv = 1; }
//       else { cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(mapped[i + 1]) & 0x3Fu); adv = 2; }
//       int16_t raw = bm::kU2B[cp];   // 0x120 => 0x20(空格)；raw < 0 表示非法码点
//       if (raw >= 0) out.push_back(static_cast<char>(raw));
//       i += adv;
//   }
// 例："Ġhello"(字节 C4 A0 68 ...) => 0x20,0x68,... => " hello"。kU2B 只用于 decode。
inline constexpr std::array<int16_t, kMaxMappedCodepoint + 1> kU2B = makeCodepointToByte();
}  // namespace bm

// ---------------------------------------------------------------------------
// GgufTokenizer: loads tokenizer data directly from GGUF metadata.
//
// Reads:
//   - tokenizer.ggml.tokens      (vocab pieces)
//   - tokenizer.ggml.merges      (BPE merge rules)
//   - tokenizer.ggml.token_type  (to identify special/control tokens)
//   - tokenizer.ggml.bos_token_id
//   - tokenizer.ggml.eos_token_id
//
// Implements GPT-2 style BPE with byte-level fallback.
// ---------------------------------------------------------------------------
class GgufTokenizer : public ITokenizer {
public:
    GgufTokenizer() = default;
    ~GgufTokenizer() override = default;

    // Load tokenizer from a GGUF file. Returns false if the file lacks
    // the required tokenizer metadata.
    bool load(const std::string& gguf_path);

    std::vector<int> encode(const std::string& text) const override;
    std::string decodeToken(int token) const override;
    std::string decode(const std::vector<int>& tokens) const override;

    int vocabSize() const override { return static_cast<int>(id_to_token_.size()); }
    int bosId() const override { return bos_id_; }
    int eosId() const override { return eos_id_; }
    int unkId() const override { return unk_id_; }

private:
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> id_to_token_;
    std::map<std::pair<std::string, std::string>, int> merge_ranks_;
    std::vector<std::pair<std::string, int>> special_tokens_;  // sorted by length desc
    // tokenizer.ggml.pre：决定预分词规则（"gpt2"/"qwen2"…），空串按 GPT-2 处理
    std::string pre_name_;

    int bos_id_ = -1;
    int eos_id_ = -1;
    int unk_id_ = -1;
};
// ---------------------------------------------------------------------------
// Factory: create a GgufTokenizer from a GGUF file.
// Returns nullptr if the GGUF lacks tokenizer metadata.
// ---------------------------------------------------------------------------
std::unique_ptr<ITokenizer> createGgufTokenizer(const std::string& gguf_path);

}  // namespace mllama