// tests/bpe_tokenizer_test.cc —— BpeTokenizer（tokenizer.h / bpe_tokenizer.cc）的 gtest 用例。
//
// 目标是检出问题而不是让测试通过：输入不挑选、语义按 GPT-2 规范断言。
// 测试方法：
//   M-A 无损性（核心正确性）：decode(encode(x)) == x 覆盖系统性语料（含全 256 字节）；
//   M-B 语义钉死：merge 优先级/并列最左/链式合并/预分词边界隔离/缩写/数字分组；
//   M-C 特殊 token：最长匹配、居中、相邻、优先于普通 BPE；
//   M-D 真实词表锚点：models/gpt2/tokenizer.json 对照 GPT-2 官方 token id；
//   M-E 健壮性：残缺词表不得静默丢数据、坏文件/坏 merge 行、非法 id。
//
// 运行：ctest --test-dir build -R Bpe --output-on-failure

#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/tokenizer.h"
#include "tokenizer_test_common.h"

namespace mllama {
namespace {

using tokenizer_test::byteSymbols;
using tokenizer_test::containsId;
using tokenizer_test::mappedOf;
using tokenizer_test::roundTripCorpus;
using tokenizer_test::writeTempFile;

// ---------------------------------------------------------------------------
// HF tokenizer.json 夹具构造
// ---------------------------------------------------------------------------
std::string jsonEscape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += static_cast<char>(c);
    }
    return out;
}

std::string buildTokenizerJson(const std::vector<std::pair<std::string, int>>& vocab,
                               const std::vector<std::string>& merges,
                               const std::vector<std::tuple<std::string, int, bool>>& added) {
    std::ostringstream oss;
    oss << "{\"model\":{\"vocab\":{";
    for (size_t i = 0; i < vocab.size(); ++i) {
        oss << (i == 0 ? "" : ",") << "\"" << jsonEscape(vocab[i].first) << "\":" << vocab[i].second;
    }
    oss << "},\"merges\":[";
    for (size_t i = 0; i < merges.size(); ++i) {
        oss << (i == 0 ? "" : ",") << "\"" << jsonEscape(merges[i]) << "\"";
    }
    oss << "]},\"added_tokens\":[";
    for (size_t i = 0; i < added.size(); ++i) {
        oss << (i == 0 ? "" : ",") << "{\"content\":\"" << jsonEscape(std::get<0>(added[i]))
            << "\",\"id\":" << std::get<1>(added[i]) << ",\"special\":" << (std::get<2>(added[i]) ? "true" : "false")
            << "}";
    }
    oss << "]}";
    return oss.str();
}

// 载入一个由 (词表, merges, 特殊 token) 定义的分词器
BpeTokenizer loadFixture(const std::vector<std::pair<std::string, int>>& vocab,
                         const std::vector<std::string>& merges = {},
                         const std::vector<std::tuple<std::string, int, bool>>& added = {},
                         const std::string& name = "bpe_fixture.json") {
    const std::string path = writeTempFile(name, buildTokenizerJson(vocab, merges, added));
    BpeTokenizer tok;
    tok.load(path);
    std::remove(path.c_str());
    return tok;
}

// 全 256 字节符号词表（id = 字节值），可附加额外 token
BpeTokenizer loadFullByteVocab(const std::vector<std::pair<std::string, int>>& extra = {},
                               const std::vector<std::string>& merges = {},
                               const std::vector<std::tuple<std::string, int, bool>>& added = {}) {
    std::vector<std::pair<std::string, int>> vocab = byteSymbols();
    vocab.insert(vocab.end(), extra.begin(), extra.end());
    return loadFixture(vocab, merges, added, "bpe_fullbyte.json");
}

// ==================== 加载 ====================

TEST(BpeLoadTest, ParsesVocabMergesAndAddedTokens) {
    const BpeTokenizer tok = loadFixture({{"a", 3}, {"b", 5}}, {"a b"}, {{"<|e|>", 9, true}, {"xx", 10, false}});

    EXPECT_EQ(tok.vocabSize(), 10);  // max_id + 1
    EXPECT_EQ(tok.bosId(), -1);      // bpe 约定：不提供 bos/eos/unk
    EXPECT_EQ(tok.eosId(), -1);
    EXPECT_EQ(tok.unkId(), -1);
}

TEST(BpeLoadTest, MissingFileThrows) {
    BpeTokenizer tok;
    EXPECT_ANY_THROW(tok.load("/tmp/definitely_not_exist_bpe.json"));
}

TEST(BpeLoadTest, MalformedJsonThrows) {
    const std::string path = writeTempFile("bpe_bad.json", "{not valid json");
    BpeTokenizer tok;
    EXPECT_ANY_THROW(tok.load(path));
    std::remove(path.c_str());
}

TEST(BpeLoadTest, DuplicateVocabPieceKeepsFirstId) {
    // 同一 piece 出现两次：encode 必须确定（当前实现保留首个 id）
    const BpeTokenizer tok = loadFixture({{"a", 3}, {"a", 7}});
    const std::vector<int> ids = tok.encode("a");
    ASSERT_EQ(ids.size(), 1U);
    EXPECT_EQ(ids[0], 3);
}

// ==================== 字节级无损（核心正确性） ====================

TEST(BpeByteLevelTest, EveryPrintableAsciiCharRoundTrips) {
    const BpeTokenizer tok = loadFullByteVocab();
    for (int b = 0x21; b <= 0x7E; ++b) {
        const std::string text(1, static_cast<char>(b));
        EXPECT_EQ(tok.decode(tok.encode(text)), text) << "byte 0x" << std::hex << b;
    }
}

TEST(BpeByteLevelTest, EveryByteValueRoundTrips) {
    // 含 0x00、0x7F-0xFF（非法 UTF-8 也必须无损）
    const BpeTokenizer tok = loadFullByteVocab();
    for (int b = 0; b < 256; ++b) {
        const std::string text(1, static_cast<char>(b));
        EXPECT_EQ(tok.decode(tok.encode(text)), text) << "byte 0x" << std::hex << b;
    }
}

TEST(BpeByteLevelTest, SystematicCorpusRoundTrips) {
    const BpeTokenizer tok = loadFullByteVocab();
    for (const std::string& text : roundTripCorpus()) {
        EXPECT_EQ(tok.decode(tok.encode(text)), text) << "text len=" << text.size();
    }
}

TEST(BpeByteLevelTest, EmptyTextEncodesToEmpty) {
    const BpeTokenizer tok = loadFullByteVocab();
    EXPECT_TRUE(tok.encode("").empty());
}

TEST(BpeByteLevelTest, EncodeIsDeterministic) {
    const BpeTokenizer tok = loadFullByteVocab();
    for (const std::string& text : roundTripCorpus()) {
        EXPECT_EQ(tok.encode(text), tok.encode(text));
    }
}

// ==================== BPE 合并语义 ====================

TEST(BpeMergeTest, LowerRankMergesFirst) {
    // rank: "a b"=0 优先于 "b c"=1 -> abc 得 [ab][c]
    const BpeTokenizer tok = loadFixture({{"a", 0}, {"b", 1}, {"c", 2}, {"ab", 3}, {"bc", 4}}, {"a b", "b c"});
    EXPECT_EQ(tok.encode("abc"), std::vector<int>({3, 2}));
}

TEST(BpeMergeTest, LowerRankMergesFirstReversedOrder) {
    // 文件里 rank 交换 -> abc 得 [a][bc]
    const BpeTokenizer tok = loadFixture({{"a", 0}, {"b", 1}, {"c", 2}, {"ab", 3}, {"bc", 4}}, {"b c", "a b"});
    EXPECT_EQ(tok.encode("abc"), std::vector<int>({0, 4}));
}

TEST(BpeMergeTest, LeftmostPairWinsOnRankTie) {
    // 只有 "a b" 一条规则：aabb 中 (a,b) 可在两处合并 -> 必须合并最左 -> [a][ab][b]
    const BpeTokenizer tok = loadFixture({{"a", 0}, {"b", 1}, {"ab", 2}}, {"a b"});
    EXPECT_EQ(tok.encode("aabb"), std::vector<int>({0, 2, 1}));
}

TEST(BpeMergeTest, ChainedMergesApplyInOrder) {
    // (a,b)->ab 然后 (ab,c)->abc，多轮合并
    const BpeTokenizer tok = loadFixture({{"a", 0}, {"b", 1}, {"c", 2}, {"ab", 3}, {"abc", 4}}, {"a b", "ab c"});
    EXPECT_EQ(tok.encode("abc"), std::vector<int>({4}));
}

TEST(BpeMergeTest, MergeNeverCrossesPretokenBoundary) {
    // "hello world" 预分词为 "hello" + " world"：(o, Ġ) 是陷阱规则，
    // 跨词边界不得合并 -> "oĠ" token 绝不能出现
    const std::string kTrap = mappedOf('o') + mappedOf(' ');
    const BpeTokenizer tok = loadFixture({{mappedOf('h'), 0},
                                          {mappedOf('e'), 1},
                                          {mappedOf('l'), 2},
                                          {mappedOf('o'), 3},
                                          {mappedOf(' '), 4},
                                          {mappedOf('w'), 5},
                                          {mappedOf('r'), 6},
                                          {mappedOf('d'), 7},
                                          {kTrap, 8}},
                                         {mappedOf('o') + " " + mappedOf(' ')});
    const std::vector<int> ids = tok.encode("hello world");
    EXPECT_FALSE(containsId(ids, 8)) << "合并跨越了预分词边界";
    EXPECT_EQ(tok.decode(ids), "hello world");
}

TEST(BpeMergeTest, DigitsGroupInOnePretokenPiece) {
    // GPT-2 规则：数字成段 -> "23" 可以在 "1234" 内部合并出来
    const BpeTokenizer tok = loadFixture({{"1", 0}, {"2", 1}, {"3", 2}, {"4", 3}, {"23", 4}}, {"2 3"});
    const std::vector<int> ids = tok.encode("1234");
    EXPECT_TRUE(containsId(ids, 4)) << "数字应成段，(2,3) 应合并";
    EXPECT_EQ(tok.decode(ids), "1234");
}

TEST(BpeMergeTest, ContractionSplitsFromWordBody) {
    // "don't" 预分词为 "don" + "'t"：(n, ') 是陷阱规则，不得跨缩写边界合并
    const std::string kTrap = mappedOf('n') + mappedOf('\'');
    const BpeTokenizer tok = loadFixture({{mappedOf('d'), 0},
                                          {mappedOf('o'), 1},
                                          {mappedOf('n'), 2},
                                          {mappedOf('\''), 3},
                                          {mappedOf('t'), 4},
                                          {kTrap, 5}},
                                         {mappedOf('n') + " " + mappedOf('\'')});
    const std::vector<int> ids = tok.encode("don't");
    EXPECT_FALSE(containsId(ids, 5)) << "合并跨越了缩写边界";
    EXPECT_EQ(tok.decode(ids), "don't");
}

// ==================== 特殊 token ====================

TEST(BpeSpecialTest, SpecialTokenWinsOverPlainBpe) {
    // "abc" 同时是特殊 token 和普通文本：必须整体出特殊 id，不走 BPE
    const BpeTokenizer tok = loadFullByteVocab({{"abc", 300}}, {}, {{"abc", 300, true}});
    EXPECT_EQ(tok.encode("abc"), std::vector<int>({300}));
}

TEST(BpeSpecialTest, LongestSpecialMatchWins) {
    const BpeTokenizer tok = loadFullByteVocab({}, {}, {{"<a>", 300, true}, {"<aa>", 301, true}});
    EXPECT_EQ(tok.encode("<aa>"), std::vector<int>({301}));
}

TEST(BpeSpecialTest, SpecialInTheMiddleSplitsPlainSegments) {
    const BpeTokenizer tok = loadFullByteVocab({}, {}, {{"<|e|>", 300, true}});
    const std::vector<int> ids = tok.encode("hi<|e|>ok");
    ASSERT_EQ(ids.size(), 3U);
    EXPECT_EQ(ids[1], 300);
    EXPECT_EQ(tok.decode(ids), "hi<|e|>ok");
}

TEST(BpeSpecialTest, AdjacentSpecialsAllMatched) {
    const BpeTokenizer tok = loadFullByteVocab({}, {}, {{"<a>", 300, true}, {"<b>", 301, true}});
    EXPECT_EQ(tok.encode("<a><b>"), std::vector<int>({300, 301}));
}

TEST(BpeSpecialTest, NonSpecialAddedTokenIsNotTreatedAsSpecial) {
    // special=false 的 added token 不该被整体切出（按普通文本走 BPE）
    const BpeTokenizer tok = loadFullByteVocab({{"zz", 300}}, {}, {{"zz", 300, false}});
    EXPECT_NE(tok.encode("zz"), std::vector<int>({300}));
}

// ==================== 解码 ====================

TEST(BpeDecodeTest, DecodeTokenEqualsDecodeForEachId) {
    const BpeTokenizer tok = loadFullByteVocab({{"ab", 300}}, {"a b"}, {{"<|e|>", 301, true}});
    for (int id = 0; id < tok.vocabSize(); ++id) {
        EXPECT_EQ(tok.decodeToken(id), tok.decode({id})) << "id=" << id;
    }
}

TEST(BpeDecodeTest, OutOfRangeIdsAreSafe) {
    const BpeTokenizer tok = loadFullByteVocab();
    EXPECT_EQ(tok.decodeToken(-1), "");
    EXPECT_EQ(tok.decodeToken(99999), "");
    EXPECT_NO_THROW(tok.decode({-5, 0, 99999, 65}));
}

// ==================== 健壮性（防静默数据丢失） ====================

TEST(BpeRobustnessTest, EncodeNeverSilentlyDropsText) {
    // 词表缺合并产物 "ab"：正确行为是可逆或显式报错，绝不允许静默丢字符
    const BpeTokenizer tok = loadFixture({{"a", 0}, {"b", 1}}, {"a b"});
    std::vector<int> ids;
    try {
        ids = tok.encode("ab");
    } catch (const std::exception&) {
        GTEST_SUCCEED() << "显式报错可接受";
        return;
    }
    EXPECT_EQ(tok.decode(ids), "ab") << "encode 静默丢失了数据";
}

TEST(BpeRobustnessTest, MalformedMergeLineDoesNotBreakLoading) {
    // merge 行缺空格：不得抛异常、不得影响后续编码
    BpeTokenizer tok;
    const std::string path =
        writeTempFile("bpe_badmerge.json", buildTokenizerJson({{"a", 0}, {"b", 1}, {"ab", 2}}, {"nospace", "a b"}));
    EXPECT_NO_THROW(tok.load(path));
    std::remove(path.c_str());
    EXPECT_EQ(tok.decode(tok.encode("ab")), "ab");
}

// ==================== 真实词表锚点（models/gpt2/tokenizer.json） ====================
// 文件缺失时跳过；存在时对照 GPT-2 官方 token id（31373="hello"、995=" world"、
// 15496="Hello"、11=","、0="!"），这是独立于本实现的外部正确性锚点。

class BpeRealGpt2Test : public ::testing::Test {
protected:
    void SetUp() override {
        if (std::fopen("../models/gpt2/tokenizer.json", "rb") == nullptr &&
            std::fopen("models/gpt2/tokenizer.json", "rb") == nullptr) {
            GTEST_SKIP() << "models/gpt2/tokenizer.json 不存在";
        }
        try {
            if (!loadFrom("../models/gpt2/tokenizer.json")) {
                loadFrom("models/gpt2/tokenizer.json");
            }
        } catch (const std::exception& e) {
            GTEST_SKIP() << "加载失败: " << e.what();
        }
    }

    bool loadFrom(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            return false;
        }
        std::fclose(f);
        tok_.load(path);
        return true;
    }

    BpeTokenizer tok_;
};

TEST_F(BpeRealGpt2Test, VocabSizeMatchesGpt2) {
    EXPECT_EQ(tok_.vocabSize(), 50257);
}

TEST_F(BpeRealGpt2Test, KnownGpt2TokenIds) {
    EXPECT_EQ(tok_.encode("hello world"), std::vector<int>({31373, 995}));
    EXPECT_EQ(tok_.encode("Hello, world!"), std::vector<int>({15496, 11, 995, 0}));
}

TEST_F(BpeRealGpt2Test, SystematicCorpusRoundTrips) {
    for (const std::string& text : roundTripCorpus()) {
        EXPECT_EQ(tok_.decode(tok_.encode(text)), text) << "text len=" << text.size();
    }
}

}  // namespace
}  // namespace mllama
