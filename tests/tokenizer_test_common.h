// tests/tokenizer_test_common.h —— tokenizer 测试共用夹具。
// 内容：字节->映射符号表、系统性语料、断言辅助、临时文件写入。
//
// 语料设计原则：不做挑选性输入——空白形态、大小写、数字、标点、英文缩写、
// CJK、emoji、全 256 原始字节（含非法 UTF-8）、长文本一律进入无损断言。
#pragma once

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "mllama/tokenizer.h"

namespace tokenizer_test {

// 原始字节 b -> 词表里的映射字符（GPT-2 bytes_to_unicode 表示）
inline std::string mappedOf(unsigned char b) {
    return std::string(mllama::bm::kB2U[b].view());
}

// 全 256 字节的 (映射符号, id) 表，id = 字节值
inline std::vector<std::pair<std::string, int>> byteSymbols() {
    std::vector<std::pair<std::string, int>> v;
    v.reserve(256);
    for (int b = 0; b < 256; ++b) {
        v.emplace_back(mappedOf(static_cast<unsigned char>(b)), b);
    }
    return v;
}

// 系统性无损语料
inline std::vector<std::string> roundTripCorpus() {
    std::string all_bytes;
    for (int b = 0; b < 256; ++b) {
        all_bytes.push_back(static_cast<char>(b));
    }
    std::string long_text;
    for (int i = 0; i < 300; ++i) {
        long_text += (i % 7 == 0) ? ' ' : "abcdefghij"[i % 10];
    }
    return {
        "",
        " ",
        "  ",
        "   ",
        "\t",
        "\n",
        "\r\n",
        " \n ",
        "a",
        "A",
        "0",
        "!",
        " ?!",
        "hello",
        "Hello",
        "HELLO",
        "hello world",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "1234",
        "42",
        "3.14159",
        "don't",
        "I'm",
        "you're",
        "it's",
        "he'll",
        "we've",
        "I'd",
        "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C",        // 你好世界
        "\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95",        // 中文测试
        "Hello\xE4\xB8\x96\xE7\x95\x8C" "123!\xF0\x9F\x99\x82",    // Hello世界123!🙂
        "\xF0\x9F\x99\x82",                                        // 🙂
        "\xF0\x9F\x9A\x80\xF0\x9F\x9A\x80",                        // 🚀🚀
        "  leading",
        "trailing  ",
        "  both  ",
        std::string(50, 'a'),
        "ababababababababababab",
        all_bytes,
        "line1\nline2\ttabbed\r\nend",
        "<|end|>",
        "x<|end|>y",
        long_text,
    };
}

inline bool containsId(const std::vector<int>& ids, int id) {
    for (int v : ids) {
        if (v == id) {
            return true;
        }
    }
    return false;
}

// 写临时夹具文件，返回路径（放系统临时目录，测试结束自清理）
inline std::string writeTempFile(const std::string& name, const std::string& content) {
    const std::string path = "/tmp/" + name;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f != nullptr) {
        std::fwrite(content.data(), 1, content.size(), f);
        std::fclose(f);
    }
    return path;
}

}  // namespace tokenizer_test
