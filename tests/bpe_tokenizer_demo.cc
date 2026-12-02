// 非单元测试：演示 BPE 分词器的编码 / 解码结果。
//
// 用法：
//   ./build/bpe_tokenizer_demo                         # 从 stdin 逐行读入
//   ./build/bpe_tokenizer_demo models/gpt2/tokenizer.json "hello world"
//
// 每行输入会打印编码得到的 token id，以及再解码回来的文本。
#include <iostream>
#include <string>
#include <vector>

#include "mllama/tokenizer.h"

int main(int argc, char** argv) {
    const std::string kTokenizerPath = (argc > 1) ? argv[1] : "models/gpt2/tokenizer.json";

    mllama::BpeTokenizer tokenizer;
    try {
        tokenizer.load(kTokenizerPath);
    } catch (const std::exception& e) {
        std::cerr << "加载 tokenizer 失败: " << e.what() << "\n";
        return 1;
    }
    std::cout << "tokenizer: " << kTokenizerPath << "  vocabSize=" << tokenizer.vocabSize() << "\n";

    auto show = [&](const std::string& text) {
        const std::vector<int> ids = tokenizer.encode(text);
        const std::string decoded = tokenizer.decode(ids);
        std::cout << "input  : " << text << "\n";
        std::cout << "ids    :";
        for (int id : ids) {
            std::cout << ' ' << id;
        }
        std::cout << "\n";
        std::cout << "decode : " << decoded << "\n";
        std::cout << "match  : " << (decoded == text ? "true" : "false") << "\n\n";
    };

    if (argc > 2) {
        // 命令行文本：后面所有参数用空格拼成一段
        std::string text;
        for (int i = 2; i < argc; ++i) {
            if (i > 2) {
                text += ' ';
            }
            text += argv[i];
        }
        show(text);
        return 0;
    }

    // 否则逐行读取 stdin，`echo "..." | ./build/bpe_tokenizer_demo`
    std::string line;
    while (std::getline(std::cin, line)) {
        show(line);
    }
    return 0;
}