#include <algorithm>
#include <stdexcept>

#include "mllama/tokenizer.h"
namespace mllama {
namespace detail {}  // namespace detail

JsonVocabTokenizer::JsonVocabTokenizer(const std::string& vocab_path) {
    json::NaiveJsonParser parser;
    auto vocab = parser.parseFile(vocab_path);
    const json::IJsonValue& root = *vocab;
    if (!root.isArray()) {
        throw std::runtime_error("Vocab json is not an array!");
    }
    int max_id = -1;
    for (std::size_t i = 0; i < root.size(); ++i) {
        const json::IJsonValue& item = root.at(i);
        VocabEntry entry;
        // TODO(LeslieFu): 没有对应字段会抛异常，这个可以先不管
        entry.id = static_cast<int>(item["id"].asInt());
        entry.content = item["content"].asString();
        entry.special = item["special"].asBool();

        if (entry.id > max_id) {
            max_id = entry.id;
        }
        if (entry.id < 0) {
            throw std::runtime_error("vocab entry id must be non-negative");
        }
        if (entry.content == "<bos>") {
            bos_id_ = entry.id;
        } else if (entry.content == "<eos>") {
            eos_id_ = entry.id;
        } else if (entry.content == "<unk>") {
            unk_id_ = entry.id;
        }
        if (static_cast<size_t>(entry.id) >= id_to_entry_.size()) {
            id_to_entry_.resize(entry.id + 1);
        }

        id_to_entry_[entry.id] = entry;
        content_to_id_.push_back({entry.content, entry.id});

        if (max_id < 0) {
            throw std::runtime_error("vocab file contains no entries");
        }
        vocab_size_ = max_id + 1;
        // 将content_to_id_按content的字符串长度从高到低排序
        std::sort(content_to_id_.begin(), content_to_id_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }
}

std::vector<int> JsonVocabTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    size_t pos = 0;
    ids.push_back(bos_id_);

    auto encode_longest_match = [this, &text, &pos]() {
        for (const auto& [content, id] : content_to_id_) {
            if (pos + content.size() <= text.size() && text.compare(pos, content.size(), content) == 0) {
                pos += content.size();
                return id;
            }
        }
        pos += 1;
        return unk_id_;
    };

    while (pos < text.size()) {
        ids.push_back(encode_longest_match());
    }
    ids.push_back(eos_id_);
    return ids;
}

std::string JsonVocabTokenizer::decodeToken(int token) const {
    if (token < 0 || static_cast<size_t>(token) >= id_to_entry_.size()) {
        return "<unk>";
    }
    return id_to_entry_[token].content;
}

std::string JsonVocabTokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    for (int token : tokens) {
        result += decodeToken(token);
    }
    return result;
}

std::unique_ptr<ITokenizer> createTokenizer(const std::string& vocab_path) {
    if (!vocab_path.empty()) {
        std::ifstream f(vocab_path);
        if (f.good()) {
            try {
                return std::make_unique<JsonVocabTokenizer>(vocab_path);
            } catch (const std::exception& e) {
                std::cerr << "Warning: failed to load vocab '" << vocab_path
                          << "', falling back to ASCII tokenizer: " << e.what() << std::endl;
            }
        }
    }
    return std::make_unique<AsciiTokenizer>();
}
}  // namespace mllama