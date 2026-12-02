#include "mllama/tokenizer.h"

namespace mllama {

std::vector<int> AsciiTokenizer::encode(const std::string& text) const {
    std::vector<int> tokens;
    tokens.push_back(bosId());
    for (unsigned char c : text) {
        int id = static_cast<int>(c);
        if (id >= kVocabSize) {
            tokens.push_back(unkId());
        } else {
            tokens.push_back(id);
        }
    }
    return tokens;
}

std::string AsciiTokenizer::decodeToken(int token) const {
    if (token == bosId()) {
        return "<bos>";
    }
    if (token == eosId()) {
        return "<eos>";
    }
    if (token == unkId()) {
        return "<unk>";
    }
    if (token >= kVocabSize) {
        return "<unk>";
    }
    if (token < 32 || token == 127) {
        return "";
    }
    return std::string(1, static_cast<char>(token));
}

std::string AsciiTokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    result.reserve(tokens.size());
    for (int token : tokens) {
        result += decodeToken(token);
    }
    return result;
}

}  // namespace mllama