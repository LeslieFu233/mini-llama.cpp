#include "mllama/chat.h"

namespace mllama {

void ChatSession::clear() {
    messages.clear();
    token_history.clear();
    prefix_cache.clear();
    total_prompt_tokens = 0;
    total_generated_tokens = 0;
    total_time_ms = 0.0;
}

void ChatSession::addMessage(const std::string& role, const std::string& content) {
    messages.push_back({role, content});
}

void ChatSession::recordTurn(int prompt_tokens, int generated_tokens, double time_ms) {
    total_prompt_tokens += prompt_tokens;
    total_generated_tokens += generated_tokens;
    total_time_ms += time_ms;
}

void ChatSession::setTokenHistory(const std::vector<int>& tokens) {
    token_history = tokens;
}

void ChatSession::appendToken(int token) {
    token_history.push_back(token);
}

void ChatSession::recordPrefix(const std::vector<int>& tokens) {
    prefix_cache.insert(tokens);
}

size_t ChatSession::longestCachedPrefix(const std::vector<int>& tokens) const {
    return prefix_cache.longestPrefix(tokens);
}

}  // namespace mllama