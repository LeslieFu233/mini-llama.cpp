#pragma once
#include <string>
#include <vector>
#include "mllama/radix_tree.h"
#include "mllama/sampler.h"
namespace mllama {
struct ChatMessage {
    std::string role;  // "system", "user", "assistant"
    std::string content;
};

struct ChatSession {
public:
    // 提供结构化对话历史
    std::vector<ChatMessage> messages;
    // 保存已经计算的token序列
    std::vector<int> token_history;
    // 构建的radix tree
    RadixTree prefix_cache;
    // 采样参数
    SamplingParams sampling_params;

    // Stats
    int total_prompt_tokens = 0;
    int total_generated_tokens = 0;
    double total_time_ms = 0.0;

    ChatSession() = default;

    // Reset messages and stats.
    void clear();

    // Add a message to the history.
    void addMessage(const std::string& role, const std::string& content);

    // Increment stats after a turn.
    void recordTurn(int prompt_tokens, int generated_tokens, double time_ms);

    // Replace the current token history for the latest evaluated context.
    void setTokenHistory(const std::vector<int>& tokens);

    // Append one generated token to the tracked context.
    void appendToken(int token);

    // Record a token sequence whose prefix has been evaluated.
    void recordPrefix(const std::vector<int>& tokens);

    // Return the longest cached prefix for a token sequence.
    size_t longestCachedPrefix(const std::vector<int>& tokens) const;
};
}  // namespace mllama