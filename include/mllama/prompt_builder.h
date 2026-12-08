#pragma once
#include <string>
#include <vector>

#include "mllama/chat.h"
namespace mllama {
class PromptBuilder {
public:
    PromptBuilder() = default;

    // Set a chat template. If empty, uses plain text mode.
    void setChatTemplate(const std::string& template_str);

    // Build prompt from messages.
    std::string build(const std::vector<ChatMessage>& messages) const;

private:
    std::string chat_template_;

    std::string buildPlain(const std::vector<ChatMessage>& messages) const;
    std::string buildQwen2(const std::vector<ChatMessage>& messages) const;
};
}  // namespace mllama