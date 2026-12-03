#pragma once
#include <string>
#include <vector>
namespace mllama {
struct ChatMessage {
    std::string role;  // "system", "user", "assistant"
    std::string content;
};

class ChatSession{
  
};
}  // namespace mllama