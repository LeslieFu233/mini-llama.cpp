#pragma once
#include "mllama/chat.h"
#include "mllama/model.h"
#include "mllama/tokenizer.h"
namespace mllama {
class Terminal {
public:
    Terminal() = default;

    // Print the user prompt (e.g., "mini-llama > ").
    void printUserPrompt() const;

    // Read a line from stdin. Returns empty string on EOF.
    std::string readLine() const;

    // Print assistant prefix (e.g., "assistant > ").
    void printAssistantPrefix() const;

    // Print a single decoded token (no newline, no flush).
    void printTokenText(const std::string& text) const;

    // Flush stdout.
    void flush() const;

    // Print a newline.
    void newLine() const;

    // Print the /help text.
    void printHelp() const;

    // Print session stats.
    void printStats(const ChatSession& session) const;

    // Print current sampling params.
    void printParams(const SamplingParams& params) const;

    // Print a generic message.
    void printMessage(const std::string& msg) const;
};
}  // namespace mllama