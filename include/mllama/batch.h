#pragma once

#include <vector>

namespace mllama {
struct MiniBatch {
    std::vector<int> tokens;     // token ids
    std::vector<int> positions;  // position for each token

    int numTokens() const { return static_cast<int>(tokens.size()); }

    // Build a single-token batch (Decode step).
    static MiniBatch single(int token, int pos);

    // Build a multi-token batch from a sequence (prefill step).
    // positions start at start_pos and increment by 1.
    static MiniBatch fromTokens(const std::vector<int>& toks, int start_pos = 0);
};
}  // namespace mllama