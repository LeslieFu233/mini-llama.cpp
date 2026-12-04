#include "mllama/batch.h"

#include <cstddef>
#include <stdexcept>

#include "mllama/forward.h"
namespace mllama {

MiniBatch MiniBatch::single(int token, int pos) {
    MiniBatch batch;
    batch.tokens.push_back(token);
    batch.positions.push_back(pos);
    return batch;
}

MiniBatch MiniBatch::fromTokens(const std::vector<int>& toks, int start_pos) {
    MiniBatch batch;
    batch.tokens = toks;
    batch.positions.reserve(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.positions.push_back(start_pos + static_cast<int>(i));
    }
    return batch;
}

}  // namespace mllama