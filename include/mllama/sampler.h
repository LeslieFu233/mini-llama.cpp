#pragma once
#include <random>

#include "mllama/tensor.h"
namespace mllama {
struct SamplingParams {
    float temperature = 0.0f;
    int top_k = 0;          // 0 means disabled
    unsigned int seed = 0;  // 0 means use random device
};
class MllamaSampler {
public:
    // 可以传入固定seed，这样便于调试，同样的seed可以复现同样的结果
    explicit MllamaSampler(unsigned int seed = 0);
    static int sampleGreedy(const Tensor& logits);
    // Top-k sampling (temperature applied within top-k).
    int sampleTopK(const Tensor& logits, float temperature, int top_k);

private:
    std::mt19937 rng_;
};

// Legacy free function for backward compatibility.
int sampleGreedy(const Tensor& logits);
}  // namespace mllama