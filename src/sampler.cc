#include "mllama/sampler.h"

#include <algorithm>
#include <vector>
#include <stdexcept>

#include "mllama/ops.h"

namespace mllama {
namespace detail {
constexpr float kGreedyTemperature = 1e-6f;
void validateLogits(const Tensor& logits) {
    if (logits.totalShapeNum() == 0) {
        throw std::runtime_error("sampler: cannot sample from empty logits");
    }
    for (float value : logits.data) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("sampler: logits must be finite");
        }
    }
}

void validateTemperature(float temperature) {
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        throw std::runtime_error("sampler: temperature must be finite and non-negative");
    }
}

void validateTopK(int top_k) {
    if (top_k <= 0) {
        throw std::runtime_error("sampler: top_k must be non-negative");
    }
}
}  // namespace detail

MllamaSampler::MllamaSampler(unsigned int seed) {
    if (seed != 0) {
        rng_.seed(seed);
    } else {
        std::random_device rd;
        rng_.seed(rd());
    }
}

int MllamaSampler::sampleTopK(const Tensor& logits, float temperature, int top_k) {
    detail::validateLogits(logits);
    detail::validateTemperature(temperature);
    detail::validateTopK(top_k);
    if (top_k == 1 || temperature < detail::kGreedyTemperature) {
        return sampleGreedy(logits);
    }
    top_k = std::min(top_k, static_cast<int>(logits.totalShapeNum()));
    std::vector<std::pair<float, int>> top_k_items;
    top_k_items.reserve(top_k);

    auto great_cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
    for (size_t i = 0; i < logits.totalShapeNum(); i++) {
        if (top_k_items.size() < top_k) {
            // 堆没满，直接放进去并上浮
            top_k_items.push_back({logits.data[i], i});
            std::push_heap(top_k_items.begin(), top_k_items.end(), great_cmp);
        } else if (logits.data[i] > top_k_items.front().first) {
            // 堆已满：只和堆顶比，比堆顶大才换
            std::pop_heap(top_k_items.begin(), top_k_items.end(), great_cmp);   // 堆顶挪到末尾
            top_k_items.back() = {logits.data[i], i};                           // 原地替换
            std::push_heap(top_k_items.begin(), top_k_items.end(), great_cmp);  // 重新成堆
        }
    }
    std::vector<float> probs(top_k_items.size(), 0.0f);
    float sum = 0.0f;
    float max_logit = std::max_element(top_k_items.begin(), top_k_items.end())->first;
    for (size_t i = 0; i < top_k_items.size(); ++i) {
        probs[i] = std::exp((top_k_items[i].first - max_logit) / temperature);
        sum += probs[i];
    }
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cumulative = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cumulative += probs[i] / sum;
        if (r <= cumulative) {
            return top_k_items[i].second;
        }
    }
    return top_k_items.back().second;
}

int MllamaSampler::sampleGreedy(const Tensor& logits) {
    detail::validateLogits(logits);
    return argMax(logits);
}

int sampleGreedy(const Tensor& logits) {
    return MllamaSampler::sampleGreedy(logits);
}

}  // namespace mllama