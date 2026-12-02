#include <stdexcept>

#include "mllama/ops.h"

namespace mllama {
namespace detail {
void applyRopeNormalToHeadsNaive(Tensor& x, int pos, float base) {
    int n_heads = x.shape[0];
    int d_head = x.shape[1];
    for (int h = 0; h < n_heads; h++) {
        for (int i = 0; i < d_head; i += 2) {
            float freq = 1.0f / std::pow(base, static_cast<float>(i) / static_cast<float>(d_head));
            float cos_val = std::cos(static_cast<float>(pos) * freq);
            float sin_val = std::sin(static_cast<float>(pos) * freq);
            int x1_pos = h * d_head + i;
            int x2_pos = x1_pos + 1;
            float x1 = x.data[x1_pos];
            float x2 = x.data[x2_pos];
            x.data[x1_pos] = x1 * cos_val - x2 * sin_val;
            x.data[x2_pos] = x1 * sin_val + x2 * cos_val;
        }
    }
}
void applyRopeNeoXToHeadsNaive(Tensor& x, int pos, float base) {
    int n_heads = x.shape[0];
    int d_head = x.shape[1];
    int half_d_head = d_head / 2;
    for (int h = 0; h < n_heads; h++) {
        for (int i = 0; i < d_head / 2; i++) {
            float freq = 1.0f / std::pow(base, static_cast<float>(i) / static_cast<float>(half_d_head));
            float cos_val = std::cos(static_cast<float>(pos) * freq);
            float sin_val = std::sin(static_cast<float>(pos) * freq);
            int x1_pos = h * d_head + i;
            int x2_pos = x1_pos + half_d_head;
            float x1 = x.data[x1_pos];
            float x2 = x.data[x2_pos];
            x.data[x1_pos] = x1 * cos_val - x2 * sin_val;
            x.data[x2_pos] = x1 * sin_val + x2 * cos_val;
        }
    }
}
}  // namespace detail

void ropeDispatch(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type, OpsMode mode) {
    (void)mode;
    if (q.dimsNum() != 2 || k.dimsNum() != 2) {
        throw std::runtime_error("Rope: expected 2D tensors");
    }
    if (pos < 0) {
        throw std::out_of_range("Rope: position must be non-negative");
    }
    if (!std::isfinite(theta) || theta <= 0.0f) {
        throw std::runtime_error("Rope: theta must be finite and positive");
    }

    int n_heads = q.shape[0];
    int head_dim = q.shape[1];
    int n_kv_heads = k.shape[0];
    int k_head_dim = k.shape[1];
    if (head_dim != k_head_dim) {
        throw std::runtime_error("Rope: q and k head_dim mismatch");
    }
    if (head_dim <= 0 || head_dim % 2 != 0) {
        throw std::runtime_error("Rope: head_dim must be positive and even, got " + std::to_string(head_dim));
    }

    if (rope_type == RopeType::kNeoX) {
        detail::applyRopeNeoXToHeadsNaive(q, pos, theta);
        detail::applyRopeNeoXToHeadsNaive(k, pos, theta);
    } else {
        detail::applyRopeNormalToHeadsNaive(q, pos, theta);
        detail::applyRopeNormalToHeadsNaive(k, pos, theta);
    }
}
}  // namespace mllama