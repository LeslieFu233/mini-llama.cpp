#include <stdexcept>

#include "mllama/ops.h"

namespace mllama {
namespace detail {
void applyRopeNormalToHeadsNaive(Tensor& x, int pos, float base) {
    int n_heads = x.shape[0];
    int d_head = x.shape[1];
    for (int h = 0; h < n_heads; h++) {
        for (int i = 0; i < d_head; i += 2) {
            float freq = std::pow(base, 1.0f / (static_cast<float>(i) / static_cast<float>(d_head)));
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
    int half_d_head = d_head /2;
    for (int h = 0; h < n_heads; h++) {
        for (int i = 0; i < d_head / 2; i++) {
            float freq = std::pow(base, 1.0f / (static_cast<float>(i) / static_cast<float>(half_d_head)));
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
}  // namespace mllama