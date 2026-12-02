#pragma once

#include "mllama/tensor.h"

namespace mllama {
struct KvCache {
    // shape configuration
    // keys:   [n_layers, max_seq_len, n_kv_heads, head_dim]
    // values: [n_layers, max_seq_len, n_kv_heads, head_dim]
    Tensor keys;
    Tensor values;

    KvCache() = default;
    KvCache(int n_layers, int max_seq_len, int n_kv_heads, int head_dim);

    // Write k and v for a specific layer and position
    // k: [n_kv_heads, head_dim]
    // v: [n_kv_heads, head_dim]
    void write(int layer, int pos, const Tensor& k, const Tensor& v);

    const float* keyPtr(int layer, int pos, int kv_head) const;
    const float* valuePtr(int layer, int pos, int kv_head) const;
};
}  // namespace mllama
