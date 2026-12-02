#include "mllama/kv_cache.h"

#include <cstring>
#include <stdexcept>

namespace mllama {
namespace detail {

// kv cache tensor must be 4d tensor: [n_layers, max_seq_len, n_kv_heads, head_dim]
void require4DCacheShape(const Tensor& t, const char* name) {
    if (t.dimsNum() != 4) {
        throw std::runtime_error(std::string(name) + " must be a 4D tensor");
    }
}

}  // namespace detail

KvCache::KvCache(int n_layers, int max_seq_len, int n_kv_heads, int head_dim)
    : keys(makeTensor4D(n_layers, max_seq_len, n_kv_heads, head_dim)),
      values(makeTensor4D(n_layers, max_seq_len, n_kv_heads, head_dim)) {}

// k: [n_kv_heads, head_dim]
// v: [n_kv_heads, head_dim]
void KvCache::write(int layer, int pos, const Tensor& k, const Tensor& v) {
    detail::require4DCacheShape(keys, "keys");
    detail::require4DCacheShape(values, "values");
    // 检测写入的k，v向量是否维度相同
    if (k.dimsNum() != 2 || v.dimsNum() != 2 || k.shape != v.shape) {
        throw std::out_of_range("KvCache::write expected matching [n_kv_heads, head_dim] tensors");
    }
    // 检测待写入的向量位置是否合法
    if (layer < 0 || layer >= keys.shape[0]) {
        throw std::out_of_range("KvCache::write layer out of range");
    }
    if (pos < 0 || pos >= keys.shape[1]) {
        throw std::out_of_range("KvCache::write position out of range");
    }
    // 检测待写入的kv向量的头数和头维度是否与kvcache匹配
    int n_kv_heads = k.shape[0];
    int head_dim = k.shape[1];
    if (n_kv_heads != keys.shape[2] || head_dim != keys.shape[3]) {
        throw std::out_of_range("KvCache::write tensor shape does not match cache shape");
    }

    size_t layer_stride = static_cast<size_t>(keys.shape[1] * keys.shape[2] * keys.shape[3]);
    size_t pos_stride = static_cast<size_t>(keys.shape[2] * keys.shape[3]);
    size_t head_stride = static_cast<size_t>(head_dim);

    size_t base = layer * layer_stride + pos * pos_stride;

    for (int h = 0; h < n_kv_heads; ++h) {
        size_t offset = base + h * head_stride;
        std::memcpy(&keys.data[offset], &k.data[h * head_dim], head_dim * sizeof(float));
        std::memcpy(&values.data[offset], &v.data[h * head_dim], head_dim * sizeof(float));
    }
}

const float* KvCache::keyPtr(int layer, int pos, int kv_head) const {
    detail::require4DCacheShape(keys, "keys");
    if (layer < 0 || layer >= keys.shape[0] || pos < 0 || pos >= keys.shape[1] || kv_head < 0 ||
        kv_head >= keys.shape[2]) {
        throw std::out_of_range("KvCache::KeyPtr FlatIndex out of range");
    }
    size_t layer_stride = static_cast<size_t>(keys.shape[1] * keys.shape[2] * keys.shape[3]);
    size_t pos_stride = static_cast<size_t>(keys.shape[2] * keys.shape[3]);
    size_t head_stride = static_cast<size_t>(keys.shape[3]);
    return &keys.data[layer * layer_stride + pos * pos_stride + kv_head * head_stride];
}

const float* KvCache::valuePtr(int layer, int pos, int kv_head) const {
    detail::require4DCacheShape(values, "values");
    if (layer < 0 || layer >= values.shape[0] || pos < 0 || pos >= values.shape[1] || kv_head < 0 ||
        kv_head >= values.shape[2]) {
        throw std::out_of_range("KvCache::ValuePtr FlatIndex out of range");
    }
    size_t layer_stride = static_cast<size_t>(values.shape[1] * values.shape[2] * values.shape[3]);
    size_t pos_stride = static_cast<size_t>(values.shape[2] * values.shape[3]);
    size_t head_stride = static_cast<size_t>(values.shape[3]);
    return &values.data[layer * layer_stride + pos * pos_stride + kv_head * head_stride];
}
}  // namespace mllama