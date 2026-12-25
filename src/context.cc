#include "mllama/context.h"

namespace mllama {
MllamaContext::MllamaContext(const MllamaModel* model_ptr) : model(model_ptr), pos(0) {
    if (model && !model->cuda_weights) {
        const auto& c = model->config;
        kv_cache = KvCache(c.n_layers, c.max_seq_len, c.n_kv_heads, c.head_dim);
    }
}
}  // namespace mllama