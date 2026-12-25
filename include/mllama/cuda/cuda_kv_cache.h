#pragma once
#include "mllama/cuda/cuda_runtime.h"
#include "mllama/cuda/cuda_tensor.h"
#include "mllama/tensor.h"
namespace mllama {
class CudaKvCache {
public:
    static const char* moduleName() { return "CudaKvCache"; }
    CudaKvCache() = default;
    CudaKvCache(int n_layers, int max_seq_len, int n_kv_heads, int head_dim, int device_id = 0);

    CudaKvCache(const CudaKvCache&) = delete;
    CudaKvCache& operator=(const CudaKvCache&) = delete;
    CudaKvCache(CudaKvCache&&) noexcept = default;
    CudaKvCache& operator=(CudaKvCache&&) noexcept = default;
    void reset();
    void reset(int n_layers, int max_seq_len, int n_kv_heads, int head_dim, int device_id = 0);
    void clear();

    // host -> device
    void write(int layer, int pos, const Tensor& k, const Tensor& v);
    // device -> device
    void writeDevice(int layer, int pos, const CudaTensor& k, const CudaTensor& v);
    // device -> device，直接传 device 指针（k/v 形状 [n_kv_heads, head_dim] 连续）
    void writeDeviceRaw(int layer, int pos, const void* k, const void* v);

    // device -> host
    Tensor readKey(int layer, int pos) const;
    // device -> host
    Tensor readValue(int layer, int pos) const;
    // device -> host
    Tensor readKeyHead(int layer, int pos, int kv_head) const;
    // device -> host
    Tensor readValueHead(int layer, int pos, int kv_head) const;

    // keys 的 device 指针
    const void* keysData() const;
    // values 的 device 指针
    const void* valuesData() const;

    bool empty() const;
    size_t bytes() const;

    int nLayers() const { return n_layers_; }

    int maxSeqLen() const { return max_seq_len_; }

    int nKvHeads() const { return n_kv_heads_; }

    int headDim() const { return head_dim_; }

    int deviceId() const { return device_id_; }

private:
    void validateIndices(int layer, int pos) const;
    void validateHeadIndex(int kv_head) const;
    void validateWriteTensors(const Tensor& k, const Tensor& v) const;
    // (layer, pos) 的起始偏移
    size_t slotOffsetBytes(int layer, int pos) const;
    // (layer, pos, kv_head) 的起始偏移
    size_t headOffsetBytes(int layer, int pos, int kv_head) const;

    int n_layers_ = 0;
    int max_seq_len_ = 0;
    int n_kv_heads_ = 0;
    int head_dim_ = 0;
    int device_id_ = 0;
    CudaDeviceBuffer keys_;
    CudaDeviceBuffer values_;
};
}  // namespace mllama