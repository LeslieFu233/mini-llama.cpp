#include "mllama/cuda/cuda_kv_cache.h"
#include <limits>

namespace mllama {
namespace detail {

void checkPositive(int value, const char* name)
{
    if (value <= 0) {
        throw std::runtime_error(std::string("CudaKvCache: ") + name + " must be positive");
    }
}

}  // namespace detail
CudaKvCache::CudaKvCache(int n_layers, int max_seq_len, int n_kv_heads, int head_dim, int device_id)
{
    reset(n_layers, max_seq_len, n_kv_heads, head_dim, device_id);
}

void CudaKvCache::reset()
{
    keys_.reset();
    values_.reset();
    n_layers_ = 0;
    max_seq_len_ = 0;
    n_kv_heads_ = 0;
    head_dim_ = 0;
    device_id_ = 0;
}

void CudaKvCache::reset(int n_layers, int max_seq_len, int n_kv_heads, int head_dim, int device_id)
{
#ifndef MLLAMA_WITH_CUDA
    (void)n_layers;
    (void)max_seq_len;
    (void)n_kv_heads;
    (void)head_dim;
    (void)device_id;
    throw cudaNotBuiltError();
#else
    detail::checkPositive(n_layers, "n_layers");
    detail::checkPositive(max_seq_len, "max_seq_len");
    detail::checkPositive(n_kv_heads, "n_kv_heads");
    detail::checkPositive(head_dim, "head_dim");
    size_t elements = static_cast<size_t>(n_layers);
    elements = cuda::checkMul(elements, static_cast<size_t>(max_seq_len), moduleName(), "layers * seq");
    elements = cuda::checkMul(elements, static_cast<size_t>(n_kv_heads), moduleName(), "layers * seq * heads");
    elements = cuda::checkMul(elements, static_cast<size_t>(head_dim), moduleName(), "layers * seq * heads * dim");
    size_t bytes_per_cache = cuda::checkMul(elements, sizeof(float), moduleName(), "cache bytes");
    reset();
    keys_.reset(bytes_per_cache, device_id);
    values_.reset(bytes_per_cache, device_id);
    n_layers_ = n_layers;
    max_seq_len_ = max_seq_len;
    n_kv_heads_ = n_kv_heads;
    head_dim_ = head_dim;
    device_id_ = device_id;
#endif
}

void CudaKvCache::clear()
{
#ifndef MLLAMA_WITH_CUDA
    throw cudaNotBuiltError();
#else
    if (empty()) {
        return;
    }
    cudaSetDevice(device_id_);
    cudaMemset(keys_.data(), 0, keys_.bytes());
    cudaMemset(values_.data(), 0, values_.bytes());
#endif
}

void CudaKvCache::write(int layer, int pos, const Tensor& k, const Tensor& v)
{
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    (void)k;
    (void)v;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    validateWriteTensors(k, v);
    size_t offset = slotOffsetBytes(layer, pos);
    size_t bytes_to_copy = k.totalShapeNum() * sizeof(float);
    char* key_dst = static_cast<char*>(keys_.data()) + offset;
    char* value_dst = static_cast<char*>(values_.data()) + offset;
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(key_dst, k.data.data(), bytes_to_copy, CudaMemcpyKind::kHostToDevice);
    cudaMemcpyBytes(value_dst, v.data.data(), bytes_to_copy, CudaMemcpyKind::kHostToDevice);
#endif
}

void CudaKvCache::writeDevice(int layer, int pos, const CudaTensor& k, const CudaTensor& v) {
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    (void)k;
    (void)v;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    if (k.deviceId() != device_id_ || v.deviceId() != device_id_) {
        throw std::runtime_error("CudaKvCache::WriteDevice tensor is on a different CUDA device");
    }
    const size_t expected = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    if (k.size() != expected || v.size() != expected) {
        throw std::out_of_range("CudaKvCache::WriteDevice tensor shape does not match cache shape");
    }
    writeDeviceRaw(layer, pos, k.data(), v.data());
#endif
}

void CudaKvCache::writeDeviceRaw(int layer, int pos, const void* k, const void* v) {
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    (void)k;
    (void)v;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    if (k == nullptr || v == nullptr) {
        throw std::runtime_error("CudaKvCache::WriteDeviceRaw pointer is null");
    }
    size_t offset = slotOffsetBytes(layer, pos);
    size_t bytes_to_copy = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_) * sizeof(float);
    char* key_dst = static_cast<char*>(keys_.data()) + offset;
    char* value_dst = static_cast<char*>(values_.data()) + offset;
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(key_dst, k, bytes_to_copy, CudaMemcpyKind::kDeviceToDevice);
    cudaMemcpyBytes(value_dst, v, bytes_to_copy, CudaMemcpyKind::kDeviceToDevice);
#endif
}

Tensor CudaKvCache::readKey(int layer, int pos) const {
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    Tensor out({n_kv_heads_, head_dim_}, 0.0f);
    const char* src = static_cast<const char*>(keys_.data()) + slotOffsetBytes(layer, pos);
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(out.data.data(), src, out.totalShapeNum() * sizeof(float), CudaMemcpyKind::kDeviceToHost);
    return out;
#endif
}

Tensor CudaKvCache::readValue(int layer, int pos) const{
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    Tensor out({n_kv_heads_, head_dim_}, 0.0f);
    const char* src = static_cast<const char*>(values_.data()) + slotOffsetBytes(layer, pos);
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(out.data.data(), src, out.totalShapeNum() * sizeof(float), CudaMemcpyKind::kDeviceToHost);
    return out;
#endif
}

Tensor CudaKvCache::readKeyHead(int layer, int pos, int kv_head) const{
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    (void)kv_head;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    validateHeadIndex(kv_head);
    Tensor out({head_dim_}, 0.0f);
    const char* src = static_cast<const char*>(keys_.data()) + headOffsetBytes(layer, pos, kv_head);
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(out.data.data(), src, out.totalShapeNum() * sizeof(float), CudaMemcpyKind::kDeviceToHost);
    return out;
#endif
}

Tensor CudaKvCache::readValueHead(int layer, int pos, int kv_head) const{
#ifndef MLLAMA_WITH_CUDA
    (void)layer;
    (void)pos;
    (void)kv_head;
    throw cudaNotBuiltError();
#else
    validateIndices(layer, pos);
    validateHeadIndex(kv_head);
    Tensor out({head_dim_}, 0.0f);
    const char* src = static_cast<const char*>(values_.data()) + headOffsetBytes(layer, pos, kv_head);
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(out.data.data(), src, out.totalShapeNum() * sizeof(float), CudaMemcpyKind::kDeviceToHost);
    return out;
#endif
}

const void* CudaKvCache::keysData() const {
  if (empty()) {
    throw std::runtime_error("CudaKvCache: cache is empty");
  }
  return keys_.data();
}

const void* CudaKvCache::valuesData() const {
  if (empty()) {
    throw std::runtime_error("CudaKvCache: cache is empty");
  }
  return values_.data();
}

bool CudaKvCache::empty() const {
    return keys_.empty() || values_.empty();
}

size_t CudaKvCache::bytes() const { 
    return keys_.bytes() + values_.bytes(); 
}

// validate funcs
void CudaKvCache::validateIndices(int layer, int pos) const {
    if (empty()) {
        throw std::runtime_error("CudaKvCache: cache is empty");
    }
    if (layer < 0 || layer >= n_layers_) {
        throw std::out_of_range("CudaKvCache layer out of range");
    }
    if (pos < 0 || pos >= max_seq_len_) {
        throw std::out_of_range("CudaKvCache position out of range");
    }
}

void CudaKvCache::validateHeadIndex(int kv_head) const {
    if (kv_head < 0 || kv_head >= n_kv_heads_) {
        throw std::out_of_range("CudaKvCache head out of range");
    }
}

void CudaKvCache::validateWriteTensors(const Tensor& k, const Tensor& v) const {
    if (k.dimsNum() != 2 || v.dimsNum() != 2 || k.shape != v.shape) {
        throw std::out_of_range("CudaKvCache::Write expected matching [n_kv_heads, head_dim] tensors");
    }
    if (k.shape[0] != n_kv_heads_ || k.shape[1] != head_dim_) {
        throw std::out_of_range("CudaKvCache::Write tensor shape does not match cache shape");
    }
}

size_t CudaKvCache::slotOffsetBytes(int layer, int pos) const {
    size_t slot = static_cast<size_t>(layer);
    slot = slot * static_cast<size_t>(max_seq_len_) + static_cast<size_t>(pos);
    slot = slot * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    return slot * sizeof(float);
}

size_t CudaKvCache::headOffsetBytes(int layer, int pos, int kv_head) const {
    size_t offset = slotOffsetBytes(layer, pos);
    offset += static_cast<size_t>(kv_head) * static_cast<size_t>(head_dim_) * sizeof(float);
    return offset;
}

}  // namespace mllama