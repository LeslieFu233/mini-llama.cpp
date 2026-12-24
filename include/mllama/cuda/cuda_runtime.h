#pragma once

#include <stdexcept>
#include <string>
namespace mllama {

struct CudaDeviceInfo {
    int id = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    size_t total_memory_bytes = 0;
    int driver_version = 0;
    int runtime_version = 0;
};

enum class CudaMemcpyKind {
    kHostToHost,
    kHostToDevice,
    kDeviceToHost,
    kDeviceToDevice,
};

// 以下函数开启stub防御编程，在cuda编译宏未开启的情况下运行会出错
bool cudaRuntimeBuilt();
int cudaDeviceCount();
void cudaSetDevice(int device_id);
CudaDeviceInfo cudaGetDeviceInfo(int device_id);
std::string cudaFormatDeviceInfo(const CudaDeviceInfo& info);

void* cudaMallocBytes(size_t bytes);
void cudaFreeBytes(void* ptr);
void cudaMemset(void* ptr, int val, size_t count);
void cudaMemcpyBytes(void* dst, const void* src, size_t bytes, CudaMemcpyKind kind);
// 抛 cuda 未编译异常
std::runtime_error cudaNotBuiltError();
class CudaDeviceBuffer {
public:
    CudaDeviceBuffer() = default;
    explicit CudaDeviceBuffer(size_t bytes, int device_id = 0);
    ~CudaDeviceBuffer();

    // 禁用拷贝构造和赋值
    CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;

    CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept;
    CudaDeviceBuffer& operator=(CudaDeviceBuffer&& other) noexcept;

    // 清除已管理 device 内存
    void reset();
    // 清除已管理 device 内存，并申请 bytes device 内存
    void reset(size_t bytes, int device_id = 0);
    // host -> device 内存复制
    void upload(const void* src, size_t bytes);
    // device -> host 内存复制
    void download(void* dst, size_t bytes) const;

    void* data() { return data_; }
    const void* data() const { return data_; }
    size_t bytes() const { return bytes_; }
    int deviceId() const { return device_id_; }
    bool empty() const { return data_ == nullptr; }

private:
    void releaseNoexcept() noexcept;
    void* data_ = nullptr; // device 内存指针
    size_t bytes_ = 0;
    int device_id_ = 0;
};

#ifdef MLLAMA_WITH_CUDA

namespace cuda {

#include <cuda_runtime_api.h>
void checkCuda(cudaError_t err, const char* module, const char* label);
void checkLastKernel(const char* name);
size_t checkMul(size_t a, size_t b, const char* module, const char* label);

template <typename T>
void checkPositive(T value, const char* module, const char* label)
{
    if (value <= 0) {
        throw std::runtime_error(std::string(module) + ": " + label + " must be positive");
    }
}
}

#ifndef CEIL
#define CEIL(a, b) ((a + b - 1) / (b))
#endif

#endif
}  // namespace mllama