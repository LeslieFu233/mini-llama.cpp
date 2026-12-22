#include "mllama/cuda/cuda_runtime.h"

#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mllama/utils.h"

namespace mllama {

#ifdef MLLAMA_WITH_CUDA
namespace cuda {

void checkCuda(cudaError_t err, const char* module, const char* label)
{
    if (err != cudaSuccess) {
        throw std::runtime_error(
            "CUDA error in " + std::string(module) + " 's " + std::string(label) + ": " + cudaGetErrorString(err));
    }
}

void checkLastKernel(const char* name)
{
    checkCuda(cudaGetLastError(), "runtime", name);
}

size_t checkMul(size_t a, size_t b, const char* module, const char* label)
{
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::runtime_error(module + std::string(": size overflow for ") + label);
    }
    return a * b;
}
}  // namespace cuda
#endif

namespace detail {
#ifdef MLLAMA_WITH_CUDA
cuda::cudaMemcpyKind toCudaMemcpyKind(CudaMemcpyKind kind)
{
    switch (kind) {
        case CudaMemcpyKind::kHostToHost:
            return cuda::cudaMemcpyHostToHost;
        case CudaMemcpyKind::kHostToDevice:
            return cuda::cudaMemcpyHostToDevice;
        case CudaMemcpyKind::kDeviceToHost:
            return cuda::cudaMemcpyDeviceToHost;
        case CudaMemcpyKind::kDeviceToDevice:
            return cuda::cudaMemcpyDeviceToDevice;
    }
    throw std::runtime_error("unknown CUDA memcpy kind");
}
#endif
}  // namespace detail

std::runtime_error cudaNotBuiltError()
{
    return std::runtime_error("CUDA was not built. Reconfigure with -DMLLAMA_CUDA=ON on a NVIDIA CUDA machine.");
}

bool cudaRuntimeBuilt()
{
#ifdef MLLAMA_WITH_CUDA
    return true;
#else
    return false;
#endif
}

int cudaDeviceCount()
{
#ifndef MLLAMA_WITH_CUDA
    throw cudaNotBuiltError();
#else
    int count = 0;
    cuda::checkCuda(cuda::cudaGetDeviceCount(&count), "runtime", "cudaGetDeviceCount");
    return count;
#endif
}

void cudaSetDevice(int device_id)
{
#ifndef MLLAMA_WITH_CUDA
    (void)device_id;
    throw cudaNotBuiltError();
#else
    cuda::checkCuda(cuda::cudaSetDevice(device_id), "runtime", "cudaSetDevice");
#endif
}

CudaDeviceInfo cudaGetDeviceInfo(int device_id)
{
#ifndef MLLAMA_WITH_CUDA
    (void)device_id;
    throw cudaNotBuiltError();
#else
    int count = cudaDeviceCount();
    if (device_id < 0 || device_id >= count) {
        throw std::runtime_error(
            "CUDA device " + std::to_string(device_id) + " is not available; detected " + std::to_string(count) +
            " device(s)");
    }

    cuda::cudaDeviceProp prop{};
    cuda::checkCuda(cudaGetDeviceProperties(&prop, device_id), "runtime", "cudaGetDeviceProperties");

    CudaDeviceInfo info;
    info.id = device_id;
    info.name = prop.name;
    info.compute_major = prop.major;
    info.compute_minor = prop.minor;
    info.total_memory_bytes = prop.totalGlobalMem;
    cuda::checkCuda(cuda::cudaDriverGetVersion(&info.driver_version), "runtime", "cudaDriverGetVersion");
    cuda::checkCuda(cuda::cudaRuntimeGetVersion(&info.runtime_version), "runtime", "cudaRuntimeGetVersion");
    return info;
#endif
}

std::string cudaFormatDeviceInfo(const CudaDeviceInfo& info)
{
    double total_gb = static_cast<double>(info.total_memory_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::ostringstream out;
    // clang-format off
    out << "device " << info.id << ": " << info.name 
        << ", compute capability " << info.compute_major << "." << info.compute_minor 
        << ", total memory " << total_gb << " GB"
        << ", cuda runtime " << info.runtime_version 
        << ", driver " << info.driver_version;
    // clang-format on
    return out.str();
}

void* cudaMallocBytes(size_t bytes)
{
#ifndef MLLAMA_WITH_CUDA
    (void)bytes;
    throw cudaNotBuiltError();
#else
    if (bytes == 0) {
        return nullptr;
    }
    void* ptr = nullptr;
    cuda::checkCuda(cuda::cudaMalloc(&ptr, bytes), "runtime", "cudaMalloc");
    return ptr;
#endif
}

void cudaFreeBytes(void* ptr)
{
#ifdef MLLAMA_WITH_CUDA
    if (ptr == nullptr) {
        return;
    }
    cuda::checkCuda(cuda::cudaFree(ptr), "runtime", "cudaFree");
#else
    (void)ptr;
    throw cudaNotBuiltError();
#endif
}

void cudaMemset(void* ptr, int val, size_t count){
#ifndef MLLAMA_WITH_CUDA
    (void)ptr;
    (void)val;
    (void)count;
    throw cudaNotBuiltError();
#else
    if (ptr == nullptr || count == 0) {
        return;
    }
    cuda::checkCuda(cuda::cudaMemset(ptr, val, count), "runtime", "cudaMemset");
#endif
}

void cudaMemcpyBytes(void* dst, const void* src, size_t bytes, CudaMemcpyKind kind)
{
#ifdef MLLAMA_WITH_CUDA
    if (bytes == 0) {
        return;
    }
    if (dst == nullptr || src == nullptr) {
        throw std::runtime_error("cudaMemcpy requires non-null src and dst for non-empty copies");
    }
    cuda::checkCuda(cudaMemcpy(dst, src, bytes, detail::toCudaMemcpyKind(kind)), "runtime", "cudaMemcpy");
#else
    (void)dst;
    (void)src;
    (void)bytes;
    (void)kind;
    throw cudaNotBuiltError();
#endif
}

// CudaDeviceBuffer
// 这里保存的是device指针
CudaDeviceBuffer::CudaDeviceBuffer(size_t bytes, int device_id)
{
    reset(bytes, device_id);
}

CudaDeviceBuffer::~CudaDeviceBuffer()
{
    releaseNoexcept();
}

CudaDeviceBuffer::CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept
    : data_(other.data_), bytes_(other.bytes_), device_id_(other.device_id_)
{
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.device_id_ = 0;
}

CudaDeviceBuffer& CudaDeviceBuffer::operator=(CudaDeviceBuffer&& other) noexcept
{
    if (this == &other) {
        return *this;
    }
    releaseNoexcept();
    data_ = other.data_;
    bytes_ = other.bytes_;
    device_id_ = other.device_id_;
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.device_id_ = 0;
    return *this;
}

void CudaDeviceBuffer::reset()
{
    if (data_ == nullptr) {
        return;
    }
    cudaSetDevice(device_id_);
    mllama::cudaFreeBytes(data_);
    data_ = nullptr;
    bytes_ = 0;
    device_id_ = 0;
}

void CudaDeviceBuffer::reset(size_t bytes, int device_id)
{
    reset();
    if (bytes == 0) {
        device_id_ = device_id;
        return;
    }
    cudaSetDevice(device_id);
    data_ = mllama::cudaMallocBytes(bytes);
    bytes_ = bytes;
    device_id_ = device_id;
}

void CudaDeviceBuffer::upload(const void* src, size_t bytes)
{
    if (bytes > bytes_) {
        throw std::runtime_error("CUDA upload exceeds device buffer size");
    }
    cudaSetDevice(device_id_);
    mllama::cudaMemcpyBytes(data_, src, bytes, CudaMemcpyKind::kHostToDevice);
}

void CudaDeviceBuffer::download(void* dst, size_t bytes) const
{
    if (bytes > bytes_) {
        throw std::runtime_error("CUDA download exceeds device buffer size");
    }
    cudaSetDevice(device_id_);
    cudaMemcpyBytes(dst, data_, bytes, CudaMemcpyKind::kDeviceToHost);
}

void CudaDeviceBuffer::releaseNoexcept() noexcept
{
    try {
        reset();
    } catch (...) {
    }
}

}  // namespace mllama