#pragma once
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mllama {
namespace detail {
// 检查shape是否合法，总大小是否溢出，并返回总维数
size_t checkedNumel(const std::vector<int>& shape, const char* caller);
// 将shape转成string，方便日志排查
std::string shapeToString(const std::vector<int>& shape);
// 抛 cuda 未编译异常
std::runtime_error cudaNotBuiltError();

template <typename T>
T ceilSize(T total, T base) {
    if (base == 0) {
        return 0;
    }
    return static_cast<size_t>((total + base - 1) / base);
}

#ifdef MLLAMA_WITH_CUDA
#include <cuda_runtime_api.h>
void checkCudaError(cudaError_t err, const char* expr);
void checkLastKernel(const char* name);
constexpr unsigned int kThreadsPerBlock = 256;
#endif

}  // namespace detail

}  // namespace mllama