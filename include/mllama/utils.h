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
}  // namespace detail
}  // namespace mllama