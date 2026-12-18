#include "mllama/utils.h"

namespace mllama {
namespace detail {
size_t checkedNumel(const std::vector<int>& shape, const char* caller) {
    if (shape.empty()) {
        return 0;
    }
    size_t total = 1;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        int dim = shape[axis];
        if (dim <= 0) {
            throw std::runtime_error(std::string(caller) + ": dimension at axis " + std::to_string(axis) +
                                     " must be positive, got " + std::to_string(dim));
        }
        size_t dim_size = static_cast<size_t>(dim);
        if (total > std::numeric_limits<size_t>::max() / dim_size) {
            throw std::runtime_error(std::string(caller) + ": shape element count overflow");
        }
        total *= dim_size;
    }
    return total;
}

std::string shapeToString(const std::vector<int>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

#ifdef MLLAMA_WITH_CUDA
void checkCudaError(cudaError_t err, const char* expr) {
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA quant error in " + std::string(expr) + ": " + cudaGetErrorString(err));
    }
}
void checkLastKernel(const char* name) {
  checkCudaError(cudaGetLastError(), name);
}
#endif

}  // namespace detail
}  // namespace mllama