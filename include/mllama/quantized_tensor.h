#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mllama/tensor.h"
#include "mllama/utils.h"
namespace mllama {
enum class QuantType {
    kF32,
    kQ80,
    kQ40,
    kQ41,
};

// ---------------------------------------------------------------------------
// Q8_0 block layout (ggml / llama.cpp compatible)
// Each block covers 32 elements.
// ---------------------------------------------------------------------------
constexpr int kQ80BlockSize = 32;
#define Q80_BLOCK_SIZE_BIT (5)
#define Q80_BLOCK_SIZE_MASK (31)
struct BlockQ80 {
    uint16_t d;     // FP16 delta (scale)
    int8_t qs[32];  // quantized values
};
static_assert(sizeof(BlockQ80) == sizeof(uint16_t) + kQ80BlockSize, "wrong Q8_0 block size");

// ---------------------------------------------------------------------------
// Q4_0 block layout (ggml / llama.cpp compatible)
// Each block covers 32 elements, packed into 16 bytes.
// ---------------------------------------------------------------------------
constexpr int kQ40BlockSize = 32;

// 每个块含有32个4-bit value，反量化过程为 q-8
struct BlockQ40 {
    uint16_t d;      // FP16 delta (scale)
    uint8_t qs[16];  // 32 x 4-bit values, packed (2 per byte)
};

static_assert(sizeof(BlockQ40) == sizeof(uint16_t) + kQ40BlockSize / 2, "wrong Q4_0 block size");

// ---------------------------------------------------------------------------
// Q4_1 block layout (ggml / llama.cpp compatible)
// Each block covers 32 elements, packed into 16 bytes.
// Value formula: x = d * q + m, q in [0, 15].
// ---------------------------------------------------------------------------
constexpr int kQ41BlockSize = 32;

struct BlockQ41 {
    uint16_t d;      // FP16 delta (scale)
    uint16_t m;      // FP16 minimum/offset
    uint8_t qs[16];  // 32 x 4-bit values, packed (2 per byte)
};

static_assert(sizeof(BlockQ41) == sizeof(uint16_t) * 2 + kQ41BlockSize / 2, "wrong Q4_1 block size");

struct QuantizedTensor {
    QuantType type = QuantType::kF32;
    std::vector<int> shape;

    // Valid when type == F32
    std::vector<float> f32_data;

    // Valid when type == Q8_0
    std::vector<BlockQ80> q8_0_data;

    // Valid when type == Q4_0
    std::vector<BlockQ40> q4_0_data;

    // Valid when type == Q4_1
    std::vector<BlockQ41> q4_1_data;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    // shape的总维数，代表的是数据的总大小，而非块数
    size_t numElements() const {
        size_t n = 1;
        for (int d : shape) {
            n *= static_cast<size_t>(d);
        }
        return n;
    }
    // blocks数量，如果是f32则直接返回元素数量，本质是检查data size
    size_t numBlocks() const {
        switch (type) {
            case QuantType::kF32:
                return f32_data.size();
            case QuantType::kQ80:
                return q8_0_data.size();
            case QuantType::kQ40:
                return q4_0_data.size();
            case QuantType::kQ41:
                return q4_1_data.size();
        }
        return 0;
    }
    size_t numBytes() const {
        switch (type) {
            case QuantType::kF32:
                return f32_data.size();
            case QuantType::kQ80:
                return q8_0_data.size() * sizeof(BlockQ80);
            case QuantType::kQ40:
                return q4_0_data.size() * sizeof(BlockQ40);
            case QuantType::kQ41:
                return q4_1_data.size() * sizeof(BlockQ41);
        }
        return 0;
    }
    // shape自身的维度
    int numDims() const { return static_cast<int>(shape.size()); }
    int blockSize() const {
        switch (type) {
            case QuantType::kF32:
                return 1;
            case QuantType::kQ80:
                return kQ80BlockSize;
            case QuantType::kQ40:
                return kQ40BlockSize;
            case QuantType::kQ41:
                return kQ41BlockSize;
        }
        return 0;
    }
    void assertDataShape(const char* caller) const {
        // 先检查data是否为空
        if (numBlocks() == 0) {
            throw std::runtime_error("CUDA weight upload: empty data for " + std::string(caller));
        }
        if (type == QuantType::kF32) {
            if (numBlocks() != numElements()) {
                throw std::runtime_error("CUDA weight upload: data size mismatch for " + std::string(caller) +
                                         ", expected " + std::to_string(numElements()) + ", got " +
                                         std::to_string(numBlocks()));
            }
        } else {
            if (numDims() != 2) {
                throw std::runtime_error("CUDA weight upload: expected 2D Q4_1 weight for " + std::string(caller));
            }
            const int kOutFeatures = shape[0];
            const int kInFeatures = shape[1];
            const int kBlocksPerRow = detail::ceilSize(kInFeatures, blockSize());
            const size_t kExpectedBlocks = static_cast<size_t>(kOutFeatures) * kBlocksPerRow;
            if (numBlocks() != kExpectedBlocks) {
                throw std::runtime_error("CUDA weight upload: block count mismatch for " + std::string(caller) +
                                         ", expected " + std::to_string(kExpectedBlocks) + ", got " +
                                         std::to_string(numBlocks()));
            }
        }
    }
    const void* getDataPtr() const{
        switch (type) {
            case QuantType::kF32:
                return f32_data.data();
            case QuantType::kQ80:
                return q8_0_data.data();
            case QuantType::kQ40:
                return q4_0_data.data();
            case QuantType::kQ41:
                return q4_1_data.data();
        }
        return nullptr;
    }
    std::string shapeStringShort() const { return detail::shapeToString(shape); }
    void assertShape(const std::vector<int>& expected, const char* caller) const {
        if (shape != expected) {
            throw std::runtime_error(std::string(caller) + ": shape mismatch, expected " +
                                     QuantizedTensor{QuantType::kF32, expected}.shapeStringShort() + ", got " +
                                     shapeStringShort());
        }
    }
};

// Convert a QuantizedTensor (type==F32) to a plain Tensor.
Tensor toTensor(const QuantizedTensor& q);

// Convert a plain Tensor to a QuantizedTensor (type==F32).
QuantizedTensor toQuantizedTensor(const Tensor& t);

}  // namespace mllama