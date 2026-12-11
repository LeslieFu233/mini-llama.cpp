#include "mllama/quant.h"
#include "mllama/utils.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "mllama/quantized_tensor.h"

namespace fp16 {}  // namespace fp16

namespace mllama {
namespace detail {
// C++17 替代 std::bit_cast：memcpy 转位模式，编译器会优化成直接寄存器移动
inline uint32_t floatToBits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}
inline float bitsToFloat(uint32_t b) {
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

float halfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;

    if (exp == 0) {
        if (man == 0) {
            return bitsToFloat(sign);  // ±0
        }
        // 非规格化数：手动规格化，左移尾数直到隐含位顶出
        exp = 127 - 15 + 1;
        while (!(man & 0x400)) {
            man <<= 1;
            exp--;
        }
        man &= 0x3FF;
        return bitsToFloat(sign | (exp << 23) | (man << 13));
    }

    if (exp == 0x1F) {
        // Inf / NaN
        return bitsToFloat(sign | 0x7F800000u | (man << 13));
    }

    // 规格化数：指数 +112（偏移差 127-15），尾数左移对齐 23 位
    return bitsToFloat(sign | ((exp + 112) << 23) | (man << 13));
}
uint16_t floatToHalf(float f) {
    uint32_t x = floatToBits(f);
    uint32_t sign = (x >> 16) & 0x8000;
    uint32_t exp = (x >> 23) & 0xFF;  // 先用原始指数判断 Inf/NaN
    uint32_t man = x & 0x7FFFFF;

    if (exp == 0xFF) {
        // Inf / NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0));
    }

    // 调整指数偏移：fp16 偏移 15，差 127-15=112
    int32_t e = static_cast<int32_t>(exp) - 112;

    // 上溢：饱和成 Inf
    if (e >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // 下溢
    if (e <= 0) {
        if (e < -10) {
            return static_cast<uint16_t>(sign);  // 太小，归零
        }
        // 非规格化数：补隐含位后右移
        man |= 0x800000;
        uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t round = (man >> (shift - 1)) & 1;
        uint32_t m = (man >> shift) + round;
        return static_cast<uint16_t>(sign | m);
    }

    // 规格化数：尾数 23→10 位，舍入到最近、一半时向偶数
    // rem 是被丢弃的低 13 位：bit12(0x1000) 是舍入位，低 12 位是粘性位
    uint32_t m = man >> 13;
    const uint32_t rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (m & 1u) == 1u)) {
        ++m;
        if (m == 0x400) {  // 尾数进位溢出
            m = 0;
            ++e;
            if (e >= 0x1F) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | m);
}

}  // namespace detail

std::vector<BlockQ80> quantizeToQ80(const Tensor& src) {
    if (src.totalShapeNum() == 0) {
        return {};
    }
    int row_size = src.dimsNum() >= 2 ? src.shape.back() : static_cast<int>(src.totalShapeNum());
    int n_rows = src.dimsNum() >= 2 ? static_cast<int>(src.totalShapeNum()) / row_size : 1;
    int row_blocks = (row_size + kQ80BlockSize - 1) / kQ80BlockSize;
    size_t total_blocks = static_cast<size_t>(n_rows) * row_blocks;
    std::vector<BlockQ80> blocks;
    blocks.reserve(total_blocks);
    for (int row = 0; row < n_rows; row++) {
        int row_offset = row * row_size;
        for (int rb = 0; rb < row_blocks; rb++) {
            int base = row_offset + rb * kQ80BlockSize;
            int block_end = std::min(base + kQ80BlockSize, row_offset + row_size);
            int block_len = block_end - base;
            float max_abs = 0.0f;
            for (int k = base; k < block_end; k++) {
                float abs_val = std::abs(src.data[k]);
                max_abs = std::max(max_abs, abs_val);
            }
            BlockQ80 block;
            std::memset(&block, 0, sizeof(block));
            if (max_abs > 0.0f) {
                float block_d = max_abs / 127.0f;
                block.d = detail::floatToHalf(block_d);
                float stored_d = detail::halfToFloat(block.d);
                float id = stored_d == 0.0f ? 0.0f : 1.0f / stored_d;
                for (int i = 0; i < block_len; i++) {
                    float q = src.data[base + i];
                    int iq = static_cast<int>(std::round(q * id));
                    iq = std::max(-127, iq);
                    iq = std::min(127, iq);
                    block.qs[i] = static_cast<int8_t>(iq);
                }
            }
            // 如果都是0.0f，不用动
            // 填充剩下的位置
            for (int i = block_len; i < kQ80BlockSize; ++i) {
                block.qs[i] = 0;
            }
            blocks.push_back(block);
        }
    }
    return blocks;
}
void getBlockSizeFromQ80(const QuantizedTensor& q, int& row_size, int& n_rows, int& row_blocks) {
    size_t total = detail::checkedNumel(q.shape, "DequantizeFromQ80");

    // row_size是gguf shape的最内维
    row_size = q.shape.size() >= 2 ? q.shape.back() : static_cast<int>(total);
    // gguf shape 外维总维度
    n_rows = q.shape.size() >= 2 ? static_cast<int>(total) / row_size : 1;
    // 量化块不能跨行，这里计算的是最内维的块数
    row_blocks = (row_size + kQ80BlockSize - 1) / kQ80BlockSize;
    // 总块数应该是外维总维度*内维块数
    size_t expected_blocks = static_cast<size_t>(n_rows) * row_blocks;
    if (q.q8_0_data.size() != expected_blocks) {
        throw std::runtime_error("DequantizeFromQ80: block count mismatch: expected " +
                                 std::to_string(expected_blocks) + ", got " + std::to_string(q.q8_0_data.size()));
    }
}
Tensor dequantizeFromQ80(const std::vector<BlockQ80>& blocks, const std::vector<int>& shape) {
    size_t total = detail::checkedNumel(shape, "DequantizeFromQ80");

    // row_size是gguf shape的最内维
    int row_size = shape.size() >= 2 ? shape.back() : static_cast<int>(total);
    // gguf shape 外维总维度
    int n_rows = shape.size() >= 2 ? static_cast<int>(total) / row_size : 1;
    // 量化块不能跨行，这里计算的是最内维的块数
    int row_blocks = (row_size + kQ80BlockSize - 1) / kQ80BlockSize;
    // 总块数应该是外维总维度*内维块数
    size_t expected_blocks = static_cast<size_t>(n_rows) * row_blocks;
    if (blocks.size() != expected_blocks) {
        throw std::runtime_error("DequantizeFromQ80: block count mismatch: expected " +
                                 std::to_string(expected_blocks) + ", got " + std::to_string(blocks.size()));
    }

    Tensor dst(shape, 0.0f);
    size_t block_idx = 0;
    for (int row = 0; row < n_rows; ++row) {
        int row_offset = row * row_size;
        for (int rb = 0; rb < row_blocks; ++rb) {
            int base = row_offset + rb * kQ80BlockSize;
            int k_end = std::min(base + kQ80BlockSize, row_offset + row_size);
            const BlockQ80& block = blocks[block_idx++];
            float d = detail::halfToFloat(block.d);
            for (int k = base; k < k_end; ++k) {
                dst.data[k] = d * static_cast<float>(block.qs[k - base]);
            }
        }
    }

    return dst;
}
}  // namespace mllama