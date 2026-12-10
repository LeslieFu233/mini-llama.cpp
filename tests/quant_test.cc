// tests/quant_test.cc —— Q8_0 量化（mllama/quant.h、src/quant.cc）的 gtest 用例。
//
// 三个重点轴（按任务要求）：
//   1. 量化/反量化转换正确性：quantizeToQ80 -> dequantizeFromQ80 的往返保真；
//   2. 尺寸边界：空/1 元素/整块 32/非整块 31、33、100/多维分行/块数校验；
//   3. 计算精度：逐元素误差界、无系统性偏置、fp16 标度转换精度、
//      退化标度（下溢/上溢）的正确行为。
//
// 精度契约（Q8_0 标准定义）：
//   q = round(x / d)，d = max|x| / 127，反量化 y = d * q
//   => 逐元素 |y - x| <= stored_d / 2（stored_d 是 d 经 fp16 存取后的值，
//      量化与反量化共用同一个 stored_d，因此 fp16 舍入不额外贡献误差）；
//   截断（而非舍入）会让误差上界劣化到 ~stored_d 且产生向零偏置 —— 用例 6/7 会
//   把这两种劣化钉出来。
//
// 运行：ctest --test-dir build -R Quant --output-on-failure

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/quant.h"

namespace mllama {
namespace {

Tensor makeTensor(const std::vector<int>& shape, std::vector<float> values) {
    Tensor t(shape);
    if (values.size() != t.data.size()) {
        throw std::logic_error("makeTensor: value count does not match shape");
    }
    t.data = std::move(values);
    return t;
}

// 确定性图案值：((i*37)%23 - 11) * scale，覆盖正负、大小混合，免随机数
float patternValue(size_t i, float scale) {
    return static_cast<float>(static_cast<int>(i * 37 % 23) - 11) * scale;
}

// 块内真实存储的尺度（fp16 解码）
float storedScale(const BlockQ80& block) {
    return detail::halfToFloat(block.d);
}

// ==================== fp16 转换精度（quantize 的标度存储基础） ====================

TEST(QuantHalfTest, HalfRoundTripIsBitExact) {
    // 对全部 65536 个 fp16 位模式：float -> half 必须还原出原位模式
    // （NaN 载荷允许被规范化，跳过）
    int mismatches = 0;
    uint16_t first_bad = 0;
    for (uint32_t h = 0; h < 0x10000; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const bool is_nan = ((bits >> 10) & 0x1F) == 0x1F && (bits & 0x3FF) != 0;
        if (is_nan) {
            continue;
        }
        const uint16_t rt = detail::floatToHalf(detail::halfToFloat(bits));
        if (rt != bits) {
            if (mismatches == 0) {
                first_bad = bits;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "首个不一致的 fp16 位模式: 0x" << std::hex << first_bad;
}

TEST(QuantHalfTest, HalfKnownValues) {
    EXPECT_FLOAT_EQ(detail::halfToFloat(0x3C00), 1.0f);
    EXPECT_FLOAT_EQ(detail::halfToFloat(0x3800), 0.5f);
    EXPECT_FLOAT_EQ(detail::halfToFloat(0xC000), -2.0f);
    EXPECT_FLOAT_EQ(detail::halfToFloat(0x7BFF), 65504.0f);               // fp16 最大
    EXPECT_FLOAT_EQ(detail::halfToFloat(0x0400), std::ldexp(1.0f, -14));  // 最小正规 2^-14
    EXPECT_FLOAT_EQ(detail::halfToFloat(0x0001), std::ldexp(1.0f, -24));  // 最小非正规 2^-24
    EXPECT_EQ(detail::floatToHalf(1.0f), 0x3C00);
    EXPECT_EQ(detail::floatToHalf(0.5f), 0x3800);
    EXPECT_EQ(detail::floatToHalf(-2.0f), 0xC000);
}

TEST(QuantHalfTest, HalfPreservesSpecials) {
    EXPECT_EQ(detail::floatToHalf(0.0f), 0x0000);
    EXPECT_EQ(detail::floatToHalf(-0.0f), 0x8000);  // 保号
    EXPECT_EQ(detail::floatToHalf(std::numeric_limits<float>::infinity()), 0x7C00);
    EXPECT_EQ(detail::floatToHalf(-std::numeric_limits<float>::infinity()), 0xFC00);
    const uint16_t nan_bits = detail::floatToHalf(std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(nan_bits & 0x7C00, 0x7C00);  // NaN 编码为 NaN
    EXPECT_NE(nan_bits & 0x3FF, 0);
}

TEST(QuantHalfTest, FloatToHalfSaturatesToInfinity) {
    EXPECT_EQ(detail::floatToHalf(1e30f), 0x7C00);  // 上溢饱和
    EXPECT_EQ(detail::floatToHalf(-1e30f), 0xFC00);
    EXPECT_EQ(detail::floatToHalf(65504.0f), 0x7BFF);  // 边界内
}

TEST(QuantHalfTest, FloatToHalfUnderflowToZero) {
    EXPECT_EQ(detail::floatToHalf(1e-9f), 0x0000);  // 远小于最小非正规 -> 归零
    EXPECT_EQ(detail::floatToHalf(-1e-9f), 0x8000);
}

// ==================== 量化/反量化往返正确性与精度 ====================

TEST(QuantRoundTripTest, RoundTripErrorWithinHalfStep) {
    // 核心精度契约：q=round(x/d) => |dequant - orig| <= stored_d/2
    const int n = 256;
    std::vector<float> values(n);
    for (int i = 0; i < n; ++i) {
        values[i] = patternValue(i, 0.08f);
    }
    const Tensor t = makeTensor({n}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 8U);  // 256/32
    const Tensor out = dequantizeFromQ80(blocks, t.shape);

    for (int i = 0; i < n; ++i) {
        const float d = storedScale(blocks[static_cast<size_t>(i) / 32]);
        EXPECT_NEAR(out.data[i], values[i], d * 0.5005f + 1e-6f) << "i=" << i;
    }
}

TEST(QuantRoundTripTest, QuantizationHasNoSystematicBias) {
    // 向零截断会给正值带来 ~ -d/2 的系统性偏置；舍入则均值应接近 0
    std::vector<float> values(32);
    for (int i = 0; i < 32; ++i) {
        values[i] = 0.1f + 0.02f * static_cast<float>(i);  // [0.1, 0.72] 全正
    }
    const Tensor t = makeTensor({32}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    const Tensor out = dequantizeFromQ80(blocks, t.shape);

    double err_sum = 0.0;
    for (int i = 0; i < 32; ++i) {
        err_sum += static_cast<double>(out.data[i]) - values[i];
    }
    const double d = storedScale(blocks[0]);
    EXPECT_NEAR(err_sum / 32.0, 0.0, 0.15 * d) << "量化存在系统性偏置";
}

TEST(QuantRoundTripTest, MaxAbsElementMapsToFullScale) {
    std::vector<float> values(32, 0.1f);
    values[3] = 1.0f;
    values[20] = -1.0f;
    const Tensor t = makeTensor({32}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    EXPECT_EQ(blocks[0].qs[3], 127);
    EXPECT_EQ(blocks[0].qs[20], -127);
}

TEST(QuantRoundTripTest, ExactlyRepresentableValuesRoundTripExactly) {
    // 值取 k/128（k=96..127）：max_abs=127/128 => d=2^-7（fp16 精确），
    // x/d = k 为整数 -> 量化无损，反量化必须逐位还原
    std::vector<float> values(32);
    for (int i = 0; i < 32; ++i) {
        values[i] = static_cast<float>(96 + i) / 128.0f;
    }
    const Tensor t = makeTensor({32}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    const Tensor out = dequantizeFromQ80(blocks, t.shape);
    EXPECT_EQ(out.data, t.data) << "精确可表示的值必须无损";
}

TEST(QuantRoundTripTest, NegativeValuesQuantizeSymmetrically) {
    // q(-x) == -q(x)（非钳位位置），对称性是舍入/截断都应满足的性质
    std::vector<float> pos(32);
    std::vector<float> neg(32);
    for (int i = 0; i < 32; ++i) {
        pos[i] = 0.05f + 0.03f * static_cast<float>(i);  // (0.05, 0.98)
        neg[i] = -pos[i];
    }
    const std::vector<BlockQ80> pb = quantizeToQ80(makeTensor({32}, pos));
    const std::vector<BlockQ80> nb = quantizeToQ80(makeTensor({32}, neg));
    ASSERT_EQ(pb.size(), 1U);
    ASSERT_EQ(nb.size(), 1U);
    for (int i = 0; i < 32; ++i) {
        EXPECT_EQ(nb[0].qs[i], static_cast<int8_t>(-pb[0].qs[i])) << "i=" << i;
    }
}

TEST(QuantRoundTripTest, ZeroBlockStaysZero) {
    const Tensor t = makeTensor({32}, std::vector<float>(32, 0.0f));

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    EXPECT_EQ(blocks[0].d, 0);  // 全零块标度为 0
    for (int q : blocks[0].qs) {
        EXPECT_EQ(q, 0);
    }
    EXPECT_EQ(dequantizeFromQ80(blocks, t.shape).data, t.data);
}

// ==================== 尺寸边界与布局 ====================

TEST(QuantSizeTest, EmptyTensorRoundTrips) {
    const Tensor empty;
    const std::vector<BlockQ80> blocks = quantizeToQ80(empty);
    EXPECT_TRUE(blocks.empty());
    // 往返必须闭合：空张量量化后应能反量化回空张量
    const Tensor out = dequantizeFromQ80(blocks, empty.shape);
    EXPECT_EQ(out.data.size(), 0U);
}

TEST(QuantSizeTest, SingleElementUsesOneBlock) {
    const Tensor t = makeTensor({1}, {0.25f});
    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    // 量化固有损失：d = 0.25/127 无法被 fp16 精确表示，断言 d/2 精度界即可
    //（逐位相等只对 fp16 可精确表示的 scale 成立，见 ExactlyRepresentable 用例）
    const float d = storedScale(blocks[0]);
    EXPECT_NEAR(dequantizeFromQ80(blocks, t.shape).at1(0), 0.25f, d * 0.5005f + 1e-6f);
}

TEST(QuantSizeTest, ExactlyOneBlockOf32) {
    std::vector<float> values(32);
    for (int i = 0; i < 32; ++i) {
        values[i] = patternValue(i, 0.01f);
    }
    const Tensor t = makeTensor({32}, values);
    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    const Tensor out = dequantizeFromQ80(blocks, t.shape);
    EXPECT_EQ(out.data.size(), 32U);
}

TEST(QuantSizeTest, PartialBlocksPadWithZeroCodes) {
    // 33 元素 = 2 块：尾块只有 1 个有效值，其余 31 个位置必须补 0 码
    std::vector<float> values(33);
    for (int i = 0; i < 33; ++i) {
        values[i] = patternValue(i, 0.01f);
    }
    const Tensor t = makeTensor({33}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 2U);
    for (int i = 1; i < 32; ++i) {
        EXPECT_EQ(blocks[1].qs[i], 0) << "尾块填充位置必须为 0, i=" << i;
    }
    const Tensor out = dequantizeFromQ80(blocks, t.shape);
    for (int i = 0; i < 33; ++i) {
        const float d = storedScale(blocks[static_cast<size_t>(i) / 32]);
        EXPECT_NEAR(out.data[i], values[i], d * 0.5005f + 1e-6f) << "i=" << i;
    }
}

TEST(QuantSizeTest, HundredElementsUseFourBlocks) {
    std::vector<float> values(100);
    for (int i = 0; i < 100; ++i) {
        values[i] = patternValue(i, 0.01f);
    }
    const Tensor t = makeTensor({100}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 4U);  // ceil(100/32)
    const Tensor out = dequantizeFromQ80(blocks, t.shape);
    EXPECT_EQ(out.data.size(), 100U);
}

TEST(QuantSizeTest, MultiDimRowsNeverShareBlocks) {
    // shape {2,3,33}：6 行 x ceil(33/32)=2 块 = 12 块；量化块不得跨行
    const int n = 2 * 3 * 33;
    std::vector<float> values(n);
    for (int i = 0; i < n; ++i) {
        values[i] = patternValue(i, 0.02f);
    }
    const Tensor t = makeTensor({2, 3, 33}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 12U);
    const Tensor out = dequantizeFromQ80(blocks, t.shape);
    for (int i = 0; i < n; ++i) {
        const float d = storedScale(blocks[static_cast<size_t>(i / 33) * 2 + (i % 33) / 32]);
        EXPECT_NEAR(out.data[i], values[i], d * 0.5005f + 1e-6f) << "i=" << i;
    }
}

TEST(QuantSizeTest, GetBlockSizeMatchesLayout) {
    QuantizedTensor q;
    q.type = QuantType::kQ80;
    q.shape = {2, 3, 33};
    std::vector<float> values(2 * 3 * 33, 0.5f);
    q.q8_0_data = quantizeToQ80(makeTensor(q.shape, values));

    int row_size = 0;
    int n_rows = 0;
    int row_blocks = 0;
    getBlockSizeFromQ80(q, row_size, n_rows, row_blocks);
    EXPECT_EQ(row_size, 33);
    EXPECT_EQ(n_rows, 6);
    EXPECT_EQ(row_blocks, 2);
}

TEST(QuantSizeTest, BlockCountMismatchThrows) {
    std::vector<float> values(33, 0.5f);
    const Tensor t = makeTensor({33}, values);
    std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 2U);

    blocks.pop_back();
    EXPECT_THROW(dequantizeFromQ80(blocks, t.shape), std::runtime_error);
    blocks.push_back(BlockQ80{});
    blocks.push_back(BlockQ80{});
    EXPECT_THROW(dequantizeFromQ80(blocks, t.shape), std::runtime_error);
}

TEST(QuantSizeTest, InvalidShapeThrows) {
    const std::vector<BlockQ80> blocks(1);
    EXPECT_THROW(dequantizeFromQ80(blocks, {0}), std::runtime_error);
    EXPECT_THROW(dequantizeFromQ80(blocks, {-1, 3}), std::runtime_error);
}

// ==================== 退化标度与超范围（精度边界） ====================

TEST(QuantEdgeTest, TinyValuesZeroScaleProducesZeroCodes) {
    // max|x| ~3e-6 -> d ~2.4e-8 会在 fp16 下溢为 0：此时块只能表示 0，
    // 量化码必须全部为 0（除以 0 的路径是 UB，必须被挡住）
    const Tensor t = makeTensor({2}, {3e-6f, -2e-6f});

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    EXPECT_EQ(blocks[0].d, 0);
    for (int i = 0; i < 32; ++i) {
        EXPECT_EQ(blocks[0].qs[i], 0) << "零标度块的量化码必须为 0, i=" << i;
    }
}

TEST(QuantEdgeTest, SubnormalScaleBlockStillWorks) {
    // d ~7.9e-8 是 fp16 非正规数但非零：量化应正常工作且保持精度界
    std::vector<float> values(4, 1e-5f);
    values[1] = -1e-5f;
    values[3] = 5e-6f;
    const Tensor t = makeTensor({4}, values);

    const std::vector<BlockQ80> blocks = quantizeToQ80(t);
    ASSERT_EQ(blocks.size(), 1U);
    const float d = storedScale(blocks[0]);
    EXPECT_GT(d, 0.0f);
    const Tensor out = dequantizeFromQ80(blocks, t.shape);
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(out.data[i], values[i], d * 0.5005f + 1e-9f) << "i=" << i;
    }
}

TEST(QuantEdgeTest, HugeValuesFailExplicitlyOrStayBounded) {
    // max|x| ~1e30 -> d ~7.9e27 超出 fp16 表示范围：正确行为是显式报错，
    // 或者结果有限且相对误差有界；绝不允许静默产生 inf/NaN 或 UB
    const Tensor t = makeTensor({2}, {1e30f, -3e29f});
    std::vector<BlockQ80> blocks;
    Tensor out;
    try {
        blocks = quantizeToQ80(t);
        out = dequantizeFromQ80(blocks, t.shape);
    } catch (const std::exception&) {
        GTEST_SUCCEED() << "显式报错可接受";
        return;
    }
    ASSERT_EQ(out.data.size(), 2U);
    for (int i = 0; i < 2; ++i) {
        EXPECT_TRUE(std::isfinite(out.data[i])) << "反量化出现非有限值, i=" << i;
        EXPECT_NEAR(out.data[i], t.data[i], std::fabs(t.data[i]) * 0.02f) << "相对误差超界, i=" << i;
    }
}

}  // namespace
}  // namespace mllama
