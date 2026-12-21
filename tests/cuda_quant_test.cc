// tests/cuda_quant_test.cc —— CUDA Q8_0 矩阵乘（cuda_quant.h/.cc/.cu）的测试。
//
// 写测试的三步思路（也是本文件的结构）：
//   第 1 步：先写"参考实现"（文件底部 referenceQ80Linear）。它是标准答案，
//           故意写得直白、只用 CPU、与被测代码零共享——两边独立算出同样的
//           结果才能证明 GPU 实现是对的。
//   第 2 步：核心正确性 = GPU 输出 ≈ 参考实现。浮点比较要留容差：
//           GPU 的求和顺序（warp 规约）和 CPU 不同，结果只在数学上相等。
//   第 3 步：契约与错误路径（形状/块数/空指针/跨设备/stub），错误信息要断言
//           "内容"而不只是"抛了"——能区分错误来自哪一层校验。
//
// 运行环境：没有 GPU 时正向用例自动 GTEST_SKIP（并在消息里写明根因）；
// 校验类用例不碰硬件，任何环境都真实执行。
//
// 运行：ctest --test-dir build -R CudaQuant --output-on-failure

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/cuda/cuda_quant.h"
#include "mllama/cuda/cuda_runtime.h"
#include "mllama/ops.h"
#include "mllama/quant.h"

namespace mllama {
namespace {

// ==================== 测试辅助（夹具与环境） ====================

// 确定性图案值：免随机数，失败可复现。范围约 [-1.1, 1.1]。
float pattern(size_t i, unsigned seed) {
    return static_cast<float>(static_cast<int>((i * 37 + seed * 101) % 23) - 11) / 10.0f;
}

Tensor makePatterned(const std::vector<int>& shape, unsigned seed) {
    Tensor t(shape);
    for (size_t i = 0; i < t.data.size(); ++i) {
        t.data[i] = pattern(i, seed);
    }
    return t;
}

// 量化权重夹具：复用 CPU 的 quantizeToQ80 造 Q8_0 数据。
// （好习惯：用被测系统的"上游生产者"造夹具，比手搓字节块更贴近真实数据。）
std::vector<BlockQ80> makeQuantWeight(int out_features, int in_features, unsigned seed) {
    return quantizeToQ80(makePatterned({out_features, in_features}, seed));
}

// 当前进程能不能真正使用 GPU（没 GPU 时正向用例跳过）。
// 注：cuda_quant.h 的 cudaQuantBuilt() 只有声明没有定义（见报告），
// 所以这里用同语义的 cudaRuntimeBuilt() 判断编译开关。
bool gpuUsable() {
    static const bool usable = [] {
        if (!cudaRuntimeBuilt()) {
            return false;
        }
        try {
            return cudaDeviceCount() > 0;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return usable;
}

std::string skipReason() {
    return gpuUsable() ? "" : "没有可用 GPU（驱动/设备未透传），正向数值用例无法执行";
}

// ==================== 第 1 步：参考实现自检（无 GPU 也可跑） ====================

// CPU 参考实现：y[row][o] = Σ_j x[row][j] * w[o][j] (+ bias)
// 写得越笨越好——它和 GPU kernel 不共享任何代码，是独立的"标准答案"。
// double 累加让参考值比 float 实现更准，容差只反映被测方的误差。
std::vector<float> referenceQ80Linear(const Tensor& x, const std::vector<BlockQ80>& w_blocks,
                                      const std::vector<int>& w_shape, const Tensor* bias) {
    const Tensor w = dequantizeFromQ80(w_blocks, w_shape);  // 反量化到 F32 再做点积
    const bool is_1d = x.dimsNum() == 1;
    const int rows = is_1d ? 1 : x.shape[0];
    const int in = is_1d ? x.shape[0] : x.shape[1];
    const int out = w_shape[0];
    std::vector<float> y(static_cast<size_t>(rows * out), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < out; ++o) {
            double acc = 0.0;
            for (int j = 0; j < in; ++j) {
                const float xv = is_1d ? x.at1(j) : x.at2(r, j);
                acc += static_cast<double>(xv) * static_cast<double>(w.at2(o, j));
            }
            if (bias != nullptr) {
                acc += bias->at1(o);
            }
            y[static_cast<size_t>(r * out + o)] = static_cast<float>(acc);
        }
    }
    return y;
}

// 先证明"参考实现"可信：它必须和你们自己的 CPU linear（dequantize 后）一致。
// 参考实现错了，后面所有 GPU 对照都是自欺欺人。
TEST(CudaQuantReferenceTest, ReferenceAgreesWithCpuLinear) {
    const Tensor x = makePatterned({8}, 1);          // 1D：in=8
    const auto w_blocks = makeQuantWeight(3, 8, 2);  // [out=3, in=8]
    const Tensor w_f32 = dequantizeFromQ80(w_blocks, {3, 8});

    const std::vector<float> ref = referenceQ80Linear(x, w_blocks, {3, 8}, nullptr);
    const Tensor cpu = linear(x, w_f32);

    ASSERT_EQ(cpu.data.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(cpu.data[i], ref[i], 1e-5f) << "i=" << i;
    }
}

// ==================== 第 2 步：GPU 输出 ≈ 参考实现 ====================

// 手算小例子（教学用）：
//   x = [1, 2]，W = [[0.5, 0.25], [-0.25, 1.0]]
//   y[0] = 1*0.5 + 2*0.25  = 1.0
//   y[1] = 1*(-0.25) + 2*1 = 1.75
// 注意 W 先被量化（8bit + fp16 scale）再参与计算，所以和解析值之间
// 存在量化损失——容差按量化误差界取 0.02，而不是 1e-6。
TEST(CudaQuantTest, TinyHandComputedCase) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    Tensor x({2});
    x.data = {1.0f, 2.0f};
    Tensor w({2, 2});
    w.data = {0.5f, 0.25f, -0.25f, 1.0f};
    const auto w_blocks = quantizeToQ80(w);

    const Tensor y = cudaQ80Linear(x, w_blocks, {2, 2});

    ASSERT_EQ(y.shape, std::vector<int>({2}));
    EXPECT_NEAR(y.at1(0), 1.0f, 0.02f);
    EXPECT_NEAR(y.at1(1), 1.75f, 0.02f);
}

// 核心正确性：一批输入（batch=3、in=40 含尾块、out=5）逐元素对照参考实现。
// 容差 1e-4 的来历：GPU 按 32 元素块规约求和，顺序与 CPU 不同，
// 浮点加法不结合，误差随累加长度小幅增长；数值量级 O(1) 时 1e-4 足够
// 捕获"下标算错/漏项/scale 用错"这类真 bug（它们的误差是 O(1) 级别的）。
TEST(CudaQuantTest, GpuMatchesCpuReference) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    const Tensor x = makePatterned({3, 40}, 3);       // [batch=3, in=40]：40 = 32+8，含尾块
    const auto w_blocks = makeQuantWeight(5, 40, 4);  // [out=5, in=40]
    const std::vector<float> ref = referenceQ80Linear(x, w_blocks, {5, 40}, nullptr);

    const Tensor y = cudaQ80Linear(x, w_blocks, {5, 40});

    ASSERT_EQ(y.shape, std::vector<int>({3, 5}));
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(y.data[i], ref[i], 1e-4f) << "i=" << i;
    }
}

// bias 语义：带 bias 的结果 - 不带 bias 的结果 == bias（逐元素）。
// 这样断言不必关心矩阵乘本身的值，只验证"加法做没做、加的是不是它"。
TEST(CudaQuantTest, BiasIsAdded) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    const Tensor x = makePatterned({4}, 5);
    const auto w_blocks = makeQuantWeight(3, 4, 6);
    Tensor bias({3});
    bias.data = {0.25f, -0.5f, 1.0f};

    const Tensor without = cudaQ80Linear(x, w_blocks, {3, 4}, nullptr);
    const Tensor with = cudaQ80Linear(x, w_blocks, {3, 4}, &bias);

    for (int o = 0; o < 3; ++o) {
        EXPECT_NEAR(with.at1(o) - without.at1(o), bias.at1(o), 1e-5f) << "o=" << o;
    }
}

// 入口等价性 1：1D 输入 [in] 与 2D 单行 [1, in] 必须给出相同结果。
TEST(CudaQuantTest, OneDAndSingleRowAgree) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    const auto w_blocks = makeQuantWeight(3, 16, 7);
    Tensor x1d({16});
    for (int i = 0; i < 16; ++i) {
        x1d.at1(i) = pattern(i, 8);
    }
    Tensor x2d = x1d;
    x2d.reshapeChecked({1, 16}, "test");

    const Tensor y1 = cudaQ80Linear(x1d, w_blocks, {3, 16});
    const Tensor y2 = cudaQ80Linear(x2d, w_blocks, {3, 16});

    EXPECT_EQ(y1.shape, std::vector<int>({3}));
    EXPECT_EQ(y2.shape, std::vector<int>({1, 3}));
    for (int o = 0; o < 3; ++o) {
        EXPECT_FLOAT_EQ(y1.at1(o), y2.at2(0, o)) << "o=" << o;
    }
}

// 入口等价性 2：权重放显存（DeviceWeight）与放内存（host 版）结果必须一致。
// 这是"权重只上传一次、反复计算"这一使用模式的正确性保障。
TEST(CudaQuantTest, DeviceWeightMatchesHostWeight) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    const Tensor x = makePatterned({2, 32}, 9);  // 恰好整块
    const auto w_blocks = makeQuantWeight(4, 32, 10);

    CudaDeviceBuffer w_dev(w_blocks.size() * sizeof(BlockQ80));
    w_dev.upload(w_blocks.data(), w_blocks.size() * sizeof(BlockQ80));

    const Tensor via_host = cudaQ80Linear(x, w_blocks, {4, 32});
    const Tensor via_dev = cudaQ80LinearDeviceWeight(x, w_dev.data(), w_blocks.size(), {4, 32});

    EXPECT_EQ(via_dev.data, via_host.data);
}

// 入口等价性 3：输入也放显存（DeviceInput）——全程 GPU、输出下载回来对比。
TEST(CudaQuantTest, DeviceInputMatchesHostInput) {
    if (!gpuUsable()) {
        GTEST_SKIP() << skipReason();
    }
    const Tensor x = makePatterned({2, 32}, 11);
    const auto w_blocks = makeQuantWeight(4, 32, 12);
    CudaDeviceBuffer w_dev(w_blocks.size() * sizeof(BlockQ80));
    w_dev.upload(w_blocks.data(), w_blocks.size() * sizeof(BlockQ80));

    CudaTensor x_dev = cudaTensorFromHost(x, 0);
    const CudaTensor y_dev = cudaQ80LinearDeviceInput(x_dev, w_dev.data(), w_blocks.size(), {4, 32});

    const Tensor y = y_dev.download();
    const Tensor ref = cudaQ80Linear(x, w_blocks, {4, 32});

    EXPECT_EQ(y.shape, ref.shape);
    EXPECT_EQ(y.data, ref.data);
}

// ==================== 第 3 步：契约与错误路径 ====================

// 形状/块数校验发生在 kernel 启动之前——断言"错误信息内容"能确认
// 报错来自校验层（而不是某个 CUDA 运行时错误），错误层次也是契约的一部分。
TEST(CudaQuantContractTest, ThrowsOnBadShapeAndBlockCount) {
    const Tensor x = makePatterned({2, 32}, 13);
    const auto w_blocks = makeQuantWeight(4, 32, 14);

    // in_features 对不上：32 vs 16
    try {
        cudaQ80Linear(x, w_blocks, {4, 16});
        FAIL() << "维度不匹配必须报错";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("dimension mismatch"), std::string::npos) << e.what();
    }

    // 权重块数对不上（4 行 × 1 块 = 4，给 3）
    try {
        cudaQ80LinearDeviceWeight(x, w_blocks.data(), 3, {4, 32}, nullptr);
        FAIL() << "块数不匹配必须报错";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("block count mismatch"), std::string::npos) << e.what();
    }

    // 权重不是二维
    EXPECT_THROW(cudaQ80Linear(x, w_blocks, {4, 32, 1}), std::runtime_error);
}

TEST(CudaQuantContractTest, ThrowsOnNullDeviceWeight) {
    const Tensor x = makePatterned({2, 32}, 15);
    try {
        cudaQ80LinearDeviceWeight(x, nullptr, 4, {4, 32});
        FAIL() << "设备权重指针为空必须报错";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("null"), std::string::npos) << e.what();
    }
}

// 构建开关/驱动不可用时的防御契约：
//   - 未构建（stub）：抛 "not built"（cuda_quant.cc 的 #ifndef 分支）；
//   - 已构建但无 GPU：底层 CUDA 调用失败应包装成 runtime_error，不得崩溃。
//   本用例在任何环境都真实执行，是"无 GPU 机器"上的安全网。
TEST(CudaQuantContractTest, StubOrDriverErrorsAreClean) {
    const Tensor x = makePatterned({2, 32}, 16);
    const auto w_blocks = makeQuantWeight(4, 32, 17);

    try {
        const Tensor y = cudaQ80Linear(x, w_blocks, {4, 32});
        // 走到这里说明 GPU 真的可用：结果必须形状正确且有限
        EXPECT_EQ(y.shape, std::vector<int>({2, 4}));
        for (float v : y.data) {
            EXPECT_TRUE(std::isfinite(v));
        }
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        if (!cudaRuntimeBuilt()) {
            EXPECT_NE(msg.find("not built"), std::string::npos) << msg;
        } else {
            EXPECT_FALSE(msg.empty());  // 无驱动：报驱动错误即可，但必须是异常而非崩溃
        }
    }
}

}  // namespace
}  // namespace mllama
