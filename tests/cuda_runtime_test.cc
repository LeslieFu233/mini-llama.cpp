// tests/cuda_runtime_test.cc —— mllama CUDA 运行时（cuda/cuda_runtime.h、cuda_runtime.cc）
// 的 gtest 用例。目标是检出问题：系统性覆盖全部函数，不挑输入。
//
// 被测接口：cudaRuntimeBuilt / cudaDeviceCount / cudaSetDeviceId / cudaGetDeviceInfo /
// cudaFormatDeviceInfo / cudaMallocBytes / cudaFreeBytes / cudaMemcpyBytes /
// CudaDeviceBuffer（构造、移动、reset、upload、download、访问器、析构）。
//
// 三态测试设计（同一份用例在三种环境都给出有效断言）：
//   A. stub 构建（MLLAMA_WITH_CUDA 未定义）：按头文件契约，所有运行函数必须抛
//      std::runtime_error 且消息含 "CUDA backend was not built"（防御式 stub）；
//   B. CUDA 构建但驱动不可用：调用应把底层错误包装成 std::runtime_error 抛出
//      （checkCuda 传播），不得崩溃/静默；
//   C. CUDA 构建且有 GPU：验证正向语义（malloc/memcpy 往返、buffer 生命周期、
//      多设备、错误路径）。无 GPU 时这些用例 GTEST_SKIP 并注明原因。
//   纯函数（cudaFormatDeviceInfo）与不依赖 CUDA 的防御检查（尺寸校验、nullptr
//   校验、默认/移动语义）在任何环境都完整执行。
//
// 运行：ctest --test-dir build -R Cuda --output-on-failure

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/cuda/cuda_runtime.h"

namespace mllama {
namespace {

// 探测当前运行环境属于三态中的哪一种
struct CudaEnv {
    bool built = false;          // 编译时是否开启 CUDA
    bool driver_usable = false;  // 运行时能否真正使用（有驱动+设备）
    int device_count = 0;
    std::string probe_error;  // 不可用时的底层错误（供 skip 消息溯源）

    static CudaEnv probe() {
        CudaEnv env;
        env.built = cudaRuntimeBuilt();
        if (env.built) {
            try {
                env.device_count = cudaDeviceCount();
                env.driver_usable = env.device_count > 0;
            } catch (const std::exception& e) {
                env.driver_usable = false;
                env.probe_error = e.what();
            }
        }
        return env;
    }
};

const CudaEnv& env() {
    static const CudaEnv e = CudaEnv::probe();
    return e;
}

// 环境受限的统一跳过理由（带根因，CI 日志自解释）
std::string skipReason() {
    if (!env().built) {
        return "stub 构建（未定义 MLLAMA_WITH_CUDA）";
    }
    return "CUDA 不可用，根因: " + (env().probe_error.empty() ? "无设备" : env().probe_error);
}

// 生成确定性图案数据
std::vector<unsigned char> patternBytes(size_t n, unsigned seed) {
    std::vector<unsigned char> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<unsigned char>((i * 37 + seed * 101) & 0xFF);
    }
    return v;
}

// ==================== A 态：stub 防御契约 ====================

TEST(CudaStubTest, RuntimeBuiltFlagMatchesBuildConfiguration) {
#ifdef MLLAMA_WITH_CUDA
    EXPECT_TRUE(cudaRuntimeBuilt());
#else
    EXPECT_FALSE(cudaRuntimeBuilt());
#endif
}

TEST(CudaStubTest, AllRuntimeFunctionsThrowNotBuilt) {
    if (cudaRuntimeBuilt()) {
        GTEST_SKIP() << "本用例只验证 stub 防御契约";
    }
    // 头文件契约：CUDA 宏未开启时"运行会出错"——所有运行函数必须抛异常
    EXPECT_THROW(cudaDeviceCount(), std::runtime_error);
    EXPECT_THROW(cudaSetDeviceId(0), std::runtime_error);
    EXPECT_THROW(cudaGetDeviceInfo(0), std::runtime_error);
    EXPECT_THROW(cudaMallocBytes(64), std::runtime_error);
    EXPECT_THROW(cudaFreeBytes(nullptr), std::runtime_error);  // 含 nullptr/0 字节
    EXPECT_THROW(cudaMemcpyBytes(nullptr, nullptr, 0, CudaMemcpyKind::kHostToHost), std::runtime_error);
    EXPECT_THROW(CudaDeviceBuffer(64), std::runtime_error);
}

TEST(CudaStubTest, NotBuiltMessageIsActionable) {
    if (cudaRuntimeBuilt()) {
        GTEST_SKIP() << "本用例只验证 stub 防御契约";
    }
    try {
        cudaMallocBytes(1);
        FAIL() << "应当抛出 not-built 异常";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("CUDA backend was not built"), std::string::npos) << "错误信息应指明原因与修复方式: " << msg;
    }
}

// ==================== 设备查询 ====================

TEST(CudaDeviceTest, DeviceCountWorksOrPropagatesDriverError) {
    if (!cudaRuntimeBuilt()) {
        EXPECT_THROW(cudaDeviceCount(), std::runtime_error);
        return;
    }
    try {
        const int count = cudaDeviceCount();
        EXPECT_GE(count, 0);
        env();  // 记录到探测结构（副作用：初始化）
    } catch (const std::runtime_error& e) {
        EXPECT_FALSE(std::string(e.what()).empty()) << "错误信息不应为空";
    }
}

TEST(CudaDeviceTest, DeviceCountCrashesOnMissingDriver) {
    // 无驱动环境（如 CI）：必须以异常报告，而不是崩溃/返回垃圾
    if (!env().driver_usable) {
        if (!cudaRuntimeBuilt()) {
            GTEST_SKIP() << "stub 构建";
        }
        EXPECT_THROW(cudaDeviceCount(), std::runtime_error);
    } else {
        EXPECT_GE(cudaDeviceCount(), 1);
    }
}

TEST(CudaDeviceTest, SetDeviceIdRejectsInvalidIds) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    EXPECT_THROW(cudaSetDeviceId(-1), std::runtime_error);
    EXPECT_THROW(cudaSetDeviceId(env().device_count), std::runtime_error);
    EXPECT_NO_THROW(cudaSetDeviceId(0));
}

TEST(CudaDeviceTest, GetDeviceInfoFieldsAreSane) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    const CudaDeviceInfo info = cudaGetDeviceInfo(0);
    EXPECT_EQ(info.id, 0);
    EXPECT_FALSE(info.name.empty());
    EXPECT_GE(info.compute_major, 1);
    EXPECT_GE(info.compute_minor, 0);
    EXPECT_GT(info.total_memory_bytes, 0U);
    EXPECT_GT(info.driver_version, 0);
    EXPECT_GT(info.runtime_version, 0);
}

TEST(CudaDeviceTest, GetDeviceInfoRejectsInvalidIds) {
    if (!cudaRuntimeBuilt()) {
        EXPECT_THROW(cudaGetDeviceInfo(0), std::runtime_error);
        return;
    }
    // 驱动不可用时底层错误传播；可用时必须做边界校验
    EXPECT_THROW(cudaGetDeviceInfo(-1), std::runtime_error);
    if (env().driver_usable) {
        EXPECT_THROW(cudaGetDeviceInfo(env().device_count), std::runtime_error);
    }
}

// ==================== cudaFormatDeviceInfo（纯函数，无条件全测） ====================

TEST(CudaFormatTest, FormatsKnownFieldsExactly) {
    CudaDeviceInfo info;
    info.id = 0;
    info.name = "TestGPU";
    info.compute_major = 8;
    info.compute_minor = 9;
    info.total_memory_bytes = 16ull << 30;  // 16 GiB
    info.runtime_version = 12030;
    info.driver_version = 12020;

    // 钉死输出格式：注意 runtime 在 driver 之前，内存单位换算是 1024^3
    EXPECT_EQ(cudaFormatDeviceInfo(info),
              "device 0: TestGPU, compute capability 8.9, total memory 16 GB, cuda runtime 12030, driver 12020");
}

TEST(CudaFormatTest, FormatsZeroInfoWithoutCrash) {
    const CudaDeviceInfo info;
    EXPECT_EQ(cudaFormatDeviceInfo(info),
              "device 0: , compute capability 0.0, total memory 0 GB, cuda runtime 0, driver 0");
}

TEST(CudaFormatTest, FormatsFractionalMemoryWithDefaultPrecision) {
    CudaDeviceInfo info;
    info.total_memory_bytes = (8ull << 30) + (1ull << 29);  // 8.5 GiB
    const std::string s = cudaFormatDeviceInfo(info);
    EXPECT_NE(s.find("total memory 8.5 GB"), std::string::npos) << s;

    // 默认流精度为 6 位有效数字——钉住现状（改精度需同步改本用例）
    info.total_memory_bytes = static_cast<size_t>(12.3456789 * 1024.0 * 1024.0 * 1024.0);
    EXPECT_NE(cudaFormatDeviceInfo(info).find("total memory 12.3457 GB"), std::string::npos);
}

// ==================== cudaMemcpyBytes ====================

TEST(CudaMemcpyTest, ZeroByteCopyIsNoop) {
    if (!cudaRuntimeBuilt()) {
        // stub 契约：未构建时一律抛（含 0 字节）
        EXPECT_THROW(cudaMemcpyBytes(nullptr, nullptr, 0, CudaMemcpyKind::kHostToHost), std::runtime_error);
        return;
    }
    // 已构建：0 字节是无事可做的 no-op，不应抛
    EXPECT_NO_THROW(cudaMemcpyBytes(nullptr, nullptr, 0, CudaMemcpyKind::kHostToHost));
    EXPECT_NO_THROW(cudaMemcpyBytes(nullptr, nullptr, 0, CudaMemcpyKind::kDeviceToDevice));
}

TEST(CudaMemcpyTest, RejectsNullPointersForNonEmptyCopy) {
    if (!cudaRuntimeBuilt()) {
        GTEST_SKIP() << "stub 构建下 null 校验之前就抛 not-built";
    }
    // null 校验在 CUDA 调用之前——即使无驱动也应报"non-null"而不是驱动错误
    char buf[4] = {0};
    try {
        cudaMemcpyBytes(buf, nullptr, 4, CudaMemcpyKind::kHostToHost);
        FAIL() << "src 为 null 必须抛异常";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("non-null"), std::string::npos) << e.what();
    }
    try {
        cudaMemcpyBytes(nullptr, buf, 4, CudaMemcpyKind::kHostToHost);
        FAIL() << "dst 为 null 必须抛异常";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("non-null"), std::string::npos) << e.what();
    }
}

TEST(CudaMemcpyTest, HostToDeviceRoundTripPreservesBytes) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    const std::vector<unsigned char> src = patternBytes(256, 7);
    void* dev = cudaMallocBytes(src.size());
    ASSERT_NE(dev, nullptr);
    cudaMemcpyBytes(dev, src.data(), src.size(), CudaMemcpyKind::kHostToDevice);

    std::vector<unsigned char> back(src.size(), 0);
    cudaMemcpyBytes(back.data(), dev, src.size(), CudaMemcpyKind::kDeviceToHost);
    EXPECT_EQ(back, src);

    cudaFreeBytes(dev);
}

TEST(CudaMemcpyTest, DeviceToDeviceCopyPreservesBytes) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    const std::vector<unsigned char> src = patternBytes(128, 3);
    void* dev1 = cudaMallocBytes(src.size());
    void* dev2 = cudaMallocBytes(src.size());
    cudaMemcpyBytes(dev1, src.data(), src.size(), CudaMemcpyKind::kHostToDevice);
    cudaMemcpyBytes(dev2, dev1, src.size(), CudaMemcpyKind::kDeviceToDevice);

    std::vector<unsigned char> back(src.size(), 0);
    cudaMemcpyBytes(back.data(), dev2, src.size(), CudaMemcpyKind::kDeviceToHost);
    EXPECT_EQ(back, src);

    cudaFreeBytes(dev1);
    cudaFreeBytes(dev2);
}

TEST(CudaMemcpyTest, HostToHostCopyWorks) {
    if (!cudaRuntimeBuilt()) {
        GTEST_SKIP() << "stub 构建";
    }
    const std::vector<unsigned char> src = patternBytes(64, 1);
    std::vector<unsigned char> dst(64, 0);
    try {
        cudaMemcpyBytes(dst.data(), src.data(), src.size(), CudaMemcpyKind::kHostToHost);
        EXPECT_EQ(dst, src);  // 成功时必须逐位一致
    } catch (const std::runtime_error&) {
        GTEST_SKIP() << skipReason();
    }
}

TEST(CudaMemcpyTest, MallocZeroReturnsNull) {
    if (!cudaRuntimeBuilt()) {
        GTEST_SKIP() << "stub 构建";
    }
    try {
        EXPECT_EQ(cudaMallocBytes(0), nullptr);
    } catch (const std::runtime_error&) {
        GTEST_SKIP() << "无驱动环境";
    }
}

TEST(CudaMemcpyTest, FreeNullptrIsSafe) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    EXPECT_NO_THROW(cudaFreeBytes(nullptr));
}

TEST(CudaMemcpyTest, HugeAllocationFailsWithRuntimeError) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    // 超大分配必须报错而不是崩溃
    EXPECT_THROW(cudaMallocBytes(SIZE_MAX / 2), std::runtime_error);
}

// ==================== CudaDeviceBuffer ====================

TEST(CudaBufferTest, DefaultBufferIsEmpty) {
    const CudaDeviceBuffer b;
    EXPECT_TRUE(b.empty());
    EXPECT_EQ(b.data(), nullptr);
    EXPECT_EQ(b.bytes(), 0U);
    EXPECT_EQ(b.deviceId(), 0);
}

TEST(CudaBufferTest, ZeroByteConstructionKeepsDeviceId) {
    const CudaDeviceBuffer b(0, 7);
    EXPECT_TRUE(b.empty());
    EXPECT_EQ(b.bytes(), 0U);
    EXPECT_EQ(b.deviceId(), 7);  // 现状契约：零字节构造保留 device_id
}

TEST(CudaBufferTest, AllocThrowsInCurrentEnvironment) {
    // stub 抛 not-built；CUDA 无驱动抛驱动错误；有 GPU 则应当成功
    if (env().driver_usable) {
        CudaDeviceBuffer b(64);
        EXPECT_FALSE(b.empty());
        EXPECT_EQ(b.bytes(), 64U);
        EXPECT_NE(b.data(), nullptr);
    } else {
        EXPECT_THROW(CudaDeviceBuffer(64), std::runtime_error);
    }
}

TEST(CudaBufferTest, MoveTransfersOwnership) {
    CudaDeviceBuffer src(0, 5);
    CudaDeviceBuffer dst = std::move(src);

    EXPECT_TRUE(src.empty());
    EXPECT_EQ(src.bytes(), 0U);
    EXPECT_EQ(src.deviceId(), 0);
    EXPECT_TRUE(dst.empty());
    EXPECT_EQ(dst.deviceId(), 5);
}

TEST(CudaBufferTest, MoveAssignmentReleasesTarget) {
    CudaDeviceBuffer target(0, 3);
    CudaDeviceBuffer source(0, 5);
    target = std::move(source);

    EXPECT_EQ(target.deviceId(), 5);
    EXPECT_TRUE(source.empty());
    EXPECT_EQ(source.deviceId(), 0);
}

TEST(CudaBufferTest, SelfMoveIsSafe) {
    CudaDeviceBuffer b(0, 7);
    CudaDeviceBuffer& alias = b;
    b = std::move(alias);  // 自移动不得破坏状态

    EXPECT_EQ(b.deviceId(), 7);
    EXPECT_TRUE(b.empty());
    EXPECT_EQ(b.bytes(), 0U);
}

TEST(CudaBufferTest, ResetClearsStateIncludingDeviceId) {
    CudaDeviceBuffer b(0, 5);
    b.reset();
    EXPECT_TRUE(b.empty());
    // 契约期望：reset() 回到默认构造态（含 device_id=0）。
    // 当前实现对空 buffer 提前 return，device_id_ 未清零 -> 与 reset(0,id) 行为
    // 不一致（D11）。若设计决定"空 buffer 的 reset() 保留 device_id"，
    // 请改这里为 EXPECT_EQ(b.deviceId(), 5) 并在头文件注明。
    EXPECT_EQ(b.deviceId(), 0);
}

TEST(CudaBufferTest, ResetWithZeroBytesKeepsDeviceId) {
    CudaDeviceBuffer b;
    b.reset(0, 5);
    EXPECT_TRUE(b.empty());
    EXPECT_EQ(b.bytes(), 0U);
    EXPECT_EQ(b.deviceId(), 5);
}

TEST(CudaBufferTest, UploadDownloadZeroBytesIsNoop) {
    // 安全约定：0 字节"无事可做"，应无害返回（与 cudaMemcpyBytes 的约定一致、
    // 与 reset() 空 buffer 不抛一致）
    CudaDeviceBuffer b;
    EXPECT_NO_THROW(b.upload(nullptr, 0));
    EXPECT_NO_THROW(b.download(nullptr, 0));
}

TEST(CudaBufferTest, UploadExceedsBufferThrows) {
    CudaDeviceBuffer b;  // 0 字节
    char buf[4] = {0};
    EXPECT_THROW(b.upload(buf, 1), std::runtime_error);
}

TEST(CudaBufferTest, DownloadExceedsBufferThrows) {
    const CudaDeviceBuffer b;  // 0 字节
    char buf[4] = {0};
    EXPECT_THROW(b.download(buf, 1), std::runtime_error);
}

TEST(CudaBufferTest, DestructorNeverThrows) {
    // 空/移动后析构必须静默（releaseNoexcept 契约）
    EXPECT_NO_THROW({
        CudaDeviceBuffer a;
        CudaDeviceBuffer b(0, 2);
        CudaDeviceBuffer c = std::move(b);
    });
}

TEST(CudaBufferTest, RoundTripPreservesBytes) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    const std::vector<unsigned char> src = patternBytes(1024, 9);
    CudaDeviceBuffer b(src.size());
    EXPECT_EQ(b.bytes(), src.size());
    EXPECT_EQ(b.deviceId(), 0);

    b.upload(src.data(), src.size());
    std::vector<unsigned char> back(src.size(), 0);
    b.download(back.data(), back.size());
    EXPECT_EQ(back, src);
}

TEST(CudaBufferTest, PartialUploadAndDownloadRespectsBounds) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    CudaDeviceBuffer b(16);
    std::vector<unsigned char> src = patternBytes(16, 4);
    b.upload(src.data(), 8);  // 部分上传

    std::vector<unsigned char> back(8, 0);
    b.download(back.data(), 8);  // 部分下载
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(back[i], src[i]) << "i=" << i;
    }
    // 恰好等于容量：合法
    EXPECT_NO_THROW(b.upload(src.data(), 16));
    // 越界：报错
    EXPECT_THROW(b.upload(src.data(), 17), std::runtime_error);
}

TEST(CudaBufferTest, ResetReallocatesAcrossSizes) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    CudaDeviceBuffer b(256);
    b.reset(64);  // 大 -> 小
    EXPECT_EQ(b.bytes(), 64U);
    b.reset(512);  // 小 -> 大
    EXPECT_EQ(b.bytes(), 512U);
    b.reset();  // 释放
    EXPECT_TRUE(b.empty());
    b.reset(32);  // 复用
    EXPECT_EQ(b.bytes(), 32U);
}

TEST(CudaBufferTest, MovedFromBufferIsReusable) {
    if (!env().driver_usable) {
        GTEST_SKIP() << skipReason();
    }
    CudaDeviceBuffer a(64);
    CudaDeviceBuffer b = std::move(a);

    // 移动后源对象必须可继续使用（重新分配）
    EXPECT_NO_THROW(a.reset(32));
    EXPECT_EQ(a.bytes(), 32U);
    EXPECT_NE(a.data(), nullptr);
    EXPECT_EQ(b.bytes(), 64U);
}

}  // namespace
}  // namespace mllama
