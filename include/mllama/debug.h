#pragma once

#include <iomanip>
#include <sstream>
#include <string>

namespace mllama {

// 一轮对话的推理性能统计：prefill（处理 prompt）与 decode（逐 token 生成）分开计时。
struct BenchmarkResult {
    double prefill_ms = 0.0;  // 整段 prompt 的 prefill 耗时
    double decode_ms = 0.0;   // 逐 token 生成的总耗时（仅 forward，不含采样/解码文本）
    int prefill_tokens = 0;   // prefill 处理的 token 数
    int decode_tokens = 0;    // decode 生成的 token 数

    double prefillTokensPerSec() const {
        return prefill_ms > 0.0 ? static_cast<double>(prefill_tokens) * 1000.0 / prefill_ms : 0.0;
    }
    double decodeTokensPerSec() const {
        return decode_ms > 0.0 ? static_cast<double>(decode_tokens) * 1000.0 / decode_ms : 0.0;
    }

    // 单行输出：benchmark: prefill=... ms (... tok, ... tok/s), decode=... ms (... tok, ... tok/s)
    std::string format() const {
        std::ostringstream out;
        out << std::fixed << std::setprecision(2) << "benchmark: prefill=" << prefill_ms << " ms (" << prefill_tokens
            << " tok, " << prefillTokensPerSec() << " tok/s), decode=" << decode_ms << " ms (" << decode_tokens
            << " tok, " << decodeTokensPerSec() << " tok/s)";
        return out.str();
    }
};

}  // namespace mllama