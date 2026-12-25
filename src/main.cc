#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "mllama/backend.h"
#include "mllama/batch.h"
#include "mllama/context.h"
#include "mllama/debug.h"
#include "mllama/forward.h"
#include "mllama/gguf_loader.h"
#include "mllama/model.h"
#include "mllama/prompt_builder.h"
#include "mllama/request_context.h"
#include "mllama/sampler.h"
#include "mllama/tensor.h"
#include "mllama/terminal.h"
#include "mllama/tokenizer.h"
namespace mllama {
namespace detail {
    void printGlobalUsage(const char* prog) {
    std::cout << "Usage: " << prog << " <command> [options]\n"
              << "Commands:\n"
              << "  generate      One-shot text generation (default)\n"
              << "  run           Interactive chat mode\n"
              << "  inspect       Inspect model metadata\n"
              << "  inspect-gguf  Inspect GGUF file\n"
              << "  bench         Benchmark inference performance\n"
              << "  --cuda-info   Print CUDA device information for the selected "
                 "CUDA build\n"
              << "\n"
              << "Run \"" << prog << " generate --help\", \"" << prog << " run --help\", or \"" << prog
              << " bench --help\" for details.\n";
}

void printGenerateUsage(const char* prog) {
    std::cout << "Usage: " << prog << " generate [options]\n"
              << "Options:\n"
              << "  --model <path|dir>   Path to model weights binary or model "
                 "directory (default: models/tiny/model.bin)\n"
              << "  --config <path>      Path to model config JSON (default: "
                 "models/tiny/model.json)\n"
              << "  -p, --prompt <str>   Input prompt text (default: \"hello\")\n"
              << "  -n, --n-predict <n>  Number of tokens to generate (default: 16)\n"
              << "  --temperature <T>    Sampling temperature (default: 0.0 = greedy)\n"
              << "  --top-k <k>          Top-k sampling (default: 0 = disabled)\n"
              << "  --seed <S>           Random seed for reproducible sampling "
                 "(default: 0 = random)\n"
              << "  --tokenizer <path>   Path to vocab.json tokenizer file\n"
              << "  --quant q8_0|q4_0    Quantize loaded Linear weights before "
                 "generation\n"
              << "  --threads <n>        Number of threads for parallel ops (0 = "
                 "auto)\n"
              << "  --backend cpu|cuda   Execution backend (default: cpu; cuda "
                 "requires -DMINI_LLAMA_CUDA=ON)\n"
              << "  --device <n>         CUDA device id for --backend cuda (default: "
                 "0)\n"
              << "  --dump-logits <dir>  Dump logits for each step to directory\n"
              << "  -h, --help           Show this help\n";
}

void printRunUsage(const char* prog) {
    std::cout << "Usage: " << prog << " run <model-path|dir> [options]\n"
              << "Options:\n"
              << "  --temperature <T>  Sampling temperature (default: 0.0 = greedy)\n"
              << "  --top-k <k>        Top-k sampling (default: 0 = disabled)\n"
              << "  --seed <S>         Random seed (default: 0 = random)\n"
              << "  -n, --n-predict <n> Maximum response tokens per turn (default: "
                 "64)\n"
              << "  --tokenizer <path> Path to vocab.json tokenizer file\n"
              << "  --backend cpu|cuda Execution backend (default: cpu; cuda requires "
                 "-DMINI_LLAMA_CUDA=ON)\n"
              << "  --device <n>       CUDA device id for --backend cuda (default: 0)\n"
              << "  -h, --help         Show this help\n";
}
// ---------------------------------------------------------------------------
// Argument parsing helpers
// ---------------------------------------------------------------------------

bool parseIntArg(const char* text, int& value) {
    char* end = nullptr;
    int64_t parsed = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    if (parsed < 0 || parsed > 1000000) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

bool parseFloatArg(const char* text, float& value) {
    char* end = nullptr;
    errno = 0;
    double parsed = std::strtod(text, &end);
    if (end == text || *end != '\0') {
        return false;
    }
    if (errno == ERANGE || !std::isfinite(parsed) || parsed < 0.0 || parsed > 10000.0) {
        return false;
    }
    value = static_cast<float>(parsed);
    return true;
}

bool parseUintArg(const char* text, unsigned int& value) {
    if (text[0] == '-' || text[0] == '\0') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    uint64_t parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    if (errno == ERANGE || parsed > std::numeric_limits<unsigned int>::max()) {
        return false;
    }
    value = static_cast<unsigned int>(parsed);
    return true;
}

bool parseBackendArg(const char* text, BackendConfig& config) {
    BackendKind kind = {};
    if (!parseBackendKind(text, kind)) {
        return false;
    }
    config.kind = kind;
    return true;
}

bool validateBackendOrPrint(const BackendConfig& config) {
    try {
        validateBackend(config);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Backend setup failed: " << e.what() << "\n";
        return false;
    }
}

void printBackendInfo(const BackendConfig& config) {
    std::cout << "backend: " << backendKindName(config.kind) << "\n";
    std::cout << backendExecutionNote(config) << "\n";
}

std::string formatMb(size_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MB";
    return out.str();
}

Tensor runLogitsForTokens(const MllamaModel& model, const std::vector<int>& tokens) {
    MllamaContext ctx(&model);
    MiniBatch batch = MiniBatch::fromTokens(tokens, 0);
    return forwardBatch(ctx, model, batch);
}

std::pair<float, float> logitsError(const Tensor& baseline, const Tensor& candidate) {
    if (baseline.shape != candidate.shape) {
        throw std::runtime_error("LogitsError: baseline and candidate shape mismatch");
    }
    float max_err = 0.0f;
    float sum_err = 0.0f;
    for (size_t i = 0; i < baseline.totalShapeNum(); ++i) {
        float err = std::abs(baseline.data[i] - candidate.data[i]);
        max_err = std::max(max_err, err);
        sum_err += err;
    }
    return {max_err, sum_err / static_cast<float>(baseline.totalShapeNum())};
}

// ---------------------------------------------------------------------------
// Dump func
// ---------------------------------------------------------------------------
// 将 logits 张量以二进制格式写入指定文件（调试用）,文件内容为原始 float 数组的内存镜像，打开失败或写入失败时抛出异常
void dumpLogits(const Tensor& logits, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("failed to open logits dump file: " + path);
    }
    out.write(reinterpret_cast<const char*>(logits.data.data()),
              static_cast<std::streamsize>(logits.data.size() * sizeof(float)));
    if (!out.good()) {
        throw std::runtime_error("failed to write logits to: " + path);
    }
}

void ensureDumpDirectory(const std::string& path) {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) {
        throw std::runtime_error("failed to create logits dump directory: " + path + ": " + error.message());
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("logits dump path is not a directory: " + path);
    }
}

void dumpTokens(const std::vector<int>& tokens, const std::string& path) {
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("failed to open generation token dump file: " + path);
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) {
            out << " ";
        }
        out << tokens[i];
    }
    out << "\n";
    if (!out.good()) {
        throw std::runtime_error("failed to write generation tokens to: " + path);
    }
}

// cuda

bool prepareCudaWeightsOrPrint(MllamaModel& model, const BackendConfig& config) {
  if (config.kind != BackendKind::kCuda) {
    return true;
  }
  try {
    uploadModelWeightsToCuda(model, config.device_id);
    return true;
  } catch (const std::exception& e) {
    std::cerr << "CUDA weight upload failed: " << e.what() << "\n";
    return false;
  }
}

// ---------------------------------------------------------------------------
// Generate mode (generate once)
// ---------------------------------------------------------------------------

int runGenerate(int argc, char** argv) {
    std::string model_path = "models/tiny/model.bin";
    std::string config_path = "models/tiny/model.json";
    bool config_path_set = false;
    std::string prompt = "hello";
    int n_predict = 16;
    float temperature = 0.0f;
    int top_k = 0;
    unsigned int seed = 0;
    std::string dump_logits_dir;
    std::string tokenizer_path;
    std::string quant_type;
    int n_threads = 0;
    BackendConfig backend_config;
    for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      model_path = argv[++i];
    } else if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
      config_path = argv[++i];
      config_path_set = true;
    } else if ((std::strcmp(argv[i], "-p") == 0 ||
                std::strcmp(argv[i], "--prompt") == 0) &&
               i + 1 < argc) {
      prompt = argv[++i];
    } else if ((std::strcmp(argv[i], "-n") == 0 ||
                std::strcmp(argv[i], "--n-predict") == 0) &&
               i + 1 < argc) {
      if (!parseIntArg(argv[++i], n_predict)) {
        std::cerr
            << "Invalid --n-predict value. Expected a non-negative integer.\n";
        return 1;
      }
    } else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
      if (!parseFloatArg(argv[++i], temperature)) {
        std::cerr
            << "Invalid --temperature value. Expected a non-negative float.\n";
        return 1;
      }
    } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
      if (!parseIntArg(argv[++i], top_k)) {
        std::cerr
            << "Invalid --top-k value. Expected a non-negative integer.\n";
        return 1;
      }
    } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      if (!parseUintArg(argv[++i], seed)) {
        std::cerr << "Invalid --seed value. Expected a non-negative integer.\n";
        return 1;
      }
    } else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
      dump_logits_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
      tokenizer_path = argv[++i];
    } else if (std::strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
      quant_type = argv[++i];
    } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      if (!parseIntArg(argv[++i], n_threads) || n_threads < 0) {
        std::cerr << "Invalid --threads value.\n";
        return 1;
      }
    } else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
      if (!parseBackendArg(argv[++i], backend_config)) {
        std::cerr << "Invalid --backend value. Supported values: cpu, cuda.\n";
        return 1;
      }
    } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
      if (!parseIntArg(argv[++i], backend_config.device_id)) {
        std::cerr << "Invalid --device value. Expected a non-negative integer.\n";
        return 1;
      }
      backend_config.device_id_set = true;
    } else if (std::strcmp(argv[i], "-h") == 0 ||
               std::strcmp(argv[i], "--help") == 0) {
      printGenerateUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << argv[i] << "\n";
      printGenerateUsage(argv[0]);
      return 1;
    }
  }
  return 1;
}

// ---------------------------------------------------------------------------
// Request Context print
// ---------------------------------------------------------------------------
void printRequestTrace(const RequestContext& request, std::ostream& out = std::cout) {
    for (const std::string& line : formatRequestTraceEvents(request)) {
        out << line << "\n";
    }
    out << formatRequestTraceSummary(request) << "\n";
}

// ---------------------------------------------------------------------------
// GGUF 对话驱动：load model + tokenizer -> PromptBuilder -> prefill/decode -> 采样
// 说明：MllamaContext 跨轮存活，配合 ChatSession::prefix_cache（RadixTree）做 KV 前缀复用，
//       每轮只 prefill 未命中前缀的新增 token；/clear 清空树后自然退回全量 prefill。
// ---------------------------------------------------------------------------
struct GenParams {
    int n_predict = 64;
    float temperature = 0.7f;
    int top_k = 40;
    unsigned int seed = 0;
    bool stream = true;
    bool bench = false;  // 每轮结束打印 prefill/decode 性能
    bool trace_cuda = false;  // 打印 CUDA 分阶段耗时
    BackendConfig backend;    // 执行后端（默认 cpu）
};

void printCudaTrace(const MllamaModel& model, std::ostream& out) {
    out << formatModelCudaProfile(model) << "\n";
    if (modelHasCudaWeights(model)) {
        out << "cuda stats: linear_calls=" << modelCudaLinearCalls(model)
            << " linear_cpu_fallbacks=" << modelCudaLinearCpuFallbacks(model)
            << " activation_calls=" << modelCudaActivationCalls(model)
            << " attention_calls=" << modelCudaAttentionCalls(model)
            << " kv_write_bytes=" << modelCudaKvCacheWriteBytes(model)
            << " kv_read_bytes=" << modelCudaKvCacheReadBytes(model)
            << " h2d_copies=" << modelCudaHostToDeviceCopies(model)
            << " h2d_bytes=" << modelCudaHostToDeviceBytes(model)
            << " d2h_copies=" << modelCudaDeviceToHostCopies(model)
            << " d2h_bytes=" << modelCudaDeviceToHostBytes(model) << "\n";
    }
}

// 返回字符串里最后一个完整 UTF-8 字符的末尾字节下标（末尾不完整的多字节序列先不输出）
size_t utf8CompleteLen(const std::string& s) {
    size_t i = 0;
    size_t last = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if (c >= 0xF0) {
            len = 4;
        } else if (c >= 0xE0) {
            len = 3;
        } else if (c >= 0xC0) {
            len = 2;
        }
        if (i + len > s.size()) {
            break;  // 末尾多字节序列还没凑齐
        }
        i += len;
        last = i;
    }
    return last;
}

// 对一段 prompt 跑 prefill + decode，边生成边打印，返回完整回复文本。
std::string generateReply(const MllamaModel& model, const ITokenizer& tok, const std::string& prompt,
                          const GenParams& gp, BenchmarkResult& bench,
                          MllamaContext& ctx, ChatSession& session) {
    std::vector<int> ids = tok.encode(prompt);
    const int maxSeq = model.config.max_seq_len;
    if (static_cast<int>(ids.size()) >= maxSeq) {
        std::cerr << "\n[error] prompt too long: " << ids.size() << " tokens >= max_seq_len " << maxSeq << "\n";
        return "";
    }

    // prefill：RadixTree 命中前缀的 KV 直接复用，只算未命中的尾巴 token
    size_t hit = session.longestCachedPrefix(ids);
    if (!ids.empty() && hit >= ids.size()) {
        hit = ids.size() - 1;  // 整段命中时至少重算最后一个 token，保证拿到 logits
    }
    bench.prefill_tokens = static_cast<int>(ids.size() - hit);
    const auto prefillStart = RequestClock::now();
    Tensor logits = forwardBatch(ctx, model,
                                 MiniBatch::fromTokens(std::vector<int>(ids.begin() + hit, ids.end()),
                                                       static_cast<int>(hit)));
    bench.prefill_ms = elapsedMs(prefillStart);
    session.setTokenHistory(ids);  // 已评估 token 序列，decode 中逐个追加
    int pos = static_cast<int>(ids.size());  // forwardBatch 停在 P-1，decode 从 P 开始

    MllamaSampler sampler(gp.seed);
    std::vector<int> out;
    std::string printed;

    auto flush = [&](bool final) {
        const std::string full = tok.decode(out);
        const size_t safe = final ? full.size() : utf8CompleteLen(full);
        if (safe > printed.size() && full.compare(0, printed.size(), printed) == 0) {
            std::cout << full.substr(printed.size(), safe - printed.size());
            std::cout.flush();
            printed = full.substr(0, safe);
        }
    };

    bench.decode_ms = 0.0;
    bench.decode_tokens = 0;
    for (int step = 0; step < gp.n_predict && pos < maxSeq; ++step) {
        const int next = (gp.temperature > 0.0f && gp.top_k > 0)
                             ? sampler.sampleTopK(logits, gp.temperature, gp.top_k)
                             : MllamaSampler::sampleGreedy(logits);
        if (next == tok.eosId()) {
            break;
        }
        out.push_back(next);
        if (gp.stream) {
            flush(false);
        }
        ctx.pos = pos++;  // 契约：位置由调用方推进
        const auto decodeStart = RequestClock::now();
        logits = forwardToken(ctx, model, next);
        bench.decode_ms += elapsedMs(decodeStart);
        ++bench.decode_tokens;
        session.appendToken(next);  // 生成的 token 也进了 KV，登记给下一轮命中
    }

    // 本轮评估过的完整序列（prompt+回复）登记进 radix 树，供下一轮前缀复用
    session.recordPrefix(session.token_history);
    session.recordTurn(bench.prefill_tokens, bench.decode_tokens, bench.prefill_ms + bench.decode_ms);

    if (gp.stream) {
        flush(true);
    } else {
        std::cout << tok.decode(out);
        std::cout.flush();
    }
    return tok.decode(out);
}

void printChatUsage(const char* prog) {
    std::cout << "Usage: " << prog
              << " [gguf_path] [-p prompt] [-n N] [--temperature T] [--top-k K] [--seed S] [--no-stream] [--bench]\n"
              << "  default gguf: models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf\n"
              << "  -p, --prompt <str>   one-shot prompt (omit for interactive REPL)\n"
              << "  -n, --n-predict <n>  max tokens to generate (default 64)\n"
              << "  --temperature <T>    sampling temperature (default 0.7; 0 = greedy)\n"
              << "  --top-k <k>          top-k sampling (default 40; needs temperature > 0)\n"
              << "  --seed <S>           RNG seed (default 0 = random)\n"
              << "  --no-stream          print the whole reply at once\n"
              << "  --bench              after each turn, print prefill/decode time and tokens/s\n"
              << "  --backend cpu|cuda   execution backend (default: cpu)\n"
              << "  --device <n>         CUDA device id for --backend cuda (default: 0)\n"
              << "  --trace-cuda         print per-stage CUDA timing and copy stats\n"
              << "  -h, --help\n";
}

int runGgufChat(const std::string& gguf_path, const GenParams& gp, bool oneshot, const std::string& prompt_text) {
    MllamaModel model = loadGgufModel(gguf_path);
    if (!model.loaded) {
        std::cerr << "failed to load model: " << model.load_error << "\n";
        return 1;
    }
    auto tok = createGgufTokenizer(gguf_path);
    if (!tok) {
        std::cerr << "failed to load tokenizer from: " << gguf_path << "\n";
        return 1;
    }
    if (!prepareCudaWeightsOrPrint(model, gp.backend)) {
        return 1;
    }
    if (gp.backend.kind == BackendKind::kCuda) {
        printBackendInfo(gp.backend);
    }
    if (gp.trace_cuda) {
        if (modelHasCudaWeights(model)) {
            setModelCudaProfileEnabled(model, true);
        } else {
            std::cerr << "--trace-cuda requires --backend cuda with available GPU\n";
        }
    }

    PromptBuilder builder;
    // 用内置 ChatML：比走迷你 Jinja 解析 GGUF 模板更稳（后者不支持 else/elif）
    builder.setChatTemplate("qwen2");
    ChatSession session;

    if (oneshot) {
        session.addMessage("user", prompt_text);
        BenchmarkResult bench;
        MllamaContext ctx(&model);
        generateReply(model, *tok, builder.build(session.messages), gp, bench, ctx, session);
        std::cout << "\n";
        if (gp.bench) {
            std::cout << bench.format() << "\n";
        }
        if (gp.trace_cuda && modelHasCudaWeights(model)) {
            printCudaTrace(model, std::cout);
        }
        return 0;
    }

    Terminal term;
    term.printMessage("interactive chat. commands: /help /clear /quit");
    MllamaContext ctx(&model);  // 跨轮存活：KV cache 配合 session.prefix_cache 做前缀复用
    while (true) {
        term.printUserPrompt();
        const std::string line = term.readLine();
        if (line.empty()) {
            if (std::cin.eof()) {
                break;
            }
            continue;
        }
        if (line == "/quit" || line == "/exit") {
            break;
        }
        if (line == "/help") {
            term.printHelp();
            continue;
        }
        if (line == "/clear") {
            session.clear();  // 连 prefix_cache/token_history 一起清；KV 格子下轮全量 prefill 自然覆写
            term.printMessage("history cleared");
            continue;
        }

        session.addMessage("user", line);
        const std::string prompt = builder.build(session.messages);
        term.printAssistantPrefix();
        BenchmarkResult bench;
        const std::string reply = generateReply(model, *tok, prompt, gp, bench, ctx, session);
        term.newLine();
        if (gp.bench) {
            term.printMessage(bench.format());
        }
        if (gp.trace_cuda && modelHasCudaWeights(model)) {
            std::ostringstream trace;
            printCudaTrace(model, trace);
            term.printMessage(trace.str());
        }
        session.addMessage("assistant", reply);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Help print
// ---------------------------------------------------------------------------


}  // namespace detail
}  // namespace mllama

int main(int argc, char** argv) {
    using namespace mllama::detail;

    std::string gguf_path = "models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf";
    bool gguf_set = false;
    std::string prompt;
    bool has_prompt = false;
    GenParams gp;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printChatUsage(argv[0]);
            return 0;
        } else if ((arg == "-p" || arg == "--prompt") && i + 1 < argc) {
            prompt = argv[++i];
            has_prompt = true;
        } else if ((arg == "-n" || arg == "--n-predict") && i + 1 < argc) {
            gp.n_predict = std::atoi(argv[++i]);
        } else if (arg == "--temperature" && i + 1 < argc) {
            gp.temperature = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--top-k" && i + 1 < argc) {
            gp.top_k = std::atoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            gp.seed = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--no-stream") {
            gp.stream = false;
        } else if (arg == "--bench") {
            gp.bench = true;
        } else if (arg == "--trace-cuda") {
            gp.trace_cuda = true;
        } else if (arg == "--backend" && i + 1 < argc) {
            if (!parseBackendArg(argv[++i], gp.backend)) {
                std::cerr << "Invalid --backend value. Supported values: cpu, cuda.\n";
                return 1;
            }
        } else if (arg == "--device" && i + 1 < argc) {
            if (!parseIntArg(argv[++i], gp.backend.device_id)) {
                std::cerr << "Invalid --device value. Expected a non-negative integer.\n";
                return 1;
            }
            gp.backend.device_id_set = true;
        } else if (!arg.empty() && arg[0] != '-' && !gguf_set) {
            gguf_path = arg;
            gguf_set = true;
        } else {
            std::cerr << "unknown or incomplete argument: " << arg << "\n";
            printChatUsage(argv[0]);
            return 1;
        }
    }

    if (!validateBackendOrPrint(gp.backend)) {
        return 1;
    }
    return runGgufChat(gguf_path, gp, has_prompt, prompt);
}