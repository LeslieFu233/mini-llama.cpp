#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

#include "mllama/backend.h"
#include "mllama/batch.h"
#include "mllama/context.h"
#include "mllama/forward.h"
#include "mllama/model.h"
#include "mllama/request_context.h"
#include "mllama/tensor.h"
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
      else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc){
        // TODO(LeslieFu): device
        std::cerr << "cuda not support yet.\n";
        return 1;
      }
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
// Help print
// ---------------------------------------------------------------------------


}  // namespace detail
}  // namespace mllama

// int main(int argc, char** argv) {
//     if (argc < 2) {
//         mllama::detail::printGlobalUsage(argv[0]);
//         return 1;
//     }
//     std::string command = argv[1];
//     if (command == "generate") {
//         return mllama::detail::runGenerate(argc, argv);
//     }
// }