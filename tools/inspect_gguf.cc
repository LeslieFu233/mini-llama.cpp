// inspect_gguf: 检查 GGUF 权重文件的元数据与张量信息
#include <cstring>
#include <iostream>
#include <string>

#include "mllama/gguf.h"

namespace {
void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " <model.gguf's relative path>\n"
              << "Load a GGUF file and print its metadata and tensor table.\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || std::strcmp(argv[1], "-h") == 0 ||
        std::strcmp(argv[1], "--help") == 0) {
        printUsage(argv[0]);
        return argc == 2 ? 0 : 1;
    }

    mllama::GgufReader reader;
    if (!reader.load(argv[1])) {
        std::cerr << "Failed to load GGUF file: " << argv[1] << "\n"
                  << "  " << reader.load_error << "\n";
        return 1;
    }

    mllama::inspectGguf(reader);
    return 0;
}