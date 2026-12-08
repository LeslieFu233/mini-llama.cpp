#pragma once
#include <string>

#include "mllama/model.h"
namespace mllama {
MllamaModel loadGgufModel(const std::string& gguf_path);
}