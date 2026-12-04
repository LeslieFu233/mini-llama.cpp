#include "mllama/gguf.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mllama {
// ---------------------------------------------------------------------------
// Type name helpers
// ---------------------------------------------------------------------------
const char* ggmlTypeName(uint32_t type) {
    switch (type) {
        case kGgmlTypeF32:
            return "F32";
        case kGgmlTypeF16:
            return "F16";
        case kGgmlTypeQ40:
            return "Q4_0";
        case kGgmlTypeQ41:
            return "Q4_1";
        case kGgmlTypeQ80:
            return "Q8_0";
        default:
            return "UNKNOWN";
    }
}

const char* ggufValueTypeName(uint32_t type) {
    switch (type) {
        case kGgufTypeUint8:
            return "uint8";
        case kGgufTypeInt8:
            return "int8";
        case kGgufTypeUint16:
            return "uint16";
        case kGgufTypeInt16:
            return "int16";
        case kGgufTypeUint32:
            return "uint32";
        case kGgufTypeInt32:
            return "int32";
        case kGgufTypeFloat32:
            return "float32";
        case kGgufTypeBool:
            return "bool";
        case kGgufTypeString:
            return "string";
        case kGgufTypeArray:
            return "array";
        case kGgufTypeUint64:
            return "uint64";
        case kGgufTypeInt64:
            return "int64";
        case kGgufTypeFloat64:
            return "float64";
        default:
            return "unknown";
    }
}

namespace detail {
constexpr uint64_t kDefaultAlignment = 32;
constexpr uint64_t kMaxAlignment = 1024 * 1024;
constexpr uint64_t kMaxStringBytes = 16 * 1024 * 1024;
constexpr uint64_t kMaxMetadataEntries = 1000000;
constexpr uint64_t kMaxTensorEntries = 1000000;
constexpr uint64_t kMaxArrayElements = 10000000;
constexpr uint32_t kMaxTensorDims = 8;
constexpr uint64_t kQuantBlockSize = 32;

template <typename T>
bool readLe(std::ifstream& f, T& out) {
    char buf[sizeof(T)];
    if (!f.read(buf, sizeof(T))) {
        return false;
    }
    std::memcpy(&out, buf, sizeof(T));
    return true;
}

bool readU32(std::ifstream& f, uint32_t& out) {
    return readLe(f, out);
}

bool readU64(std::ifstream& f, uint64_t& out) {
    return readLe(f, out);
}

// gguf中的字符串不太一样，是uint64长度+字符串本身，没有'\0'
bool readString(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!readU64(f, len)) {
        return false;
    }
    if (len > kMaxStringBytes || len > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    out.resize(len);
    if (len > 0 && !f.read(out.data(), static_cast<std::streamsize>(len))) {
        return false;
    }
    return true;
}

bool skipValue(std::ifstream& f, uint32_t type) {
    switch (type) {
        case kGgufTypeUint8:
        case kGgufTypeInt8: {
            char dummy;
            return f.read(&dummy, 1).good();
        }
        case kGgufTypeUint16:
        case kGgufTypeInt16: {
            char dummy[2];
            return f.read(dummy, 2).good();
        }
        case kGgufTypeUint32:
        case kGgufTypeInt32:
        case kGgufTypeFloat32: {
            char dummy[4];
            return f.read(dummy, 4).good();
        }
        case kGgufTypeBool: {
            char dummy;
            return f.read(&dummy, 1).good();
        }
        case kGgufTypeString: {
            std::string dummy;
            return readString(f, dummy);
        }
        case kGgufTypeUint64:
        case kGgufTypeInt64:
        case kGgufTypeFloat64: {
            char dummy[8];
            return f.read(dummy, 8).good();
        }
        case kGgufTypeArray: {
            uint32_t elem_type = 0;
            uint64_t len = 0;
            if (!readU32(f, elem_type) || !readU64(f, len)) {
                return false;
            }
            if (len > kMaxArrayElements) {
                return false;
            }
            for (uint64_t i = 0; i < len; ++i) {
                if (!skipValue(f, elem_type)) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool multiplyChecked(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

// 填入tensor的总维度
bool tensorNumel(const GgufTensorInfo& tensor, uint64_t& out) {
    out = 1;
    for (uint64_t dim : tensor.shape) {
        if (dim == 0) {
            return false;
        }
        if (!multiplyChecked(out, dim, out)) {
            return false;
        }
    }
    return true;
}

// 填入tensor的总size（tensorNumel * sizeof(T)）
bool tensorDataSize(const GgufTensorInfo& tensor, uint64_t& out) {
    uint64_t num_elements = 0;
    if (!tensorNumel(tensor, num_elements)) {
        return false;
    }

    switch (tensor.type) {
        case kGgmlTypeF32:
            return multiplyChecked(num_elements, 4, out);
        case kGgmlTypeF16:
            return multiplyChecked(num_elements, 2, out);
        case kGgmlTypeQ40: {
            if (num_elements % kQuantBlockSize != 0) {
                return false;
            }
            uint64_t n_blocks = num_elements / kQuantBlockSize;
            return multiplyChecked(n_blocks, 18, out);
        }
        case kGgmlTypeQ41: {
            if (num_elements % kQuantBlockSize != 0) {
                return false;
            }
            uint64_t n_blocks = num_elements / kQuantBlockSize;
            return multiplyChecked(n_blocks, 20, out);
        }
        case kGgmlTypeQ80: {
            if (num_elements % kQuantBlockSize != 0) {
                return false;
            }
            uint64_t n_blocks = num_elements / kQuantBlockSize;
            return multiplyChecked(n_blocks, 34, out);
        }
        default:
            out = 0;
            return true;
    }
}

bool addChecked(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

// Read a scalar value and convert to string representation.
bool readValueAsString(std::ifstream& f, uint32_t type, std::string& out) {
    std::ostringstream oss;
    switch (type) {
        case kGgufTypeUint8: {
            uint8_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << static_cast<unsigned>(v);
            break;
        }
        case kGgufTypeInt8: {
            int8_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << static_cast<int>(v);
            break;
        }
        case kGgufTypeUint16: {
            uint16_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeInt16: {
            int16_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeUint32: {
            uint32_t v = 0;
            if (!readU32(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeInt32: {
            int32_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeFloat32: {
            float v = 0.0f;
            if (!readLe(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeBool: {
            uint8_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << (v ? "true" : "false");
            break;
        }
        case kGgufTypeString: {
            if (!readString(f, out)) {
                return false;
            }
            return true;
        }
        case kGgufTypeUint64: {
            uint64_t v = 0;
            if (!readU64(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeInt64: {
            int64_t v = 0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeFloat64: {
            double v = 0.0;
            if (!readLe(f, v)) {
                return false;
            }
            oss << v;
            break;
        }
        case kGgufTypeArray: {
            uint32_t elem_type = 0;
            uint64_t len = 0;
            if (!readU32(f, elem_type) || !readU64(f, len)) {
                return false;
            }
            if (len > kMaxArrayElements) {
                return false;
            }
            oss << "[" << len << " x " << ggufValueTypeName(elem_type) << "]";
            for (uint64_t i = 0; i < len; ++i) {
                if (!skipValue(f, elem_type)) {
                    return false;
                }
            }
            break;
        }
        default:
            return false;
    }
    out = oss.str();
    return true;
}

uint64_t parseAlignment(const std::vector<GgufMetadataKv>& metadata) {
    uint64_t alignment = kDefaultAlignment;
    for (const auto& kv : metadata) {
        if (kv.key != "general.alignment") {
            continue;
        }
        try {
            size_t parsed = 0;
            alignment = std::stoull(kv.value_str, &parsed);
            if (parsed != kv.value_str.size()) {
                return 0;
            }
        } catch (const std::exception&) {
            return 0;
        }
    }
    if (alignment == 0 || alignment > kMaxAlignment) {
        return 0;
    }
    // 看是不是2的幂
    if ((alignment & (alignment - 1)) != 0) {
        return 0;
    }
    return alignment;
}
}  // namespace detail

bool GgufReader::load(const std::string& path) {
    version = 0;
    n_tensors = 0;
    n_metadata = 0;
    metadata.clear();
    tensors.clear();
    data_offset = 0;
    load_error.clear();

    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        load_error = "failed to open: " + path;
        return false;
    }
    // Magic
    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        load_error = "invalid GGUF magic";
        return false;
    }
    // Version
    if (!detail::readU32(f, version)) {
        load_error = "failed to read version";
        return false;
    }
    if (version != 3) {
        load_error = "unsupported GGUF version: " + std::to_string(version);
        return false;
    }
    // n_tensors, n_metadata
    if (!detail::readU64(f, n_tensors) || !detail::readU64(f, n_metadata)) {
        load_error = "failed to read header counts";
        return false;
    }
    if (n_tensors > detail::kMaxTensorEntries) {
        load_error = "too many tensors: " + std::to_string(n_tensors);
        return false;
    }
    if (n_metadata > detail::kMaxMetadataEntries) {
        load_error = "too many metadata entries: " + std::to_string(n_metadata);
        return false;
    }
}
}  // namespace mllama