#include "mllama/json_helper.h"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <utility>

namespace mllama {
namespace json {
namespace {

constexpr double kInt64Min = -9223372036854775808.0;
constexpr double kInt64MaxExclusive = 9223372036854775808.0;

bool isDigit(char c) { return c >= '0' && c <= '9'; }

bool isIntegralInRange(double value) {
    return std::isfinite(value) && value == std::trunc(value) && value >= kInt64Min && value < kInt64MaxExclusive;
}

// 递归下降解析器。只负责从文本构造出 NaiveJsonValue 树。
class Parser {
public:
    explicit Parser(const std::string& text) : text_(text) {}

    std::unique_ptr<IJsonValue> parseDocument() {
        skipWhitespace();
        if (atEnd()) {
            fail("unexpected end of input, expected a value");
        }
        std::unique_ptr<IJsonValue> value = parseValue();
        skipWhitespace();
        if (!atEnd()) {
            fail("unexpected trailing characters after value");
        }
        return value;
    }

private:
    [[noreturn]] void fail(const std::string& message) const { throw ParseError(message, pos_); }

    bool atEnd() const { return pos_ >= text_.size(); }
    char peek() const { return text_[pos_]; }

    void skipWhitespace() {
        while (!atEnd()) {
            char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    std::unique_ptr<IJsonValue> parseValue() {
        if (atEnd()) {
            fail("unexpected end of input, expected a value");
        }
        char c = peek();
        switch (c) {
            case '{':
                return parseObject();
            case '[':
                return parseArray();
            case '"':
                return std::make_unique<NaiveJsonValue>(parseString());
            case 't':
                expectLiteral("true");
                return std::make_unique<NaiveJsonValue>(true);
            case 'f':
                expectLiteral("false");
                return std::make_unique<NaiveJsonValue>(false);
            case 'n':
                expectLiteral("null");
                return std::make_unique<NaiveJsonValue>();
            default:
                if (c == '-' || isDigit(c)) {
                    return std::make_unique<NaiveJsonValue>(parseNumber());
                }
                fail(std::string("unexpected character '") + c + "'");
        }
    }

    void expectLiteral(const std::string& literal) {
        if (text_.compare(pos_, literal.size(), literal) != 0) {
            fail("expected '" + literal + "'");
        }
        pos_ += literal.size();
    }

    std::unique_ptr<IJsonValue> parseArray() {
        ++pos_;  // '['
        NaiveJsonValue::Array items;
        skipWhitespace();
        if (!atEnd() && peek() == ']') {
            ++pos_;
            return std::make_unique<NaiveJsonValue>(std::move(items));
        }
        while (true) {
            skipWhitespace();
            items.push_back(parseValue());
            skipWhitespace();
            if (atEnd()) {
                fail("unterminated array");
            }
            char c = text_[pos_++];
            if (c == ']') {
                break;
            }
            if (c != ',') {
                fail("expected ',' or ']' in array");
            }
        }
        return std::make_unique<NaiveJsonValue>(std::move(items));
    }

    std::unique_ptr<IJsonValue> parseObject() {
        ++pos_;  // '{'
        NaiveJsonValue::Object items;
        skipWhitespace();
        if (!atEnd() && peek() == '}') {
            ++pos_;
            return std::make_unique<NaiveJsonValue>(std::move(items));
        }
        while (true) {
            skipWhitespace();
            if (atEnd() || peek() != '"') {
                fail("expected a string key in object");
            }
            std::string key = parseString();
            skipWhitespace();
            if (atEnd() || peek() != ':') {
                fail("expected ':' after object key");
            }
            ++pos_;
            skipWhitespace();
            items[std::move(key)] = parseValue();  // 重复键：后者覆盖前者
            skipWhitespace();
            if (atEnd()) {
                fail("unterminated object");
            }
            char c = text_[pos_++];
            if (c == '}') {
                break;
            }
            if (c != ',') {
                fail("expected ',' or '}' in object");
            }
        }
        return std::make_unique<NaiveJsonValue>(std::move(items));
    }

    std::string parseString() {
        ++pos_;  // 起始引号
        std::string out;
        while (true) {
            if (atEnd()) {
                fail("unterminated string");
            }
            unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') {
                break;
            }
            if (c == '\\') {
                if (atEnd()) {
                    fail("unterminated escape sequence");
                }
                char esc = text_[pos_++];
                switch (esc) {
                    case '"':
                        out.push_back('"');
                        break;
                    case '\\':
                        out.push_back('\\');
                        break;
                    case '/':
                        out.push_back('/');
                        break;
                    case 'b':
                        out.push_back('\b');
                        break;
                    case 'f':
                        out.push_back('\f');
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    case 'u':
                        appendUnicodeEscape(out);
                        break;
                    default:
                        fail(std::string("invalid escape '\\") + esc + "'");
                }
            } else if (c < 0x20) {
                fail("unescaped control character in string");
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return out;
    }

    unsigned readHex4() {
        if (pos_ + 4 > text_.size()) {
            fail("incomplete \\u escape");
        }
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            char h = text_[pos_++];
            int digit = 0;
            if (h >= '0' && h <= '9') {
                digit = h - '0';
            } else if (h >= 'a' && h <= 'f') {
                digit = h - 'a' + 10;
            } else if (h >= 'A' && h <= 'F') {
                digit = h - 'A' + 10;
            } else {
                fail("invalid hex digit in \\u escape");
            }
            value = value * 16 + static_cast<unsigned>(digit);
        }
        return value;
    }

    void appendUnicodeEscape(std::string& out) {
        unsigned code = readHex4();
        if (code >= 0xD800 && code <= 0xDBFF) {  // 高代理，尝试拼接低代理
            if (pos_ + 2 <= text_.size() && text_[pos_] == '\\' && text_[pos_ + 1] == 'u') {
                std::size_t saved = pos_;
                pos_ += 2;
                unsigned low = readHex4();
                if (low >= 0xDC00 && low <= 0xDFFF) {
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                } else {
                    pos_ = saved;  // 不是合法的低代理，让它单独解析
                    code = 0xFFFD;
                }
            } else {
                code = 0xFFFD;
            }
        } else if (code >= 0xDC00 && code <= 0xDFFF) {  // 孤立低代理
            code = 0xFFFD;
        }
        appendUtf8(out, code);
    }

    static void appendUtf8(std::string& out, unsigned code) {
        if (code <= 0x7F) {
            out.push_back(static_cast<char>(code));
        } else if (code <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else if (code <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (code >> 18)));
            out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }

    double parseNumber() {
        std::size_t start = pos_;
        if (peek() == '-') {
            ++pos_;
        }
        if (atEnd()) {
            fail("incomplete number");
        }
        if (peek() == '0') {
            ++pos_;
        } else if (peek() >= '1' && peek() <= '9') {
            while (!atEnd() && isDigit(peek())) {
                ++pos_;
            }
        } else {
            fail("invalid number");
        }
        if (!atEnd() && peek() == '.') {
            ++pos_;
            if (atEnd() || !isDigit(peek())) {
                fail("expected digit after decimal point");
            }
            while (!atEnd() && isDigit(peek())) {
                ++pos_;
            }
        }
        if (!atEnd() && (peek() == 'e' || peek() == 'E')) {
            ++pos_;
            if (!atEnd() && (peek() == '+' || peek() == '-')) {
                ++pos_;
            }
            if (atEnd() || !isDigit(peek())) {
                fail("expected digit in exponent");
            }
            while (!atEnd() && isDigit(peek())) {
                ++pos_;
            }
        }
        double value = 0.0;
        const char* begin = text_.data() + start;
        const char* end = text_.data() + pos_;
        auto result = std::from_chars(begin, end, value);
        if (result.ec != std::errc() || result.ptr != end) {
            fail("invalid number");
        }
        return value;
    }

    const std::string& text_;
    std::size_t pos_ = 0;
};

// ---- 序列化辅助 ----

void writeString(const std::string& value, std::string& out) {
    out.push_back('"');
    for (char ch : value) {
        unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c < 0x20) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0F]);
                    out.push_back(kHex[c & 0x0F]);
                } else {
                    out.push_back(ch);  // 非 ASCII 原样透传（UTF-8）
                }
        }
    }
    out.push_back('"');
}

void writeNumber(double value, std::string& out) {
    char buffer[64];
    if (isIntegralInRange(value)) {
        auto result = std::to_chars(buffer, buffer + sizeof(buffer), static_cast<std::int64_t>(value));
        out.append(buffer, result.ptr);
        return;
    }
    if (!std::isfinite(value)) {  // NaN / Inf 不是合法 JSON
        out += "null";
        return;
    }
    auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    out.append(buffer, result.ptr);
}

void writeIndent(std::string& out, int indent, int depth) {
    if (indent < 0) {
        return;
    }
    out.push_back('\n');
    out.append(static_cast<std::size_t>(indent) * static_cast<std::size_t>(depth), ' ');
}

void writeValue(const IJsonValue& value, std::string& out, int indent, int depth) {
    switch (value.type()) {
        case JsonType::kNull:
            out += "null";
            break;
        case JsonType::kBool:
            out += value.asBool() ? "true" : "false";
            break;
        case JsonType::kNumber:
            writeNumber(value.asNumber(), out);
            break;
        case JsonType::kString:
            writeString(value.asString(), out);
            break;
        case JsonType::kArray: {
            std::size_t count = value.size();
            out.push_back('[');
            for (std::size_t i = 0; i < count; ++i) {
                if (i != 0) {
                    out.push_back(',');
                }
                writeIndent(out, indent, depth + 1);
                writeValue(value.at(i), out, indent, depth + 1);
            }
            if (count != 0) {
                writeIndent(out, indent, depth);
            }
            out.push_back(']');
            break;
        }
        case JsonType::kObject: {
            std::size_t count = value.size();
            out.push_back('{');
            for (std::size_t i = 0; i < count; ++i) {
                if (i != 0) {
                    out.push_back(',');
                }
                writeIndent(out, indent, depth + 1);
                writeString(value.keyAt(i), out);
                out.push_back(':');
                if (indent >= 0) {
                    out.push_back(' ');
                }
                writeValue(value.valueAt(i), out, indent, depth + 1);
            }
            if (count != 0) {
                writeIndent(out, indent, depth);
            }
            out.push_back('}');
            break;
        }
    }
}

}  // namespace

// ---- ParseError ----

ParseError::ParseError(const std::string& message, std::size_t offset)
    : JsonError(message + " (at byte " + std::to_string(offset) + ")"), offset_(offset) {}

// ---- NaiveJsonValue ----

NaiveJsonValue::NaiveJsonValue(bool value) : storage_(value) {}
NaiveJsonValue::NaiveJsonValue(double value) : storage_(value) {}
NaiveJsonValue::NaiveJsonValue(std::string value) : storage_(std::move(value)) {}
NaiveJsonValue::NaiveJsonValue(Array items) : storage_(std::move(items)) {}
NaiveJsonValue::NaiveJsonValue(Object items) : storage_(std::move(items)) {}

JsonType NaiveJsonValue::type() const noexcept {
    if (std::holds_alternative<std::monostate>(storage_)) {
        return JsonType::kNull;
    }
    if (std::holds_alternative<bool>(storage_)) {
        return JsonType::kBool;
    }
    if (std::holds_alternative<double>(storage_)) {
        return JsonType::kNumber;
    }
    if (std::holds_alternative<std::string>(storage_)) {
        return JsonType::kString;
    }
    if (std::holds_alternative<Array>(storage_)) {
        return JsonType::kArray;
    }
    return JsonType::kObject;
}

bool NaiveJsonValue::asBool() const {
    if (const bool* value = std::get_if<bool>(&storage_)) {
        return *value;
    }
    throw TypeError("expected a JSON boolean");
}

std::int64_t NaiveJsonValue::asInt() const {
    double value = asNumber();
    if (!isIntegralInRange(value)) {
        throw TypeError("expected an integral JSON number");
    }
    return static_cast<std::int64_t>(value);
}

double NaiveJsonValue::asNumber() const {
    if (const double* value = std::get_if<double>(&storage_)) {
        return *value;
    }
    throw TypeError("expected a JSON number");
}

const std::string& NaiveJsonValue::asString() const {
    if (const std::string* value = std::get_if<std::string>(&storage_)) {
        return *value;
    }
    throw TypeError("expected a JSON string");
}

std::size_t NaiveJsonValue::size() const noexcept {
    if (const Array* items = std::get_if<Array>(&storage_)) {
        return items->size();
    }
    if (const Object* items = std::get_if<Object>(&storage_)) {
        return items->size();
    }
    return 0;
}

const IJsonValue& NaiveJsonValue::at(std::size_t index) const {
    const Array* items = std::get_if<Array>(&storage_);
    if (items == nullptr) {
        throw TypeError("expected a JSON array");
    }
    if (index >= items->size()) {
        throw std::out_of_range("JSON array index out of range");
    }
    return *(*items)[index];
}

const IJsonValue* NaiveJsonValue::find(const std::string& key) const noexcept {
    const Object* items = std::get_if<Object>(&storage_);
    if (items == nullptr) {
        return nullptr;
    }
    auto it = items->find(key);
    return it == items->end() ? nullptr : it->second.get();
}

const IJsonValue& NaiveJsonValue::operator[](const std::string& key) const {
    const Object* items = std::get_if<Object>(&storage_);
    if (items == nullptr) {
        throw TypeError("expected a JSON object");
    }
    auto it = items->find(key);
    if (it == items->end()) {
        throw std::out_of_range("missing JSON object key: " + key);
    }
    return *it->second;
}

const std::string& NaiveJsonValue::keyAt(std::size_t index) const {
    const Object* items = std::get_if<Object>(&storage_);
    if (items == nullptr) {
        throw TypeError("expected a JSON object");
    }
    if (index >= items->size()) {
        throw std::out_of_range("JSON object index out of range");
    }
    auto it = items->begin();
    std::advance(it, static_cast<std::ptrdiff_t>(index));
    return it->first;
}

const IJsonValue& NaiveJsonValue::valueAt(std::size_t index) const {
    const Object* items = std::get_if<Object>(&storage_);
    if (items == nullptr) {
        throw TypeError("expected a JSON object");
    }
    if (index >= items->size()) {
        throw std::out_of_range("JSON object index out of range");
    }
    auto it = items->begin();
    std::advance(it, static_cast<std::ptrdiff_t>(index));
    return *it->second;
}

const NaiveJsonValue::Array& NaiveJsonValue::elements() const {
    const Array* items = std::get_if<Array>(&storage_);
    if (items == nullptr) {
        throw TypeError("expected a JSON array");
    }
    return *items;
}

const NaiveJsonValue::Object& NaiveJsonValue::members() const {
    const Object* items = std::get_if<Object>(&storage_);
    if (items == nullptr) {
        throw TypeError("expected a JSON object");
    }
    return *items;
}

std::string NaiveJsonValue::dump(int indent) const {
    std::string out;
    writeValue(*this, out, indent, 0);
    return out;
}

// ---- NaiveJsonParser ----

std::unique_ptr<IJsonValue> NaiveJsonParser::parse(const std::string& text) const {
    Parser parser(text);
    return parser.parseDocument();
}

std::unique_ptr<IJsonValue> NaiveJsonParser::parseFile(const std::string& path) const {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw JsonError("failed to open JSON file: " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return parse(buffer.str());
}

}  // namespace json
}  // namespace mllama