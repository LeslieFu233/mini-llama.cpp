#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace mllama {
namespace json {

// ============================================================================
// mllama::json —— 无第三方依赖的 JSON 工具（接口 + 朴素实现，仅用 C++17 标准库）
//
// 解析后得到一个只读 JSON 树（std::unique_ptr<IJsonValue>），通过 IJsonValue
// 接口读取，用 dump() 序列化；解析/类型错误分别抛 ParseError / TypeError。
//
// ---- 1. 解析文本或文件 ----
//   json::NaiveJsonParser parser;
//   auto doc   = parser.parse(text);                          // 失败抛 json::ParseError
//   auto vocab = parser.parseFile("models/tiny/vocab.json");   // I/O 失败抛 json::JsonError
//   const json::IJsonValue& root = *vocab;                    // doc/vocab 持有树的生命周期
//
// ---- 2. 类型判断与取值 ----
//   if (root.isArray()) { /* ... */ }
//   std::int64_t id  = root["id"].asInt();                    // 类型不符抛 json::TypeError
//   double       n   = root["score"].asNumber();
//   bool         sp  = root["special"].asBool();
//   std::string  s   = root["content"].asString();
//   // 带默认值：类型不符返回 fallback，不抛异常
//   int         timeout = static_cast<int>(root["timeout"].intOr(30));
//   std::string name    = root["name"].stringOr("default");
//
// ---- 3. 对象 / 数组访问 ----
//   root.contains("key");   // 是否存在该键
//   root.find("key");       // 不存在返回 nullptr，存在返回 const IJsonValue*
//   root["key"];            // 键不存在抛 std::out_of_range
//   root.size();            // 数组元素数 / 对象键数；标量为 0
//   root.at(0);             // 数组下标，越界抛 std::out_of_range
//   root.keyAt(i);          // 对象第 i 个键（顺序由实现决定）
//   root.valueAt(i);        // 对象第 i 个值
//
// ---- 4. 遍历 ----
//   for (std::size_t i = 0; i < root.size(); ++i) {           // 数组
//       const json::IJsonValue& item = root.at(i);
//       std::string content = item["content"].asString();
//   }
//   for (std::size_t i = 0; i < root.size(); ++i) {           // 对象
//       std::string key   = root.keyAt(i);
//       double      value = root.valueAt(i).numberOr(0);
//   }
//
// ---- 5. 序列化 ----
//   std::string compact = root.dump();    // 紧凑：{"a":1,"b":[2,3]}
//   std::string pretty  = root.dump(2);   // 美化：缩进 2 个空格
//
// ---- 6. 异常处理 ----
//   try {
//       auto v = parser.parse(text);
//   } catch (const json::ParseError& e) {
//       // e.what() 带描述，e.offset() 为出错字节偏移
//   } catch (const json::TypeError& e) {
//       // 以错误类型访问取值
//   }
//
// ---- 7. 面向接口（可替换实现 / 便于测试）----
//   void loadConfig(const json::IJsonParser& parser, const std::string& path) {
//       auto doc = parser.parseFile(path);
//       // ...
//   }
// ============================================================================

enum class JsonType { kNull, kBool, kNumber, kString, kArray, kObject };

// 所有 JSON 相关异常的基类。
class JsonError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// 输入不是合法 JSON 时抛出。offset() 为解析失败处的字节偏移（从 0 开始）。
class ParseError : public JsonError {
public:
    ParseError(const std::string& message, std::size_t offset);
    std::size_t offset() const noexcept { return offset_; }

private:
    std::size_t offset_;
};

// 以错误类型访问值时抛出，例如把数组当对象取、用整数下标索引对象。
class TypeError : public JsonError {
public:
    using JsonError::JsonError;
};

// 只读 JSON 节点接口。节点负责自身的类型化取值、容器访问与序列化。
class IJsonValue {
public:
    virtual ~IJsonValue() = default;
    IJsonValue(const IJsonValue&) = delete;
    IJsonValue& operator=(const IJsonValue&) = delete;
    IJsonValue(IJsonValue&&) = delete;
    IJsonValue& operator=(IJsonValue&&) = delete;

    virtual JsonType type() const noexcept = 0;

    bool isNull() const noexcept { return type() == JsonType::kNull; }
    bool isBool() const noexcept { return type() == JsonType::kBool; }
    bool isNumber() const noexcept { return type() == JsonType::kNumber; }
    bool isString() const noexcept { return type() == JsonType::kString; }
    bool isArray() const noexcept { return type() == JsonType::kArray; }
    bool isObject() const noexcept { return type() == JsonType::kObject; }

    // 类型化取值：类型不符抛 TypeError。asInt 仅接受整数值。
    virtual bool asBool() const = 0;
    virtual std::int64_t asInt() const = 0;
    virtual double asNumber() const = 0;
    virtual const std::string& asString() const = 0;

    // 带默认值的取值：类型不符时返回 fallback。
    bool boolOr(bool fallback) const {
        try {
            return asBool();
        } catch (const TypeError&) {
            return fallback;
        }
    }
    std::int64_t intOr(std::int64_t fallback) const {
        try {
            return asInt();
        } catch (const TypeError&) {
            return fallback;
        }
    }
    double numberOr(double fallback) const {
        try {
            return asNumber();
        } catch (const TypeError&) {
            return fallback;
        }
    }
    std::string stringOr(const std::string& fallback) const {
        try {
            return asString();
        } catch (const TypeError&) {
            return fallback;
        }
    }

    // 数组或对象的元素个数；标量返回 0。
    virtual std::size_t size() const noexcept = 0;
    bool empty() const noexcept { return size() == 0; }

    // 数组访问：越界抛 std::out_of_range，非数组抛 TypeError。
    virtual const IJsonValue& at(std::size_t index) const = 0;

    // 对象访问：键不存在时 find 返回 nullptr，operator[] 抛 std::out_of_range。
    virtual const IJsonValue* find(const std::string& key) const noexcept = 0;
    virtual const IJsonValue& operator[](const std::string& key) const = 0;
    bool contains(const std::string& key) const { return find(key) != nullptr; }

    // 对象按索引遍历（顺序由实现决定），越界抛 std::out_of_range。
    virtual const std::string& keyAt(std::size_t index) const = 0;
    virtual const IJsonValue& valueAt(std::size_t index) const = 0;

    // 序列化：indent < 0 输出紧凑格式，indent >= 0 按该缩进美化。
    virtual std::string dump(int indent = -1) const = 0;

protected:
    IJsonValue() = default;
};

// JSON 解析器接口：输入文本 / 文件，输出只读的 JSON 根节点。
class IJsonParser {
public:
    virtual ~IJsonParser() = default;
    IJsonParser(const IJsonParser&) = delete;
    IJsonParser& operator=(const IJsonParser&) = delete;
    IJsonParser(IJsonParser&&) = delete;
    IJsonParser& operator=(IJsonParser&&) = delete;

    virtual std::unique_ptr<IJsonValue> parse(const std::string& text) const = 0;
    virtual std::unique_ptr<IJsonValue> parseFile(const std::string& path) const = 0;

protected:
    IJsonParser() = default;
};

// ---- 朴素实现：递归下降解析 + variant 存储 ----

class NaiveJsonValue final : public IJsonValue {
public:
    using Array = std::vector<std::unique_ptr<IJsonValue>>;
    using Object = std::map<std::string, std::unique_ptr<IJsonValue>>;

    NaiveJsonValue() = default;  // null
    explicit NaiveJsonValue(bool value);
    explicit NaiveJsonValue(double value);
    explicit NaiveJsonValue(std::string value);
    explicit NaiveJsonValue(Array items);
    explicit NaiveJsonValue(Object items);

    JsonType type() const noexcept override;
    bool asBool() const override;
    std::int64_t asInt() const override;
    double asNumber() const override;
    const std::string& asString() const override;

    std::size_t size() const noexcept override;
    const IJsonValue& at(std::size_t index) const override;
    const IJsonValue* find(const std::string& key) const noexcept override;
    const IJsonValue& operator[](const std::string& key) const override;
    const std::string& keyAt(std::size_t index) const override;
    const IJsonValue& valueAt(std::size_t index) const override;

    // 直接暴露底层容器（O(1) 取出，可 O(n) 遍历）。
    // 仅当类型匹配时可用：elements() 需数组，members() 需对象，否则抛 TypeError。
    const Array& elements() const;
    const Object& members() const;

    std::string dump(int indent = -1) const override;

private:
    using Storage = std::variant<std::monostate, bool, double, std::string, Array, Object>;
    Storage storage_;
};

class NaiveJsonParser final : public IJsonParser {
public:
    std::unique_ptr<IJsonValue> parse(const std::string& text) const override;
    std::unique_ptr<IJsonValue> parseFile(const std::string& path) const override;
};

}  // namespace json
}  // namespace mllama