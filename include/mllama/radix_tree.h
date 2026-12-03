#pragma once
#include <map>
#include <memory>
#include <vector>
namespace mllama {
class RadixTree {
public:
    RadixTree() = default;
    ~RadixTree() = default;
    RadixTree(const RadixTree&) = delete;
    RadixTree& operator=(const RadixTree&) = delete;
    RadixTree(RadixTree&&) noexcept = default;
    RadixTree& operator=(RadixTree&&) noexcept = default;
    void clear();
    bool empty() const;
    size_t size() const;

    void insert(const std::vector<int>& tokens);

    // 返回和radix树前缀命中最后的位置
    size_t longestPrefix(const std::vector<int>& tokens) const;

private:
    struct Node {
        std::vector<int> key;
        bool terminal = false;
        std::map<int, std::unique_ptr<Node>> children; // children的key代表key的第一个元素
    };

    static size_t commonPrefixLength(const std::vector<int>& a, size_t a_offset, const std::vector<int>& b);
    void insertInto(Node* parent, std::vector<int> suffix);

    Node root_;
    size_t terminal_count_ = 0;
};
}  // namespace mllama