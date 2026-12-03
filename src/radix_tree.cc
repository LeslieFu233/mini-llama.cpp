#include "mllama/radix_tree.h"

namespace mllama {
void RadixTree::clear() {
    root_.children.clear();
    root_.terminal = false;
    root_.key.clear();
    terminal_count_ = 0;
}

bool RadixTree::empty() const {
    return terminal_count_ == 0;
}

size_t RadixTree::size() const {
    return terminal_count_;
}

size_t RadixTree::commonPrefixLength(const std::vector<int>& a, size_t a_offset, const std::vector<int>& b) {
    size_t i = 0;
    while (a_offset + i < a.size() && i < b.size() && a[a_offset + i] == b[i]) {
        ++i;
    }
    return i;
}

void RadixTree::insert(const std::vector<int>& tokens) {
    if (tokens.empty()) {
        if (!root_.terminal) {
            root_.terminal = true;
            ++terminal_count_;
        }
        return;
    }
    insertInto(&root_, tokens);
}

void RadixTree::insertInto(Node* parent, std::vector<int> suffix) {
    auto child_it = parent->children.find(suffix[0]);
    // 与任何child都不匹配，直接当作新child挂载
    if (child_it == parent->children.end()) {
        auto child = std::make_unique<Node>();
        child->key = std::move(suffix);
        child->terminal = true;
        parent->children[child->key[0]] = std::move(child);
        ++terminal_count_;
        return;
    }
    std::unique_ptr<Node>& child = child_it->second;
    // common <= child->key.size()
    size_t common = commonPrefixLength(suffix, 0, child->key);
    // 如果公共部分等于child的key长度，则suffix和child是完全匹配的，直接挂载在child上就行
    if (common == child->key.size()) {
        // 这里说明child和suffix相等，那就不能重复挂载了
        if (common == suffix.size()) {
            if (!child->terminal) {
                child->terminal = true;
                ++terminal_count_;
            }
            return;
        }
        std::vector<int> remaining(suffix.begin() + static_cast<long>(common), suffix.end());
        // 挂载到child上
        insertInto(child.get(), std::move(remaining));
        return;
    }

    // 如果公共部分小于child的key长度，那就要做切分了，因为此时公共前缀已经不是child->key，需要做切分
    auto split = std::make_unique<Node>();
    split->key.assign(child->key.begin(), child->key.begin() + static_cast<long>(common));
    // child->key = |---common---|---key.size()-common---|
    child->key.erase(child->key.begin(), child->key.begin() + static_cast<long>(common));
    // child->key = |---key.size()（原来的）-common---|
    // 所以这个其实是擦除公共头后的first，需要接在分离节点后面
    int old_child_first = child->key[0];
    split->children[old_child_first] = std::move(child);
    if (common == suffix.size()) {
        split->terminal = true;
        terminal_count_++;
    } else {
        auto new_child = std::make_unique<Node>();
        new_child->key.assign(suffix.begin() + static_cast<long>(common), suffix.end());
        new_child->terminal = true;
        split->children[new_child->key[0]] = std::move(new_child);
        terminal_count_++;
    }
    child_it->second = std::move(split);
}

size_t RadixTree::longestPrefix(const std::vector<int>& tokens) const {
    if (tokens.empty()) {
        return 0;
    }

    const Node* node = &root_;
    size_t pos = 0;
    while (pos < tokens.size()) {
        auto child_it = node->children.find(tokens[pos]);
        if (child_it == node->children.end()) {
            return pos;
        }

        const Node* child = child_it->second.get();
        size_t common = commonPrefixLength(tokens, pos, child->key);
        pos += common;
        if (common < child->key.size()) {
            return pos;
        }
        node = child;
    }
    return pos;
}
}  // namespace mllama