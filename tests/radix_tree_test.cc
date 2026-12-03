// tests/radix_tree_test.cc —— mllama::RadixTree（radix_tree.h / radix_tree.cc）的 gtest 用例。
//
// 覆盖接口：insert / longestPrefix / clear / empty / size 及移动语义。
//
// 语义契约：
//   1. 树存"不同"的 token 序列集合；size() = 不同序列数（含空序列），重复插入不计数；
//   2. longestPrefix(q) = q 在树内的最长前缀长度（经过非 terminal 节点也算命中——
//      即插过 [1,2,3] 时查 [1,2] 返回 2；这是前缀复用语义）；
//   3. insert({}) 插入空序列（挂在 root），longestPrefix({}) 恒为 0；
//   4. clear() 后完全回到初始态并可复用；
//   5. 移动构造/赋值把树的所有权交给目标对象（源对象按 C++ 惯例应至少可安全
//      析构、可 clear() 后复用）。
//
// 测试方法侧重：
//   - 结构操作（分裂/合并/扩展）是私有的，用"查询结果黑盒等价"验证：
//     同一集合以不同顺序插入 -> 任何查询结果必须一致（不变式）；
//   - 对抗性场景：短序列后插长序列、长序列后插短序列（触发分裂）、分裂后再
//     扩展分支、重复 token 序列、多根分支。
//
// 运行：ctest --test-dir build -R RadixTree --output-on-failure

#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mllama/radix_tree.h"

namespace mllama {
namespace {

// ==================== 查询语义 ====================

TEST(RadixTreeQueryTest, EmptyTreeHasNoMatch) {
    const RadixTree tree;

    EXPECT_TRUE(tree.empty());
    EXPECT_EQ(tree.size(), 0U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3}), 0U);
    EXPECT_EQ(tree.longestPrefix({}), 0U);
}

TEST(RadixTreeQueryTest, LongestPrefixMatchesWholeSequence) {
    RadixTree tree;
    tree.insert({1, 2, 3});

    EXPECT_EQ(tree.longestPrefix({1, 2, 3}), 3U);
}

TEST(RadixTreeQueryTest, LongestPrefixMatchesProperPrefixes) {
    // 契约 2：非 terminal 前缀也算命中（[1,2] 未插入，但作为 [1,2,3] 的前缀可复用）
    RadixTree tree;
    tree.insert({1, 2, 3});

    EXPECT_EQ(tree.longestPrefix({1}), 1U);
    EXPECT_EQ(tree.longestPrefix({1, 2}), 2U);
}

TEST(RadixTreeQueryTest, LongestPrefixStopsAtDivergence) {
    RadixTree tree;
    tree.insert({1, 2, 3});

    EXPECT_EQ(tree.longestPrefix({1, 2, 9}), 2U);  // 第 3 个 token 分叉
    EXPECT_EQ(tree.longestPrefix({1, 9}), 1U);
    EXPECT_EQ(tree.longestPrefix({9}), 0U);
}

TEST(RadixTreeQueryTest, LongestPrefixOfLongerQueryReturnsStoredPrefix) {
    RadixTree tree;
    tree.insert({1, 2});

    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 4}), 2U);
}

TEST(RadixTreeQueryTest, LongestPrefixOnEmptyQueryIsZero) {
    RadixTree tree;
    tree.insert({1, 2, 3});

    EXPECT_EQ(tree.longestPrefix({}), 0U);
}

TEST(RadixTreeQueryTest, LongestPrefixAfterSplit) {
    // 先长后短触发分裂：root -> [1,2] -> [3]
    RadixTree tree;
    tree.insert({1, 2, 3});
    tree.insert({1, 2});

    EXPECT_EQ(tree.longestPrefix({1, 2, 3}), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2}), 2U);
    EXPECT_EQ(tree.longestPrefix({1}), 1U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 4}), 2U);  // [1,2] 之后分叉
}

TEST(RadixTreeQueryTest, LongestPrefixWithDuplicateTokens) {
    RadixTree tree;
    tree.insert({1, 1, 1});

    EXPECT_EQ(tree.longestPrefix({1, 1}), 2U);
    EXPECT_EQ(tree.longestPrefix({1, 1, 1, 1}), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 1, 2}), 2U);
}

// ==================== 插入与计数 ====================

TEST(RadixTreeInsertTest, InsertSingleSequence) {
    RadixTree tree;
    tree.insert({1, 2, 3});

    EXPECT_FALSE(tree.empty());
    EXPECT_EQ(tree.size(), 1U);
}

TEST(RadixTreeInsertTest, DuplicateInsertCountsOnce) {
    RadixTree tree;
    tree.insert({1, 2});
    tree.insert({1, 2});
    tree.insert({1, 2});

    EXPECT_EQ(tree.size(), 1U);
}

TEST(RadixTreeInsertTest, SizeCountsPrefixRelatedSequences) {
    RadixTree tree;
    tree.insert({1});
    tree.insert({1, 2});
    tree.insert({1, 2, 3});

    EXPECT_EQ(tree.size(), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3}), 3U);
}

TEST(RadixTreeInsertTest, SizeCountsEmptySequenceOnce) {
    RadixTree tree;
    tree.insert({});
    tree.insert({});

    EXPECT_EQ(tree.size(), 1U);

    tree.insert({1});
    EXPECT_EQ(tree.size(), 2U);
}

TEST(RadixTreeInsertTest, DivergentTailsSharePrefixNode) {
    RadixTree tree;
    tree.insert({1, 2, 3, 4});
    tree.insert({1, 2, 3, 5});

    EXPECT_EQ(tree.size(), 2U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 4}), 4U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 5}), 4U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 6}), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3}), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2}), 2U);
}

TEST(RadixTreeInsertTest, SplitOnShorterPrefixInsert) {
    // 逐层后插短序列，连续触发分裂：[1,2,3] -> [1,2] -> [1]
    RadixTree tree;
    tree.insert({1, 2, 3});
    tree.insert({1, 2});
    tree.insert({1});

    EXPECT_EQ(tree.size(), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3}), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2}), 2U);
    EXPECT_EQ(tree.longestPrefix({1}), 1U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 4}), 2U);
    EXPECT_EQ(tree.longestPrefix({1, 4}), 1U);
}

TEST(RadixTreeInsertTest, ExtendAfterSplit) {
    // 分裂后再向既有分支追加更长序列
    RadixTree tree;
    tree.insert({1, 2, 3, 4});
    tree.insert({1, 2, 3, 5});     // 分裂出 [1,2,3]
    tree.insert({1, 2, 3, 4, 6});  // 沿 [4] 分支下探

    EXPECT_EQ(tree.size(), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 4, 6}), 5U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 4, 7}), 4U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 3, 5, 7}), 4U);
}

TEST(RadixTreeInsertTest, MultipleRootBranches) {
    RadixTree tree;
    tree.insert({1, 2});
    tree.insert({2, 2});
    tree.insert({3});

    EXPECT_EQ(tree.size(), 3U);
    EXPECT_EQ(tree.longestPrefix({1, 2, 9}), 2U);
    EXPECT_EQ(tree.longestPrefix({2, 2}), 2U);
    EXPECT_EQ(tree.longestPrefix({3, 1}), 1U);
    EXPECT_EQ(tree.longestPrefix({4}), 0U);
}

TEST(RadixTreeInsertTest, InsertOrderDoesNotMatter) {
    // 黑盒不变式：同一集合任意插入顺序，查询结果一致（验证分裂/合并结构正确）
    const std::vector<std::vector<int>> kSet = {
        {1, 2, 3}, {1, 2}, {1, 4}, {2}, {1, 2, 3, 4}, {1, 2, 3}, {1},
    };
    RadixTree forward;
    for (const auto& seq : kSet) {
        forward.insert(seq);
    }
    RadixTree backward;
    for (auto it = kSet.rbegin(); it != kSet.rend(); ++it) {
        backward.insert(*it);
    }

    EXPECT_EQ(forward.size(), backward.size());
    const std::vector<std::vector<int>> kQueries = {
        {}, {1}, {1, 2}, {1, 2, 3}, {1, 2, 3, 4}, {1, 2, 3, 5}, {1, 4, 9}, {2, 1}, {2}, {3},
    };
    for (const auto& query : kQueries) {
        EXPECT_EQ(forward.longestPrefix(query), backward.longestPrefix(query)) << "query differs";
    }
}

// ==================== 契约：生命周期 ====================

TEST(RadixTreeContractTest, ClearResetsTree) {
    RadixTree tree;
    tree.insert({1, 2});
    tree.insert({3});
    tree.clear();

    EXPECT_TRUE(tree.empty());
    EXPECT_EQ(tree.size(), 0U);
    EXPECT_EQ(tree.longestPrefix({1, 2}), 0U);

    tree.insert({1, 2});  // 清空后可复用，计数从头开始
    EXPECT_EQ(tree.size(), 1U);
}

TEST(RadixTreeContractTest, MoveTransfersOwnership) {
    RadixTree source;
    source.insert({1, 2, 3});
    source.insert({4});

    RadixTree target = std::move(source);

    EXPECT_EQ(target.size(), 2U);
    EXPECT_EQ(target.longestPrefix({1, 2, 3}), 3U);
    EXPECT_EQ(target.longestPrefix({4, 5}), 1U);

    // 源对象按惯例至少应可安全清空并复用
    source.clear();
    source.insert({9});
    EXPECT_EQ(source.size(), 1U);
    EXPECT_EQ(source.longestPrefix({9}), 1U);
}

TEST(RadixTreeContractTest, LongestPrefixNeverExceedsInputLength) {
    RadixTree tree;
    tree.insert({1, 2, 3, 4});
    tree.insert({1, 2, 5});
    tree.insert({7});

    for (const auto& query : std::vector<std::vector<int>>{{1, 2, 3, 4, 5, 6}, {1, 2}, {7, 7}, {}}) {
        EXPECT_LE(tree.longestPrefix(query), query.size());
    }
}

}  // namespace
}  // namespace mllama
