#pragma once
#include <functional>
#include <thread>
#include <vector>
namespace mllama {
// Get the configured number of threads for parallel operations.
// Defaults to std::thread::hardware_concurrency().
int getThreadCount();

// Set the number of threads for parallel operations.
// Pass 0 to Reset to hardware_concurrency().
void setThreadCount(int n);

// Simple parallel for: split [0, n) into roughly equal chunks.
// Uses GetThreadCount() to decide how many threads to spawn.
// n 是按输出维度切分的任务，(begin, end]是具体线程任务执行的写入区间
void parallelFor(int n, const std::function<void(int begin, int end)>& fn);
}  // namespace mllama