#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

namespace bare {

/// Threads that stay alive between calls, because a model multiplies hundreds of matrices per word.
class Pool {
public:
    explicit Pool(unsigned threads);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    /// Splits [0, count) in equal parts and waits until all of them are done. The work must not throw.
    void run(std::size_t count, const std::function<void(std::size_t, std::size_t)>& work);

    unsigned size() const { return static_cast<unsigned>(workers_.size()) + 1; }

private:
    void part(std::size_t index) const;

    std::vector<std::jthread> workers_;
    const std::function<void(std::size_t, std::size_t)>* work_ = nullptr;
    std::size_t count_ = 0;
    std::atomic<unsigned> round_{0};
    std::atomic<unsigned> pending_{0};
    std::atomic<bool> stop_{false};
};

}  // namespace bare
