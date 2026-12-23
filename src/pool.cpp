#include "pool.h"

#include <algorithm>

namespace bare {

Pool::Pool(unsigned threads) {
    for (unsigned i = 1; i < std::max(1u, threads); ++i) {
        workers_.emplace_back([this, i] {
            unsigned seen = 0;
            for (;;) {
                round_.wait(seen);
                seen = round_.load();
                if (stop_) return;
                part(i);
                if (pending_.fetch_sub(1) == 1) pending_.notify_one();
            }
        });
    }
}

Pool::~Pool() {
    stop_ = true;
    round_.fetch_add(1);
    round_.notify_all();
}

void Pool::part(std::size_t index) const {
    const std::size_t parts = workers_.size() + 1;
    const std::size_t from = count_ * index / parts;
    const std::size_t to = count_ * (index + 1) / parts;
    if (from < to) (*work_)(from, to);
}

void Pool::run(std::size_t count, const std::function<void(std::size_t, std::size_t)>& work) {
    work_ = &work;
    count_ = count;
    pending_ = static_cast<unsigned>(workers_.size());
    round_.fetch_add(1);
    round_.notify_all();
    part(0);
    for (unsigned left = pending_; left != 0; left = pending_) pending_.wait(left);
}

}  // namespace bare
