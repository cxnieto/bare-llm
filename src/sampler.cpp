#include "sampler.h"

#include <algorithm>
#include <numeric>
#include <vector>

#include "tensor.h"

namespace bare {

Token most_likely(std::span<const float> logits) {
    return static_cast<Token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

Token Sampler::pick(std::span<const float> logits) {
    if (options_.temperature <= 0) return most_likely(logits);
    std::vector<Token> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    const std::size_t keep = options_.top_k == 0 ? order.size() : std::min(options_.top_k, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](Token a, Token b) { return logits[a] > logits[b]; });
    std::vector<float> chances(keep);
    for (std::size_t i = 0; i < keep; ++i) chances[i] = logits[order[i]] / options_.temperature;
    softmax(chances);

    float total = 0;
    std::size_t kept = 0;
    while (kept < keep && (kept == 0 || total < options_.top_p)) total += chances[kept++];
    // Dividing by hand gives the same numbers with every compiler, which the standard distributions do not promise.
    float target = static_cast<float>(static_cast<double>(random_() >> 11) * 0x1p-53) * total;
    for (std::size_t i = 0; i + 1 < kept; ++i) {
        if (target < chances[i]) return order[i];
        target -= chances[i];
    }
    return order[kept - 1];
}

}  // namespace bare
