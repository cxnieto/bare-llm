#pragma once

#include <cstdint>
#include <random>
#include <span>

#include "tokenizer.h"

namespace bare {

struct SamplerOptions {
    float temperature = 0.0f;
    std::size_t top_k = 40;
    float top_p = 0.95f;
    std::uint64_t seed = 1;
};

/// Picks the next token. With temperature 0 it is always the most likely one.
class Sampler {
public:
    explicit Sampler(SamplerOptions options) : options_(options), random_(options.seed) {}
    Token pick(std::span<const float> logits);

private:
    SamplerOptions options_;
    std::mt19937_64 random_;
};

Token most_likely(std::span<const float> logits);

}  // namespace bare
