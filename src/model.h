#pragma once

#include <span>
#include <vector>

#include "gguf.h"
#include "pool.h"
#include "tokenizer.h"

namespace bare {

struct Config {
    std::size_t layers, width, hidden, heads, kv_heads, head_size, vocabulary, context;
    float rope_base, epsilon;
    bool qwen;
};

/// A Llama or Qwen2 transformer. It reads one token at a time and remembers the keys and values of the earlier ones.
class Model {
public:
    /// The file must outlive the model, which only points to its weights.
    Model(const Gguf& file, std::size_t context, Pool& pool);

    /// Scores of every possible next token, valid until the next call.
    std::span<const float> next(Token token);

    void reset() { position_ = 0; }
    std::size_t position() const { return position_; }
    const Config& config() const { return config_; }

private:
    struct Layer {
        std::vector<float> attention_norm, feed_norm, q_bias, k_bias, v_bias;
        Tensor q, k, v, output, gate, up, down;
        std::vector<float> keys, values;
    };

    void attention(Layer& layer, std::span<const float> x, std::span<float> out);
    void feed_forward(const Layer& layer, std::span<const float> x, std::span<float> out);
    void rotate(std::span<float> head) const;

    Config config_;
    Pool& pool_;
    Tensor embedding_, output_;
    std::vector<float> output_norm_, frequencies_;
    std::vector<Layer> layers_;
    std::vector<float> x_, norm_, step_, q_, k_, v_, mixed_, gate_, up_, logits_;
    std::size_t position_ = 0;
};

}  // namespace bare
