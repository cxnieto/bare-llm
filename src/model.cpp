#include "model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bare {
namespace {

Config read_config(const Gguf& file, std::size_t context) {
    const auto kind = file.get<std::string>("general.architecture");
    if (kind != "llama" && kind != "qwen2") {
        throw FormatError("architecture " + kind + " is not supported, only llama and qwen2");
    }
    const auto size = [&](const std::string& key) {
        const auto value = file.get<std::int64_t>(kind + "." + key);
        if (value <= 0 || value > 1 << 24) throw FormatError("bad value in " + kind + "." + key);
        return static_cast<std::size_t>(value);
    };
    Config c{};
    c.qwen = kind == "qwen2";
    c.layers = size("block_count");
    c.width = size("embedding_length");
    c.hidden = size("feed_forward_length");
    c.heads = size("attention.head_count");
    c.kv_heads = size("attention.head_count_kv");
    c.context = std::min(context, size("context_length"));
    c.rope_base = static_cast<float>(file.get_or<double>(kind + ".rope.freq_base", 10000.0));
    c.epsilon = static_cast<float>(file.get<double>(kind + ".attention.layer_norm_rms_epsilon"));
    if (c.width % c.heads != 0 || c.heads % c.kv_heads != 0) throw FormatError("the heads do not divide the width");
    c.head_size = c.width / c.heads;
    c.vocabulary = file.tensor("token_embd.weight").rows;
    return c;
}

}  // namespace

Model::Model(const Gguf& file, std::size_t context, Pool& pool) : config_(read_config(file, context)), pool_(pool) {
    const auto& c = config_;
    const auto matrix = [&](const std::string& name, std::size_t rows, std::size_t cols) {
        const Tensor& t = file.tensor(name);
        if (t.rows != rows || t.cols != cols) throw FormatError(name + " does not have the expected size");
        return t;
    };
    const auto vector = [&](const std::string& name, std::size_t size) {
        std::vector<float> values(size);
        unpack_row(matrix(name, 1, size), 0, values);
        return values;
    };
    const std::size_t kv_width = c.kv_heads * c.head_size;

    embedding_ = matrix("token_embd.weight", c.vocabulary, c.width);
    output_ = file.has_tensor("output.weight") ? matrix("output.weight", c.vocabulary, c.width) : embedding_;
    output_norm_ = vector("output_norm.weight", c.width);
    for (std::size_t i = 0; i < c.layers; ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        Layer layer;
        layer.attention_norm = vector(prefix + "attn_norm.weight", c.width);
        layer.feed_norm = vector(prefix + "ffn_norm.weight", c.width);
        layer.q = matrix(prefix + "attn_q.weight", c.width, c.width);
        layer.k = matrix(prefix + "attn_k.weight", kv_width, c.width);
        layer.v = matrix(prefix + "attn_v.weight", kv_width, c.width);
        if (c.qwen) {
            layer.q_bias = vector(prefix + "attn_q.bias", c.width);
            layer.k_bias = vector(prefix + "attn_k.bias", kv_width);
            layer.v_bias = vector(prefix + "attn_v.bias", kv_width);
        }
        layer.output = matrix(prefix + "attn_output.weight", c.width, c.width);
        layer.gate = matrix(prefix + "ffn_gate.weight", c.hidden, c.width);
        layer.up = matrix(prefix + "ffn_up.weight", c.hidden, c.width);
        layer.down = matrix(prefix + "ffn_down.weight", c.width, c.hidden);
        layer.keys.resize(c.context * kv_width);
        layer.values.resize(c.context * kv_width);
        layers_.push_back(std::move(layer));
    }
    for (std::size_t i = 0; i < c.head_size; i += 2) {
        frequencies_.push_back(std::pow(c.rope_base, -static_cast<float>(i) / static_cast<float>(c.head_size)));
    }
    for (auto* buffer : {&x_, &norm_, &step_, &q_, &mixed_}) buffer->resize(c.width);
    for (auto* buffer : {&k_, &v_}) buffer->resize(kv_width);
    for (auto* buffer : {&gate_, &up_}) buffer->resize(c.hidden);
    logits_.resize(c.vocabulary);
}

/// Rotary position embedding: each pair of numbers turns by an angle that grows with the position.
/// GGUF stores the pairs of Llama side by side, and the ones of Qwen2 half a head apart.
void Model::rotate(std::span<float> head) const {
    for (std::size_t i = 0; i < frequencies_.size(); ++i) {
        const float angle = static_cast<float>(position_) * frequencies_[i];
        const float c = std::cos(angle), s = std::sin(angle);
        float& x = head[config_.qwen ? i : 2 * i];
        float& y = head[config_.qwen ? i + frequencies_.size() : 2 * i + 1];
        const float a = x, b = y;
        x = a * c - b * s;
        y = a * s + b * c;
    }
}

void Model::attention(Layer& layer, std::span<const float> x, std::span<float> out) {
    const auto& c = config_;
    const std::size_t size = c.head_size, kv_width = c.kv_heads * size, shared = c.heads / c.kv_heads;
    multiply(layer.q, x, q_, pool_);
    multiply(layer.k, x, k_, pool_);
    multiply(layer.v, x, v_, pool_);
    if (c.qwen) {
        add(q_, layer.q_bias);
        add(k_, layer.k_bias);
        add(v_, layer.v_bias);
    }
    for (std::size_t h = 0; h < c.heads; ++h) rotate(std::span(q_).subspan(h * size, size));
    for (std::size_t h = 0; h < c.kv_heads; ++h) rotate(std::span(k_).subspan(h * size, size));
    std::copy(k_.begin(), k_.end(), layer.keys.begin() + static_cast<std::ptrdiff_t>(position_ * kv_width));
    std::copy(v_.begin(), v_.end(), layer.values.begin() + static_cast<std::ptrdiff_t>(position_ * kv_width));

    pool_.run(c.heads, [&](std::size_t from, std::size_t to) {
        std::vector<float> weights(position_ + 1);
        for (std::size_t h = from; h < to; ++h) {
            const std::size_t column = h / shared * size;
            const auto query = std::span<const float>(q_).subspan(h * size, size);
            for (std::size_t t = 0; t <= position_; ++t) {
                const auto key = std::span<const float>(layer.keys).subspan(t * kv_width + column, size);
                weights[t] = dot(query, key) / std::sqrt(static_cast<float>(size));
            }
            softmax(weights);
            float* result = mixed_.data() + h * size;
            std::fill_n(result, size, 0.0f);
            for (std::size_t t = 0; t <= position_; ++t) {
                const float* value = layer.values.data() + t * kv_width + column;
                for (std::size_t i = 0; i < size; ++i) result[i] += weights[t] * value[i];
            }
        }
    });
    multiply(layer.output, mixed_, out, pool_);
}

/// SwiGLU: one projection decides how much of the other one passes.
void Model::feed_forward(const Layer& layer, std::span<const float> x, std::span<float> out) {
    multiply(layer.gate, x, gate_, pool_);
    multiply(layer.up, x, up_, pool_);
    for (std::size_t i = 0; i < gate_.size(); ++i) gate_[i] = gate_[i] / (1.0f + std::exp(-gate_[i])) * up_[i];
    multiply(layer.down, gate_, out, pool_);
}

std::span<const float> Model::next(Token token) {
    if (position_ >= config_.context) throw std::length_error("the context is full");
    if (token < 0 || static_cast<std::size_t>(token) >= config_.vocabulary) throw std::out_of_range("unknown token");
    unpack_row(embedding_, static_cast<std::size_t>(token), x_);
    for (auto& layer : layers_) {
        rms_norm(x_, layer.attention_norm, config_.epsilon, norm_);
        attention(layer, norm_, step_);
        add(x_, step_);
        rms_norm(x_, layer.feed_norm, config_.epsilon, norm_);
        feed_forward(layer, norm_, step_);
        add(x_, step_);
    }
    rms_norm(x_, output_norm_, config_.epsilon, norm_);
    multiply(output_, norm_, logits_, pool_);
    ++position_;
    return logits_;
}

}  // namespace bare
