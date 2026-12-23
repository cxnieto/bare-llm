#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace bare {

class Pool;

/// Weight formats this program can read. The numbers are the ones GGUF uses.
enum class Type : std::uint32_t { f32 = 0, f16 = 1, q4_0 = 2, q4_1 = 3, q8_0 = 8 };

bool is_supported(std::uint32_t type);
std::size_t block_size(Type type);

/// A matrix stored by rows inside the model file. It does not own the memory.
struct Tensor {
    Type type = Type::f32;
    std::size_t rows = 0;
    std::size_t cols = 0;
    const std::byte* data = nullptr;

    std::size_t row_bytes() const;
    const std::byte* row(std::size_t i) const { return data + i * row_bytes(); }
};

float half_to_float(std::uint16_t half);
void unpack_row(const Tensor& m, std::size_t row, std::span<float> out);
float dot_row(const Tensor& m, std::size_t row, std::span<const float> x);

/// out = m * x, with the rows shared between threads.
void multiply(const Tensor& m, std::span<const float> x, std::span<float> out, Pool& pool);

float dot(std::span<const float> a, std::span<const float> b);
void add(std::span<float> a, std::span<const float> b);
void softmax(std::span<float> x);
void rms_norm(std::span<const float> x, std::span<const float> weight, float epsilon, std::span<float> out);

}  // namespace bare
