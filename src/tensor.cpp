#include "tensor.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "pool.h"

namespace bare {
namespace {

constexpr std::size_t kBlock = 32;

float read_float(const std::byte* p) {
    float value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

/// There are only 65,536 half-precision numbers, so converting one is looking it up.
const std::vector<float> kHalves = [] {
    std::vector<float> values(65536);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = half_to_float(static_cast<std::uint16_t>(i));
    return values;
}();

float read_half(const std::byte* p) {
    std::uint16_t value;
    std::memcpy(&value, p, sizeof value);
    return kHalves[value];
}

/// 32 numbers of 4 bits: the low halves of the 16 bytes come first, then the high halves.
void unpack_nibbles(const std::byte* p, float* out) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < kBlock / 2; ++i) out[i] = static_cast<float>(bytes[i] & 15);
    for (std::size_t i = 0; i < kBlock / 2; ++i) out[i + kBlock / 2] = static_cast<float>(bytes[i] >> 4);
}

/// Turns one block into floats. Each format keeps a scale, and q4_1 also the lowest value of the block.
void unpack_block(Type type, const std::byte* p, float* out) {
    switch (type) {
        case Type::q4_0: {
            const float scale = read_half(p);
            unpack_nibbles(p + 2, out);
            for (std::size_t i = 0; i < kBlock; ++i) out[i] = (out[i] - 8.0f) * scale;
            break;
        }
        case Type::q4_1: {
            const float scale = read_half(p);
            const float low = read_half(p + 2);
            unpack_nibbles(p + 4, out);
            for (std::size_t i = 0; i < kBlock; ++i) out[i] = out[i] * scale + low;
            break;
        }
        case Type::q8_0: {
            const float scale = read_half(p);
            const auto* q = reinterpret_cast<const std::int8_t*>(p + 2);
            for (std::size_t i = 0; i < kBlock; ++i) out[i] = static_cast<float>(q[i]) * scale;
            break;
        }
        default: throw std::logic_error("not a block format");
    }
}

std::size_t block_bytes(Type type) {
    switch (type) {
        case Type::f32: return 4;
        case Type::f16: return 2;
        case Type::q4_0: return 2 + 16;
        case Type::q4_1: return 4 + 16;
        case Type::q8_0: return 2 + 32;
    }
    throw std::logic_error("unknown type");
}

float dot_floats(const float* a, const float* b, std::size_t n) {
    float sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

/// The scale of each block multiplies the whole sum once, instead of every weight.
template <Type type>
float dot_blocks(const std::byte* p, std::span<const float> x) {
    float total = 0;
    float q[kBlock];
    for (std::size_t i = 0; i < x.size(); i += kBlock) {
        const float* v = x.data() + i;
        const float scale = read_half(p);
        if constexpr (type == Type::q8_0) {
            const auto* bytes = reinterpret_cast<const std::int8_t*>(p + 2);
            for (std::size_t j = 0; j < kBlock; ++j) q[j] = static_cast<float>(bytes[j]);
            total += scale * dot_floats(q, v, kBlock);
            p += 2 + kBlock;
        } else {
            constexpr std::size_t header = type == Type::q4_1 ? 4 : 2;
            unpack_nibbles(p + header, q);
            float sum = 0;
            for (std::size_t j = 0; j < kBlock; ++j) sum += v[j];
            const float low = type == Type::q4_1 ? read_half(p + 2) : -8.0f * scale;
            total += scale * dot_floats(q, v, kBlock) + low * sum;
            p += header + kBlock / 2;
        }
    }
    return total;
}

}  // namespace

bool is_supported(std::uint32_t type) {
    return type <= 3 || type == 8;
}

std::size_t block_size(Type type) {
    return type == Type::f32 || type == Type::f16 ? 1 : kBlock;
}

std::size_t Tensor::row_bytes() const {
    return cols / block_size(type) * block_bytes(type);
}

float half_to_float(std::uint16_t half) {
    const std::uint32_t sign = (half & 0x8000u) << 16;
    const std::uint32_t exponent = (half >> 10) & 31;
    const std::uint32_t fraction = half & 0x3ffu;
    if (exponent == 0) {
        const float tiny = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -tiny : tiny;
    }
    const std::uint32_t wide = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (wide << 23) | (fraction << 13));
}

void unpack_row(const Tensor& m, std::size_t row, std::span<float> out) {
    const std::byte* p = m.row(row);
    if (m.type == Type::f32) {
        std::memcpy(out.data(), p, m.cols * sizeof(float));
    } else if (m.type == Type::f16) {
        for (std::size_t i = 0; i < m.cols; ++i) out[i] = read_half(p + 2 * i);
    } else {
        const std::size_t step = block_bytes(m.type);
        for (std::size_t i = 0; i < m.cols; i += kBlock, p += step) unpack_block(m.type, p, out.data() + i);
    }
}

float dot_row(const Tensor& m, std::size_t row, std::span<const float> x) {
    const std::byte* p = m.row(row);
    float sum = 0;
    if (block_size(m.type) == 1) {
        const std::size_t step = block_bytes(m.type);
        for (std::size_t i = 0; i < m.cols; ++i) {
            sum += (m.type == Type::f32 ? read_float(p + i * step) : read_half(p + i * step)) * x[i];
        }
        return sum;
    }
    switch (m.type) {
        case Type::q4_0: return dot_blocks<Type::q4_0>(p, x);
        case Type::q4_1: return dot_blocks<Type::q4_1>(p, x);
        default: return dot_blocks<Type::q8_0>(p, x);
    }
}

void multiply(const Tensor& m, std::span<const float> x, std::span<float> out, Pool& pool) {
    if (x.size() != m.cols || out.size() != m.rows) throw std::logic_error("sizes do not match");
    pool.run(m.rows, [&](std::size_t from, std::size_t to) {
        for (std::size_t i = from; i < to; ++i) out[i] = dot_row(m, i, x);
    });
}

float dot(std::span<const float> a, std::span<const float> b) {
    return dot_floats(a.data(), b.data(), a.size());
}

void add(std::span<float> a, std::span<const float> b) {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] += b[i];
}

void softmax(std::span<float> x) {
    const float top = *std::max_element(x.begin(), x.end());
    float sum = 0;
    for (float& v : x) sum += v = std::exp(v - top);
    for (float& v : x) v /= sum;
}

void rms_norm(std::span<const float> x, std::span<const float> weight, float epsilon, std::span<float> out) {
    const float scale = 1.0f / std::sqrt(dot(x, x) / static_cast<float>(x.size()) + epsilon);
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * scale * weight[i];
}

}  // namespace bare
