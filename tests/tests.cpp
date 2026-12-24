#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <string>

#include "gguf.h"
#include "model.h"
#include "pool.h"
#include "sampler.h"
#include "tensor.h"
#include "tokenizer.h"

namespace {

int failures = 0;

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            std::cerr << __FILE__ << ':' << __LINE__ << ": " << #condition << '\n';   \
            ++failures;                                                               \
        }                                                                             \
    } while (false)

template <class Error>
bool throws(const std::function<void()>& action) {
    try {
        action();
    } catch (const Error&) {
        return true;
    }
    return false;
}

/// Writes small GGUF files, so the tests do not need to download a model.
class Writer {
public:
    template <class T>
    Writer& put(T value) {
        const auto* p = reinterpret_cast<const std::byte*>(&value);
        bytes.insert(bytes.end(), p, p + sizeof value);
        return *this;
    }
    Writer& text(const std::string& s) {
        put<std::uint64_t>(s.size());
        for (const char c : s) put(c);
        return *this;
    }
    Writer& integer(const std::string& key, std::uint32_t value) { return text(key).put<std::uint32_t>(4).put(value); }
    Writer& real(const std::string& key, float value) { return text(key).put<std::uint32_t>(6).put(value); }
    Writer& string(const std::string& key, const std::string& value) { return text(key).put<std::uint32_t>(8).text(value); }

    std::vector<std::byte> bytes;
};

std::vector<std::byte> tiny_model(const std::string& kind = "llama") {
    constexpr std::uint32_t width = 8, hidden = 12, heads = 2, kv_heads = 1, vocabulary = 10, layers = 2;
    std::vector<std::pair<std::string, std::pair<std::uint64_t, std::uint64_t>>> shapes = {
        {"token_embd.weight", {width, vocabulary}}, {"output_norm.weight", {width, 0}}};
    for (std::uint32_t i = 0; i < layers; ++i) {
        const auto name = [&](const char* part) { return "blk." + std::to_string(i) + "." + part + ".weight"; };
        shapes.push_back({name("attn_norm"), {width, 0}});
        shapes.push_back({name("ffn_norm"), {width, 0}});
        shapes.push_back({name("attn_q"), {width, width}});
        shapes.push_back({name("attn_k"), {width, width / heads * kv_heads}});
        shapes.push_back({name("attn_v"), {width, width / heads * kv_heads}});
        shapes.push_back({name("attn_output"), {width, width}});
        shapes.push_back({name("ffn_gate"), {width, hidden}});
        shapes.push_back({name("ffn_up"), {width, hidden}});
        shapes.push_back({name("ffn_down"), {hidden, width}});
        if (kind != "qwen2") continue;
        const auto bias = [&](const char* part) { return "blk." + std::to_string(i) + "." + part + ".bias"; };
        shapes.push_back({bias("attn_q"), {width, 0}});
        shapes.push_back({bias("attn_k"), {width / heads * kv_heads, 0}});
        shapes.push_back({bias("attn_v"), {width / heads * kv_heads, 0}});
    }
    Writer w;
    w.put<std::uint32_t>(0x46554747).put<std::uint32_t>(3).put<std::uint64_t>(shapes.size()).put<std::uint64_t>(8);
    w.string("general.architecture", kind);
    w.integer(kind + ".block_count", layers).integer(kind + ".embedding_length", width);
    w.integer(kind + ".feed_forward_length", hidden).integer(kind + ".attention.head_count", heads);
    w.integer(kind + ".attention.head_count_kv", kv_heads).integer(kind + ".context_length", 16);
    w.real(kind + ".attention.layer_norm_rms_epsilon", 1e-5f);
    std::uint64_t offset = 0;
    for (const auto& [name, shape] : shapes) {
        const auto [cols, rows] = shape;
        w.text(name).put<std::uint32_t>(rows ? 2 : 1).put(cols);
        if (rows) w.put(rows);
        w.put<std::uint32_t>(0).put(offset);
        offset += (cols * std::max<std::uint64_t>(rows, 1) * 4 + 31) / 32 * 32;
    }
    while (w.bytes.size() % 32) w.put<char>(0);
    std::mt19937 random(7);
    for (std::uint64_t i = 0; i < offset / 4; ++i) w.put(static_cast<float>(random() % 2000) / 1000.0f - 1.0f);
    return w.bytes;
}

void test_half() {
    CHECK(bare::half_to_float(0x3c00) == 1.0f);
    CHECK(bare::half_to_float(0xc000) == -2.0f);
    CHECK(bare::half_to_float(0x3555) > 0.3332f && bare::half_to_float(0x3555) < 0.3334f);
    CHECK(bare::half_to_float(0x0001) == 0x1p-24f);
    CHECK(bare::half_to_float(0x8000) == 0.0f);
    CHECK(bare::half_to_float(0x7bff) == 65504.0f);
}

void test_dot_products_match_unpacked_rows() {
    std::mt19937 random(3);
    std::vector<float> x(64), row(64);
    for (auto& v : x) v = static_cast<float>(random() % 1000) / 500.0f - 1.0f;
    for (const auto type : {bare::Type::f32, bare::Type::f16, bare::Type::q4_0, bare::Type::q4_1, bare::Type::q8_0}) {
        bare::Tensor m{type, 3, 64, nullptr};
        std::vector<std::byte> data(m.row_bytes() * m.rows);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::byte>(random() & 255);
        const std::uint16_t scale = 0x3266, low = 0xb800;
        const std::size_t block = m.row_bytes() / 2;
        for (std::size_t at = 0; at < data.size(); at += block) {
            if (type == bare::Type::f32) {
                for (std::size_t i = 0; i < block; i += 4) {
                    const float v = static_cast<float>(random() % 100) / 50.0f;
                    std::memcpy(&data[at + i], &v, 4);
                }
            } else if (type == bare::Type::f16) {
                for (std::size_t i = 0; i < block; i += 2) std::memcpy(&data[at + i], &scale, 2);
            } else {
                std::memcpy(&data[at], &scale, 2);
                if (type == bare::Type::q4_1) std::memcpy(&data[at + 2], &low, 2);
            }
        }
        m.data = data.data();
        for (std::size_t r = 0; r < m.rows; ++r) {
            bare::unpack_row(m, r, row);
            double expected = 0;
            for (std::size_t i = 0; i < row.size(); ++i) expected += static_cast<double>(row[i]) * x[i];
            CHECK(std::abs(bare::dot_row(m, r, x) - expected) < 1e-3 * (1 + std::abs(expected)));
        }
    }
}

void test_pool_covers_everything_once() {
    for (const unsigned threads : {1u, 2u, 5u}) {
        bare::Pool pool(threads);
        for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{1000}}) {
            std::vector<std::atomic<int>> seen(count);
            for (int round = 0; round < 50; ++round) {
                pool.run(count, [&](std::size_t from, std::size_t to) {
                    for (std::size_t i = from; i < to; ++i) ++seen[i];
                });
            }
            CHECK(std::all_of(seen.begin(), seen.end(), [](const auto& n) { return n == 50; }));
        }
    }
}

void test_word_split() {
    using Words = std::vector<std::string>;
    const auto split = [](const char* text) { return bare::Tokenizer::split(text); };
    CHECK(split("Hello world") == (Words{"Hello", " world"}));
    CHECK(split("it's  fine") == (Words{"it", "'s", " ", " fine"}));
    CHECK(split("in 2026") == (Words{"in", " ", "2", "0", "2", "6"}));
    CHECK(split("a\n\n b  ") == (Words{"a", "\n\n", " b", "  "}));
    CHECK(split("¿Qué tal?") == (Words{"¿", "Qué", " tal", "?"}));
    CHECK(split("x = y;") == (Words{"x", " =", " y", ";"}));
    CHECK(split("").empty());
}

void test_qwen_word_split() {
    using Words = std::vector<std::string>;
    const auto split = [](const char* text) { return bare::Tokenizer::split_qwen(text); };
    CHECK(split("Hello world") == (Words{"Hello", " world"}));
    CHECK(split("IT'S  fine") == (Words{"IT", "'S", " ", " fine"}));
    CHECK(split("in 2026") == (Words{"in", " ", "2", "0", "2", "6"}));
    CHECK(split("a \n\n b  ") == (Words{"a", " \n\n", " b", "  "}));
    CHECK(split("¿Qué tal?\n\nBien") == (Words{"¿Qué", " tal", "?\n\n", "Bien"}));
    CHECK(split("x = (y);") == (Words{"x", " =", " (", "y", ");"}));
    CHECK(split("").empty());
}

void test_bpe() {
    // "Ġ" is how GPT-2 writes a space.
    const bare::Tokenizer t({"a", "b", "c", "Ġ", "ab", "abc", "Ġab", "<|end|>", "<", "|", "e", "n", "d", ">"},
                            {"a b", "ab c", "Ġ ab"}, {1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1});
    CHECK(t.encode("abc") == (std::vector<bare::Token>{5}));
    CHECK(t.encode("ab ab") == (std::vector<bare::Token>{4, 6}));
    CHECK(t.encode("a<|end|>b", true) == (std::vector<bare::Token>{0, 7, 1}));
    const auto plain = t.encode("a<|end|>b");
    CHECK(std::find(plain.begin(), plain.end(), 7) == plain.end());
    CHECK(t.decode(6) == " ab");
    CHECK(t.decode(7).empty());
    CHECK(t.find("nope") == -1);
}

void test_sampler() {
    const std::vector<float> logits = {0.1f, 3.0f, 2.9f, -5.0f};
    CHECK(bare::Sampler({}).pick(logits) == 1);
    bare::Sampler a({.temperature = 1.0f, .seed = 9}), b({.temperature = 1.0f, .seed = 9});
    std::vector<int> seen(4);
    for (int i = 0; i < 2000; ++i) {
        const auto token = a.pick(logits);
        CHECK(token == b.pick(logits));
        ++seen[token];
    }
    CHECK(seen[1] > 800 && seen[2] > 700 && seen[3] == 0);
    bare::Sampler only_best({.temperature = 1.0f, .top_k = 1});
    CHECK(only_best.pick(logits) == 1);
    bare::Sampler narrow({.temperature = 1.0f, .top_k = 0, .top_p = 0.01f});
    CHECK(narrow.pick(logits) == 1);
}

void test_model(const std::string& kind) {
    const auto file = bare::Gguf::parse(tiny_model(kind));
    bare::Pool one(1), three(3);
    bare::Model a(file, 64, one), b(file, 64, three);
    CHECK(a.config().context == 16);
    std::vector<std::vector<float>> first;
    for (const bare::Token token : {1, 2, 3, 2}) {
        const auto x = a.next(token);
        const auto y = b.next(token);
        CHECK(std::equal(x.begin(), x.end(), y.begin()));
        CHECK(std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }));
        first.emplace_back(x.begin(), x.end());
    }
    CHECK(first[1] != first[3]);
    a.reset();
    const auto again = a.next(1);
    CHECK(std::equal(again.begin(), again.end(), first[0].begin()));
    CHECK(throws<std::out_of_range>([&] { a.next(10); }));
    CHECK(throws<std::out_of_range>([&] { a.next(-1); }));
    for (int i = 1; i < 16; ++i) a.next(1);
    CHECK(throws<std::length_error>([&] { a.next(1); }));
}

/// A cut or altered file must end in an error, never in reading memory that is not ours.
void test_damaged_files(const std::string& kind) {
    const auto good = tiny_model(kind);
    for (std::size_t size = 0; size < good.size(); size += size < 2000 ? 1 : 97) {
        const std::vector<std::byte> cut(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(size));
        CHECK(throws<bare::FormatError>([&] { bare::Gguf::parse(cut); }));
    }
    std::mt19937 random(11);
    bare::Pool pool(1);
    for (int i = 0; i < 3000; ++i) {
        auto bad = good;
        for (int n = 0; n < 3; ++n) bad[random() % 1500] = static_cast<std::byte>(random() & 255);
        try {
            const auto file = bare::Gguf::parse(std::move(bad));
            bare::Model model(file, 16, pool);
            model.next(1);
        } catch (const bare::FormatError&) {
        }
    }
}

}  // namespace

int main() {
    test_half();
    test_dot_products_match_unpacked_rows();
    test_pool_covers_everything_once();
    test_word_split();
    test_qwen_word_split();
    test_bpe();
    test_sampler();
    for (const char* kind : {"llama", "qwen2"}) test_model(kind);
    for (const char* kind : {"llama", "qwen2"}) test_damaged_files(kind);
    std::cout << (failures ? "failed" : "all tests passed") << '\n';
    return failures ? 1 : 0;
}
