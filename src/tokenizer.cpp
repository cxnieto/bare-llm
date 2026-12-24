#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>

namespace bare {
namespace {

enum class Class { letter, digit, space, other };

struct Char {
    std::uint32_t code;
    std::size_t size;
};

Char read_char(std::string_view text, std::size_t at) {
    const auto byte = [&](std::size_t i) { return static_cast<std::uint8_t>(text[i]); };
    const std::uint8_t first = byte(at);
    const std::size_t size = first < 0x80 ? 1 : first >> 5 == 6 ? 2 : first >> 4 == 14 ? 3 : first >> 3 == 30 ? 4 : 0;
    if (size == 0 || at + size > text.size()) return {0xfffd, 1};
    std::uint32_t code = size == 1 ? first : first & (0xffu >> (size + 1));
    for (std::size_t i = 1; i < size; ++i) {
        if (byte(at + i) >> 6 != 2) return {0xfffd, 1};
        code = code << 6 | (byte(at + i) & 63);
    }
    return {code, size};
}

void append_utf8(std::string& out, std::uint32_t code) {
    if (code < 0x80) {
        out += static_cast<char>(code);
    } else {
        out += static_cast<char>(0xc0 | code >> 6);
        out += static_cast<char>(0x80 | (code & 63));
    }
}

/// Exact for ASCII and Latin-1. Above that, blocks of punctuation, symbols and emoji are told apart from letters.
Class classify(std::uint32_t c) {
    if (c < 0x80) {
        if (c >= '0' && c <= '9') return Class::digit;
        if ((c | 32) >= 'a' && (c | 32) <= 'z') return Class::letter;
        return c == ' ' || (c >= 9 && c <= 13) ? Class::space : Class::other;
    }
    if (c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 ||
        c == 0x202f || c == 0x205f || c == 0x3000) {
        return Class::space;
    }
    if (c < 0xc0) {
        if (c == 0xaa || c == 0xb5 || c == 0xba) return Class::letter;
        const bool number = c == 0xb2 || c == 0xb3 || c == 0xb9 || (c >= 0xbc && c <= 0xbe);
        return number ? Class::digit : Class::other;
    }
    if (c == 0xd7 || c == 0xf7) return Class::other;
    if ((c >= 0x0660 && c <= 0x0669) || (c >= 0x0966 && c <= 0x096f)) return Class::digit;
    if ((c >= 0x0300 && c <= 0x036f) || (c >= 0x2010 && c <= 0x2bff) || (c >= 0x3001 && c <= 0x3004) ||
        (c >= 0x3008 && c <= 0x3020) || (c >= 0xfe00 && c <= 0xfe0f) || (c >= 0xff01 && c <= 0xff0f) ||
        (c >= 0xe000 && c <= 0xf8ff) || c >= 0x1f000 || c == 0xfffd) {
        return Class::other;
    }
    return Class::letter;
}

/// GPT-2 gives every byte a printable character, so that merges can be written as text.
const std::array<std::string, 256>& byte_letters() {
    static const auto table = [] {
        std::array<std::string, 256> letters;
        std::uint32_t next = 256;
        for (std::uint32_t b = 0; b < 256; ++b) {
            const bool printable = (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
            append_utf8(letters[b], printable ? b : next++);
        }
        return letters;
    }();
    return table;
}

std::size_t contraction(std::string_view text) {
    for (const std::string_view end : {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"}) {
        if (text.starts_with(end)) return end.size();
    }
    return 0;
}

}  // namespace

Tokenizer::Tokenizer(const Gguf& file)
    : Tokenizer(file.get<std::vector<std::string>>("tokenizer.ggml.tokens"),
                file.get<std::vector<std::string>>("tokenizer.ggml.merges"),
                file.get<std::vector<std::int64_t>>("tokenizer.ggml.token_type"),
                file.get_or<std::string>("tokenizer.ggml.pre", "") == "qwen2") {
    if (file.get<std::string>("tokenizer.ggml.model") != "gpt2") throw FormatError("only GPT-2 tokenizers are supported");
}

Tokenizer::Tokenizer(std::vector<std::string> tokens, const std::vector<std::string>& merges,
                     const std::vector<std::int64_t>& kinds, bool qwen)
    : tokens_(std::move(tokens)), qwen_(qwen) {
    constexpr std::int64_t control = 3;
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        ids_.emplace(tokens_[i], static_cast<Token>(i));
        if (i < kinds.size() && kinds[i] == control && !tokens_[i].empty()) control_.push_back(static_cast<Token>(i));
    }
    for (std::size_t i = 0; i < merges.size(); ++i) ranks_.emplace(merges[i], static_cast<int>(i));
}

Token Tokenizer::find(std::string_view token) const {
    const auto found = ids_.find(std::string(token));
    return found == ids_.end() ? -1 : found->second;
}

/// Same words as the pattern 's|'t|'re|'ve|'m|'ll|'d| ?letters| ?others|spaces, with every digit on its own.
std::vector<std::string> Tokenizer::split(std::string_view text) {
    std::vector<std::string> words;
    std::size_t at = 0;
    const auto class_at = [&](std::size_t i) { return classify(read_char(text, i).code); };
    const auto run_end = [&](std::size_t i, Class kind) {
        while (i < text.size() && class_at(i) == kind) i += read_char(text, i).size;
        return i;
    };
    while (at < text.size()) {
        std::size_t end;
        const Class kind = class_at(at);
        if (kind == Class::digit) {
            end = at + read_char(text, at).size;
        } else if (const auto size = contraction(text.substr(at))) {
            end = at + size;
        } else if (kind != Class::space) {
            end = run_end(at, kind);
        } else {
            end = run_end(at, Class::space);
            const bool word_follows = end < text.size() && class_at(end) != Class::digit;
            std::size_t last = at;
            for (std::size_t i = at; i < end; i += read_char(text, i).size) last = i;
            if (word_follows && last > at) {
                end = last;
            } else if (word_follows && text[at] == ' ') {
                end = run_end(end, class_at(end));
            }
        }
        words.emplace_back(text.substr(at, end - at));
        at = end;
    }
    return words;
}

/// Same words as the pattern in Qwen2's tokenizer.json, whose options are tried in this order:
/// contraction | one symbol or space and letters | digit | symbols and line ends | spaces up to a line end | spaces
std::vector<std::string> Tokenizer::split_qwen(std::string_view text) {
    std::vector<std::string> words;
    const auto class_at = [&](std::size_t i) { return classify(read_char(text, i).code); };
    const auto run_end = [&](std::size_t i, Class kind) {
        while (i < text.size() && class_at(i) == kind) i += read_char(text, i).size;
        return i;
    };
    const auto line_end = [&](std::size_t i) { return text[i] == '\n' || text[i] == '\r'; };
    for (std::size_t at = 0, end; at < text.size(); at = end) {
        const Class kind = class_at(at);
        const std::size_t next = at + read_char(text, at).size;
        const Class after = next < text.size() ? class_at(next) : Class::space;
        std::string start(text.substr(at, 3));
        for (char& c : start) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c | 32) : c;
        if (const auto size = contraction(start)) {
            end = at + size;
        } else if (kind == Class::letter || (kind != Class::digit && !line_end(at) && after == Class::letter)) {
            end = run_end(next, Class::letter);
        } else if (kind == Class::digit) {
            end = next;
        } else if (kind == Class::other || (text[at] == ' ' && after == Class::other)) {
            end = run_end(next, Class::other);
            while (end < text.size() && line_end(end)) ++end;
        } else {
            end = run_end(at, Class::space);
            std::size_t last = at, line = at;
            for (std::size_t i = at; i < end; i += read_char(text, i).size) {
                last = i;
                if (line_end(i)) line = i + 1;
            }
            if (line > at) end = line;
            else if (end < text.size() && last > at) end = last;
        }
        words.emplace_back(text.substr(at, end - at));
    }
    return words;
}

std::vector<Token> Tokenizer::encode(std::string_view text, bool control) const {
    std::vector<Token> out;
    const auto plain = [&](std::string_view piece) {
        for (const auto& word : qwen_ ? split_qwen(piece) : split(piece)) encode_word(word, out);
    };
    while (control && !text.empty()) {
        std::size_t start = std::string_view::npos;
        Token found = -1;
        for (const Token id : control_) {
            const auto at = text.find(tokens_[id]);
            if (at < start || (at == start && found >= 0 && tokens_[id].size() > tokens_[found].size())) {
                start = at;
                found = id;
            }
        }
        if (found < 0) break;
        plain(text.substr(0, start));
        out.push_back(found);
        text.remove_prefix(start + tokens_[found].size());
    }
    plain(text);
    return out;
}

/// Joins the pair that was learned first until no known pair is left.
void Tokenizer::encode_word(std::string_view word, std::vector<Token>& out) const {
    std::vector<std::string> parts;
    for (const char c : word) parts.push_back(byte_letters()[static_cast<std::uint8_t>(c)]);
    while (parts.size() > 1) {
        int best = INT_MAX;
        std::string left, right;
        for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
            const auto found = ranks_.find(parts[i] + " " + parts[i + 1]);
            if (found != ranks_.end() && found->second < best) {
                best = found->second;
                left = parts[i];
                right = parts[i + 1];
            }
        }
        if (best == INT_MAX) break;
        std::vector<std::string> joined;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (i + 1 < parts.size() && parts[i] == left && parts[i + 1] == right) {
                joined.push_back(left + right);
                ++i;
            } else {
                joined.push_back(parts[i]);
            }
        }
        parts = std::move(joined);
    }
    for (const auto& part : parts) {
        if (const Token id = find(part); id >= 0) out.push_back(id);
    }
}

std::string Tokenizer::decode(Token token) const {
    static const auto bytes = [] {
        std::unordered_map<std::string, char> table;
        for (int b = 0; b < 256; ++b) table.emplace(byte_letters()[b], static_cast<char>(b));
        return table;
    }();
    const std::string& text = tokens_.at(static_cast<std::size_t>(token));
    if (std::find(control_.begin(), control_.end(), token) != control_.end()) return {};
    std::string out;
    for (std::size_t i = 0; i < text.size();) {
        const auto size = read_char(text, i).size;
        const auto piece = text.substr(i, size);
        const auto found = bytes.find(piece);
        out += found == bytes.end() ? piece : std::string(1, found->second);
        i += size;
    }
    return out;
}

}  // namespace bare
