#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace bare {

using Token = std::int32_t;

/// Byte-level BPE, as in GPT-2, with the way SmolLM2 or Qwen2 splits text into words.
class Tokenizer {
public:
    explicit Tokenizer(const Gguf& file);
    Tokenizer(std::vector<std::string> tokens, const std::vector<std::string>& merges,
              const std::vector<std::int64_t>& kinds, bool qwen = false);

    /// Control tokens such as <|im_start|> are only recognized if asked, so user text cannot forge them.
    std::vector<Token> encode(std::string_view text, bool control = false) const;
    std::string decode(Token token) const;

    Token find(std::string_view token) const;
    std::size_t size() const { return tokens_.size(); }

    static std::vector<std::string> split(std::string_view text);
    static std::vector<std::string> split_qwen(std::string_view text);

private:
    void encode_word(std::string_view word, std::vector<Token>& out) const;

    std::vector<std::string> tokens_;
    std::unordered_map<std::string, Token> ids_;
    std::unordered_map<std::string, int> ranks_;
    std::vector<Token> control_;
    bool qwen_;
};

}  // namespace bare
