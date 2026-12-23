#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "tensor.h"

namespace bare {

struct FormatError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using Value = std::variant<std::int64_t, double, bool, std::string, std::vector<std::int64_t>, std::vector<double>,
                           std::vector<std::string>>;

/// A GGUF file: a header with typed settings, then the tensors. The file stays in memory and tensors point into it.
class Gguf {
public:
    static Gguf load(const std::string& path);
    static Gguf parse(std::vector<std::byte> bytes);

    const Tensor& tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const { return tensors_.contains(name); }

    template <class T>
    const T& get(const std::string& key) const {
        const auto found = values_.find(key);
        if (found == values_.end()) throw FormatError("missing setting: " + key);
        const T* value = std::get_if<T>(&found->second);
        if (!value) throw FormatError("setting with an unexpected type: " + key);
        return *value;
    }

    template <class T>
    T get_or(const std::string& key, T fallback) const {
        return values_.contains(key) ? get<T>(key) : fallback;
    }

private:
    std::vector<std::byte> bytes_;
    std::map<std::string, Value> values_;
    std::map<std::string, Tensor> tensors_;
};

}  // namespace bare
