#include "gguf.h"

#include <cstring>
#include <filesystem>
#include <fstream>

namespace bare {
namespace {

enum Kind : std::uint32_t { u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64 };

/// Reads the header. Every length comes from the file, so each one is checked before it is used.
class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    template <class T>
    T number() {
        T value;
        std::memcpy(&value, take(sizeof(T)), sizeof(T));
        return value;
    }

    std::string text() {
        const auto size = number<std::uint64_t>();
        const auto* start = take(size);
        return {reinterpret_cast<const char*>(start), static_cast<std::size_t>(size)};
    }

    std::int64_t integer(std::uint32_t kind) {
        switch (kind) {
            case u8: return number<std::uint8_t>();
            case i8: return number<std::int8_t>();
            case u16: return number<std::uint16_t>();
            case i16: return number<std::int16_t>();
            case u32: return number<std::uint32_t>();
            case i32: return number<std::int32_t>();
            case u64: return static_cast<std::int64_t>(number<std::uint64_t>());
            case i64: return number<std::int64_t>();
            default: throw FormatError("unknown value type " + std::to_string(kind));
        }
    }

    Value value(std::uint32_t kind) {
        switch (kind) {
            case f32: return static_cast<double>(number<float>());
            case f64: return number<double>();
            case boolean: return number<std::uint8_t>() != 0;
            case string: return text();
            case array: return list();
            default: return integer(kind);
        }
    }

    std::size_t position() const { return at_; }

private:
    Value list() {
        const auto kind = number<std::uint32_t>();
        const auto count = number<std::uint64_t>();
        if (kind == array) throw FormatError("nested lists are not supported");
        if (count > bytes_.size() - at_) throw FormatError("list longer than the file");
        if (kind == string) {
            std::vector<std::string> items(count);
            for (auto& item : items) item = text();
            return items;
        }
        if (kind == f32 || kind == f64) {
            std::vector<double> items(count);
            for (auto& item : items) item = kind == f32 ? number<float>() : number<double>();
            return items;
        }
        std::vector<std::int64_t> items(count);
        for (auto& item : items) item = kind == boolean ? number<std::uint8_t>() : integer(kind);
        return items;
    }

    const std::byte* take(std::uint64_t size) {
        if (size > bytes_.size() - at_) throw FormatError("the file ends too early");
        const auto* start = bytes_.data() + at_;
        at_ += static_cast<std::size_t>(size);
        return start;
    }

    std::span<const std::byte> bytes_;
    std::size_t at_ = 0;
};

}  // namespace

Gguf Gguf::load(const std::string& path) {
    const std::filesystem::path file(std::u8string(path.begin(), path.end()));
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in) throw FormatError("cannot open " + path);
    std::vector<std::byte> bytes(static_cast<std::size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw FormatError("cannot read " + path);
    return parse(std::move(bytes));
}

Gguf Gguf::parse(std::vector<std::byte> bytes) {
    Gguf file;
    file.bytes_ = std::move(bytes);
    Reader in(file.bytes_);
    if (in.number<std::uint32_t>() != 0x46554747) throw FormatError("this is not a GGUF file");
    const auto version = in.number<std::uint32_t>();
    if (version != 2 && version != 3) throw FormatError("GGUF version " + std::to_string(version) + " is not supported");
    const auto tensor_count = in.number<std::uint64_t>();
    const auto value_count = in.number<std::uint64_t>();

    for (std::uint64_t i = 0; i < value_count; ++i) {
        auto key = in.text();
        const auto kind = in.number<std::uint32_t>();
        file.values_.insert_or_assign(std::move(key), in.value(kind));
    }

    struct Entry {
        std::string name;
        Tensor tensor;
        std::uint64_t offset;
    };
    std::vector<Entry> entries;
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        Entry entry{in.text(), {}, 0};
        const auto dims = in.number<std::uint32_t>();
        if (dims < 1 || dims > 2) throw FormatError(entry.name + " has " + std::to_string(dims) + " dimensions");
        const auto cols = in.number<std::uint64_t>();
        const auto rows = dims == 2 ? in.number<std::uint64_t>() : 1;
        const auto type = in.number<std::uint32_t>();
        entry.offset = in.number<std::uint64_t>();
        constexpr std::uint64_t limit = 1u << 30;
        if (cols == 0 || rows == 0 || cols > limit || rows > limit) throw FormatError(entry.name + " has a bad size");
        if (!is_supported(type)) throw FormatError(entry.name + " uses type " + std::to_string(type) + ", not supported");
        entry.tensor.type = static_cast<Type>(type);
        entry.tensor.cols = static_cast<std::size_t>(cols);
        entry.tensor.rows = static_cast<std::size_t>(rows);
        if (entry.tensor.cols % block_size(entry.tensor.type) != 0) throw FormatError(entry.name + " has a bad width");
        entries.push_back(std::move(entry));
    }

    const auto align = static_cast<std::uint64_t>(file.get_or<std::int64_t>("general.alignment", 32));
    if (align == 0 || align > 4096) throw FormatError("bad alignment");
    const std::uint64_t base = (in.position() + align - 1) / align * align;
    for (auto& [name, tensor, offset] : entries) {
        const std::uint64_t size = std::uint64_t{tensor.rows} * tensor.row_bytes();
        const std::uint64_t total = file.bytes_.size();
        if (base > total || offset > total - base || size > total - base - offset) {
            throw FormatError(name + " is outside the file");
        }
        tensor.data = file.bytes_.data() + base + offset;
        file.tensors_.insert_or_assign(name, tensor);
    }
    return file;
}

const Tensor& Gguf::tensor(const std::string& name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) throw FormatError("missing tensor: " + name);
    return found->second;
}

}  // namespace bare
