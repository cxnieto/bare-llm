#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32")
#endif

#include "model.h"
#include "sampler.h"

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kUsage = R"(usage: bare-llm MODEL.gguf [PROMPT] [options]

Without a prompt it opens a chat.

  --system TEXT     instructions for the model (You are a helpful assistant)
  --raw             continue the text instead of answering it
  -n COUNT          most tokens to write (256)
  -c SIZE           context size (2048)
  -t THREADS        threads (all)
  --temp VALUE      0 always picks the most likely token (0)
  --top-k COUNT     keep only the best candidates (40, 0 is all)
  --top-p VALUE     keep candidates until they add up to this (0.95)
  --seed NUMBER     same seed, same text (1)
  --tokens          print the tokens of the prompt and stop
  --score           print the best next token and the log-probability of the real one, for each position
)";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Options {
    std::string model, prompt, system = "You are a helpful assistant";
    bool has_prompt = false, raw = false, tokens = false, score = false;
    std::size_t count = 256, context = 2048;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    bare::SamplerOptions sampler;
};

template <class T>
T number(const std::string& name, const std::string& text) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) throw UsageError(name + " needs a number");
    return value;
}

Options parse(const std::vector<std::string>& args) {
    Options o;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw UsageError(arg + " needs a value");
            return args[++i];
        };
        if (arg == "--raw") o.raw = true;
        else if (arg == "--system") o.system = value();
        else if (arg == "--tokens") o.tokens = true;
        else if (arg == "--score") o.score = true;
        else if (arg == "-n") o.count = number<std::size_t>(arg, value());
        else if (arg == "-c") o.context = number<std::size_t>(arg, value());
        else if (arg == "-t") o.threads = number<unsigned>(arg, value());
        else if (arg == "--temp") o.sampler.temperature = number<float>(arg, value());
        else if (arg == "--top-k") o.sampler.top_k = number<std::size_t>(arg, value());
        else if (arg == "--top-p") o.sampler.top_p = number<float>(arg, value());
        else if (arg == "--seed") o.sampler.seed = number<std::uint64_t>(arg, value());
        else if (arg.size() > 1 && arg[0] == '-') throw UsageError("unknown option " + arg);
        else if (o.model.empty()) o.model = arg;
        else if (!o.has_prompt) o.prompt = arg, o.has_prompt = true;
        else throw UsageError("unexpected argument " + arg);
    }
    if (o.model.empty()) throw UsageError("missing the model file");
    if ((o.tokens || o.score || o.raw) && !o.has_prompt) throw UsageError("missing the prompt");
    return o;
}

class Session {
public:
    explicit Session(const Options& options)
        : options_(options), file_(bare::Gguf::load(options.model)), tokenizer_(file_), pool_(options.threads),
          model_(file_, options.context, pool_), sampler_(options.sampler) {
        for (const char* end : {"<|im_end|>", "<|endoftext|>"}) stops_.push_back(tokenizer_.find(end));
    }

    void print_tokens() {
        for (const auto token : tokenizer_.encode(options_.prompt)) std::cout << token << '\n';
    }

    void score() {
        const auto tokens = tokenizer_.encode(options_.prompt);
        std::cout << std::setprecision(6);
        for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
            const auto logits = model_.next(tokens[i]);
            double top = logits[bare::most_likely(logits)], sum = 0;
            for (const float v : logits) sum += std::exp(static_cast<double>(v) - top);
            std::cout << bare::most_likely(logits) << ' ' << logits[tokens[i + 1]] - top - std::log(sum) << '\n';
        }
    }

    void answer(const std::string& prompt) {
        std::vector<bare::Token> input;
        const auto add = [&](const std::string& text, bool control) {
            const auto more = tokenizer_.encode(text, control);
            input.insert(input.end(), more.begin(), more.end());
        };
        if (options_.raw) {
            add(prompt, false);
        } else {
            if (tokenizer_.find("<|im_start|>") < 0) throw UsageError("this model has no chat format, use --raw");
            if (model_.position() == 0) {
                add("<|im_start|>system\n", true);
                add(options_.system, false);
                add("<|im_end|>", true);
            }
            add("\n", true);
            add("<|im_start|>user\n", true);
            add(prompt, false);
            add("<|im_end|>\n<|im_start|>assistant\n", true);
        }
        if (input.empty()) throw UsageError("the prompt is empty");

        const auto start = Clock::now();
        std::span<const float> logits;
        for (const auto token : input) logits = model_.next(token);
        const auto read = Clock::now();
        std::size_t written = 0;
        while (written < options_.count && model_.position() < model_.config().context) {
            const auto token = sampler_.pick(logits);
            const bool stop = std::find(stops_.begin(), stops_.end(), token) != stops_.end();
            if (!stop) std::cout << tokenizer_.decode(token) << std::flush;
            logits = model_.next(token);
            ++written;
            if (stop) break;
        }
        const auto end = Clock::now();
        std::cout << '\n';
        const auto speed = [](std::size_t n, Clock::duration t) { return n / std::chrono::duration<double>(t).count(); };
        std::cerr << std::fixed << std::setprecision(1) << "[read " << input.size() << " tokens at "
                  << speed(input.size(), read - start) << "/s, wrote " << written << " at " << speed(written, end - read)
                  << "/s, " << pool_.size() << " threads]\n";
    }

    void chat() {
        std::string line;
        while (std::cout << "> " << std::flush && std::getline(std::cin, line)) {
            if (line == "/exit") return;
            if (line == "/new") model_.reset();
            else if (!line.empty()) answer(line);
        }
    }

private:
    const Options& options_;
    bare::Gguf file_;
    bare::Tokenizer tokenizer_;
    bare::Pool pool_;
    bare::Model model_;
    bare::Sampler sampler_;
    std::vector<bare::Token> stops_;
};

std::vector<std::string> arguments(int argc, char** argv) {
#ifdef _WIN32
    (void)argv;
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &argc);
    for (int i = 1; i < argc; ++i) {
        const int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
        std::string text(static_cast<std::size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, text.data(), size, nullptr, nullptr);
        text.pop_back();
        args.push_back(std::move(text));
    }
    LocalFree(wide);
    return args;
#else
    return {argv + 1, argv + argc};
#endif
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(arguments(argc, argv));
        Session session(options);
        if (options.tokens) session.print_tokens();
        else if (options.score) session.score();
        else if (options.has_prompt) session.answer(options.prompt);
        else session.chat();
        return 0;
    } catch (const UsageError& e) {
        std::cerr << "error: " << e.what() << "\n\n" << kUsage;
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
