# bare-llm

A language model running from scratch: about 1,300 lines of C++20 that read the model file, split the text into tokens, run the transformer and write the answer. **No libraries**, not even for linear algebra.

Its predictions match a double precision calculation in **350 of 350** positions.

```
> bare-llm SmolLM2-135M-Instruct.Q4_1.gguf "What is the capital of France?"
The capital of France is Paris.
[read 26 tokens at 18.8/s, wrote 8 at 20.0/s, 2 threads]
```

I use local models in [NEO](https://github.com/cxnieto/neo) through Ollama. This is what happens underneath.

## What is inside

| File | What it does |
|---|---|
| [`gguf.cpp`](src/gguf.cpp) | Reads GGUF, the format of llama.cpp and Ollama. Checks every length before using it |
| [`tokenizer.cpp`](src/tokenizer.cpp) | Byte-level BPE. User text can't forge control tokens such as `<\|im_start\|>` |
| [`tensor.cpp`](src/tensor.cpp) | Dot products over weights of 4, 8, 16 and 32 bits, without unpacking the model |
| [`model.cpp`](src/model.cpp) | The transformer: RMSNorm, rotary positions, grouped attention, SwiGLU and the key and value cache |
| [`sampler.cpp`](src/sampler.cpp) | Temperature, top-k and top-p. The same seed gives the same text with any compiler |
| [`pool.cpp`](src/pool.cpp) | Threads that wait between multiplications instead of being created each time |

```mermaid
flowchart LR
    text[Text] --> bpe[BPE tokens] --> emb[Embedding]
    emb --> att
    subgraph layer [30 layers]
        att[Attention<br/>reads earlier keys and values] --> ff[SwiGLU]
    end
    ff --> out[Score of 49,152 tokens] --> pick[Sampler] --> word[Next token]
    word --> emb
```

## Build

Requires CMake 3.20 and a C++20 compiler: Visual Studio 2022, GCC 13 or Clang 17.

```powershell
git clone https://github.com/cxnieto/bare-llm
cd bare-llm
cmake -S . -B build
cmake --build build --config Release
```

Get SmolLM2 (98 MB). It comes inside a Python package, so `pip` can download it:

```powershell
pip download --no-deps llm-smollm2==0.1.2 -d wheel
python -m zipfile -e (Get-Item wheel\*.whl) wheel
Move-Item wheel\llm_smollm2\*.gguf model.gguf

.\build\Release\bare-llm.exe model.gguf "Why is the sky blue?"
.\build\Release\bare-llm.exe model.gguf
```

Without a prompt it opens a chat. `/new` starts over and `/exit` closes it. `--system` changes the instructions of the model. Run it with no arguments to see the options.

## Is it correct?

A model with a mistake inside still writes fluent text, so reading the output proves nothing. [`compare.py`](tests/compare.py) checks 350 positions in seven texts (English, Spanish, code, prices, Japanese, emoji) against two independent references:

| Compared with | Same tokens | Same best next token | Difference in log-probability |
|---|---|---|---|
| NumPy, double precision | | **350/350** | 0.000004 on average |
| llama.cpp | **7/7 texts** | 339/350 | 0.067 on average |

The second row was the surprise. My first comparison was only against llama.cpp, and 11 different predictions looked like a bug of mine. So I wrote the same calculation again in NumPy with double precision. This program matches it, and llama.cpp is the one that moves away, by the same 0.067: it also rounds the values between layers to go faster. It hardly matters in practice, with a perplexity of 34.5 against 34.4.

### Qwen2

Qwen2 differs from Llama in three places: it adds a bias to the queries, keys and values, its rotary pairs are half a head apart, and it splits words in another way. [`qwen2.py`](tests/qwen2.py) checks them without downloading weights: **45 of 45** texts give the same tokens as llama.cpp, and a small random model gives the same best token as transformers in **309 of 309** positions, with log-probabilities that differ by less than 0.0001.

[`qwen2_real.py`](tests/qwen2_real.py) repeats it with Qwen2.5 1.5B Instruct converted from its original weights: **309 of 309** positions with the same best token, and 0.0001 of difference at most. In Q8_0 it writes 9 tokens per second on a 4-thread GitHub runner. The GGUF files that Qwen publishes also load, but their weights are not the same as the original ones: with the fp16 file, 285 of 309 positions match.

CI repeats the comparison on Linux and Windows. The unit tests also run with the address and undefined behavior sanitizers, and feed the reader 3,000 files with random bytes changed.

## Speed

On a cloud machine with two virtual cores it writes 24 tokens per second and llama.cpp writes 144. The difference is mostly llama.cpp's hand-written instructions for each processor. Here the compiler does that work, and the code stays readable.

What did help: multiplying by the scale of each block once instead of 32 times, and looking up half-precision numbers in a table instead of converting them. Together they went from 12 to 18 tokens per second on one thread.

## Limitations

- Only the Llama and Qwen2 architectures with a GPT-2 tokenizer. Llama is tested with SmolLM2 135M. Qwen2 is tested with Qwen2.5 1.5B Instruct.
- Text is not normalized to NFC, as in llama.cpp. Accents written as two characters give other tokens than the original Qwen tokenizer.
- Only the F32, F16, Q4_0, Q4_1 and Q8_0 formats. The popular Q4_K_M isn't supported.
- The prompt is read one token at a time, with no batches, so long prompts are slow.
- Only CPU.
- The word splitter tells letters from symbols by ranges and not with the full Unicode tables, so rare scripts can give different tokens.
- SmolLM2 135M is tiny and often wrong. That is the model, not the engine.

## Development

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
python tests/compare.py build/Release/bare-llm.exe model.gguf
```

`tests/reference.py` writes the reference again. `tests/qwen2.py` needs the vocabulary files of llama.cpp; its first lines explain it.

## License

MIT. SmolLM2 is by Hugging Face, under Apache 2.0.
