"""Checks Qwen2 support without downloading weights.

Usage: python tests/qwen2.py BINARY ggml-vocab-qwen2.gguf
Needs: gguf torch transformers

The vocabulary file comes from llama.cpp (models/), next to its test texts (.inp) and their tokens (.out).
The model has the real vocabulary and small random weights, and transformers says what it should answer.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

NAMES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
}


def rename(name: str) -> str:
    name = name.removeprefix("model.")
    if name.startswith("layers."):
        _, layer, rest = name.split(".", 2)
        part, kind = rest.rsplit(".", 1)
        return f"blk.{layer}.{NAMES[part]}.{kind}"
    return {"embed_tokens.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}[name]


def write(path: Path, model, vocabulary: str) -> None:
    fields = gguf.GGUFReader(vocabulary).fields
    c = model.config
    out = gguf.GGUFWriter(path, "qwen2")
    out.add_block_count(c.num_hidden_layers)
    out.add_context_length(2048)
    out.add_embedding_length(c.hidden_size)
    out.add_feed_forward_length(c.intermediate_size)
    out.add_head_count(c.num_attention_heads)
    out.add_head_count_kv(c.num_key_value_heads)
    out.add_layer_norm_rms_eps(c.rms_norm_eps)
    out.add_rope_freq_base(1_000_000.0)
    out.add_tokenizer_model("gpt2")
    out.add_tokenizer_pre("qwen2")
    out.add_token_list(fields["tokenizer.ggml.tokens"].contents())
    out.add_token_merges(fields["tokenizer.ggml.merges"].contents())
    out.add_token_types(fields["tokenizer.ggml.token_type"].contents())
    for name, tensor in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        out.add_tensor(rename(name), tensor.float().numpy())
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


def run(binary: str, model: Path, text: str, mode: str) -> list[list[str]]:
    result = subprocess.run([binary, str(model), text, mode], capture_output=True, encoding="utf-8", check=True)
    return [line.split() for line in result.stdout.splitlines()]


def check_scores(binary: str, path: Path, model, texts: list[str]) -> bool:
    same = total = 0
    worst = 0.0
    for text in texts:
        tokens = [int(line[0]) for line in run(binary, path, text, "--tokens")]
        with torch.no_grad():
            logs = model(torch.tensor([tokens])).logits[0].log_softmax(-1)
        for i, (best, score) in enumerate(run(binary, path, text, "--score")):
            total += 1
            same += int(best) == int(logs[i].argmax())
            worst = max(worst, abs(float(score) - float(logs[i, tokens[i + 1]])))
    print(f"{path.stem}: same best token {same}/{total}, log-probability differs {worst:.6f} at most")
    return worst < 0.001 and same == total


def main() -> int:
    binary, vocabulary = sys.argv[1:3]
    size = len(gguf.GGUFReader(vocabulary).fields["tokenizer.ggml.tokens"].contents())
    torch.manual_seed(1)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=size,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
    )
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3 if p.ndim == 2 else 1)
    model = model.float().double().eval()

    inputs = Path(vocabulary + ".inp").read_bytes().decode("utf-8").split("\n__ggml_vocab_test__\n")
    outputs = Path(vocabulary + ".out").read_text("utf-8").splitlines()
    texts = json.loads(Path(__file__).with_name("texts.json").read_text("utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        exact = Path(folder, "f32.gguf")
        write(exact, model, vocabulary)
        good = checked = 0
        for text, expected in zip(inputs, outputs, strict=False):
            if not text or "\0" in text:
                continue
            checked += 1
            found = [line[0] for line in run(binary, exact, text, "--tokens")]
            good += found == expected.split()
            if found != expected.split():
                print(f"different tokens: {text!r}\n  {found}\n  {expected.split()}")
        print(f"tokenizer: {good}/{checked} texts with the same tokens as llama.cpp")
        ok = good == checked and check_scores(binary, exact, model, texts)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
