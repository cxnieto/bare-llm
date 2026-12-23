"""Writes reference.json: what the model should answer, from two independent sources.

"exact" is a plain NumPy version in double precision, and "llama" is llama.cpp.
Only needed to write the file again: pip install numpy gguf llama-cpp-python
"""

import json
import sys
from pathlib import Path

import llama_cpp
import numpy as np
from gguf import GGUFReader, quants

HERE = Path(__file__).parent
LAYERS, WIDTH, HEADS, KV_HEADS, SIZE = 30, 576, 9, 3, 64


def rms(x, weight):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * weight


def forward(weights: dict, tokens: list[int]):
    n = len(tokens)
    x = weights["token_embd.weight"][tokens]
    angles = np.outer(np.arange(n), 100000.0 ** (-np.arange(0, SIZE, 2) / SIZE))
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(h):
        a, b = h[..., 0::2], h[..., 1::2]
        out = np.empty_like(h)
        out[..., 0::2], out[..., 1::2] = a * cos - b * sin, a * sin + b * cos
        return out

    def heads(h, count):
        return h.reshape(n, count, SIZE).swapaxes(0, 1)

    future = np.triu(np.full((n, n), -np.inf), 1)
    for i in range(LAYERS):
        w = {k: weights[f"blk.{i}.{k}.weight"] for k in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_output")}
        h = rms(x, w["attn_norm"])
        q = rotate(heads(h @ w["attn_q"].T, HEADS))
        k = rotate(heads(h @ w["attn_k"].T, KV_HEADS)).repeat(HEADS // KV_HEADS, 0)
        v = heads(h @ w["attn_v"].T, KV_HEADS).repeat(HEADS // KV_HEADS, 0)
        a = q @ k.swapaxes(1, 2) / np.sqrt(SIZE) + future
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).swapaxes(0, 1).reshape(n, WIDTH) @ w["attn_output"].T
        w = {k: weights[f"blk.{i}.ffn_{k}.weight"] for k in ("norm", "gate", "up", "down")}
        h = rms(x, w["norm"])
        gate = h @ w["gate"].T
        x = x + (gate / (1 + np.exp(-gate)) * (h @ w["up"].T)) @ w["down"].T
    return rms(x, weights["output_norm.weight"]) @ weights["token_embd.weight"].T


def summary(scores, tokens: list[int]) -> dict:
    scores = np.asarray(scores[: len(tokens) - 1], dtype=np.float64)
    logs = scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)
    return {
        "best": scores.argmax(1).tolist(),
        "logprob": [round(float(logs[i, t]), 6) for i, t in enumerate(tokens[1:])],
    }


def main() -> None:
    weights = {
        t.name: quants.dequantize(t.data, t.tensor_type).astype(np.float64) for t in GGUFReader(sys.argv[1]).tensors
    }
    llm = llama_cpp.Llama(sys.argv[1], n_ctx=2048, logits_all=True, verbose=False)
    out = []
    for text in json.loads((HERE / "texts.json").read_text("utf-8")):
        tokens = llm.tokenize(text.encode(), add_bos=False, special=False)
        llm.reset()
        llm.eval(tokens)
        out.append(
            {"tokens": tokens, "exact": summary(forward(weights, tokens), tokens), "llama": summary(llm.scores, tokens)}
        )
    (HERE / "reference.json").write_text(json.dumps(out) + "\n", "utf-8", newline="\n")


if __name__ == "__main__":
    main()
