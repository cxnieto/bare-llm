"""Compares a downloaded Qwen2 model with transformers.

Usage: python tests/qwen2_real.py BINARY f16.gguf Qwen/Qwen2.5-1.5B-Instruct
Needs: torch transformers

Convert the GGUF from the original weights. The files that Qwen publishes have other weights and give other scores.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(*command: str) -> list[list[str]]:
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
    return [line.split() for line in result.stdout.splitlines()]


def main() -> int:
    binary, path, name = sys.argv[1:4]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    texts = json.loads(Path(__file__).with_name("texts.json").read_text("utf-8"))
    good = same = total = 0
    worst = 0.0
    for text in texts:
        tokens = tokenizer.encode(text)
        good += tokens == [int(line[0]) for line in run(binary, path, text, "--tokens")]
        with torch.no_grad():
            logs = model(torch.tensor([tokens])).logits[0].log_softmax(-1)
        for i, (best, score) in enumerate(run(binary, path, text, "--score")):
            total += 1
            same += int(best) == int(logs[i].argmax())
            worst = max(worst, abs(float(score) - float(logs[i, tokens[i + 1]])))
    print(f"tokenizer: {good}/{len(texts)} texts with the same tokens as transformers")
    print(f"{name}: same best token {same}/{total}, log-probability differs {worst:.4f} at most")
    return 0 if good == len(texts) and same >= 0.99 * total else 1


if __name__ == "__main__":
    raise SystemExit(main())
