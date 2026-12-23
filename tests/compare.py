"""Compares bare-llm with reference.json: the tokens, the best next token and the probability of the real one."""

import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def run(binary: str, model: str, text: str, mode: str) -> list[list[str]]:
    result = subprocess.run([binary, model, text, mode], capture_output=True, encoding="utf-8", check=True)
    return [line.split() for line in result.stdout.splitlines()]


def compare(name: str, rows: list[tuple[int, float, int, float]]) -> float:
    agree = sum(best == want for best, _, want, _ in rows)
    gaps = [abs(log - want) for _, log, _, want in rows]
    perplexity = math.exp(-sum(want for *_, want in rows) / len(rows))
    print(
        f"{name:<12} same best token {agree}/{len(rows)}, log-probability differs {sum(gaps) / len(gaps):.6f} on average "
        f"and {max(gaps):.6f} at most, perplexity {perplexity:.3f}"
    )
    return max(gaps) if agree == len(rows) else math.inf


def main() -> int:
    binary, model = sys.argv[1:3]
    texts = json.loads((HERE / "texts.json").read_text("utf-8"))
    reference = json.loads((HERE / "reference.json").read_text("utf-8"))
    rows: dict[str, list] = {"exact": [], "llama": []}
    same = 0
    for text, expected in zip(texts, reference, strict=True):
        if [int(line[0]) for line in run(binary, model, text, "--tokens")] != expected["tokens"]:
            print(f"different tokens: {text[:40]!r}")
            continue
        same += 1
        scores = run(binary, model, text, "--score")
        for name, found in rows.items():
            source = expected[name]
            found += [
                (int(b), float(p), want, log)
                for (b, p), want, log in zip(scores, source["best"], source["logprob"], strict=True)
            ]
    print(f"{'tokenizer':<12} {same}/{len(texts)} texts with the same tokens as llama.cpp")
    print(f"{'bare-llm':<12} perplexity {math.exp(-sum(r[1] for r in rows['exact']) / len(rows['exact'])):.3f}")
    worst = compare("exact", rows["exact"])
    compare("llama.cpp", rows["llama"])
    return 0 if same == len(texts) and worst < 0.001 else 1


if __name__ == "__main__":
    raise SystemExit(main())
