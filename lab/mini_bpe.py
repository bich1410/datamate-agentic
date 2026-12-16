#!/usr/bin/env python3
"""Byte Pair Encoding from scratch, trained on this project's own text.

Start from single characters, then repeatedly merge the most frequent adjacent pair into a new token.
The result is the ordered list of merges (the "merge rules"); vocabulary = characters + one token per merge.

Run:  python lab/mini_bpe.py --split data/train --merges 300 [--tokenizer Qwen/Qwen3-8B]
"""
import argparse
import json
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))
END = "</w>"  # marks the end of a word, so "an" inside a word differs from "an" ending one


def train_bpe(text, num_merges):
    words = Counter(text.split())
    vocab = {tuple(word) + (END,): freq for word, freq in words.items()}  # word as a tuple of symbols
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for symbols, freq in vocab.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += freq
        if not pairs:
            break
        best = max(pairs, key=lambda pair: (pairs[pair], pair))  # most frequent; ties broken by the pair itself
        merges.append(best)
        vocab = {merge_pair(symbols, best): freq for symbols, freq in vocab.items()}
    return merges


def merge_pair(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def encode_word(word, merges):
    """Applies the merge rules in the order they were learned."""
    symbols = tuple(word) + (END,)
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    return list(symbols)


def project_text(split):
    """All natural-language text of a split: rulebook, business READMEs, questions."""
    texts = [(split / "rulebook.md").read_text(encoding="utf8")]
    texts += [p.read_text(encoding="utf8") for p in sorted((split / "data").glob("*/README.md"))]
    texts += [json.loads(line)["question"] for line in open(split / "questions.jsonl", encoding="utf-8-sig") if line.strip()]
    return "\n".join(texts).lower()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="data/train")
    parser.add_argument("--merges", type=int, default=300)
    parser.add_argument("--tokenizer", default="", help="also show the real model's tokens (repo id, folder or tokenizer.json)")
    options = parser.parse_args()

    text = project_text(pathlib.Path(options.split))
    merges = train_bpe(text, options.merges)
    characters = {c for c in text if not c.isspace()}
    print(f"corpus: {len(text)} characters, {len(set(text.split()))} distinct words")
    print(f"vocabulary = {len(characters)} characters + the end marker + {len(merges)} merges = {len(characters) + 1 + len(merges)} tokens")
    print("first merges:", " ".join(f"{a}+{b}" for a, b in merges[:15]))

    print("\nwords split by the mini BPE (one casual spelling, one standard spelling):")
    samples = ["hnay", "hôm", "dthu", "doanh", "bn", "bao", "nhiêu", "trc", "trước", "tuan", "tuần"]
    for word in samples:
        print(f"  {word:<8} -> {' '.join(encode_word(word, merges))}")
    if options.tokenizer:
        import tokens

        tok = tokens.load(options.tokenizer)
        print("\nthe same words in the real model's tokenizer:")
        for word in samples:
            print(f"  {word:<8} -> {' | '.join(piece for _, piece in tokens.pieces(tok, word))}")