#!/usr/bin/env python3
"""Token utilities: count, clip and inspect text with the model's own tokenizer.

The model never sees characters, only token IDs. The context window, the prompt size and every
output budget are measured in tokens, so each budget in this project goes through this file.
(The original repo does the same: predict.py takes --tokenizer, and the agent caps tool output
at --tool-limit tokens, not characters.)

CLI demo:  python tokens.py --tokenizer Qwen/Qwen3-8B "hnay dthu bn" "hôm nay doanh thu bao nhiêu"
"""
import argparse
import pathlib
from functools import lru_cache

from tokenizers import Tokenizer


@lru_cache(maxsize=None)
def load(source):
    """Tokenizer from a tokenizer.json file, a model folder, or a Hugging Face repo id."""
    path = pathlib.Path(str(source))
    if path.is_file():
        return Tokenizer.from_file(str(path))
    if path.is_dir():
        return Tokenizer.from_file(str(path / "tokenizer.json"))
    from huggingface_hub import hf_hub_download

    return Tokenizer.from_file(hf_hub_download(str(source), "tokenizer.json"))


def encode(tok, text):
    """Text -> Encoding (.ids = token IDs, .offsets = character span of each token)."""
    return tok.encode(text, add_special_tokens=False)


def count(tok, text):
    return len(encode(tok, text).ids)


def pieces(tok, text):
    """[(token id, text of the token)]. A token that is only part of a multi-byte character shows as <byte>."""
    shown = []
    for token_id in encode(tok, text).ids:
        piece = tok.decode([token_id])
        shown.append((token_id, "<byte>" if "�" in piece else piece))
    return shown


def clip_tokens(tok, text, limit):
    """Keeps the first and last limit/2 tokens of a long text; the middle is replaced by a marker."""
    encoding = encode(tok, text)
    total = len(encoding.ids)
    if total <= limit:
        return text
    half = max(1, limit // 2)
    head_end = encoding.offsets[half - 1][1]
    tail_start = encoding.offsets[total - half][0]
    return f"{text[:head_end]}\n...{total - 2 * half} tokens omitted...\n{text[tail_start:]}"


def budget_table(tok, parts, window):
    """Text table: tokens of each prompt part and its share of the context window."""
    rows = [(name, count(tok, text)) for name, text in parts.items()]
    total = sum(n for _, n in rows)
    lines = [f"  {name:<10}{n:>8} tokens  {n / window:>6.1%}" for name, n in rows]
    lines.append(f"  {'total':<10}{total:>8} tokens  {total / window:>6.1%} of a {window}-token window")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json, a model folder, or a repo id")
    parser.add_argument("texts", nargs="+")
    options = parser.parse_args()
    tok = load(options.tokenizer)
    for text in options.texts:
        shown = pieces(tok, text)
        print(f"{text!r}: {len(text)} characters -> {len(shown)} tokens ({len(text) / max(1, len(shown)):.2f} chars/token)")
        print("  " + " | ".join(f"{piece}" for _, piece in shown))
        print("  ids:", [token_id for token_id, _ in shown])