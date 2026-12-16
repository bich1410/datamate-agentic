#!/usr/bin/env python3
"""Self-attention with one head, in plain numpy, on a real question.

  token IDs -> embedding vectors (+ positional vectors) -> Q, K, V by three projection matrices
  scores = Q K^T / sqrt(d)  ->  (causal mask)  ->  softmax per row  ->  output = weights @ V

The weights here are random: the point is the shapes and the flow of numbers, not the meaning.
In the real model W_Q, W_K, W_V and the embeddings are learned by backpropagation from the
next-token cross-entropy loss, and there are many heads and many layers.

Run:  python lab/attention.py [--tokenizer Qwen/Qwen3-8B] [--text "hnay dthu bn"] [--d-model 16]
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))


def positional(length, d_model):
    """Sinusoidal positional vectors: each position gets its own pattern, added to the token embedding."""
    pos = np.arange(length)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / d_model)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)  # subtracting the max does not change the result, it avoids overflow
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def self_attention(x, w_q, w_k, w_v, causal):
    """x: (n tokens, d_model). Returns (output (n, d), weights (n, n))."""
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    scores = q @ k.T / np.sqrt(k.shape[-1])  # dividing by sqrt(d) keeps the scores from growing with d
    if causal:  # decoder: token i may look only at tokens 0..i, because the later ones are not generated yet
        scores = np.where(np.tril(np.ones_like(scores)) == 1, scores, -np.inf)
    weights = softmax(scores)
    return weights @ v, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="hnay dthu bn")
    parser.add_argument("--tokenizer", default="", help="real tokenizer; default: one token per word")
    parser.add_argument("--d-model", type=int, default=16)
    options = parser.parse_args()

    if options.tokenizer:
        import tokens

        tok = tokens.load(options.tokenizer)
        ids = tokens.encode(tok, options.text).ids
        labels = [piece for _, piece in tokens.pieces(tok, options.text)]
        vocab_size = tok.get_vocab_size()
    else:
        labels = options.text.split()
        vocab_size, ids = len(labels), list(range(len(labels)))

    rng = np.random.default_rng(0)
    d = options.d_model
    embedding = rng.normal(size=(vocab_size, d))  # the learned embedding table: vocab_size x d_model
    w_q, w_k, w_v = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
    x = embedding[ids] + positional(len(ids), d)  # encoder input: token embedding + positional embedding
    print(f"{len(ids)} tokens, embedding table {vocab_size} x {d}, x = {x.shape}, W_Q/W_K/W_V = {w_q.shape}")

    for causal in (False, True):
        out, weights = self_attention(x, w_q, w_k, w_v, causal)
        print(f"\n{'decoder (causal mask)' if causal else 'encoder (every token sees every token)'}: "
              f"output {out.shape}; each row of the weights sums to 1")
        print(" " * 12 + " ".join(f"{label[:6]:>6}" for label in labels))
        for label, row in zip(labels, weights):
            print(f"{label[:10]:>10} |" + " ".join(f"{w:6.2f}" for w in row))