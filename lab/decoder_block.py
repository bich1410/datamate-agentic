#!/usr/bin/env python3
"""A tiny decoder-only language model in numpy, built with the lecture-2 architecture choices.

  ids -> embedding -> [decoder block] x layers -> final RMSNorm -> linear to vocab -> logits per position
  pre-norm block:   x = x + attention(rmsnorm(x));  x = x + ffn(rmsnorm(x))
  attention:        causal, RoPE on q and k (no positional vector is added to the embedding), GQA
  ffn:              dense, or a Mixture of Experts (lab/moe.py)

The weights are random. What matters is the flow and the checks it prints: RoPE only sees m - n, GQA shrinks
the KV cache, pre-norm keeps a direct residual path, and an untrained model's loss is about ln(vocab size).

Run:  python lab/decoder_block.py [--heads 8 --kv-heads 2 --layers 4 --experts 0 --post-norm]
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from attention import softmax  # noqa: E402  (lecture-1 lab)
from moe import ffn, moe_ffn  # noqa: E402


def rmsnorm(x, weight, eps=1e-6):
    """Divides each vector by its root mean square (no mean subtraction, unlike LayerNorm), then scales it."""
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps) * weight


def rope(x, positions, theta=10000.0):
    """Rotary position embedding. x: (tokens, head_dim). Dimension i is paired with i + head_dim/2 and the pair
    is rotated by the angle position * theta^(-i / (head_dim/2)): the "rotate half" layout of Llama and Qwen."""
    half = x.shape[-1] // 2
    angle = positions[:, None] * theta ** (-np.arange(half) / half)[None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = x[:, :half], x[:, half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def attention(x, w, n_heads, n_kv_heads, positions):
    """Causal multi-head attention with RoPE and grouped K/V heads. w: W_Q, W_K, W_V and the output W_O."""
    n, head_dim = x.shape[0], w["q"].shape[1] // n_heads
    q = (x @ w["q"]).reshape(n, n_heads, head_dim)
    k = (x @ w["k"]).reshape(n, n_kv_heads, head_dim)  # fewer K and V heads: this is all the KV cache stores
    v = (x @ w["v"]).reshape(n, n_kv_heads, head_dim)
    group = n_heads // n_kv_heads
    causal = np.tril(np.ones((n, n))) == 1
    heads = []
    for h in range(n_heads):
        kv = h // group  # query head h uses the K/V head of its group
        scores = rope(q[:, h], positions) @ rope(k[:, kv], positions).T / np.sqrt(head_dim)
        heads.append(softmax(np.where(causal, scores, -np.inf)) @ v[:, kv])
    return np.concatenate(heads, axis=-1) @ w["o"]  # heads side by side, then the output projection


def feed_forward(x, layer, options):
    if options.experts:
        return moe_ffn(x, layer["experts"], layer["gate"], options.top_k)[0]
    return ffn(x, *layer["ffn"])


def block(x, layer, options, positions):
    attend = lambda h: attention(h, layer["attn"], options.heads, options.kv_heads, positions)  # noqa: E731
    if options.post_norm:  # original Transformer: normalize after the residual add
        x = rmsnorm(x + attend(x), layer["norm1"])
        return rmsnorm(x + feed_forward(x, layer, options), layer["norm2"])
    x = x + attend(rmsnorm(x, layer["norm1"]))  # pre-norm: normalize the sublayer's input only
    return x + feed_forward(rmsnorm(x, layer["norm2"]), layer, options)


def init(options, rng):
    d, head_dim = options.d_model, options.d_model // options.heads
    matrix = lambda rows, cols: rng.normal(size=(rows, cols)) / np.sqrt(rows)  # noqa: E731
    layers = []
    for _ in range(options.layers):
        layer = {"norm1": np.ones(d), "norm2": np.ones(d),
                 "attn": {"q": matrix(d, options.heads * head_dim), "k": matrix(d, options.kv_heads * head_dim),
                          "v": matrix(d, options.kv_heads * head_dim), "o": matrix(options.heads * head_dim, d)}}
        if options.experts:
            layer["experts"] = [(matrix(d, 4 * d), matrix(4 * d, d)) for _ in range(options.experts)]
            layer["gate"] = matrix(d, options.experts)
        else:
            layer["ffn"] = (matrix(d, 4 * d), matrix(4 * d, d))
        layers.append(layer)
    return {"embedding": rng.normal(size=(options.vocab, d)), "layers": layers,
            "final_norm": np.ones(d), "lm_head": matrix(d, options.vocab)}


def forward(ids, params, options):
    """Logits for every position, and the size of the residual stream after each layer."""
    x, positions, sizes = params["embedding"][ids], np.arange(len(ids), dtype=float), []
    for layer in params["layers"]:
        x = block(x, layer, options, positions)
        sizes.append(float(np.sqrt(np.mean(x ** 2))))
    return rmsnorm(x, params["final_norm"]) @ params["lm_head"], sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=1000)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2, help="= heads: MHA, 1: MQA, in between: GQA")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--experts", type=int, default=0, help="0: dense FFN, otherwise MoE with this many experts")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--post-norm", action="store_true")
    parser.add_argument("--tokens", type=int, default=12)
    options = parser.parse_args()
    rng = np.random.default_rng(0)
    head_dim = options.d_model // options.heads

    q, k = rng.normal(size=(1, head_dim)), rng.normal(size=(1, head_dim))
    at = lambda m, n: (rope(q, np.array([m], float)) @ rope(k, np.array([n], float)).T).item()  # noqa: E731
    print(f"RoPE: q.k at positions (5, 2) = {at(5, 2):.4f}, (13, 10) = {at(13, 10):.4f}, (5, 3) = {at(5, 3):.4f}"
          "  -> the same whenever m - n is the same")

    kv, mha = 2 * options.kv_heads * head_dim, 2 * options.heads * head_dim
    print(f"GQA: {options.heads} query heads, {options.kv_heads} K/V heads -> the KV cache keeps {kv} numbers per token "
          f"per layer, {mha} with MHA ({kv / mha:.0%})")

    ids = rng.integers(0, options.vocab, size=options.tokens)
    logits, sizes = forward(ids, init(options, rng), options)
    probs = softmax(logits)
    print(f"{'post' if options.post_norm else 'pre'}-norm, {options.layers} layers, "
          f"{'MoE ' + str(options.experts) + ' experts' if options.experts else 'dense FFN'}: logits {logits.shape}")
    print("  residual stream size after each layer: " + " ".join(f"{s:.2f}" for s in sizes))
    print(f"  next token after the last position: id {int(probs[-1].argmax())} with p = {probs[-1].max():.4f}")
    loss = -np.mean(np.log(probs[np.arange(len(ids) - 1), ids[1:]]))  # every position predicts the next token
    print(f"  next-token loss on the {len(ids)} tokens = {loss:.2f}; ln(vocab) = {np.log(options.vocab):.2f} "
          "(an untrained model is about as unsure as a uniform guess)")