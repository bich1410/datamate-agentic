#!/usr/bin/env python3
"""A Mixture-of-Experts FFN in numpy: a gate (router) sends every token to its top-k experts.

  gate scores (one per expert) -> keep the k best -> softmax over those k -> weighted sum of their FFN outputs
  (+ a shared expert that every token goes through)
Load-balancing loss = N * sum_i f_i * P_i  (f_i: share of routing slots given to expert i, P_i: mean gate
probability of expert i). It is about 1 when tokens spread evenly and grows toward N when a few experts take
everything (routing collapse). Training adds it to the next-token loss so the gate learns to spread tokens.

Run:  python lab/moe.py [--experts 8 --top-k 2 --tokens 512]
"""
import argparse

import numpy as np


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def ffn(x, w_in, w_out):
    """One ordinary FFN: d_model -> hidden -> d_model, with a ReLU between. One expert is one of these."""
    return np.maximum(x @ w_in, 0) @ w_out


def route(x, w_gate, k):
    """Per token: gate scores for every expert, the k chosen experts, and their weights."""
    scores = x @ w_gate  # (tokens, experts): the gate is one small linear layer, learned by backprop
    chosen = np.argsort(-scores, axis=-1)[:, :k]  # (tokens, k)
    weights = softmax(np.take_along_axis(scores, chosen, axis=-1))  # softmax over the kept k only
    return scores, chosen, weights


def moe_ffn(x, experts, w_gate, k, shared=None):
    """x: (tokens, d_model). Each expert runs only on the tokens that chose it."""
    scores, chosen, weights = route(x, w_gate, k)
    out = np.zeros_like(x)
    for e, (w_in, w_out) in enumerate(experts):
        rows, slot = np.nonzero(chosen == e)  # the tokens that picked expert e, and in which of their k slots
        if len(rows):
            out[rows] += weights[rows, slot][:, None] * ffn(x[rows], w_in, w_out)
    if shared is not None:
        out += ffn(x, *shared)
    return out, scores, chosen


def load_balancing_loss(scores, chosen, n_experts):
    share = np.bincount(chosen.ravel(), minlength=n_experts) / chosen.size  # f_i
    mean_prob = softmax(scores).mean(axis=0)  # P_i
    return n_experts * float(np.sum(share * mean_prob)), share


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=16)
    options = parser.parse_args()

    rng = np.random.default_rng(0)
    d, n = options.d_model, options.experts
    x = rng.normal(size=(options.tokens, d)) + 1.0  # every token shares a common direction (all ones)
    experts = [(rng.normal(size=(d, 4 * d)) / np.sqrt(d), rng.normal(size=(4 * d, d)) / np.sqrt(4 * d)) for _ in range(n)]
    shared = (rng.normal(size=(d, 4 * d)) / np.sqrt(d), rng.normal(size=(4 * d, d)) / np.sqrt(4 * d))
    balanced = rng.normal(size=(d, n)) / np.sqrt(d)
    balanced -= balanced.mean(axis=0)  # no expert column follows the common direction
    collapsed = balanced.copy()
    collapsed[:, 0] += 1.0  # expert 0's column follows the common direction: it wins for almost every token

    print(f"{options.tokens} tokens, {n} experts, top-{options.top_k}: each token runs {options.top_k}/{n} "
          f"= {options.top_k / n:.0%} of the expert FFNs, plus the shared expert")
    for name, gate in (("balanced gate", balanced), ("collapsed gate", collapsed)):
        out, scores, chosen = moe_ffn(x, experts, gate, options.top_k, shared)
        loss, share = load_balancing_loss(scores, chosen, n)
        print(f"\n{name}: output {out.shape}, load-balancing loss {loss:.2f} "
              f"(even spread = 1; one expert in every token's top-{options.top_k} = {n / options.top_k:g})")
        print("  share of tokens per expert: " + " ".join(f"{s:.0%}" for s in share))