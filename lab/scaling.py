#!/usr/bin/env python3
"""The Chinchilla scaling law (Hoffmann et al., 2022) as numbers.

Two rules of thumb from the lecture: compute-optimal training uses about 20 tokens per parameter, and
training costs about 6 x parameters x tokens FLOPs (2 for the forward pass, 4 for the backward pass).

Run:  python lab/scaling.py [--params 8.2e9 --trained-tokens 36e12]
"""
import argparse
import math

GOPHER_FLOPS = 5.76e23  # Gopher's training compute = "1 Gopher unit" in the lecture's table
SLIDE = [(400e6, 1.92e19), (1e9, 1.21e20), (10e9, 1.23e22), (67e9, 5.76e23), (175e9, 3.85e24),
         (280e9, 9.90e24), (520e9, 3.43e25), (1e12, 1.27e26), (10e12, 1.30e28)]  # (parameters, FLOPs) on the slide


def chinchilla_tokens(params):
    return 20 * params


def training_flops(params, tokens):
    return 6 * params * tokens


def optimal_for_compute(compute):
    """With D = 20 N, C = 6 N D = 120 N^2, so a compute budget C fixes the model size N and the tokens D."""
    params = math.sqrt(compute / 120)
    return params, chinchilla_tokens(params)


def human(x):
    for unit, size in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if x >= size:
            return f"{x / size:.1f}{unit}"
    return f"{x:.0f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=float, default=0, help="a model's parameter count, e.g. 8.2e9")
    parser.add_argument("--trained-tokens", type=float, default=0, help="the tokens it was really trained on")
    options = parser.parse_args()

    print(f"{'parameters':>10} {'tokens=20N':>11} {'6ND FLOPs':>10} {'slide FLOPs':>12} {'ratio':>6} {'Gopher units':>13}")
    for params, slide in SLIDE:
        tokens = chinchilla_tokens(params)
        estimate = training_flops(params, tokens)
        units = slide / GOPHER_FLOPS
        shown = f"1/{1 / units:,.0f}" if units < 1 else f"{units:,.1f}"
        print(f"{human(params):>10} {human(tokens):>11} {estimate:>10.2e} {slide:>12.2e} {slide / estimate:>6.2f} {shown:>13}")

    if options.params and options.trained_tokens:
        n, d = options.params, options.trained_tokens
        compute = training_flops(n, d)
        best_n, best_d = optimal_for_compute(compute)
        print(f"\nmodel: {human(n)} parameters trained on {human(d)} tokens = {d / n:,.0f} tokens per parameter "
              f"({d / n / 20:,.0f}x the Chinchilla ratio), {compute:.2e} FLOPs")
        print(f"Chinchilla-optimal for the same compute: {human(best_n)} parameters on {human(best_d)} tokens")