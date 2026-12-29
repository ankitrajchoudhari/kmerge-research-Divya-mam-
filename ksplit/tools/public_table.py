"""Ratio of the largest to the smallest adapter energy in random groups of twelve. usage: public_table.py proof/public_adapters/adapters.csv"""
import sys

import numpy as np
import pandas as pd


def ratios(v, k=12, n=10000):
    v, g = np.asarray(v), np.random.default_rng(0)
    draws = [v[g.permutation(len(v))[:k]] for _ in range(n)]
    return np.array([d.max() / d.min() for d in draws])


for base, d in pd.read_csv(sys.argv[1]).groupby("base"):
    e = d.energy_qkvo.dropna()
    low, high = e.quantile([0.1, 0.9])
    for name, v in (("all", e), ("middle 80%", e[e.between(low, high)])):
        r = ratios(v)
        print(f"{base:34s} {name:11s} {len(v):4d} adapters  5% {np.quantile(r, .05):.4g}  median {np.median(r):.5g}  95% {np.quantile(r, .95):.4g}  "
              f"ratio of 15 or more: {(r >= 15).mean():.2%}")
