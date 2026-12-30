"""Results of the merge test on public adapters, as fixed in PROTOCOL_MERGE.md. usage: public_merge_table.py proof/public_adapters/merge"""
import glob
import sys

import numpy as np
import pandas as pd

s = pd.concat(pd.read_csv(p) for p in sorted(glob.glob(sys.argv[1] + "/part*/scores.csv")))
assert len(s) == 8 * 12 * 4 and not s.duplicated(["group", "rule", "repo"]).any() and s.peak.max() <= 1
s["small"] = s.groupby(["group", "rule"]).energy.rank() <= 6
g = s.groupby(["rule", "group"]).agg(agree=("agree", "mean"), lowest=("agree", "min"), kl_kept=("kl_kept", "mean"), error=("error", "mean"),
                                     floor=("base_agree", "mean"))
t = 100 * g.groupby("rule").mean()
t["small"], t["large"] = (100 * s[s.small == x].groupby("rule").agree.mean() for x in (True, False))
print(t.round(2).to_string())
print("base model on small and large:", (100 * s[s.rule == "O"].groupby("small").base_agree.mean()).round(2).to_dict())
e = s[s.rule == "O"].groupby("group").energy.agg(lambda v: v.max() / v.min())
print("largest over smallest energy per group:", e.round(0).tolist(), "median", round(e.median()))


def paired(a, b, what, part=None):
    d = s if part is None else s[s.small == part]
    p = d.pivot_table(index=["group", "repo"], columns="rule", values=what)
    v = 100 * (p[a] - p[b]).groupby("group").mean()
    rng = np.random.default_rng(0)
    draws = [v.to_numpy()[rng.integers(len(v), size=len(v))].mean() for _ in range(10000)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"{a} - {b:6s} {what:8s} {'' if part is None else 'small' if part else 'large':5s} {v.mean():6.2f} [{lo:.2f}, {hi:.2f}]  groups won {(v > 0).sum()} of {len(v)}  {v.round(1).tolist()}")


for b in ("U", "C", "U_free"):
    paired("O", b, "agree")
    for part in (True, False):
        paired("O", b, "agree", part)
    paired("O", b, "kl_kept")
print("different adapters:", s.repo.nunique(), "of", 96)
