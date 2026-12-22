"""The worksheet pairs, recomputed from the stored outputs of runs 27 and 28.

    python tools/pairs.py proof/kaggle_runs tables

Twelve merge runs on Qwen2.5-1.5B: the current-energy (C) and original-energy (O) refits in one rank-4 slot, seeds
0-2, grouped and random orders. Writes pairs.csv (one row per seed and order, as entered in the worksheet),
pairs_tasks.csv (each task's retention under both rules and its arrival position) and pairs_storage.csv (largest
stored count and reload error of each run), and prints the paired interval for O minus C. Uses the loader and
bootstrap of build_tables.py.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tables import CONFIGS, draws, load, score  # noqa: E402

ORDERS = {"clustered": "grouped", "random": "random"}


def read(root, name):
    frames = []
    for d in sorted(os.listdir(root)):
        f = os.path.join(root, d, "kmerge_real", CONFIGS["qwen15"], name)
        for g in (f, f + ".gz"):
            if os.path.exists(g):
                frames.append(pd.read_csv(g))
    return pd.concat(frames, ignore_index=True)


def summary(d):
    gain = ((d.score - d.base) / (d.solo - d.base)).mean()
    return pd.Series({"mean": 100 * d.nscore.mean(), "worst": 100 * d.nscore.min(), "gain": 100 * gain})


def boot(cache, d, idx):
    out = []
    for r in d.itertuples():
        s = score(r.task, cache[f"pair_{r.rule}|s{r.seed}|r{r.r_slot}|{r.order}|{r.task}"]["stats"], idx[r.task])
        own = score(r.task, cache[f"solo|s{r.seed}|{r.task}"]["stats"], idx[r.task])
        out.append(np.where(own >= 0.05, s / np.maximum(own, 1e-12), s))
    return np.array(out)


def interval(cache, res, grouped=False):
    cols = ["seed", "order", "task"]
    o = res[res.rule == "orig"].sort_values(cols)
    c = res[res.rule == "cur"].sort_values(cols)
    assert (o[cols].values == c[cols].values).all()
    idx = draws(1, grouped)
    diff = 100 * (boot(cache, o, idx).mean(0) - boot(cache, c, idx).mean(0))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return 100 * (o.nscore.mean() - c.nscore.mean()), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, steps = read(a.runs, "pair_results.csv"), read(a.runs, "pair_steps.csv")
    _, _, cache = load(a.runs, "qwen15")

    runs = res.groupby(["seed", "order", "rule"]).apply(summary).unstack("rule")
    runs.columns = [f"{m}_{'C' if r == 'cur' else 'O'}" for m, r in runs.columns]
    runs["O_minus_C"] = runs.mean_O - runs.mean_C
    runs = runs.reset_index()
    runs["order"] = runs.order.map(ORDERS)
    runs = runs[["seed", "order", "mean_C", "worst_C", "gain_C", "mean_O", "worst_O", "gain_O", "O_minus_C"]]
    avg = runs.drop(columns=["seed", "order"]).mean()
    out = pd.concat([runs, pd.DataFrame([{"seed": "average", "order": "", **avg}])], ignore_index=True)
    out.round(2).to_csv(os.path.join(a.out, "pairs.csv"), index=False)
    print(out.round(1).to_string(index=False))

    t = res.pivot_table(index=["seed", "order", "task"], columns="rule", values="nscore").reset_index()
    t = t.merge(res[res.rule == "orig"][["seed", "order", "task", "position"]])
    t["O_minus_C"] = 100 * (t.orig - t.cur)
    t["order"] = t.order.map(ORDERS)
    t = t.rename(columns={"cur": "C", "orig": "O"}).sort_values(["seed", "order", "position"])
    t[["C", "O"]] *= 100
    t.round(2).to_csv(os.path.join(a.out, "pairs_tasks.csv"), index=False)
    early = t.position <= 4
    print(f"\nO below C on {int((t[early].O_minus_C < 0).sum())} of {int(early.sum())} tasks in positions 1-4 "
          f"(mean {t[early].O_minus_C.mean():+.1f}) and on {int((t[~early].O_minus_C < 0).sum())} of "
          f"{int((~early).sum())} later tasks (mean {t[~early].O_minus_C.mean():+.1f})")

    s = steps.groupby(["seed", "order", "rule"]).agg(largest=("scalars", "max"), cap=("cap", "first"),
                                                     reload_error=("rel_err", "max")).reset_index()
    s["order"] = s.order.map(ORDERS)
    s.to_csv(os.path.join(a.out, "pairs_storage.csv"), index=False)
    print(f"largest stored count over {len(steps)} arrivals: {steps.scalars.max():,} of {steps.cap.max():,} "
          f"(over the cap: {int((steps.scalars > steps.cap).sum())}); largest reload error {steps.rel_err.max():.1e}")

    for label, sel in (("both orders", res.order.notna()), ("grouped", res.order == "clustered"),
                       ("random", res.order == "random")):
        d, lo, hi = interval(cache, res[sel])
        print(f"O minus C, {label}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
