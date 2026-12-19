"""Scores with some test items of one task left out, from the stored evaluation caches.

    python drop_items.py --runs ../proof/kaggle_runs --model Qwen2_5_1_5B --task gec_it --drop 26 36 66 68 91 104 124

Reports, per method, the task's normalized score and the 12-task mean with all test items and without the
dropped ones, for the K=2/K=4 streams (random and clustered orders) and the crowded slot.
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd

from pool_contrasts import TASKS, stat_score, test_sizes

PAIRS = (("ksplit_plus", "kmerge"), ("split", "kmerge"), ("ksplit_plus", "kshare"), ("ksplit_plus", "split"),
         ("ksplit_plus_online_ow", "ksplit_plus"))


def load_cache(paths):
    cache = {}
    for path in paths:
        f = gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")
        with f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                cache.setdefault(d["k"], d["m"])
    return cache


def nscore(cache, key, task, seed, idx):
    s = stat_score(task, cache[key]["stats"], idx)
    o = stat_score(task, cache[f"solo|s{seed}|{task}"]["stats"], idx)
    return float(s / o if o >= 0.05 else s)


def table(rows, cache, task, keep, full):
    out = []
    for method, g in rows.groupby("method"):
        a, b, ta, tb = [], [], [], []
        for r in g.itertuples():
            if r.key not in cache:
                continue
            x = nscore(cache, r.key, r.task, r.seed, full[r.task])
            y = nscore(cache, r.key, r.task, r.seed, keep if r.task == task else full[r.task])
            a.append(x)
            b.append(y)
            if r.task == task:
                ta.append(x)
                tb.append(y)
        if ta:
            out.append({"method": method, "rows": len(a), f"{task}_all": 100 * np.mean(ta),
                        f"{task}_kept": 100 * np.mean(tb), "mean_all": 100 * np.mean(a), "mean_kept": 100 * np.mean(b)})
    t = pd.DataFrame(out).set_index("method")
    t["d_task"] = t[f"{task}_kept"] - t[f"{task}_all"]
    t["d_mean"] = t["mean_kept"] - t["mean_all"]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--model", default="Qwen2_5_1_5B")
    ap.add_argument("--task", default="gec_it")
    ap.add_argument("--drop", type=int, nargs="+", required=True)
    args = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(args.runs, "*", "kmerge_real", args.model + "_Instruct_*")))
    cache = load_cache([p for d in dirs for p in glob.glob(os.path.join(d, "eval_cache.jsonl*"))])
    sizes = test_sizes(cache)
    full = {t: np.arange(n) for t, n in sizes.items()}
    keep = np.setdiff1d(full[args.task], args.drop)
    print(f"{len(dirs)} runs, {len(cache)} cached evaluations; {args.task}: {len(keep)} of {sizes[args.task]} test items kept")

    st = pd.concat([pd.read_csv(p) for d in dirs for p in glob.glob(os.path.join(d, "stream_results.csv"))], ignore_index=True)
    st = st[st.order.isin(["random", "clustered"])].drop_duplicates(["seed", "K", "order", "method", "task"], keep="last")
    ek = st["ekey"] if "ekey" in st else pd.Series([np.nan] * len(st), index=st.index)
    st["key"] = [(e if isinstance(e, str) else f"{m}|s{s}|{sl}") + f"|{t}"
                 for e, m, s, sl, t in zip(ek, st.method, st.seed, st.slot, st.task)]
    ss = pd.concat([pd.read_csv(p) for d in dirs for p in glob.glob(os.path.join(d, "stress_results.csv"))], ignore_index=True)
    ss = ss.drop_duplicates(["seed", "r_slot", "method", "task"], keep="last")
    skey = "+".join(TASKS)
    ss["key"] = [f"{m}|s{s}|r{r}|{skey}|{t}" for m, s, r, t in zip(ss.method, ss.seed, ss.r_slot, ss.task)]

    worst = {}
    for name, rows in [(f"stream K={k}", st[st.K == k]) for k in sorted(st.K.unique())] + \
                      [(f"crowded R={r}", ss[ss.r_slot == r]) for r in sorted(ss.r_slot.unique())]:
        t = table(rows, cache, args.task, keep, full)
        print(f"\n{name}")
        print(t.round(2).to_string())
        for a, b in PAIRS:
            if a in t.index and b in t.index:
                d = (t.loc[a, "mean_kept"] - t.loc[b, "mean_kept"]) - (t.loc[a, "mean_all"] - t.loc[b, "mean_all"])
                print(f"  {a} - {b}: change {d:+.3f}")
                worst["contrast"] = max(worst.get("contrast", 0), abs(d))
        worst["task"] = max(worst.get("task", 0), t.d_task.abs().max())
        worst["mean"] = max(worst.get("mean", 0), t.d_mean.abs().max())
    print(f"\nlargest change: {args.task} {worst['task']:.2f} points, 12-task mean {worst['mean']:.3f}, "
          f"listed contrasts {worst.get('contrast', 0):.3f}")


if __name__ == "__main__":
    main()
