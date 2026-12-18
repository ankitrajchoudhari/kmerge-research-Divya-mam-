"""Paired bootstrap contrasts pooled over several Kaggle runs.

Each run writes its own eval_cache.jsonl and results CSVs, so a run only sees the seeds it computed or restored.
This script merges the caches and recomputes the contrasts of the notebook (same resampling, same normalisation)
on the union of the rows. With --common, a contrast only uses the rows both methods have, so methods run on
fewer seeds (the online variants) are compared on matching seeds.

    python pool_contrasts.py --cache a/eval_cache.jsonl b/eval_cache.jsonl --stress a/stress_results.csv b/stress_results.csv \
        --stream a/stream_results.csv b/stream_results.csv --out results/agg/<run> --common
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

TASKS = [f"{t}_{l}" for t in ("gec", "sum", "qa") for l in ("en", "de", "es", "it")]
MERGE = {"kmerge", "linear", "ties", "dare_ties", "regmean"}
STREAM_PAIRS = (("wadaptive", "split"), ("wsplit", "split"), ("wadaptive", "wsplit"), ("wadaptive", "adaptive"),
                ("wadaptive", "BEST"), ("wsplit", "BEST"), ("wadaptive", "regmean"),
                ("adaptive", "split"), ("adaptive_fair", "split"), ("kshare", "split"), ("adaptive", "kshare"),
                ("split", "BEST"), ("adaptive", "BEST"), ("kshare", "BEST"), ("split", "kmerge"),
                ("wadaptive", "kmerge"), ("adaptive", "kmerge"), ("BEST", "kmerge"), ("linear", "kmerge"),
                ("ksplit_plus", "split"), ("ksplit_plus", "kshare"), ("kshare0", "kshare"), ("ksplit_plus", "kmerge"),
                ("ksplit_plus", "BEST"), ("ksplit_plus_online", "ksplit_plus"), ("kshare_online", "kshare"),
                ("kshare0", "ksplit_plus"), ("kmerge_off", "kmerge"), ("split", "kmerge_off"),
                ("ksplit_plus", "kmerge_off"), ("ksplit_plus_online_bo", "ksplit_plus"),
                ("ksplit_plus_online_ow", "ksplit_plus"), ("ksplit_plus_online_fm", "ksplit_plus"),
                ("ksplit_plus_online_bo", "ksplit_plus_online"))
STRESS_PAIRS = (("wadaptive", "split"), ("adaptive", "split"), ("kshare", "split"), ("wsplit", "split"),
                ("wadaptive", "BEST"), ("kshare", "BEST"), ("split", "BEST"), ("wadaptive", "kmerge"),
                ("split", "kmerge"), ("ksplit_plus", "kshare"), ("ksplit_plus", "split"),
                ("ksplit_plus", "adaptive"), ("kshare0", "kshare"), ("ksplit_plus_online", "ksplit_plus"),
                ("kshare_online", "kshare"), ("ksplit_plus", "kmerge"), ("ksplit_plus_online", "adaptive"),
                ("kshare_online", "ksplit_plus_online"), ("kshare0", "ksplit_plus"), ("kmerge_off", "kmerge"),
                ("split", "kmerge_off"), ("ksplit_plus", "kmerge_off"), ("ksplit_plus_online_bo", "ksplit_plus"),
                ("ksplit_plus_online_ow", "ksplit_plus"), ("ksplit_plus_online_fm", "ksplit_plus"),
                ("ksplit_plus_online_bo", "ksplit_plus_online"), ("ksplit_plus_online_ow", "ksplit_plus_online"),
                ("ksplit_plus_online_fm", "ksplit_plus_online"), ("ksplit_plus_online_bo", "adaptive"),
                ("ksplit_plus_online_ow", "adaptive"), ("ksplit_plus_online_fm", "adaptive"))


def load_cache(paths):
    cache = {}
    for path in paths:
        for line in open(path, encoding="utf-8"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            cache.setdefault(d["k"], d["m"])
    return cache


def f05(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 1.0
    r = tp / (tp + fn) if tp + fn > 0 else 1.0
    return 1.25 * p * r / (0.25 * p + r) if p + r > 0 else 0.0


def stat_score(task, stats, idx=None):
    if task.startswith("gec"):
        tp, fp, fn = (np.asarray(stats[k]) for k in ("tp", "fp", "fn"))
        if idx is None:
            return f05(tp.sum(), fp.sum(), fn.sum())
        TP, FP, FN = tp[idx].sum(-1), fp[idx].sum(-1), fn[idx].sum(-1)
        P = np.where(TP + FP > 0, TP / np.maximum(TP + FP, 1), 1.0)
        R = np.where(TP + FN > 0, TP / np.maximum(TP + FN, 1), 1.0)
        return np.where(P + R > 0, 1.25 * P * R / np.maximum(0.25 * P + R, 1e-12), 0.0)
    v = np.asarray(stats["v"])
    return v.mean() if idx is None else v[idx].mean(-1)


def pval(x):
    return float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def test_sizes(cache):
    out = {}
    for t in TASKS:
        key = next(k for k in cache if k.startswith("solo|") and k.endswith("|" + t))
        stats = cache[key]["stats"]
        out[t] = len(stats["v"] if "v" in stats else stats["tp"])
    return out


def resample(sizes, seed, draws=2000):
    rng = np.random.default_rng(seed)
    return {t: rng.integers(0, sizes[t], (draws, sizes[t])) for t in TASKS}


def norm(cache, idx, key, task, seed):
    sb = stat_score(task, cache[key]["stats"], idx[task])
    so = stat_score(task, cache[f"solo|s{seed}|{task}"]["stats"], idx[task])
    return np.where(so >= 0.05, sb / np.maximum(so, 1e-9), sb)


def summarise(per, meth, keys, group_len):
    mb = np.mean([per[meth][k][0] for k in keys], axis=0)
    mp = np.mean([per[meth][k][1] for k in keys])
    groups = defaultdict(list)
    for k in keys:
        groups[k[:group_len]].append(k)
    wb = np.mean([np.min(np.stack([per[meth][k][0] for k in g]), axis=0) for g in groups.values()], axis=0)
    wp = np.mean([min(per[meth][k][1] for k in g) for g in groups.values()])
    return mb, mp, wb, wp


def contrast_table(per, pairs, common, group_len, with_worst):
    full = {m: summarise(per, m, list(per[m]), group_len) for m in per}
    best = max([m for m in per if m in MERGE], key=lambda m: full[m][1], default=None)
    rows = []
    for a, b in pairs:
        a, b = (best if x == "BEST" else x for x in (a, b))
        if a not in per or b not in per or a == b or any(r["contrast"] == f"{a} - {b}" for r in rows):
            continue
        keys = sorted(set(per[a]) & set(per[b])) if common else None
        ma, pa, wa, qa = summarise(per, a, keys, group_len) if common else full[a]
        mb, pb, wb, qb = summarise(per, b, keys, group_len) if common else full[b]
        dm, dw = ma - mb, wa - wb
        row = {"contrast": f"{a} - {b}", "d_mean": pa - pb,
               "mean_95CI": f"[{np.percentile(dm, 2.5):+.3f}, {np.percentile(dm, 97.5):+.3f}]", "p_mean": pval(dm)}
        if with_worst:
            row.update({"d_worst": qa - qb, "worst_95CI": f"[{np.percentile(dw, 2.5):+.3f}, {np.percentile(dw, 97.5):+.3f}]",
                        "p_worst": pval(dw)})
        used = keys if common else list(per[a])
        row["seeds"] = "s" + "".join(str(s) for s in sorted({k[0] for k in used}))
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["p_mean_holm"] = holm(df.p_mean.values)
    return df


def stream_contrasts(st, cache, sizes, K, common):
    d = st[st.K == K].drop_duplicates(["seed", "K", "order", "method", "task"], keep="last")
    idx = resample(sizes, 0)
    per = defaultdict(dict)
    for r in d.itertuples():
        ek = getattr(r, "ekey", None)
        ek = ek if isinstance(ek, str) else f"{r.method}|s{r.seed}|{r.slot}"
        if f"{ek}|{r.task}" in cache:
            per[r.method][(r.seed, r.order, r.task)] = (norm(cache, idx, f"{ek}|{r.task}", r.task, r.seed), r.nscore)
    return contrast_table(per, STREAM_PAIRS, common, 2, True)


def stress_contrasts(ss, cache, sizes, rs, common):
    g = ss[ss.r_slot == rs].drop_duplicates(["seed", "r_slot", "method", "task"], keep="last")
    idx = resample(sizes, 1)
    skey = "+".join(TASKS)
    per = defaultdict(dict)
    for r in g.itertuples():
        key = f"{r.method}|s{r.seed}|r{rs}|{skey}|{r.task}"
        if key in cache:
            per[r.method][(r.seed, r.task)] = (norm(cache, idx, key, r.task, r.seed), r.nscore)
    return contrast_table(per, STRESS_PAIRS, common, 1, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--stream", nargs="*", default=[])
    ap.add_argument("--stress", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--common", action="store_true")
    args = ap.parse_args()
    cache = load_cache(args.cache)
    sizes = test_sizes(cache)
    os.makedirs(args.out, exist_ok=True)
    if args.stream:
        st = pd.concat([pd.read_csv(p) for p in args.stream], ignore_index=True)
        st = st[st.order.isin(["random", "clustered"])]
        for K in sorted(st.K.unique()):
            stream_contrasts(st, cache, sizes, K, args.common).to_csv(os.path.join(args.out, f"contrasts_K{K}.csv"), index=False)
    if args.stress:
        ss = pd.concat([pd.read_csv(p) for p in args.stress], ignore_index=True)
        for rs in sorted(ss.r_slot.unique()):
            stress_contrasts(ss, cache, sizes, rs, args.common).to_csv(os.path.join(args.out, f"stress_contrasts_r{rs}.csv"),
                                                                       index=False)


if __name__ == "__main__":
    main()
