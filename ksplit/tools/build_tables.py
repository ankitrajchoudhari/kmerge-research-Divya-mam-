"""Rebuilds the main tables of the K-Split+ study from the stored run outputs.

    python build_tables.py RUNS_DIR OUT_DIR [--grouped]

RUNS_DIR holds one folder per Kaggle run with kmerge_real/<config>/ inside (as proof/kaggle_runs does). Folders are read
in name order and a later run wins when two runs wrote the same row. Every score is recomputed from the per-example
statistics in eval_cache.jsonl(.gz). Intervals use the notebook's paired bootstrap (2,000 draws, seed 0 for streams and
1 for the crowded slot), with F0.5 and the normalisation recomputed on every draw. --grouped resamples the four
translations of a summarisation or QA source item together.

The main tables use seeds 0-2. Seed 10 is a library trained like seed 0 but with a distinct A initialisation for every
task; distinct_init.csv compares it with seed 0 on the same test items. blackhole_events.csv counts K-Merge's merge
decisions between slots of different sizes, per run.
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd

TASKS = [f"{t}_{l}" for t in ("gec", "sum", "qa") for l in ("en", "de", "es", "it")]
GROUPS = {"sum": [f"sum_{l}" for l in ("en", "de", "es", "it")], "qa": [f"qa_{l}" for l in ("en", "de", "es", "it")]}
CONFIGS = {"qwen15": "Qwen2_5_1_5B_Instruct_r32_tr800-te150_ep2_lr0.0001",
           "llama": "Llama_3_2_1B_Instruct_r32_tr800-te150_ep2_lr0.0001",
           "qwen3b": "Qwen2_5_3B_Instruct_r32_tr800-te150_ep2_lr0.0001"}
STREAM_METHODS = ["kmerge", "kmerge_off", "linear", "ties", "dare_ties", "regmean", "tsvm", "isoc", "isocts", "knots",
                  "split", "adaptive", "kshare", "ksplit_plus", "ksplit_plus_online_ow", "kshare0"]
CROWDED_METHODS = ["kmerge", "kmerge_off", "regmean", "knots", "split", "adaptive", "kshare", "ksplit_plus", "kshare0",
                   "kspo_orig", "kspo_eq", "kspo_cur", "ksplit_plus_online"]
CONTRASTS = [("stream", 2, "split", "kmerge"), ("stream", 2, "ksplit_plus", "kmerge"),
             ("stream", 2, "ksplit_plus_online_ow", "kmerge"), ("stream", 2, "ksplit_plus_online_ow", "ksplit_plus"),
             ("stream", 2, "ksplit_plus", "kshare"), ("stream", 2, "ksplit_plus", "regmean"),
             ("stream", 4, "ksplit_plus_online_ow", "ksplit_plus"), ("stress", 4, "ksplit_plus", "split"),
             ("stress", 4, "ksplit_plus", "adaptive"), ("stress", 4, "ksplit_plus", "kshare"),
             ("stress", 8, "ksplit_plus", "kshare"), ("stress", 4, "kspo_orig", "ksplit_plus"),
             ("stress", 4, "kspo_orig", "adaptive"), ("stress", 4, "kspo_cur", "kspo_orig"),
             ("stress", 4, "kspo_eq", "kspo_orig"), ("stress", 8, "kspo_cur", "kspo_orig"),
             ("stress", 8, "kspo_eq", "kspo_orig")]
MAIN_SEEDS = (0, 1, 2)
DISTINCT = {10: 0}  # seed with its own A init per task -> seed whose data, dropout and order it reuses
DISTINCT_METHODS = {("stream", 2): ["kmerge", "kmerge_off", "split", "ksplit_plus", "kspo_orig"],
                    ("stress", 4): ["kmerge", "kmerge_off", "split", "adaptive", "kshare", "ksplit_plus", "kspo_orig"]}


def f05(tp, fp, fn):
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 1.0)
    r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1e-12), 1.0)
    return np.where(p + r > 0, 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12), 0.0)


def score(task, stats, idx):
    if task.startswith("gec"):
        tp, fp, fn = (np.asarray(stats[k], float)[idx].sum(-1) for k in ("tp", "fp", "fn"))
        return f05(tp, fp, fn)
    return np.asarray(stats["v"], float)[idx].mean(-1)


def load(root, model):
    dirs = [d for d in sorted(glob.glob(os.path.join(root, "*")))
            if os.path.isdir(os.path.join(d, "kmerge_real", CONFIGS[model]))]
    tables = {"stream_results.csv": [], "stress_results.csv": []}
    cache = {}
    for d in dirs:
        base = os.path.join(d, "kmerge_real", CONFIGS[model])
        for name in tables:
            f = os.path.join(base, name)
            if os.path.exists(f):
                tables[name].append(pd.read_csv(f))
        for f in (os.path.join(base, "eval_cache.jsonl.gz"), os.path.join(base, "eval_cache.jsonl")):
            if os.path.exists(f):
                with (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf-8") as h:
                    for line in h:
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        cache.setdefault(rec["k"], rec["m"])
    st = pd.concat(tables["stream_results.csv"]).drop_duplicates(["seed", "K", "order", "method", "task"], keep="last")
    ss = pd.concat(tables["stress_results.csv"]).drop_duplicates(["seed", "r_slot", "method", "task"], keep="last")
    return st.reset_index(drop=True), ss.reset_index(drop=True), cache


def current_energy_rows(ss, R):
    # the plain online refit was run as ksplit_plus_online before kspo_cur existed; the two give identical slots
    a = ss[(ss.method == "kspo_cur") & (ss.r_slot == R)]
    b = ss[(ss.method == "ksplit_plus_online") & (ss.r_slot == R)]
    b = b[~b.set_index(["seed", "task"]).index.isin(a.set_index(["seed", "task"]).index)]
    return pd.concat([a, b])


def rows(st, ss, kind, val, method):
    if kind == "stream":
        return st[(st.method == method) & (st.K == val) & st.order.isin(["random", "clustered"])]
    if method == "kspo_cur":
        return current_energy_rows(ss, val)
    return ss[(ss.method == method) & (ss.r_slot == val)]


def key(r, kind):
    if kind == "stream":
        ek = r.ekey if isinstance(getattr(r, "ekey", None), str) else f"{r.method}|s{r.seed}|{r.slot}"
        return f"{ek}|{r.task}"
    return f"{r.method}|s{r.seed}|r{r.r_slot}|{'+'.join(TASKS)}|{r.task}"


def draws(seed, grouped, n=150, B=2000):
    rng = np.random.default_rng(seed)
    idx = {}
    if grouped:
        for ts in GROUPS.values():
            shared = rng.integers(0, n, (B, n))
            for t in ts:
                idx[t] = shared
    for t in TASKS:
        if t not in idx:
            idx[t] = rng.integers(0, n, (B, n))
    return idx


def boot(cache, kind, d, idx):
    out = []
    for r in d.itertuples():
        s = score(r.task, cache[key(r, kind)]["stats"], idx[r.task])
        so = score(r.task, cache[f"solo|s{r.seed}|{r.task}"]["stats"], idx[r.task])
        out.append(np.where(so >= 0.05, s / np.maximum(so, 1e-12), s))
    return np.array(out)


def contrast(cache, kind, a, b, grouped, same_seed=True):
    cols = (["seed"] if same_seed else []) + ["task"] + (["K", "order"] if kind == "stream" else ["r_slot"])
    both = a[cols].merge(b[cols])
    a = a.merge(both, on=cols).sort_values(cols)
    b = b.merge(both, on=cols).sort_values(cols)
    idx = draws(0 if kind == "stream" else 1, grouped)
    diff = 100 * (boot(cache, kind, a, idx).mean(0) - boot(cache, kind, b, idx).mean(0))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return 100 * (a.nscore.mean() - b.nscore.mean()), lo, hi, p, len(a)


def summary(d, runs):
    gain = (d.score - d.base) / (d.solo - d.base)
    return {"mean": 100 * d.nscore.mean(), "weakest": 100 * d.groupby(runs).nscore.min().mean(),
            "grammar": 100 * d[d.task.str.startswith("gec")].nscore.mean(), "gain_kept": 100 * gain.mean(),
            "seeds": "".join(str(s) for s in sorted(d.seed.unique())), "rows": len(d)}


def distinct_table(st, ss, cache, grouped):
    out = []
    for seed, base in DISTINCT.items():
        for (kind, val), methods in DISTINCT_METHODS.items():
            for m in methods:
                a = rows(st, ss, kind, val, m)
                # at K=2 the first arrival fits its slot, so kspo_orig and the older online run build the same slots
                b = rows(st, ss, kind, val, "ksplit_plus_online_ow" if (kind, m) == ("stream", "kspo_orig") else m)
                a, b = a[a.seed == seed], b[b.seed == base]
                if len(a) and len(b):
                    d, lo, hi, p, n = contrast(cache, kind, a, b, grouped, same_seed=False)
                    out.append({"setting": f"{'K' if kind == 'stream' else 'R'}={val}", "method": m, "seeds": f"{seed} vs {base}",
                                "distinct": 100 * a.nscore.mean(), "shared": 100 * b.nscore.mean(), "diff": d,
                                "ci_low": lo, "ci_high": hi, "rows": n})
    return pd.DataFrame(out)


def blackhole_table(root, model):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        f = os.path.join(d, "kmerge_real", CONFIGS[model], "blackhole_cosines.csv")
        if not os.path.exists(f):
            continue
        bc = pd.read_csv(f)
        for (seed, K, kind), g in bc.groupby(["seed", "K", "kind"], sort=False):
            n = une = avg = mem = 0
            for i in range(0, len(g), K):
                e = g.iloc[i:i + K]
                n += 1
                if e["size"].nunique() > 1:
                    une += 1
                    big = e["size"].max()
                    avg += int(e["size"].iloc[int(np.argmax(e.cos.values))] == big)
                    mem += int(e["size"].iloc[int(np.argmax(e.member_cos.values))] == big)
            out.append({"run": os.path.basename(d), "seed": seed, "K": K, "order": kind, "decisions": n,
                        "unequal": une, "averaged_picks_largest": avg, "members_pick_largest": mem})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--grouped", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st_all, ss_all, cache = load(a.runs, "qwen15")
    st, ss = st_all[st_all.seed.isin(MAIN_SEEDS)], ss_all[ss_all.seed.isin(MAIN_SEEDS)]
    main_rows = []
    for K in (2, 4):
        for m in STREAM_METHODS:
            d = rows(st, ss, "stream", K, m)
            if len(d):
                main_rows.append({"K": K, "method": m, **summary(d, ["seed", "order"])})
    pd.DataFrame(main_rows).round(2).to_csv(os.path.join(a.out, "main_table.csv"), index=False)
    crowd = []
    for R in (4, 8, 16):
        for m in CROWDED_METHODS:
            if m == "ksplit_plus_online":
                continue
            d = rows(st, ss, "stress", R, m)
            if len(d):
                crowd.append({"R": R, "method": m, **summary(d, ["seed"])})
    pd.DataFrame(crowd).round(2).to_csv(os.path.join(a.out, "crowded_table.csv"), index=False)
    out = []
    for kind, val, m1, m2 in CONTRASTS:
        A, B = rows(st, ss, kind, val, m1), rows(st, ss, kind, val, m2)
        if len(A) and len(B):
            d, lo, hi, p, n = contrast(cache, kind, A, B, a.grouped)
            out.append({"setting": f"{'K' if kind == 'stream' else 'R'}={val}", "contrast": f"{m1} - {m2}",
                        "diff": d, "ci_low": lo, "ci_high": hi, "p": p, "rows": n})
    pd.DataFrame(out).round(3).to_csv(os.path.join(a.out, "contrasts.csv"), index=False)
    print(pd.DataFrame(out).round(2).to_string(index=False))
    dist = distinct_table(st_all, ss_all, cache, a.grouped)
    dist.round(3).to_csv(os.path.join(a.out, "distinct_init.csv"), index=False)
    print(dist.round(2).to_string(index=False))
    blackhole_table(a.runs, "qwen15").to_csv(os.path.join(a.out, "blackhole_events.csv"), index=False)


if __name__ == "__main__":
    main()
