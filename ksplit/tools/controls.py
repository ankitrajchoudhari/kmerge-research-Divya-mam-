"""Controls added in the second revision, recomputed from the stored run outputs.

    python tools/controls.py proof/kaggle_runs tables

Writes controls.csv (paired differences against the method each control is compared with), held_out.csv (rank
sweep and scaled merges, chosen on one random half of the test items and scored on the other) and prints the
grammar edits of K-Merge's scaled 11-task slot. Uses the loader and bootstrap of build_tables.py.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tables import CONFIGS, MAIN_SEEDS, TASKS, contrast, f05, key, load, rows, score  # noqa: E402

SLOT11 = "gec_en+gec_de+gec_es+gec_it+sum_en+sum_es+sum_it+qa_en+qa_de+qa_es+qa_it"
PAIRS = [("stream", 2, "ksp_meancoef", "ksplit_plus"), ("stream", 2, "ksp_meancoef", "kmerge"),
         ("stress", 4, "ksp_meancoef", "ksplit_plus"), ("stress", 4, "ksp_meancoef", "kmerge"),
         ("stream", 2, "kmerge_perm", "kmerge"), ("stream", 2, "kmerge_off_perm", "kmerge_off"),
         ("stress", 8, "ksp_droprand", "ksplit_plus"), ("stress", 4, "ksp_droprand", "ksplit_plus"),
         ("stress", 8, "ksp_dropfix", "ksplit_plus"), ("stress", 4, "ksp_dropfix", "ksplit_plus"),
         ("stress", 4, "split_rot", "split"), ("stress", 8, "split_rot", "split"),
         ("stress", 4, "split_rot", "adaptive"), ("stress", 8, "split_rot", "adaptive"),
         ("stress", 4, "kspo_orig", "split_rot"), ("stress", 8, "kspo_orig", "split_rot")]
LLAMA = [(4, "kspo_cur", "kspo_orig"), (8, "kspo_cur", "kspo_orig"), (4, "kspo_eq", "kspo_orig"),
         (8, "kspo_eq", "kspo_orig"), (4, "kspo_orig", "ksplit_plus"), (8, "kspo_orig", "ksplit_plus")]


def halves(n=150):
    perm = np.random.default_rng(0).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def part(cache, k, task, seed, idx):
    s = score(task, cache[k]["stats"], idx)
    own = score(task, cache[f"solo|s{seed}|{task}"]["stats"], idx)
    return s / own if own >= 0.05 else s


def pair(cache, kind, a, b, label):
    d, lo, hi, p, n = contrast(cache, kind, a, b, False)
    return {"control": label, "a": 100 * a.nscore.mean(), "b": 100 * b.nscore.mean(), "diff": d, "ci_low": lo,
            "ci_high": hi, "p": p, "rows": n}


def read_all(root, model, name, keys):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "*", "kmerge_real", CONFIGS[model], name)))]
    return pd.concat(frames).drop_duplicates(keys, keep="last") if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st, ss, cache = load(a.runs, "qwen15")
    st, ss = st[st.seed.isin(MAIN_SEEDS)], ss[ss.seed.isin(MAIN_SEEDS)]
    out = []
    for kind, val, m, base in PAIRS:
        out.append(pair(cache, kind, rows(st, ss, kind, val, m), rows(st, ss, kind, val, base), f"{m} - {base}, {kind} {val}"))
    kpp = read_all(a.runs, "qwen15", "kmpp_thr0.028_results.csv", ["seed", "order", "method", "task"])
    kpp = kpp[(kpp.method == "kmerge") & kpp.seed.isin(MAIN_SEEDS)]
    out.append(pair(cache, "stream", rows(st, ss, "stream", 2, "ksplit_plus_online_ow"), kpp, "online - K-Merge++ (0.028), stream 2"))
    out.append(pair(cache, "stream", kpp, rows(st, ss, "stream", 2, "kmerge"), "K-Merge++ (0.028) - kmerge, stream 2"))
    lst, lss, lcache = load(a.runs, "llama")
    for R, m, base in LLAMA:
        out.append(pair(lcache, "stress", rows(lst, lss, "stress", R, m), rows(lst, lss, "stress", R, base), f"Llama {m} - {base}, stress {R}"))
    df = pd.DataFrame(out)
    df.round(3).to_csv(os.path.join(a.out, "controls.csv"), index=False)
    print(df.round(2).to_string(index=False))

    half_a, half_b = halves()
    held = []
    for t in TASKS:
        pts = []
        for k in (0, 1, 2, 4, 8, 16, 32):
            ck = f"base|{t}" if k == 0 else (f"solo|s0|{t}" if k == 32 else f"rank{k}|s0|{t}")
            if ck in cache:
                pts.append((k, part(cache, ck, t, 0, half_a), part(cache, ck, t, 0, half_b), part(cache, ck, t, 0, np.arange(150))))
        ok = [p for p in pts if p[1] >= 0.97]
        k, _, b, _ = ok[0] if ok else pts[-1]
        held.append({"check": "rank", "item": t, "choice": k, "half_b": 100 * b,
                     **{f"k{p[0]}": 100 * p[3] for p in pts}})
    tasks = "+".join(TASKS)
    for m in ("knots", "tsvm"):
        res = []
        for lam in (0.5, 1.0, 1.5, 2.0):
            name = m if lam == 1.0 else f"{m}x{lam:g}"
            keys = [f"{name}|s0|r4|{tasks}|{t}" for t in TASKS]
            res.append((lam, name, np.mean([part(cache, ck, t, 0, half_a) for ck, t in zip(keys, TASKS)]),
                        np.mean([part(cache, ck, t, 0, half_b) for ck, t in zip(keys, TASKS)])))
        lam, name, _, b = max(res, key=lambda r: r[2])
        held.append({"check": "scale", "item": m, "choice": lam, "half_b": 100 * b, "coef1_half_b": 100 * res[1][3]})
    for m in ("ksplit_plus", "kspo_orig", "adaptive"):
        keys = [f"{m}|s0|r4|{tasks}|{t}" for t in TASKS]
        held.append({"check": "scale", "item": m, "choice": 1.0,
                     "half_b": 100 * np.mean([part(cache, ck, t, 0, half_b) for ck, t in zip(keys, TASKS)])})
    rng = np.random.default_rng(1)
    idx = {t: half_b[rng.integers(0, len(half_b), size=(2000, len(half_b)))] for t in TASKS}

    def boot_half(m):
        r = ss[(ss.method == m) & (ss.seed == 0) & (ss.r_slot == 4)].sort_values("task")
        draws = []
        for x in r.itertuples():
            s = score(x.task, cache[key(x, "stress")]["stats"], idx[x.task])
            own = score(x.task, cache[f"solo|s0|{x.task}"]["stats"], idx[x.task])
            draws.append(np.where(own >= 0.05, s / np.maximum(own, 1e-12), s))
        return 100 * np.mean(draws, axis=0)
    for m_a, m_b in (("ksplit_plus", "knotsx2"), ("ksplit_plus", "tsvmx0.5"), ("ksplit_plus", "adaptive"), ("ksplit_plus", "knots")):
        d = boot_half(m_a) - boot_half(m_b)
        lo, hi = np.percentile(d, [2.5, 97.5])
        held.append({"check": "scale gap", "item": f"{m_a} - {m_b}", "ci_low": lo, "ci_high": hi})
    hd = pd.DataFrame(held)
    hd.round(3).to_csv(os.path.join(a.out, "held_out.csv"), index=False)
    print(hd.round(2).to_string(index=False))

    for name in ("solo|s0", f"kmerge|s0|{SLOT11}", f"kmergex2|s0|{SLOT11}", f"kmergex4|s0|{SLOT11}", f"ksp_meancoef|s0|{SLOT11}"):
        s = cache[f"{name}|gec_it"]["stats"]
        tp, fp, fn = (float(np.sum(s[k])) for k in ("tp", "fp", "fn"))
        print(f"{name.split('|')[0]:13s} Italian grammar: valid {tp:.0f}, unnecessary {fp:.0f}, missed {fn:.0f}, F0.5 {100 * f05(tp, fp, fn):.1f}")


if __name__ == "__main__":
    main()
