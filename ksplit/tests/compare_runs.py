"""Compares the result files of two notebook runs (for example the original and the cleaned notebook).

usage: compare_runs.py RUN_DIR_A RUN_DIR_B

Rows are matched on their keys; every score, normalised score, kept energy, storage ratio, prediction and
cached per-example statistic must be identical. Timing columns are ignored.
"""
import json
import sys
from pathlib import Path

import pandas as pd

a_dir, b_dir = (Path(p) for p in sys.argv[1:3])
TABLES = {
    "stream_results.csv": ["seed", "K", "order", "method", "task"],
    "stress_results.csv": ["seed", "r_slot", "method", "task"],
    "kmpp_results.csv": ["K", "order", "seed", "method", "task"],
    "routing_results.csv": ["K", "r_slot", "order", "route", "seed", "method", "task"],
    "adapter_quality.csv": ["task", "seed"],
    "partitions.csv": ["seed", "K", "order", "slot"],
    "blackhole_slots.csv": None,
    "blackhole_cosines.csv": None,
    "significance_K2.csv": ["method"],
    "contrasts_K2.csv": ["contrast"],
    "stress_contrasts_r4.csv": ["contrast"],
    "stress_table.csv": None,
}
IGNORE = {"secs", "group", "storage"}
problems, checked = [], 0
for name, keys in TABLES.items():
    fa, fb = a_dir / name, b_dir / name
    if not fa.exists() or not fb.exists():
        problems.append(f"{name}: missing in {'A' if not fa.exists() else 'B'}")
        continue
    da, db = pd.read_csv(fa), pd.read_csv(fb)
    if keys:
        da, db = da.set_index(keys).sort_index(), db.set_index(keys).sort_index()
    if len(da) != len(db) or not da.index.equals(db.index):
        problems.append(f"{name}: rows differ ({len(da)} vs {len(db)})")
        continue
    cols = [c for c in da.columns if c in db.columns and c not in IGNORE]
    for c in cols:
        x, y = da[c], db[c]
        same = (x == y) | (x.isna() & y.isna())
        if not same.all():
            problems.append(f"{name}: column {c} differs in {int((~same).sum())} rows")
        checked += len(x)

slot_a, slot_b = pd.read_csv(a_dir / "slot_log.csv"), pd.read_csv(b_dir / "slot_log.csv")
cols = ["kind", "online", "seed", "tasks", "r", "storage", "dirs"]
if not slot_a[cols].equals(slot_b[cols]):
    problems.append("slot_log.csv: storage or kept-direction values differ")
checked += slot_a[cols].size

pa, pb = pd.read_csv(a_dir / "predictions_test.csv"), pd.read_csv(b_dir / "predictions_test.csv")
ka = pa.set_index(["key", "task", "i"]).sort_index()
kb = pb.set_index(["key", "task", "i"]).sort_index()
common = ka.index.intersection(kb.index)
diff = (ka.loc[common, "pred"].fillna("") != kb.loc[common, "pred"].fillna("")).sum()
if len(common) != len(ka) or len(common) != len(kb) or diff:
    problems.append(f"predictions: {len(ka)} vs {len(kb)} rows, {diff} differ")
checked += len(common)


def load_cache(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        d = json.loads(line)
        out[d["k"]] = d["m"]
    return out


ca, cb = load_cache(a_dir / "eval_cache.jsonl"), load_cache(b_dir / "eval_cache.jsonl")
if ca.keys() != cb.keys() or any(ca[k] != cb[k] for k in ca):
    problems.append(f"eval cache: {len(ca)} vs {len(cb)} entries, {sum(ca.get(k) != cb.get(k) for k in ca)} differ")
checked += len(ca)

print(f"values compared: {checked} | problems: {len(problems)}")
for p in problems:
    print("  ", p)
sys.exit(1 if problems else 0)
