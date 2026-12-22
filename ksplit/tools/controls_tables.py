"""Tables of the control runs, from the folders written by run_controls.py.

usage: controls_tables.py PARTS_DIR [PARTS_DIR ...] OUT.json
Retention, worst task and gain are averaged as in build_tables.py. Paired intervals resample the test items 2,000 times;
translations of one source share their draws, as do seeds, orders and methods.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

*dirs, out = sys.argv[1:]
TASKS = [f"{t}_{l}" for t in ("gec", "sum", "qa") for l in ("en", "de", "es", "it")]
files = lambda name: [p for d in dirs for p in sorted(Path(d).rglob(name))]


def load(name, **kw):
    fs = files(name)
    return pd.concat([pd.read_csv(f, **kw) for f in fs], ignore_index=True) if fs else pd.DataFrame()


CTL = load("control_results.csv")
CTL = CTL.drop_duplicates(["method", "seed", "K", "r_slot", "order", "task"], keep="last")
CTL["gain"] = (CTL.score - CTL.base) / (CTL.solo - CTL.base)
RUN = ["seed", "order"]
STATS = {}
for f in files("eval_cache.jsonl"):
    llama = "Llama" in str(f)
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        STATS[llama, d["k"]] = d["m"]["stats"]


def summary(d):
    if not len(d):
        return None
    runs = d.groupby(RUN)
    return {"runs": int(runs.ngroups), "tasks": int(len(d)), "mean": 100 * d.nscore.mean(), "worst": 100 * runs.nscore.min().mean(),
            "gain": 100 * d.gain.mean(), "peak": float(d.peak_ratio.max())}


def pick(method, K=1, r=4, **kw):
    d = CTL[(CTL.method == method) & (CTL.K == K) & (CTL.r_slot == r)]
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


def score(task, stats, idx):
    if task.startswith("gec"):
        tp, fp, fn = (np.asarray(stats[k])[idx].sum(-1) for k in ("tp", "fp", "fn"))
        p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
        r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 1.0)
        return np.where(p + r > 0, 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12), 0.0)
    return np.asarray(stats["v"])[idx].mean(-1)


rng = np.random.default_rng(0)
draw = {t: rng.integers(0, 150, (2000, 150)) for t in ["sum", "qa"] + TASKS[:4]}
IDX = {t: draw[t if t.startswith("gec") else t.split("_")[0]] for t in TASKS}
BOOT = {}


def boot(key, seed, task, llama=False):
    k = (llama, key, seed, task)
    if k not in BOOT:
        own = STATS[llama, f"solo|s{seed}|{task}"]
        BOOT[k] = score(task, STATS[llama, f"{key}|{task}"], IDX[task]) / np.maximum(score(task, own, IDX[task]), 1e-9)
    return BOOT[k]


def tag(m, seed, K, r, o, llama=False):
    cands = [f"ctl_{m}|s{seed}|K{K}|r{r}|{o}"]
    if m in ("o_o", "c_c_free"):
        rule = "orig" if m == "o_o" else "cur"
        cands += [f"pair_{rule}|s{seed}|r{r}|{o}", f"kspo_{rule}|s{seed}|r{r}|{'+'.join(TASKS)}"]
    return next((c for c in cands if (llama, f"{c}|{TASKS[0]}") in STATS), None)


def contrast(a, b, r=4, K=1, llama=False):
    da, db = pick(a, K, r), pick(b, K, r)
    m = da.merge(db, on=RUN + ["task"])
    if not len(m):
        return None
    m["d"] = 100 * (m.nscore_x - m.nscore_y)
    reps = []
    for (s, o), g in m.groupby(RUN):
        ka, kb = tag(a, s, K, r, o, llama), tag(b, s, K, r, o, llama)
        if ka and kb:
            reps.append(np.mean([boot(ka, s, t, llama) - boot(kb, s, t, llama) for t in g.task], 0))
    res = {"runs": int(m.groupby(RUN).ngroups), "diff": m.d.mean(), "seeds": m.groupby("seed").d.mean().to_dict(),
           "by_run": {f"{s}|{o}": v for (s, o), v in m.groupby(RUN).d.mean().items()}}
    for name, cut in (("first", (1, 4)), ("middle", (5, 8)), ("last", (9, 12))):
        g = m[m.position_x.between(*cut)]
        res[name] = g.groupby("order").d.mean().to_dict()
    res["all"] = m.groupby("order").d.mean().to_dict()
    if len(reps) == res["runs"]:
        x = 100 * np.mean(reps, 0)
        res["lo"], res["hi"] = np.percentile(x, [2.5, 97.5])
        res["p"] = float((np.abs(x - x.mean()) >= abs(res["diff"])).mean())
    return res


T = {"runs": {}, "contrasts": {}}
for (m, K, r), d in CTL.groupby(["method", "K", "r_slot"]):
    T["runs"][f"{m}|K{K}|r{r}"] = summary(d)
for r in sorted(CTL.r_slot.unique()):
    for a, b in (("o_o", "c_at_o"), ("o_o", "u_at_o"), ("o_o", "f_at_o"), ("f_at_o", "c_at_o"), ("o_at_c", "c_o"), ("o_at_c", "u_at_c"),
                 ("o_at_c", "f_at_c"), ("f_at_c", "c_o"), ("o_o", "c_c"), ("o_o", "o_c"), ("o_o", "c_o"), ("o_c", "c_c"), ("c_o", "c_c"),
                 ("o_o", "u_o"), ("o_o", "share"), ("o_o", "randes"), ("o_o", "full"), ("o_o", "f_f"), ("o_c", "c_c_free"),
                 ("o_c", "u_c_free"), ("o_o", "robin"), ("o_o", "value")):
        c = contrast(a, b, r)
        if c:
            T["contrasts"][f"{a}-{b}|r{r}"] = c

step = load("one_step.csv")
if len(step):
    step = step.drop_duplicates(["path", "fit", "seed", "r_slot", "order", "step", "task"], keep="last")
    w = step.pivot_table(index=["path", "r_slot", "order", "step", "seed", "task", "new"], columns="fit", values="nscore").reset_index()
    w["d"] = 100 * (w.O - w.C)
    T["one_step"] = {"|".join(map(str, k)): {"prior": g[~g.new].groupby("seed").d.mean().mean(), "new": g[g.new].d.mean(),
                                               "all": g.groupby("seed").d.mean().mean(), "seeds": int(g.seed.nunique())}
                     for k, g in w.groupby(["path", "r_slot", "order", "step"])}

en = load("control_energy.csv")
if len(en):
    en = en.drop_duplicates(["method", "seed", "r_slot", "order", "step", "task", "module"], keep="last")
    en["M"] = en.E / en.Y.where(en.Y > 1e-25)
    en["gap"] = (1 - en.Y / en.E - en.moved).abs()
    T["multipliers"] = {}
    for (m, r, s), g in en.groupby(["method", "r_slot", "step"]):
        f = g.M.dropna()
        T["multipliers"][f"{m}|r{r}|{s}"] = {"runs": int(g.groupby(RUN).ngroups), "pairs": int(len(g)), "m50": f.median(), "m90": f.quantile(.9),
                                               "below1": 100 * (f < 1 - 1e-6).mean(), "atleast2": 100 * (f >= 2).mean(),
                                               "zero_e": int((g.E <= 1e-25).sum()), "zero_y": int(((g.Y <= 1e-25) & (g.E > 1e-25)).sum())}
    T["projection_gap"] = {f"{m}|r{r}": {"p95": g.gap.quantile(.95), "max": g.gap.max()} for (m, r), g in en.groupby(["method", "r_slot"])}

ic = load("implementation_checks.csv")
if len(ic):
    T["checks"] = {f"r{r}|{s}": {"runs": int(len(g)), "max_gap": g.max_gap.max(), "pairs": int(g.pairs.sum()),
                                  "excess": float((g.mean_excess * g.pairs).sum() / g.pairs.sum())}
                   for (r, s), g in ic.drop_duplicates(["seed", "r_slot", "order", "step"], keep="last").groupby(["r_slot", "step"])}
op = load("offline_prefixes.csv")
if len(op):
    T["offline_prefix"] = {int(s): {"mean": 100 * g.nscore.mean(), "seeds": int(g.seed.nunique())} for s, g in op.groupby("step")}
dc = load("device_costs.csv")
if len(dc):
    dc = dc.groupby(["seed", "members"]).tail(30)
    T["device"] = {int(n): {"reps": int(len(g)), "payload": int(g.payload.max()), "file": int(g.file.max()), "lora_file": int(g.lora_file.max()),
                             "excess": int(g.file.max() - g.lora_file.max()), "peak_mib": g.peak_mib.max(), "median": g.secs.median(),
                             "p95": g.secs.quantile(.95)} for n, g in dc.groupby("members")}
sv = load("serving.csv")
if len(sv):
    T["serving"] = {f"{m}|{k}": {"n": int(len(g)), "first_ms": g.first_ms.median(), "select_ms": g.select_ms.median(), "tokens_s": g.tokens_s.median()}
                    for (m, k), g in sv.groupby(["method", "mode"])}
sw = load("code_swaps.csv")
if len(sw):
    sw = sw.drop_duplicates(["seed", "r", "target", "source"], keep="last")
    sw["type"], sw["lang"] = sw.target.str.split("_").str[0], sw.target.str.split("_").str[1]
    st, sl = sw.source.str.split("_").str[0], sw.source.str.split("_").str[1]
    sw["kind"] = np.select([sw.source == "mean", sw.source == sw.target, st == sw.type, sl == sw.lang], ["mean", "own", "language", "task"], "both")
    g = sw.groupby(["kind", "type", "seed", "target"]).score.mean().groupby(["kind", "type"]).mean()
    T["swaps"] = {f"{k}|{t}": 100 * v for (k, t), v in g.items()}
    T["swap_seeds"] = int(sw.seed.nunique())
ro = load("rotation.csv")
if len(ro):
    T["rotation"] = {f"{m}|K{K}|r{r}": {"rotated": 100 * g.rotated.mean(), "shared": 100 * g.shared.mean(), "mean_change": g.mean_change.mean(),
                                          "max_change": g.max_change.max()} for (m, K, r), g in ro.groupby(["method", "K", "r_slot"])}
Path(out).write_text(json.dumps(T, indent=1, default=float))
for k, v in T["runs"].items():
    print(f"{k:24s} runs {v['runs']}  mean {v['mean']:6.2f}  worst {v['worst']:6.2f}  gain {v['gain']:6.2f}  peak {v['peak']:.4f}")
for k, v in T["contrasts"].items():
    print(f"{k:24s} runs {v['runs']}  {v['diff']:+.2f}" + (f" [{v['lo']:+.2f}, {v['hi']:+.2f}]" if "lo" in v else ""))
print({k: v for k, v in T.items() if k not in ("runs", "contrasts", "multipliers")})
