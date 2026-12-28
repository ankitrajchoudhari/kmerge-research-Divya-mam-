"""Checks the removal rule (Eq. 7) of fit_slot on random small adapters. usage: python tests/removal_rule.py"""

import json
import math
import random
import re
from collections import OrderedDict
from pathlib import Path

import torch

nb = json.loads((Path(__file__).resolve().parent.parent / "notebooks/kmerge_ksplit.ipynb").read_text())
src = "\n\n\n".join("".join(c["source"]).rstrip() for c in nb["cells"] if c["cell_type"] == "code")
g = {
    "torch": torch,
    "math": math,
    "random": random,
    "OrderedDict": OrderedDict,
    "R": 4,
    "REFITS": [],
    "DEVICE": torch.device("cpu"),
    "KSP": {"uniform": False, "hooi": 6, "als": 30},
}


def grab(name):
    i = src.index(f"def {name}(")
    j = re.compile(r"\n\n\n|\n(?=[A-Z#@])").search(src, i).start()
    exec(src[i:j], g)


for n in (
    "frob_inner",
    "frob_energy",
    "_top_left",
    "_psd_sqrt",
    "_reduced",
    "_joint_basis",
    "_shared_module",
    "fit_slot",
):
    grab(n)
exec(re.search(r"^CORE_COST.*$", src, re.M).group(0), g)
torch.manual_seed(0)
random.seed(0)
torch.set_default_dtype(torch.float64)
same = alt_differs = first = 0
N = 200
for trial in range(N):
    n = 5
    mods = [f"m{i}" for i in range(6)]
    facs = [
        OrderedDict(
            (m, (torch.randn(20 + 3 * i, 6) * 10 ** random.uniform(-1, 1), torch.randn(6, 15 + 2 * i)))
            for i, m in enumerate(mods)
        )
        for _ in range(n)
    ]
    E = [{m: float(((B @ A) ** 2).sum()) for m, (B, A) in f.items()} for f in facs]
    tot = [sum(e.values()) for e in E]
    eq, al = {}, {}
    for m in mods:
        _, _, c = g["_shared_module"]([f[m] for f in facs], 4, "diag", E=[e[m] for e in E])  # c = d^2 / E
        P = facs[0][m][0].shape[0] + facs[0][m][1].shape[1]
        d2 = torch.stack([c[i] * E[i][m] for i in range(n)])
        pi = torch.tensor([E[i][m] / tot[i] for i in range(n)])
        eq[m] = float((pi[:, None] * (d2 / torch.tensor([e[m] for e in E])[:, None])).sum(0).min()) / (P + n)
        al[m] = float((pi[:, None] * (d2 / d2.sum(1, keepdim=True))).sum(0).min()) / (P + n)
    g["REFITS"].clear()
    outs, ranks, _ = g["fit_slot"](facs, E, E, 1)
    got = g["REFITS"][0]["module"]
    same += got == min(eq, key=eq.get)
    alt_differs += min(al, key=al.get) != min(eq, key=eq.get)
    assert min(ranks.values()) >= 1
print(
    f"first removal equals Eq. 7 in {same}/{N}; normalising by the sum of squared codes would pick another module in {alt_differs}/{N}"
)
f = facs[0]
tie = [OrderedDict((m, facs[0]["m0"]) for m in mods)]
e = [{m: float(((B @ A) ** 2).sum()) for m, (B, A) in tie[0].items()}]
g["REFITS"].clear()
_, r, _ = g["fit_slot"](tie, e, e, 1)
print("tie: first removal in", g["REFITS"][0]["module"])
g["R"] = 1
try:
    g["fit_slot"](facs, E, E, 1)
    print("no error")
except RuntimeError as x:
    print("rank one:", x)
