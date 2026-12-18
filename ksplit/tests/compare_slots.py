"""Checks that two versions of the notebook build identical slots.

usage: compare_slots.py OLD_CELLS NEW_CELLS MODEL_DIR WORK_DIR

Both versions run their setup, model and slot cells (1 to 5) on the tiny model, then build every slot type
from the same synthetic adapters (shared A initialisation, decaying spectra, as in the real adapters) for
slots of 1, 2, 5 and 12 tasks at slot ranks 32, 8 and 4. Every per-task factor is compared exactly.
"""
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import torch

old_src, new_src, model_dir, work = sys.argv[1:5]
os.environ.update(KM_MODE="NEW_SMOKE", KM_MODEL=model_dir, KM_FAKE_DATA="1", KM_DTYPE="fp32", KM_INPUT="/nonexistent")
torch.set_num_threads(2)


def load_cells(src):
    p = Path(src)
    if p.is_dir():
        return [f.read_text() for f in sorted(p.glob("c0[1-9]*"))]
    nb = json.loads(p.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def namespace(src, tag):
    os.environ["KM_OUT"] = os.path.join(work, tag)
    ns = {"__name__": "__main__"}
    for code in load_cells(src)[:5]:
        exec(compile(code, f"<{tag}>", "exec"), ns)
    return ns


old, new = namespace(old_src, "old"), namespace(new_src, "new")
tasks = old["TASKS"]
g = torch.Generator().manual_seed(7)
shapes = {"layers.0.self_attn.q_proj": (96, 80), "layers.0.self_attn.k_proj": (40, 80),
          "layers.0.self_attn.v_proj": (40, 80), "layers.0.self_attn.o_proj": (80, 96),
          "layers.1.self_attn.q_proj": (96, 80), "layers.1.self_attn.o_proj": (80, 96)}
r = 32
fac = {0: {}}
A0 = {mk: torch.randn(r, d_in, generator=g) / d_in ** 0.5 for mk, (_, d_in) in shapes.items()}
for t in tasks:
    fac[0][t] = OrderedDict()
    for mk, (d_out, d_in) in shapes.items():
        decay = 0.75 + 0.2 * torch.rand(1, generator=g).item()
        B = torch.randn(d_out, r, generator=g) * (decay ** torch.arange(r).float())[None, :] * 0.05
        A = A0[mk] + 0.02 * torch.randn(r, d_in, generator=g)
        fac[0][t][mk] = (B, A)
grams = {}
for t in tasks:
    grams[t] = {}
    for mk, (_, d_in) in shapes.items():
        X = torch.randn(3 * d_in, d_in, generator=g) * (0.9 ** torch.arange(d_in).float())[None, :]
        grams[t][old["gram_key"](mk)] = (X.T @ X / (3 * d_in)).to(torch.bfloat16)

methods = [m for m in old["METHODS"] if m in new["METHODS"]]
skipped = sorted(set(old["METHODS"]) ^ set(new["METHODS"]))
order = list(tasks)
torch.Generator().manual_seed(0)
slots = [tasks[:1], tasks[:2], [tasks[i] for i in (0, 4, 8, 9, 11)], list(tasks)]
worst, compared, failures = 0.0, 0, []
for ns in (old, new):
    ns["FAC"], ns["GRAMS"] = fac, grams
for method in methods:
    for rank in (32, 8, 4):
        for slot in slots:
            res = []
            for ns in (old, new):
                with ns["slot_rank"](rank):
                    reps, kept = ns["build_slot"](method, slot, 0, order)
                res.append((reps, kept))
            (ro, ko), (rn, kn) = res
            for a, b in zip(ro, rn):
                for mk in a:
                    for x, y in zip(a[mk], b[mk]):
                        d = float((x - y).abs().max()) if x.numel() else 0.0
                        worst = max(worst, d)
                        if x.shape != y.shape or d > 0:
                            failures.append((method, rank, len(slot), mk, d))
                        compared += 1
            if not (ko == kn or (ko != ko and kn != kn)):
                failures.append((method, rank, len(slot), "kept", ko, kn))
print(f"methods compared: {len(methods)} | not in both versions: {skipped}")
print(f"factor tensors compared: {compared} | largest absolute difference: {worst:.3e} | mismatches: {len(failures)}")
for f in failures[:10]:
    print("  ", f)
sys.exit(1 if failures else 0)
