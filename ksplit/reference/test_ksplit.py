import itertools
import math
import os
import sys
import tempfile
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ksplit as ks


def rand_adapter(rng, shapes, r):
    return OrderedDict((m, (rng.normal(size=(d_out, r)), rng.normal(size=(r, d_in)))) for m, (d_out, d_in) in shapes.items())


def dense(a):
    return a[0] @ a[1]


def task_family(seed=0, n_types=3, n_langs=4, shapes=None, r=8, common=0.3, same_type=0.5):
    rng = np.random.default_rng(seed)
    shapes = shapes or OrderedDict((f"model.layers.{l}.self_attn.{p}_proj", (64, 64)) for l in range(3) for p in "qv")
    A0 = {m: rng.normal(size=(r, d_in)) / math.sqrt(d_in) for m, (d_out, d_in) in shapes.items()}
    base = {m: rng.normal(size=(d_out, r)) for m, (d_out, d_in) in shapes.items()}
    types = {ty: {m: rng.normal(size=(d_out, r)) for m, (d_out, d_in) in shapes.items()} for ty in range(n_types)}
    out = OrderedDict()
    for ty, lg in itertools.product(range(n_types), range(n_langs)):
        ad = OrderedDict()
        for m, (d_out, d_in) in shapes.items():
            own = rng.normal(size=(d_out, r))
            B = common * base[m] + same_type * types[ty][m] + own
            A = A0[m] + 0.05 * rng.normal(size=(r, d_in)) / math.sqrt(d_in)
            ad[m] = (B, A)
        out[f"t{ty}_l{lg}"] = ad
    return out, shapes


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("ok ", msg)


def test_algebra():
    rng = np.random.default_rng(1)
    B, A = rng.normal(size=(40, 6)), rng.normal(size=(6, 30))
    U, S, V = ks.lr_svd(B, A)
    check(np.allclose(U * S @ V.T, B @ A), "lr_svd reconstructs BA")
    a, b = (B, A), (rng.normal(size=(40, 3)), rng.normal(size=(3, 30)))
    check(abs(ks.inner(a, b) - float((dense(a) * dense(b)).sum())) < 1e-8, "inner equals Frobenius product")
    t = ks.truncate(a, 2)
    best = np.linalg.svd(B @ A, compute_uv=False)
    check(abs(np.linalg.norm(dense(a) - dense(t)) ** 2 - (best[2:] ** 2).sum()) < 1e-6, "truncate is the best rank-k fit")
    p = ks.pad(t, 6)
    check(p[0].shape == (40, 6) and np.allclose(dense(p), dense(t)), "pad keeps the product")


def test_kmerge():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(4, 16))
    s = OrderedDict(m=(rng.normal(size=(20, 4)), A.copy()))
    n_ = OrderedDict(m=(rng.normal(size=(20, 4)), A.copy()))
    f = ks.kmerge_factor(s, n_, 2)
    d = ks.kmerge_delta(s, n_, 2, 8)
    check(np.allclose(dense(f["m"]), dense(d["m"])), "factor and delta averaging agree when A is shared")
    n2 = OrderedDict(m=(n_["m"][0], rng.normal(size=(4, 16))))
    f2, d2 = ks.kmerge_factor(s, n2, 1), ks.kmerge_delta(s, n2, 1, 8)
    check(not np.allclose(dense(f2["m"]), dense(d2["m"])), "they differ when A differs")
    expected = (2 * dense(s["m"]) + dense(n_["m"])) / 3
    check(np.allclose(dense(d["m"]), expected), "delta averaging follows Eq. 8 weights")
    ms = [OrderedDict(m=(rng.normal(size=(20, 4)), rng.normal(size=(4, 16)))) for _ in range(5)]
    fa, co = ms[0], ms[0]
    for i, a in enumerate(ms[1:], start=1):
        fa, co = ks.kmerge_factor(fa, a, i), ks.kmerge_code(co, a, i)
    sB, sA = sum(a["m"][0] for a in ms), sum(a["m"][1] for a in ms)
    check(np.allclose(dense(co["m"]), sB @ sA / 5), "released-code merge stores (sum B)(sum A)/m")
    check(np.allclose(dense(co["m"]), 5 * dense(fa["m"])), "it is the factor average scaled by m")


def test_split_allocation():
    rng = np.random.default_rng(3)
    members = []
    for t in range(12):
        B, A = rng.normal(size=(30, 8)), rng.normal(size=(8, 30))
        U, S, V = ks.lr_svd(B, A)
        S = S * 0
        S[0] = 10.0 if t in (5, 9) else 1.0
        S[1:] = 1.0
        members.append((U * S, V.T))
    outs, kept, alloc = ks.split_module(members, 2, "equal")
    check(sum(alloc) == 2 and alloc[5] == 1 and alloc[9] == 1, "equal split gives spare directions to the biggest gains, not the first tasks")
    outs, kept, alloc = ks.split_module(members, 8, "energy")
    check(sum(alloc) == 8, "energy split uses the whole budget")
    U, S, V = ks.lr_svd(*members[5])
    check(abs(kept[5] - (S[:alloc[5]] ** 2).sum() / (S ** 2).sum()) < 1e-9, "split keeps the top directions of each task")


def test_kshare_kdiag():
    rng = np.random.default_rng(4)
    d_out, d_in, R, n = 50, 40, 4, 6
    U = np.linalg.qr(rng.normal(size=(d_out, R)))[0]
    V = np.linalg.qr(rng.normal(size=(d_in, R)))[0]
    full = [(U @ rng.normal(size=(R, R)), V.T) for _ in range(n)]
    _, kept = ks.kshare_module(full, R)
    check(min(kept) > 1 - 1e-8, "K-Share is exact when tasks share an R-dim basis")
    diag = [(U * rng.normal(size=R), V.T) for _ in range(n)]
    _, kept = ks.kdiag_module(diag, R)
    check(min(kept) > 0.99, f"diagonal cores fit jointly diagonal tasks (worst {min(kept):.4f})")
    _, kept_full = ks.kdiag_module(full, R)
    _, kept_share = ks.kshare_module(full, R)
    check(np.mean(kept_full) <= np.mean(kept_share) + 1e-9, "diagonal cores never beat full cores on the same basis")


def test_storage():
    shapes = OrderedDict()
    for l in range(28):
        shapes[f"l{l}.q"] = (1536, 1536)
        shapes[f"l{l}.k"] = (256, 1536)
        shapes[f"l{l}.v"] = (256, 1536)
        shapes[f"l{l}.o"] = (1536, 1536)
    for R, want in ((4, 1.97), (8, 3.95), (16, 7.89)):
        ranks = {m: R for m in shapes}
        extra = ks.storage(shapes, ranks, "full", 12) / ks.slot_budget(shapes, R) - 1
        check(abs(100 * extra - want) < 0.01, f"K-Share core overhead at R={R} is {100 * extra:.2f}% (expected {want}%)")
    ranks = {m: 4 for m in shapes}
    extra = ks.storage(shapes, ranks, "diag", 12) / ks.slot_budget(shapes, 4) - 1
    check(extra < 0.006, f"diagonal cores at R=4 cost {100 * extra:.2f}%")


def test_fit_budget():
    tasks, shapes = task_family(seed=5)
    for method in ("kshare", "kdiag"):
        out, kept, ranks, cost, budget = ks.fit_budget(tasks, method, 4)
        check(cost <= budget, f"{method}: budget-exact storage {cost} <= one slot {budget}")
        check(sum(r < 4 for r in ranks.values()) >= 1, f"{method}: trimmed {sum(r < 4 for r in ranks.values())} of {len(ranks)} modules")
        for t in tasks:
            assert all(o[0].shape[1] <= ranks[m] for m, o in out[t].items())
    out, kept, ranks, cost, budget = ks.fit_budget(tasks, "split", 4)
    check(cost == budget and all(r == 4 for r in ranks.values()), "split needs no trimming")


def test_shared_expert():
    tasks, shapes = task_family(seed=6, common=1.5, same_type=0.0)
    out, kept = ks.share(tasks, "shared_expert", 4)
    _, kept_split = ks.share(tasks, "split", 4)
    check(np.mean(list(kept.values())) >= np.mean(list(kept_split.values())) - 1e-9, "shared+expert is never below energy split (it can choose no shared part)")


def test_device():
    tasks, shapes = task_family(seed=7)
    order = list(tasks)
    dev = ks.Device(2, "average", 8, route="cosine")
    for t in order:
        dev.add(t, tasks[t])
    check(sum(len(g) for g in dev.groups()) == 12 and len(dev.groups()) == 2, f"K-Merge keeps 2 slots for 12 tasks: sizes {[len(g) for g in dev.groups()]}")
    dev = ks.Device(2, "split", 8, route="capacity")
    for t in order:
        dev.add(t, tasks[t])
    sizes = sorted(len(g) for g in dev.groups())
    check(max(sizes) - min(sizes) <= 2, f"capacity routing balances split slots: sizes {sizes}")
    dev = ks.Device(4, "average", 8, route="cosine", threshold=-1.0)
    for t in order[:3]:
        dev.add(t, tasks[t])
    check(len(dev.groups()) == 1, "K-Merge++ merges before the slots are full when similarity passes the threshold")
    dev = ks.Device(4, "average", 8, route="cosine")
    for t in order[:3]:
        dev.add(t, tasks[t])
    check(len(dev.groups()) == 3, "plain K-Merge fills empty slots first")


def test_online_energies():
    tasks, shapes = task_family(seed=4, common=0.6, same_type=0.3)
    order = list(tasks)
    kept = {}
    for plain in (True, False):
        dev = ks.Device(1, "kdiag0", 4, route="cosine", plain=plain)
        for t in order:
            dev.add(t, tasks[t])
        kept[plain] = [ks.kept_vs(tasks[t], dev.adapter_for(t)) for t in order]
    check(np.mean(kept[False]) > np.mean(kept[True]) and min(kept[False]) > min(kept[True]),
          f"stored energies keep more in a crowded slot: {np.mean(kept[False]):.3f} vs {np.mean(kept[True]):.3f} (worst task {min(kept[False]):.3f} vs {min(kept[True]):.3f})")
    en = {t: {m: ks.energy(tasks[t][m]) for m in shapes} for t in order}
    _, _, _, cost, budget = ks.fit_budget(tasks, "kdiag", 4, energies=en, extra=1)
    check(cost <= budget, f"weights and stored energies fit in one slot: {cost} <= {budget} numbers")


def test_black_hole():
    tasks, shapes = task_family(seed=8, common=0.8, same_type=0.0)
    names = list(tasks)
    cos_one = np.mean([ks.cosine(tasks[a], tasks[b]) for a, b in itertools.combinations(names[:6], 2)])
    slot = None
    vals = []
    for i, t in enumerate(names[:11]):
        slot = tasks[t] if slot is None else ks.kmerge_factor(slot, tasks[t], i)
        vals.append(ks.cosine(slot, tasks[names[11]]))
    check(vals[-1] > vals[0] > 0, f"bigger averaged slot looks more similar: cos {vals[0]:.3f} with 1 task -> {vals[-1]:.3f} with 11 (pairwise mean {cos_one:.3f})")


def test_peft_roundtrip():
    tasks, shapes = task_family(seed=9)
    ad = tasks[next(iter(tasks))]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "adapter_model.safetensors")
        ks.save_peft(ad, p, 8)
        back = ks.load_peft(p)
    check(list(back) == list(ad), "PEFT round trip keeps module names and order")
    check(all(np.allclose(dense(back[m]), dense(ad[m]), atol=1e-4) for m in ad), "PEFT round trip keeps the weights (fp32)")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"-- {name}")
            fn()
    print("all tests passed")
