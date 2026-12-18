import json
import math
import re
import struct
from collections import OrderedDict

import numpy as np


def lr_svd(B, A):
    ql, rl = np.linalg.qr(B)
    qr_, rr = np.linalg.qr(A.T)
    u, s, vt = np.linalg.svd(rl @ rr.T)
    return ql @ u, s, qr_ @ vt.T


def inner(a, b):
    return float(((a[0].T @ b[0]) * (a[1] @ b[1].T)).sum())


def energy(a):
    return inner(a, a)


def cat(parts):
    parts = [p for p in parts if p[0].shape[1] > 0]
    if not parts:
        raise ValueError("nothing to concatenate")
    return np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts], 0)


def scale(a, c):
    return a[0] * c, a[1]


def empty(d_out, d_in):
    return np.zeros((d_out, 0)), np.zeros((0, d_in))


def truncate(a, k):
    if k <= 0:
        return empty(a[0].shape[0], a[1].shape[1])
    U, S, V = lr_svd(*a)
    k = min(k, S.size)
    return U[:, :k] * S[:k], V[:, :k].T


def pad(a, r):
    B, A = a
    k = B.shape[1]
    if k > r:
        raise ValueError(f"rank {k} does not fit in {r}")
    if k < r:
        B = np.concatenate([B, np.zeros((B.shape[0], r - k))], 1)
        A = np.concatenate([A, np.zeros((r - k, A.shape[1]))], 0)
    return B, A


def residual_energy(a, b):
    return max(energy(a) - 2 * inner(a, b) + energy(b), 0.0)


def shapes_of(adapter):
    return OrderedDict((m, (B.shape[0], A.shape[1])) for m, (B, A) in adapter.items())


def cosine(fa, fb):
    cs = []
    for m in fa:
        den = math.sqrt(max(energy(fa[m]) * energy(fb[m]), 1e-300))
        cs.append(inner(fa[m], fb[m]) / den)
    return float(np.mean(cs))


def kmerge_factor(slot, new, n):
    out = OrderedDict()
    for m in slot:
        (Bs, As), (Bn, An) = slot[m], new[m]
        out[m] = ((n * Bs + Bn) / (n + 1), (n * As + An) / (n + 1))
    return out


# The released K-Merge code merges with PEFT's add_weighted_adapter(combination_type="linear") and weights
# [n/(n+1), 1/(n+1)], which scale both factors by the square root of the weight. After m arrivals the slot is
# (sum B)(sum A) / m: the direction of kmerge_factor, m times larger.
def kmerge_code(slot, new, n):
    wo, wn = math.sqrt(n / (n + 1)), math.sqrt(1 / (n + 1))
    out = OrderedDict()
    for m in slot:
        (Bs, As), (Bn, An) = slot[m], new[m]
        out[m] = (wo * Bs + wn * Bn, wo * As + wn * An)
    return out


def kmerge_delta(slot, new, n, rank):
    out = OrderedDict()
    for m in slot:
        both = cat([scale(slot[m], n / (n + 1)), scale(new[m], 1 / (n + 1))])
        out[m] = truncate(both, rank)
    return out


def spectra(members):
    return [lr_svd(*a) for a in members]


def allocate(svals, rank, rule="energy"):
    n = len(svals)
    tot = [max(float((s ** 2).sum()), 1e-300) for s in svals]
    gain = lambda t, k: float(svals[t][k] ** 2) / tot[t] if k < svals[t].size else -1.0
    ks = [0] * n
    if rule == "equal":
        base = rank // n
        ks = [min(base, s.size) for s in svals]
        left = rank - sum(ks)
        order = sorted(range(n), key=lambda t: -gain(t, ks[t]))
        for t in order[:left]:
            if gain(t, ks[t]) >= 0:
                ks[t] += 1
        return ks
    if rule == "energy":
        for _ in range(rank):
            t = max(range(n), key=lambda i: gain(i, ks[i]))
            if gain(t, ks[t]) < 0:
                break
            ks[t] += 1
        return ks
    if isinstance(rule, (list, tuple)):
        assert sum(rule) <= rank
        return list(rule)
    raise ValueError(rule)


def split_module(members, rank, rule="energy", svd=None):
    svd = svd or spectra(members)
    ks = allocate([s for _, s, _ in svd], rank, rule)
    outs, kept = [], []
    for (U, S, V), k in zip(svd, ks):
        k = min(k, S.size)
        outs.append((U[:, :k] * S[:k], V[:, :k].T))
        kept.append(float((S[:k] ** 2).sum() / max((S ** 2).sum(), 1e-300)))
    return outs, kept, ks


def _top_left(M, k):
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, :k]


def _psd_sqrt(M):
    e, Q = np.linalg.eigh((M + M.T) / 2)
    return (Q * np.sqrt(np.clip(e, 0, None))) @ Q.T


def shared_basis(members, rank, iters=10, E=None):
    d_out, d_in = members[0][0].shape[0], members[0][1].shape[1]
    s = min(rank, d_out, d_in)
    w = [1.0 / max(e, 1e-300) for e in (E or [energy(a) for a in members])]
    U = _top_left(np.concatenate([math.sqrt(c) * B @ _psd_sqrt(A @ A.T) for c, (B, A) in zip(w, members)], 1), s)
    V = _top_left(np.concatenate([math.sqrt(c) * A.T @ _psd_sqrt(B.T @ B) for c, (B, A) in zip(w, members)], 1), s)
    for _ in range(iters):
        U = _top_left(np.concatenate([math.sqrt(c) * B @ (A @ V) for c, (B, A) in zip(w, members)], 1), s)
        V = _top_left(np.concatenate([math.sqrt(c) * A.T @ (B.T @ U) for c, (B, A) in zip(w, members)], 1), s)
    return U, V


def kshare_module(members, rank, iters=10, E=None):
    if rank <= 0:
        d_out, d_in = members[0][0].shape[0], members[0][1].shape[1]
        return [empty(d_out, d_in) for _ in members], [0.0] * len(members)
    E = E or [energy(a) for a in members]
    U, V = shared_basis(members, rank, iters, E)
    outs, kept = [], []
    for (B, A), e in zip(members, E):
        G = (U.T @ B) @ (A @ V)
        outs.append((U @ G, V.T))
        kept.append(float((G ** 2).sum()) / max(e, 1e-300))
    return outs, kept


def kdiag_module(members, rank, iters=10, als_iters=50, E=None):
    if rank <= 0:
        d_out, d_in = members[0][0].shape[0], members[0][1].shape[1]
        return [empty(d_out, d_in) for _ in members], [0.0] * len(members)
    E = E or [energy(a) for a in members]
    U0, V0 = shared_basis(members, rank, iters, E)
    w = np.array([1.0 / max(e, 1e-300) for e in E])
    T = [math.sqrt(c) * (U0.T @ B) @ (A @ V0) for c, (B, A) in zip(w, members)]
    P, _, Qt = np.linalg.svd(sum(T))
    Q = Qt.T
    D = np.stack([np.diag(P.T @ t @ Q) for t in T])
    for _ in range(als_iters):
        P = sum(t @ Q * d for t, d in zip(T, D)) @ np.linalg.pinv(sum(np.outer(d, d) * (Q.T @ Q) for d in D))
        Q = sum(t.T @ P * d for t, d in zip(T, D)) @ np.linalg.pinv(sum(np.outer(d, d) * (P.T @ P) for d in D))
        H = (P.T @ P) * (Q.T @ Q)
        D = np.stack([np.linalg.lstsq(H, np.diag(P.T @ t @ Q), rcond=None)[0] for t in T])
        pn, qn = np.linalg.norm(P, axis=0) + 1e-300, np.linalg.norm(Q, axis=0) + 1e-300
        P, Q, D = P / pn, Q / qn, D * pn * qn
    Ub, Vb = U0 @ P, V0 @ Q
    outs, kept = [], []
    for c, d, (B, A) in zip(w, D, members):
        approx = (Ub * (d / math.sqrt(c)), Vb.T)
        outs.append(approx)
        kept.append((energy((B, A)) - residual_energy((B, A), approx)) * c)
    return outs, kept


def shared_expert_module(members, rank):
    n = len(members)
    mean = cat([scale(a, 1.0 / n) for a in members])
    Um, Sm, Vm = lr_svd(*mean)
    best = None
    for rs in range(0, min(rank, Sm.size) + 1):
        shared = (Um[:, :rs] * Sm[:rs], Vm[:, :rs].T)
        if rs:
            res = [cat([a, scale(shared, -1.0)]) for a in members]
        else:
            res = list(members)
        svd = spectra(res)
        ks = allocate([s for _, s, _ in svd], rank - rs, "energy")
        outs, kept = [], []
        for a, (U, S, V), k in zip(members, svd, ks):
            parts = [shared] if rs else []
            if k:
                parts.append((U[:, :k] * S[:k], V[:, :k].T))
            approx = cat(parts) if parts else empty(a[0].shape[0], a[1].shape[1])
            outs.append(approx)
            kept.append(1.0 - residual_energy(a, approx) / max(energy(a), 1e-300))
        score = float(np.mean(kept))
        if best is None or score > best[0]:
            best = (score, outs, kept, rs, ks)
    return best[1], best[2], best[3], best[4]


def slot_budget(shapes, rank):
    return sum(rank * (d_in + d_out) for d_out, d_in in shapes.values())


def core_size(kind, n, s):
    return {"none": 0, "full": n * s * s, "diag": n * s}[kind]


def storage(shapes, ranks, kind, n):
    return sum(ranks[m] * (d_in + d_out) + core_size(kind, n, ranks[m]) for m, (d_out, d_in) in shapes.items())


def run_module(method, members, rank, rule="energy", E=None):
    if method == "split":
        outs, kept, _ = split_module(members, rank, rule)
        return outs, kept
    if method == "kshare":
        return kshare_module(members, rank, E=E)
    if method == "kdiag":
        return kdiag_module(members, rank, E=E)
    if method == "shared_expert":
        outs, kept, _, _ = shared_expert_module(members, rank)
        return outs, kept
    raise ValueError(method)


KIND = {"split": "none", "shared_expert": "none", "kshare": "full", "kdiag": "diag"}


# energies: per task and module, the energy each task is normalized by. An online refit passes the energies of the
# original adapters, which the slot keeps as one number per task and module (`extra`, counted in the budget); without
# them a refit normalizes by the energies of the stored approximations and drifts in crowded slots.
def fit_budget(adapters, method, rank, n=None, energies=None, extra=0):
    names = list(adapters)
    n = n or len(names)
    shapes = shapes_of(adapters[names[0]])
    kind = KIND[method]
    en = energies or {t: {m: energy(adapters[t][m]) for m in shapes} for t in names}
    tot = {t: sum(en[t][m] for m in shapes) for t in names}
    cache = {}

    def kept_at(m, r):
        if (m, r) not in cache:
            members = [adapters[t][m] for t in names]
            outs, kept = run_module(method, members, r, E=[en[t][m] for t in names])
            share = [en[t][m] / max(tot[t], 1e-300) for t in names]
            cache[(m, r)] = (outs, kept, float(np.mean([k * s for k, s in zip(kept, share)])))
        return cache[(m, r)]

    ranks = OrderedDict((m, rank) for m in shapes)
    budget = slot_budget(shapes, rank)
    cost = storage(shapes, ranks, kind, n) + n * extra * len(shapes)
    while cost > budget:
        best = None
        for m, (d_out, d_in) in shapes.items():
            r = ranks[m]
            if r <= 1:
                continue
            loss = kept_at(m, r)[2] - kept_at(m, r - 1)[2]
            saved = (d_in + d_out) + core_size(kind, n, r) - core_size(kind, n, r - 1)
            if best is None or loss / saved < best[0]:
                best = (loss / saved, m, saved)
        if best is None:
            break
        ranks[best[1]] -= 1
        cost -= best[2]
    out = {t: OrderedDict() for t in names}
    kept = {t: 0.0 for t in names}
    for m in shapes:
        outs, k, _ = kept_at(m, ranks[m])
        for t, o, kk in zip(names, outs, k):
            out[t][m] = o
            kept[t] += kk * en[t][m] / max(tot[t], 1e-300)
    return out, kept, ranks, cost, budget


def share(adapters, method, rank, rule="energy"):
    names = list(adapters)
    shapes = shapes_of(adapters[names[0]])
    tot = {t: sum(energy(adapters[t][m]) for m in shapes) for t in names}
    out = {t: OrderedDict() for t in names}
    kept = {t: 0.0 for t in names}
    for m in shapes:
        members = [adapters[t][m] for t in names]
        outs, k = run_module(method, members, rank, rule) if method == "split" else run_module(method, members, rank)
        for t, o, kk in zip(names, outs, k):
            out[t][m] = o
            kept[t] += kk * energy(adapters[t][m]) / max(tot[t], 1e-300)
    return out, kept


def kept_vs(original, approx):
    tot = sum(energy(original[m]) for m in original)
    err = sum(residual_energy(original[m], approx[m]) for m in original)
    return 1.0 - err / max(tot, 1e-300)


def act_kept(original, approx, grams):
    num = den = 0.0
    for m in original:
        G = grams[m]
        B, A = original[m]
        den += float(np.trace((B @ (A @ G @ A.T)) @ B.T))
        Bd = np.concatenate([B, -approx[m][0]], 1) if approx[m][0].shape[1] else B
        Ad = np.concatenate([A, approx[m][1]], 0) if approx[m][1].shape[0] else A
        num += float(np.trace((Bd @ (Ad @ G @ Ad.T)) @ Bd.T))
    return 1.0 - num / max(den, 1e-300)


class Slot:
    def __init__(self, task, adapter):
        self.tasks = [task]
        self.stored = {task: adapter}
        self.merged = adapter
        self.n = 1
        self.energies = {task: OrderedDict((m, energy(a)) for m, a in adapter.items())}


class Device:
    def __init__(self, K, store, rank, merge="factor", route="cosine", threshold=None, originals=None, plain=False):
        self.K, self.store, self.rank, self.plain = K, store, rank, plain
        self.merge, self.route, self.threshold = merge, route, threshold
        self.originals = originals
        self.slots, self.log = [], []

    def view(self, slot):
        if self.store == "average":
            return slot.merged
        mods = slot.stored[slot.tasks[0]].keys()
        return OrderedDict((m, cat([scale(slot.stored[t][m], 1.0 / len(slot.tasks)) for t in slot.tasks])) for m in mods)

    def rebuild(self, slot, task, adapter):
        if self.store == "average":
            if self.merge == "factor":
                merged = kmerge_factor(slot.merged, adapter, slot.n)
            elif self.merge == "code":
                merged = kmerge_code(slot.merged, adapter, slot.n)
            else:
                merged = kmerge_delta(slot.merged, adapter, slot.n, self.rank)
            stored = {t: merged for t in slot.tasks + [task]}
            return merged, stored
        members = OrderedDict((t, slot.stored[t]) for t in slot.tasks)
        members[task] = adapter
        if self.store in ("kshare0", "kdiag0"):
            en = None
            if not self.plain:
                en = dict(slot.energies)
                en[task] = OrderedDict((m, energy(a)) for m, a in adapter.items())
            out, _, _, _, _ = fit_budget(members, {"kshare0": "kshare", "kdiag0": "kdiag"}[self.store], self.rank,
                                         energies=en, extra=0 if self.plain else 1)
        else:
            out, _ = share(members, self.store, self.rank)
        return None, out

    def loss_if_added(self, slot, task, adapter):
        _, stored = self.rebuild(slot, task, adapter)
        everyone = dict(slot.stored)
        everyone[task] = adapter
        return sum(1.0 - kept_vs(everyone[t], stored[t]) for t in stored)

    def add(self, task, adapter):
        sims = [cosine(self.view(s), adapter) for s in self.slots]
        src = self.originals or {}
        member_sims = [float(np.mean([cosine(src.get(t, s.stored[t]), adapter) for t in s.tasks])) for s in self.slots]
        sizes = [len(s.tasks) for s in self.slots]
        full = len(self.slots) >= self.K
        c = None
        if self.slots and (full or self.threshold is not None):
            if self.route == "cosine":
                c = int(np.argmax(sims))
            elif self.route == "member_cosine":
                c = int(np.argmax(member_sims))
            elif self.route == "capacity":
                c = int(np.argmin([self.loss_if_added(s, task, adapter) for s in self.slots]))
            else:
                raise ValueError(self.route)
        merge_now = full or (self.threshold is not None and c is not None and sims[c] >= self.threshold)
        self.log.append(dict(task=task, sims=sims, member_sims=member_sims, sizes=sizes,
                             members=[list(s.tasks) for s in self.slots], choice=c if merge_now else None))
        if not merge_now:
            s = Slot(task, adapter)
            if self.store != "average":
                s.stored = {task: adapter}
            self.slots.append(s)
            return
        slot = self.slots[c]
        merged, stored = self.rebuild(slot, task, adapter)
        slot.energies[task] = OrderedDict((m, energy(a)) for m, a in adapter.items())
        slot.tasks.append(task)
        slot.n += 1
        slot.stored = stored
        if merged is not None:
            slot.merged = merged

    def adapter_for(self, task):
        for s in self.slots:
            if task in s.tasks:
                return s.stored[task]
        raise KeyError(task)

    def groups(self):
        return [list(s.tasks) for s in self.slots]


def _read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            dt = info["dtype"]
            if dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4")
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dt == "BF16":
                arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            elif dt == "F64":
                arr = np.frombuffer(raw, dtype="<f8")
            else:
                raise ValueError(f"unsupported dtype {dt} in {path}")
            out[name] = arr.reshape(info["shape"]).astype(np.float64)
    return out


def load_peft(path, modules=None):
    tensors = _read_safetensors(path)
    pairs = {}
    for name, arr in tensors.items():
        m = re.match(r"(.*)\.lora_([AB])(?:\.default)?\.weight$", name)
        if not m:
            continue
        key = re.sub(r"^base_model\.model\.", "", m.group(1))
        if modules and not any(key.endswith(x) for x in modules):
            continue
        pairs.setdefault(key, {})[m.group(2)] = arr
    def order(k):
        nums = [int(x) for x in re.findall(r"\d+", k)]
        return nums, k
    return OrderedDict((k, (pairs[k]["B"], pairs[k]["A"])) for k in sorted(pairs, key=order) if len(pairs[k]) == 2)


def save_peft(adapter, path, rank, prefix="base_model.model."):
    header, blobs, offset = {}, [], 0
    for key, (B, A) in adapter.items():
        B, A = pad((B, A), rank)
        for tag, arr in (("lora_A", A), ("lora_B", B)):
            data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            header[f"{prefix}{key}.{tag}.weight"] = {"dtype": "F32", "shape": list(arr.shape),
                                                     "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
    head = json.dumps(header).encode()
    head += b" " * ((8 - len(head) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)
