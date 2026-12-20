"""Proposition 1 in simulation: cosine between a new update and a slot of m averaged updates, for averaged updates
(Delta W) and for averaged factors (B and A separately, as K-Merge does), with a shared A initialisation and with each
adapter's rank coordinates rotated (same products B A).

    python blackhole_sim.py [OUT.json]
"""
import json
import sys

import numpy as np


def cos(x, y):
    return float(np.sum(x * y) / np.linalg.norm(x) / np.linalg.norm(y))


def run(rng, rotate, m_max=11, reps=300, d=64, r=8, gamma=0.1, a_noise=0.1):
    s = np.sqrt((1 - gamma) / gamma)
    upd, fac, mem, pairs = np.zeros(m_max), np.zeros(m_max), np.zeros(m_max), []
    for _ in range(reps):
        A0 = rng.standard_normal((r, d)) / np.sqrt(d)
        Bc = rng.standard_normal((d, r))
        Bs, As = [], []
        for _ in range(m_max + 1):
            B = Bc + s * rng.standard_normal((d, r))
            A = A0 + a_noise * rng.standard_normal((r, d)) / np.sqrt(d)
            if rotate:
                Q = np.linalg.qr(rng.standard_normal((r, r)))[0]
                B, A = B @ Q, Q.T @ A
            Bs.append(B)
            As.append(A)
        W = [b @ a for b, a in zip(Bs, As)]
        pairs.append(np.mean([cos(W[i], W[j]) for i in range(m_max) for j in range(i)]))
        for m in range(1, m_max + 1):
            upd[m - 1] += cos(W[-1], np.mean(W[:m], axis=0))
            fac[m - 1] += cos(W[-1], np.mean(Bs[:m], axis=0) @ np.mean(As[:m], axis=0))
            mem[m - 1] += np.mean([cos(W[-1], W[i]) for i in range(m)])
    return upd / reps, fac / reps, mem / reps, float(np.mean(pairs))


def main():
    out = {"m": list(range(1, 12))}
    for name, rotate in (("shared_A", False), ("rotated", True)):
        upd, fac, mem, g = run(np.random.default_rng(0), rotate)
        m = np.arange(1, 12)
        out[name] = {"averaged_updates": upd.round(4).tolist(), "averaged_factors": fac.round(4).tolist(),
                     "mean_over_members": mem.round(4).tolist(), "pairwise_cos": round(g, 4),
                     "eq3": (g / np.sqrt(g + (1 - g) / m)).round(4).tolist()}
        print(name, "gamma %.3f" % g, "| updates %.3f -> %.3f" % (upd[0], upd[-1]),
              "| factors %.3f -> %.3f" % (fac[0], fac[-1]), "| eq3 at 11: %.3f" % out[name]["eq3"][-1],
              "| max |updates - eq3| %.3f" % np.abs(upd - out[name]["eq3"]).max(),
              "| max |factors - updates| %.3f" % np.abs(fac - upd).max())
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
