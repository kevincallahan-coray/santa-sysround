# Exact-expectation check of the tail schemes, including the biased first form of idea 1.
# Run: python tests/tail_bias_sim.py   (numpy only, ~40 s)
"""Exact-expectation and error checks for deterministic-integer + tail-sampling schemes.

x = S*p, a = floor(x) (deterministic), f = x - a (tail), R = sum f (integer).
Each scheme returns expected extra counts E[e_i]; unbiased iff E[e_i] == f_i.
Expectation over u is a fine grid average; within-group draws are analytic.
"""
import numpy as np

rng = np.random.default_rng(0)


def make_p(C, scale=3.0, sink=True):
    s = rng.standard_normal(C) * scale
    if sink:
        s[0] += 8.0
    p = np.exp(s - s.max())
    return p / p.sum()


def split(p, S):
    x = S * p
    a = np.floor(x)
    f = x - a
    R = int(round(f.sum()))
    f *= R / f.sum()          # pin sum to the integer R
    return a, f, R


def crossing_sets(f, u):
    """For offset u: list of (set_indices, crossing_index) as in idea 1."""
    F = np.cumsum(f)
    hi = np.floor(F + u)
    lo = np.concatenate([[np.floor(u)], hi[:-1]])
    cross = np.nonzero(hi - lo > 0)[0]
    sets, start = [], 0
    for c in cross:
        sets.append(np.arange(start, c + 1))
        start = c + 1
    return sets


def idea1_expect(f, weight, grid=4000):
    E = np.zeros_like(f)
    for u in (np.arange(grid) + 0.5) / grid:
        for st in crossing_sets(f, u):
            w = f[st] if weight == "frac" else np.exp(f[st])
            E[st] += w / w.sum()
    return E / grid


def idea1_fixed_expect(f, grid=4000):
    """Same crossing sets, but each row weighted by the part of its fraction that
    lies inside the unit window between consecutive crossings (boundary rows split)."""
    F = np.concatenate([[0.0], np.cumsum(f)])
    R = int(round(F[-1]))
    E = np.zeros_like(f)
    for u in (np.arange(grid) + 0.5) / grid:
        # thresholds k - u, k = 1..R; windows between them have length 1;
        # the head [0, 1-u) and tail [R-u, R) together form one more window.
        t = np.arange(1, R + 1) - u
        edges = np.concatenate([[0.0], t, [float(R)]])
        for k in range(len(edges) - 1):
            lo_, hi_ = edges[k], edges[k + 1]
            ov = np.clip(np.minimum(F[1:], hi_) - np.maximum(F[:-1], lo_), 0, None)
            if k == 0 or k == len(edges) - 2:
                continue
            E += ov                               # one draw, P(i) = overlap (window length 1)
        # wrapped head+tail window
        ov = (np.clip(np.minimum(F[1:], edges[1]) - np.maximum(F[:-1], 0.0), 0, None)
              + np.clip(np.minimum(F[1:], float(R)) - np.maximum(F[:-1], edges[-2]), 0, None))
        E += ov
    return E / grid


def idea2_expect(f, L, weight, grid=4000):
    C = len(f)
    nb = -(-C // L)
    G = np.array([f[b * L:(b + 1) * L].sum() for b in range(nb)])
    Gc = np.cumsum(G)
    E = np.zeros_like(f)
    for u in (np.arange(grid) + 0.5) / grid:
        hi = np.floor(Gc + u)
        m = hi - np.concatenate([[0.0], hi[:-1]])
        for b in range(nb):
            if m[b] == 0:
                continue
            blk = slice(b * L, (b + 1) * L)
            w = f[blk] if weight == "frac" else np.exp(f[blk])
            E[blk] += m[b] * w / w.sum()
    return E / grid


def sysround_expect(f, grid=4000):
    F = np.cumsum(f)
    E = np.zeros_like(f)
    for u in (np.arange(grid) + 0.5) / grid:
        hi = np.floor(F + u)
        E += hi - np.concatenate([[0.0], hi[:-1]])
    return E / grid


# ---------------------------------------------------------------- bias
print("=== bias: max |E[e_i] - f_i| and relative output bias (C=300, S=32) ===")
for trial in range(3):
    p = make_p(300)
    a, f, R = split(p, 32)
    V = rng.standard_normal((300, 16))
    exact = p @ V
    res = {
        "sysround tail": sysround_expect(f),
        "idea1 as stated, prop. to f": idea1_expect(f, "frac"),
        "idea1 as stated, softmax(f)": idea1_expect(f, "softmax"),
        "idea1 fixed (overlap weights)": idea1_fixed_expect(f),
        "idea2 L=32, prop. to f": idea2_expect(f, 32, "frac"),
        "idea2 L=32, softmax(f)": idea2_expect(f, 32, "softmax"),
    }
    print(f"-- trial {trial}: R={R} tail rows, deterministic rows={int((a > 0).sum())}")
    for k, E in res.items():
        out = ((a + E) / 32) @ V
        print(f"  {k:32s} max|E-f|={np.abs(E - f).max():.4f}  "
              f"output bias={np.linalg.norm(out - exact) / np.linalg.norm(exact):.4f}")


# ---------------------------------------------------------------- error (MC)
def draw(p, V, S, scheme, L=32):
    a, f, R = split(p, S)
    C = len(p)
    e = np.zeros(C)
    u = rng.random()
    F = np.cumsum(f)
    if scheme == "iid":                        # plain SANTA: S iid draws from p
        return np.bincount(rng.choice(C, S, p=p), minlength=C) / S @ V, None
    if scheme == "sysround":
        hi = np.floor(F + u)
        e = hi - np.concatenate([[0.0], hi[:-1]])
    elif scheme == "idea1":                    # stated: one draw per crossing set, prop. to f
        for st in crossing_sets(f, u):
            e[rng.choice(st, p=f[st] / f[st].sum())] += 1
    elif scheme == "idea1_fixed":              # one uniform point per unit window = stratified tail
        pts = (np.arange(R) + u) % R           # wrapped windows, one point each
        pts = (np.floor(pts) + rng.random(R))  # uniform inside each window
        idx = np.searchsorted(F, pts, side="right").clip(max=C - 1)
        np.add.at(e, idx, 1)
    elif scheme == "idea2":
        nb = -(-C // L)
        G = np.array([f[b * L:(b + 1) * L].sum() for b in range(nb)])
        hi = np.floor(np.cumsum(G) + u)
        m = (hi - np.concatenate([[0.0], hi[:-1]])).astype(int)
        for b in np.nonzero(m)[0]:
            blk = np.arange(b * L, min((b + 1) * L, C))
            np.add.at(e, rng.choice(blk, m[b], p=f[blk] / f[blk].sum()), 1)
    n = a + e
    return (n / S) @ V, int((n > 0).sum())


print("\n=== mean rel L2 error over 400 draws (C=4000, one heavy-tailed head) ===")
schemes = ["iid", "sysround", "idea1", "idea1_fixed", "idea2"]
for scale in (2.0, 3.0):
    p = make_p(4000, scale=scale)
    V = rng.standard_normal((4000, 64))
    exact = p @ V
    print(f"-- score scale {scale}: effective rows 1/sum(p^2) = {1 / (p ** 2).sum():.0f}")
    for S in (32, 128, 512):
        row = []
        for sc in schemes:
            errs, nnz = [], []
            for _ in range(400):
                o, k = draw(p, V, S, sc)
                errs.append(np.linalg.norm(o - exact) / np.linalg.norm(exact))
                if k is not None:
                    nnz.append(k)
            row.append(f"{sc}={np.mean(errs):.4f}" + (f"(rows {np.mean(nnz):.0f})" if nnz else ""))
        print(f"  S={S:4d}  " + "  ".join(row))
