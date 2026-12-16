"""CPU checks for sysround_backend.  Run: python tests/test_backend.py"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import sysround_backend as sb  # noqa: E402

torch.manual_seed(0)
B, G, R, C, D = 1, 2, 4, 300, 16
scores = torch.randn(B, G, R, C) * 3
scores[..., -5:] = float("-inf")                     # masked keys must never be read
value = torch.randn(B, G, C, D)
p = torch.softmax(scores, -1)
exact = torch.einsum("bgrc,bgcd->bgrd", p, value)
gen = torch.Generator().manual_seed(1)


def rel(o):
    return float(((o - exact).norm(dim=-1) / exact.norm(dim=-1)).mean())


# parsing
assert sb.parse_method("round128") == sb.Method("round128", "round", 128, "random")
assert sb.parse_method("round128-mid").offset == "midpoint"
assert sb.parse_method("dense").decoder == "dense"
for bad in ("round", "rnd128", "sys0", "round12x"):
    try:
        sb.parse_method(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)

# rounding: integer counts, floor/ceil of x, sum S, nothing on masked keys
for s in (1, 7, 128, 1000):
    u = torch.rand(B, G, R, 1, generator=gen)
    n = sb.sysround_counts(scores, s, u)
    x = p * s
    assert torch.equal(n, n.round())
    assert (n.sum(-1) == s).all(), n.sum(-1)
    assert ((n >= torch.floor(x) - 1e-6) & (n <= torch.ceil(x) + 1e-6)).all()
    assert (n[..., -5:] == 0).all()
    assert ((n > 0).sum(-1) <= s).all()
print("rounding invariants ok")

# rounding with offset u == systematic sampling with offset 1-u, draw by draw
mism = 0
for _ in range(200):
    u = torch.rand(B, G, R, 1, generator=gen).clamp(1e-4, 1 - 1e-4)
    for s in (16, 128):
        a = sb.sysround_counts(scores, s, u)
        b = sb.syssample_counts(scores, s, 1.0 - u)
        mism += int((a != b).any(-1).sum())
print("round(u) vs sys(1-u) head mismatches:", mism, "of", 200 * 2 * G * R)
assert mism <= 0.01 * 200 * 2 * G * R, mism          # rare fp32 boundary ties only (a sample shifts one row)
a = sb.sysround_counts(scores, 128, torch.full((B, G, R, 1), 0.5))
b = sb.syssample_counts(scores, 128, torch.full((B, G, R, 1), 0.5))
assert torch.equal(a, b), "midpoint offsets must coincide"

# E[n_i] = x_i
s = 32
acc = torch.zeros_like(p)
N = 4000
for _ in range(N):
    acc += sb.sysround_counts(scores, s, torch.rand(B, G, R, 1, generator=gen))
assert (acc / N - p * s).abs().max() < 0.05, (acc / N - p * s).abs().max()

# decoder: full exact; round unbiased; round huge S ~ exact; error falls with S
out, info = sb.decode_attend(scores, value, sb.parse_method("full"), gen)
assert torch.allclose(out, exact, atol=1e-5) and (info["v_rows"] == C).all()

m = sb.parse_method("round8")
acc = torch.zeros_like(exact)
for _ in range(N):
    o, info = sb.decode_attend(scores, value, m, gen)
    acc += o
print(f"round8: single rel err {rel(o):.3f}, mean-of-{N} rel err {rel(acc / N):.4f}")
assert rel(acc / N) < 0.05

o, _ = sb.decode_attend(scores, value, sb.parse_method("round1000000"), gen)
assert rel(o) < 1e-3, rel(o)

errs_r, errs_s = [], []
for s in (8, 32, 128, 512):
    er = sum(rel(sb.decode_attend(scores, value, sb.parse_method(f"round{s}"), gen)[0]) for _ in range(50)) / 50
    es = sum(rel(sb.decode_attend(scores, value, sb.parse_method(f"sys{s}"), gen)[0]) for _ in range(50)) / 50
    errs_r.append(er)
    errs_s.append(es)
print("round err vs S", [round(e, 4) for e in errs_r])
print("sys   err vs S", [round(e, 4) for e in errs_s])
assert all(x > y for x, y in zip(errs_r, errs_r[1:]))
for er, es in zip(errs_r, errs_s):
    assert abs(er - es) / es < 0.15, (er, es)

# deterministic midpoint; matches sys-mid output
a, _ = sb.decode_attend(scores, value, sb.parse_method("round16-mid"), gen)
b, _ = sb.decode_attend(scores, value, sb.parse_method("round16-mid"), gen)
c, _ = sb.decode_attend(scores, value, sb.parse_method("sys16-mid"), gen)
assert torch.equal(a, b) and torch.allclose(a, c, atol=1e-5)

# row accounting: union over GQA group, nnz per query head
o, info = sb.decode_attend(scores, value, sb.parse_method("round32"), gen)
assert info["nnz"].shape == (B, G, R) and (info["nnz"] <= 32).all()
assert ((info["v_rows"] >= info["nnz"].amax(-1)) & (info["v_rows"] <= info["nnz"].sum(-1))).all()

# context shorter than S
small = scores[..., :20].clone()
small[..., -5:] = 0.0
o, info = sb.decode_attend(small, value[..., :20, :], sb.parse_method("round128"), gen)
assert torch.isfinite(o).all()

# ---------------------------------------------------------------------------
# floor(x) + tail decoders: grp{S}[l{L}] (idea 2, iid) and grpnr (without replacement)
# ---------------------------------------------------------------------------
assert sb.parse_method("grp128") == sb.Method("grp128", "grp", 128, "random", 32)
assert sb.parse_method("grp64l8").group == 8
assert sb.parse_method("grpnr64") == sb.Method("grpnr64", "grpnr", 64, "random", 32)
assert sb.parse_method("grpnr64l8").group == 8
for bad in ("grp", "grpl32", "grp64l", "grp64l0", "grp64-mid", "grpnr", "grpnr64l", "strat64"):
    try:
        sb.parse_method(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)

fns = {"grp32": lambda sc, s, u: sb.group_counts(sc, s, 32, u, gen),
       "grp4": lambda sc, s, u: sb.group_counts(sc, s, 4, u, gen),
       "grpnr32": lambda sc, s, u: sb.group_nr_counts(sc, s, 32, u, gen),
       "grpnr8": lambda sc, s, u: sb.group_nr_counts(sc, s, 8, u, gen)}
for name, fn in fns.items():
    for s in (1, 7, 32, 128, 1000):
        u = torch.rand(B, G, R, 1, generator=gen)
        n = fn(scores, s, u)
        x = p * s
        assert torch.equal(n, n.round()), name
        assert (n.sum(-1) == s).all(), (name, s, n.sum(-1))
        assert (n >= torch.floor(x) - 1e-6).all(), name          # deterministic part kept
        assert (n[..., -5:] == 0).all(), name                    # masked keys never read
        assert ((n > 0).sum(-1) <= s).all(), name
        if name.startswith("grpnr"):                              # no repeats in the tail
            assert (n <= torch.floor(x) + 1 + 1e-6).all(), name

# E[n_i] vs x_i.  grp must be unbiased; grpnr is reported (biased by design).
s = 32
N = 6000
dev = {}
for name, fn in fns.items():
    acc = torch.zeros_like(p)
    for _ in range(N):
        acc += fn(scores, s, torch.rand(B, G, R, 1, generator=gen))
    dev[name] = float((acc / N - p * s).abs().max())
    print(f"{name}: max |E[n]-x| over {N} draws = {dev[name]:.4f}")
assert dev["grp32"] < 0.05 and dev["grp4"] < 0.05

# L=1: grp and grpnr are both round{S}, draw for draw
for s in (16, 128):
    u = torch.rand(B, G, R, 1, generator=gen)
    r_ = sb.sysround_counts(scores, s, u)
    assert torch.equal(sb.group_counts(scores, s, 1, u, gen), r_), s
    assert torch.equal(sb.group_nr_counts(scores, s, 1, u, gen), r_), s
print("grp/grpnr L=1 == round: ok")

# output bias and error vs S
for lab in ("grp8", "grpnr8"):
    acc = torch.zeros_like(exact)
    for _ in range(N):
        acc += sb.decode_attend(scores, value, sb.parse_method(lab), gen)[0]
    print(f"{lab}: mean-of-{N} rel err (bias + noise/sqrt(N)) {rel(acc / N):.4f}")
    if lab == "grp8":
        assert rel(acc / N) < 0.05, lab
for dec in ("grp", "grpnr"):
    errs = [sum(rel(sb.decode_attend(scores, value, sb.parse_method(f"{dec}{s}"), gen)[0])
                for _ in range(50)) / 50 for s in (8, 32, 128, 512)]
    print(f"{dec:5s} err vs S", [round(e, 4) for e in errs])
    assert all(x > y for x, y in zip(errs, errs[1:])), dec
for lab in ("grp128", "grpnr128"):
    o, info = sb.decode_attend(small, value[..., :20, :], sb.parse_method(lab), gen)
    assert torch.isfinite(o).all()

print("test_backend: PASS")


# --- lane{S}l{L}: L parallel systematic roundings ---------------------------
def test_lane():
    m = sb.parse_method("lane16l32")
    assert (m.decoder, m.s, m.group, m.offset) == ("lane", 16, 32, "random")
    assert sb.parse_method("lane8l4-mid").offset == "midpoint"
    for bad in ("lane16", "lane16l0", "lanel32"):
        try:
            sb.parse_method(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    sc = scores[0, 0, :1]                                       # [1, C]
    x = torch.softmax(sc, -1) * 16
    for L in (1, 4, 32, 128, 1000):
        g = torch.Generator().manual_seed(L)
        N = 20000
        u = torch.rand(N, L, generator=g)
        n = sb.lane_counts(sc.expand(N, C), 16, L, u)
        assert torch.all(n == n.round()) and n.min() >= 0
        assert n[:, -5:].abs().sum() == 0                       # masked rows never read
        tot = n.sum(-1)
        assert tot.min() >= 16 - (L - 1) - 1e-4 and tot.max() <= 16 + (L - 1) + 1e-4, (L, tot.min(), tot.max())
        assert abs(tot.mean() - 16) < 0.1, (L, tot.mean())
        err = (n.mean(0) - x).abs().max()
        assert err < 0.05, (L, err)                             # E[n_i] = x_i
        if L == 1:                                              # one lane = round{S}
            same = (n == sb.sysround_counts(sc.expand(N, C), 16, u)).all(-1).float().mean()
            assert same > 0.999, same                           # only fp32 round-off differs
    # through decode_attend: estimate is unbiased and K slots cover S + L - 1
    m = sb.parse_method("lane16l32")
    acc = torch.zeros_like(exact)
    g = torch.Generator().manual_seed(7)
    for _ in range(2000):
        o, info = sb.decode_attend(scores, value, m, g)
        acc += o
    assert rel(acc / 2000) < 0.03, rel(acc / 2000)
    print("lane ok, mean-of-2000 rel err", round(rel(acc / 2000), 4))


test_lane()


def test_lanen():
    m = sb.parse_method("lanen16l32")
    assert (m.decoder, m.s, m.group, m.offset) == ("lanen", 16, 32, "random")
    assert sb.parse_method("lanen8l4-mid").offset == "midpoint"
    # weights sum to 1: a constant V gives back that constant exactly, every draw
    const = torch.ones_like(value) * 3.0
    g = torch.Generator().manual_seed(11)
    for s, L in ((4, 128), (16, 32), (64, 64)):
        mm = sb.parse_method(f"lanen{s}l{L}")
        for _ in range(50):
            o, _ = sb.decode_attend(scores, const, mm, g)
            assert torch.allclose(o, torch.full_like(o, 3.0), atol=1e-5)
    # total-0 fallback (S=1, L=1000: most draws read nothing) still reads one row
    o, info = sb.decode_attend(scores, const, sb.parse_method("lanen1l1000"), g)
    assert torch.allclose(o, torch.full_like(o, 3.0), atol=1e-5)
    assert (info["nnz"] >= 1).all()
    # close to exact on average (ratio estimator: small bias allowed)
    acc = torch.zeros_like(exact)
    for _ in range(2000):
        o, _ = sb.decode_attend(scores, value, m, g)
        acc += o
    assert rel(acc / 2000) < 0.05, rel(acc / 2000)
    # single-draw error vs lane and round at S=16
    errs = {}
    for lab in ("round16", "lane16l32", "lanen16l32"):
        mm = sb.parse_method(lab)
        errs[lab] = sum(rel(sb.decode_attend(scores, value, mm, g)[0]) for _ in range(300)) / 300
    print("lanen ok, mean-of-2000 rel err", round(rel(acc / 2000), 4),
          "single-draw rel err", {k: round(v, 3) for k, v in errs.items()})


test_lanen()


def test_near():
    for lab, dec in (("near16", "near"), ("nearn16", "nearn")):
        m = sb.parse_method(lab)
        assert (m.decoder, m.s) == (dec, 16)
    # counts are deterministic nearest rounding of S * p
    p = torch.softmax(scores, dim=-1)
    n = sb.nearest_counts(scores, 16)
    assert torch.equal(n, torch.floor(16 * p + 0.5))
    assert (n.sum(-1) <= 32).all() and ((n > 0).sum(-1) <= 32).all()
    g = torch.Generator().manual_seed(5)
    const = torch.ones_like(value) * 3.0
    for s in (4, 16, 64):
        # deterministic: same output on repeat calls
        o1, _ = sb.decode_attend(scores, value, sb.parse_method(f"near{s}"), g)
        o2, _ = sb.decode_attend(scores, value, sb.parse_method(f"near{s}"), g)
        assert torch.equal(o1, o2)
        # near: output equals sum(n)/S * V for constant V; nearn: exactly V
        o, _ = sb.decode_attend(scores, const, sb.parse_method(f"near{s}"), g)
        tot = sb.nearest_counts(scores, s).sum(-1, keepdim=True) / s
        assert torch.allclose(o, 3.0 * tot.expand_as(o), atol=1e-5)
        o, _ = sb.decode_attend(scores, const, sb.parse_method(f"nearn{s}"), g)
        assert torch.allclose(o, torch.full_like(o, 3.0), atol=1e-5)
    # flat scores with S=1 over many rows: every count is 0
    flat = torch.zeros(1, 1, 1, 1000)
    v1 = torch.ones(1, 1, 1000, 8)
    o, info = sb.decode_attend(flat, v1, sb.parse_method("near1"), g)
    assert torch.equal(o, torch.zeros_like(o)) and (info["nnz"] == 0).all()
    o, info = sb.decode_attend(flat, v1, sb.parse_method("nearn1"), g)
    assert torch.allclose(o, torch.ones_like(o)) and (info["nnz"] == 1).all()
    errs = {lab: rel(sb.decode_attend(scores, value, sb.parse_method(lab), g)[0])
            for lab in ("near16", "nearn16", "near64", "nearn64")}
    errs["round16 (mean of 300)"] = sum(rel(sb.decode_attend(scores, value, sb.parse_method("round16"), g)[0]) for _ in range(300)) / 300
    print("near ok, rel err", {k: round(float(v), 3) for k, v in errs.items()})


test_near()
