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
# floor(x) + tail decoders: strat{S} (idea 1, corrected) and grp{S}l{L} (idea 2)
# ---------------------------------------------------------------------------
assert sb.parse_method("grp128") == sb.Method("grp128", "grp", 128, "random", 32)
assert sb.parse_method("grp64l8").group == 8
assert sb.parse_method("strat64").decoder == "strat"
for bad in ("grp", "grpl32", "grp64l", "grp64l0", "strat64-mid", "grp64-mid"):
    try:
        sb.parse_method(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)

for name, fn in (("strat", lambda sc, s, u: sb.strat_counts(sc, s, u, gen)),
                 ("grp32", lambda sc, s, u: sb.group_counts(sc, s, 32, u, gen)),
                 ("grp4", lambda sc, s, u: sb.group_counts(sc, s, 4, u, gen))):
    for s in (1, 7, 32, 128, 1000):
        u = torch.rand(B, G, R, 1, generator=gen)
        n = fn(scores, s, u)
        x = p * s
        assert torch.equal(n, n.round()), name
        assert (n.sum(-1) == s).all(), (name, s, n.sum(-1))
        assert (n >= torch.floor(x) - 1e-6).all(), name          # deterministic part kept
        assert (n[..., -5:] == 0).all(), name                    # masked keys never read
        assert ((n > 0).sum(-1) <= s).all(), name
    # unbiased: E[n_i] = x_i
    s = 32
    acc = torch.zeros_like(p)
    N = 6000
    for _ in range(N):
        acc += fn(scores, s, torch.rand(B, G, R, 1, generator=gen))
    dev = (acc / N - p * s).abs().max()
    print(f"{name}: max |E[n]-x| over {N} draws = {dev:.4f}")
    assert dev < 0.05, (name, dev)

# grp with L=1 is round{S}, draw for draw
for s in (16, 128):
    u = torch.rand(B, G, R, 1, generator=gen)
    assert torch.equal(sb.group_counts(scores, s, 1, u, gen), sb.sysround_counts(scores, s, u)), s
print("grp L=1 == round: ok")

# decoders end to end: unbiased output, error falls with S, close to round
for lab in ("strat8", "grp8"):
    acc = torch.zeros_like(exact)
    for _ in range(N):
        acc += sb.decode_attend(scores, value, sb.parse_method(lab), gen)[0]
    print(f"{lab}: mean-of-{N} rel err {rel(acc / N):.4f}")
    assert rel(acc / N) < 0.05, lab
for dec in ("strat", "grp"):
    errs = [sum(rel(sb.decode_attend(scores, value, sb.parse_method(f"{dec}{s}"), gen)[0])
                for _ in range(50)) / 50 for s in (8, 32, 128, 512)]
    print(f"{dec:5s} err vs S", [round(e, 4) for e in errs])
    assert all(x > y for x, y in zip(errs, errs[1:])), dec
    for er, eround in zip(errs, errs_r):
        assert er < 1.5 * eround, (dec, er, eround)
o, info = sb.decode_attend(small, value[..., :20, :], sb.parse_method("grp128"), gen)
assert torch.isfinite(o).all()
o, info = sb.decode_attend(small, value[..., :20, :], sb.parse_method("strat128"), gen)
assert torch.isfinite(o).all()

print("test_backend: PASS")
