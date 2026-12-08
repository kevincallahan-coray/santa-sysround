"""How biased is grp without replacement?  Run: python tests/grpnr_bias.py

Synthetic heavy-tailed heads (C=4000).  For each (S, L) the output expectation is
estimated from N independent draws; bias = ||E[out] - exact|| / ||exact||, shown
next to the single-draw error and the Monte-Carlo noise floor (single/sqrt(N)).
"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import sysround_backend as sb  # noqa: E402

torch.manual_seed(0)
gen = torch.Generator().manual_seed(1)
C, D, BATCH, REPS = 4000, 64, 500, 40          # N = BATCH * REPS draws per setting


def head(scale):
    s = torch.randn(C) * scale
    s[0] += 8.0                                  # attention sink
    return s


def run(scores, value, lab):
    m = sb.parse_method(lab)
    sc = scores.view(1, 1, 1, C).expand(1, 1, BATCH, C).contiguous()
    v = value.view(1, 1, C, D)
    p = torch.softmax(scores, -1)
    exact = p @ value
    acc = torch.zeros(D)
    single = []
    for _ in range(REPS):
        o, _ = sb.decode_attend(sc, v, m, gen)
        o = o[0, 0]                              # [BATCH, D]
        acc += o.sum(0)
        single.append(((o - exact).norm(dim=-1) / exact.norm()).mean())
    n = BATCH * REPS
    bias = float((acc / n - exact).norm() / exact.norm())
    single = float(torch.stack(single).mean())
    return bias, single, single / n ** 0.5


for scale in (2.0, 3.0):
    scores = head(scale)
    value = torch.randn(C, D)
    p = torch.softmax(scores, -1)
    print(f"\n=== score scale {scale}: effective rows 1/sum(p^2) = {1 / (p ** 2).sum():.0f} ===")
    print(f"{'method':>12} {'bias':>8} {'single':>8} {'floor':>8}  bias/single")
    for S in (32, 128, 512):
        for lab in (f"round{S}", f"grp{S}", f"grpnr{S}l8", f"grpnr{S}", f"grpnr{S}l128"):
            b, s1, fl = run(scores, value, lab)
            print(f"{lab:>12} {b:8.4f} {s1:8.4f} {fl:8.4f}  {b / s1:6.3f}")
