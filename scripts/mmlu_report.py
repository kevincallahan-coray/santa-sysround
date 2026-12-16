"""MMLU (paper setup) report: accuracy per method averaged over runs, paired
bootstrap differences against round{S}, completeness checks, and a per-shard
sanity view (to spot a bad node).

  python scripts/mmlu_report.py [results/sysround/mmlu_paper]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/sysround/mmlu_paper"
N_Q, RUNS = 1531, 3

D = defaultdict(dict)          # method -> {(run, index): (score, gen_tokens)}
SHARD = defaultdict(dict)      # method -> {(run, shard): acc}
for f in glob.glob(os.path.join(ROOT, "*", "run*", "shard*", "mmlu_paper_*.jsonl")):
    parts = f.replace("\\", "/").split("/")
    run, shard = int(parts[-3][3:]), int(parts[-2][5:])
    m = os.path.basename(f)[len("mmlu_paper_"):-len(".jsonl")]
    sc = []
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        key = (run, r["index"])
        assert key not in D[m], (m, key)
        D[m][key] = (r["score"] / 100.0, r.get("gen_tokens", 0))
        sc.append(r["score"] / 100.0)
    SHARD[m][(run, shard)] = 100 * float(np.mean(sc))


def order(m):
    mm = re.match(r"(full|round|grpnr|grp|lanen|lane)(\d*)(?:l(\d+))?$", m)
    fam = {"full": 0, "round": 1, "grp": 2, "grpnr": 3, "lane": 4, "lanen": 5}[mm.group(1)]
    return (int(mm.group(2) or 0), fam, int(mm.group(3) or 0))


methods = sorted(D, key=order)
bad = [(m, len(D[m])) for m in methods if len(D[m]) != N_Q * RUNS]
print(f"{len(methods)} methods; incomplete: {bad or 'none'}")

acc = {m: 100 * np.mean([v[0] for v in D[m].values()]) for m in methods}
gen = {m: np.mean([v[1] for v in D[m].values()]) for m in methods}
run_acc = {m: [100 * np.mean([v[0] for k, v in D[m].items() if k[0] == r]) for r in range(RUNS)] for m in methods}
rng = np.random.default_rng(0)


def paired(a, b, n_boot=2000):
    keys = sorted(set(D[a]) & set(D[b]))
    x = np.array([D[a][k][0] - D[b][k][0] for k in keys])
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1) * 100
    return x.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print(f"\ndense (full): {acc['full']:.2f}  runs {[round(v, 2) for v in run_acc['full']]}  gen {gen['full']:.0f}")
S_LIST, L_LIST = (16, 32, 64, 128, 256), (32, 64, 128)
print("\n| S | round | grp L32/64/128 | grpnr L32/64/128 | lane L32/64/128 | lanen L32/64/128 |")
print("|---|---|---|---|---|---|")
for s in S_LIST:
    cells = [f"{acc[f'round{s}']:.1f}"]
    for fam in ("grp", "grpnr", "lane", "lanen"):
        cells.append(" / ".join(f"{acc[f'{fam}{s}l{l}']:.1f}" for l in L_LIST))
    print(f"| {s} | " + " | ".join(cells) + " |")

print("\npaired difference vs round{S} (points, 95% bootstrap CI); * = CI excludes 0")
for s in S_LIST:
    out = []
    for fam in ("grp", "grpnr", "lane", "lanen"):
        for l in L_LIST:
            d, lo, hi = paired(f"{fam}{s}l{l}", f"round{s}")
            star = "*" if lo > 0 or hi < 0 else ""
            out.append(f"{fam}l{l} {d:+.1f}{star}")
    print(f"S={s}: " + ", ".join(out))
print("\nround{S} vs dense:", ", ".join(
    f"S={s} {paired(f'round{s}', 'full')[0]:+.1f}" for s in S_LIST))

print("\nmean generated tokens: dense", f"{gen['full']:.0f};",
      "; ".join(f"S={s} round {gen[f'round{s}']:.0f} lane {gen[f'lane{s}l32']:.0f} lanen {gen[f'lanen{s}l32']:.0f}"
                for s in S_LIST))

# Per-shard sanity: the S=256 methods should sit near dense on every shard.
print("\nper-shard accuracy, S=256 methods minus dense (flag if any < -8):")
flag = []
for m in [x for x in methods if x.startswith(("round256", "grp256", "grpnr256", "lane256", "lanen256"))]:
    for key, a in SHARD[m].items():
        d = a - SHARD["full"][key]
        if d < -8:
            flag.append((m, key, round(d, 1)))
print(flag or "none")
