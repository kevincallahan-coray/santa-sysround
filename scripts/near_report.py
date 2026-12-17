"""Deterministic nearest rounding (near/nearn) vs the samplers on GSM8K and 32K RULER.

Scores are paired per problem against round{S}, lane{S}l32 and dense from the
earlier runs (same prompts, same token-sampler seeds), on whatever near/nearn
shards are present.  V rows = mean value rows read per KV head per decode step.

  python scripts/near_report.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

rng = np.random.default_rng(0)


def load(pattern, key_fn):
    """method -> {key: score/100}"""
    out = defaultdict(dict)
    for f in glob.glob(pattern):
        p = f.replace("\\", "/").split("/")
        m = re.sub(r"^(gsm8k_paper|fwe|niah_multivalue|qa_1|qa_2)_", "", os.path.basename(f)[:-6])
        for k, line in enumerate(open(f, encoding="utf-8")):
            r = json.loads(line)
            out[m][key_fn(p, k, r)] = r["score"] / 100.0
    return out


def vrows(pattern):
    """method -> mean V rows, events-weighted over summary.csv files."""
    acc = defaultdict(lambda: [0.0, 0.0])
    for f in glob.glob(pattern):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            e = float(r.get("events") or 0)
            if e and r.get("mean_V_rows"):
                acc[r["method"]][0] += float(r["mean_V_rows"]) * e
                acc[r["method"]][1] += e
    return {m: a / b for m, (a, b) in acc.items() if b}


def paired(D, a, b, keys):
    x = np.array([D[a][k] - D[b][k] for k in keys])
    bs = x[rng.integers(0, len(x), (2000, len(x)))].mean(1) * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return x.mean() * 100, ("*" if lo > 0 or hi < 0 else "")


def table(title, D, V, S_list, keys_for, extra_note=""):
    print(f"\n### {title}{extra_note}\n")
    rows = [("dense", lambda s: "full"), ("round", "round{}".format), ("lane L=32", "lane{}l32".format),
            ("lanen L=32", "lanen{}l32".format), ("near (/S)", "near{}".format), ("nearn (/sum n)", "nearn{}".format)]
    print("| method | " + " | ".join(f"S={s}" for s in S_list) + " |")
    print("|---|" + "---|" * len(S_list))
    for lab, fn in rows:
        cells = []
        for s in S_list:
            m = fn(s)
            ks = keys_for(s)
            if m not in D or not ks or any(k not in D[m] for k in ks):
                cells.append("–"); continue
            acc = 100 * np.mean([D[m][k] for k in ks])
            if lab.startswith("near"):
                d, star = paired(D, m, f"round{s}", ks)
                cells.append(f"{acc:.1f} ({d:+.1f}{star})")
            else:
                cells.append(f"{acc:.1f}")
        print(f"| {lab} | " + " | ".join(cells) + " |")
    print("| V rows: round / near / nearn | " + " | ".join(
        f"{V.get(f'round{s}', float('nan')):.0f} / {V.get(f'near{s}', float('nan')):.0f} / {V.get(f'nearn{s}', float('nan')):.0f}"
        for s in S_list) + " |")


# ---------------- GSM8K ----------------
G = load("results/sysround/gsm8k_paper_b/*/run*/shard*/gsm8k_paper_*.jsonl",
         lambda p, k, r: (int(p[-3][3:]), r["index"]))
GV = vrows("results/sysround/gsm8k_paper_b/*/run*/shard*/summary.csv")
gk = sorted(set(G["near16"]))
for s in (16, 32, 64, 128, 256):
    for m in (f"near{s}", f"nearn{s}"):
        gk = [k for k in gk if k in G.get(m, {})]
runs = sorted({k[0] for k in gk})
table("GSM8K (accuracy %; near/nearn: paired difference vs round{S}, * = 95% CI excludes 0)",
      G, GV, (16, 32, 64, 128, 256), lambda s: gk,
      f" — {len(gk)} problem-runs of 3957 (runs {runs})")
print("\nmean generated tokens:", ", ".join(
    f"{m} {np.mean([json.loads(l).get('gen_tokens', 0) for f in glob.glob(f'results/sysround/gsm8k_paper_b/*/run*/shard*/gsm8k_paper_{m}.jsonl') for l in open(f, encoding='utf-8')]):.0f}"
    for m in ("full", "round16", "near16", "nearn16", "round32", "near32", "nearn32")))

# ---------------- RULER ----------------
R = load("results/sysround/ruler32k_paper*/*/shard*/*.jsonl",
         lambda p, k, r: (p[-3], int(p[-2][5:]) * 50 + k))
RV = vrows("results/sysround/ruler32k_paper_near/*/shard*/summary.csv")
RV.update({m: v for m, v in vrows("results/sysround/ruler32k_paper*/*/shard*/summary.csv").items() if not m.startswith("near")})
S_R = (4, 8, 16, 32, 64, 128, 256)
for task in ("fwe", "niah_multivalue", "qa_1", "qa_2"):
    tk = sorted(k for k in R["near4"] if k[0] == task)
    for s in S_R:
        for m in (f"near{s}", f"nearn{s}", f"round{s}", "full"):
            tk = [k for k in tk if k in R.get(m, {})]
    table(f"RULER 32K — {task}", R, {}, S_R, lambda s, tk=tk: tk, f" — {len(tk)} of 500 prompts")
avg = sorted(k for k in R["near4"])
for s in S_R:
    for m in (f"near{s}", f"nearn{s}", f"round{s}", "full"):
        avg = [k for k in avg if k in R.get(m, {})]
print(f"\n### RULER 32K — average over tasks ({len(avg)} of 2000 prompts; tasks weighted by prompts present)\n")
print("| method | " + " | ".join(f"S={s}" for s in S_R) + " |")
print("|---|" + "---|" * len(S_R))
for lab, fn in (("dense", lambda s: "full"), ("round", "round{}".format), ("near", "near{}".format), ("nearn", "nearn{}".format)):
    print(f"| {lab} | " + " | ".join(f"{100*np.mean([R[fn(s)][k] for k in avg]):.1f}" for s in S_R) + " |")
print("| V rows: round / near / nearn | " + " | ".join(
    f"{RV.get(f'round{s}', float('nan')):.0f} / {RV.get(f'near{s}', float('nan')):.0f} / {RV.get(f'nearn{s}', float('nan')):.0f}"
    for s in S_R) + " |")
