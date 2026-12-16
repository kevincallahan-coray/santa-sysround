"""Aggregate the paper-matched 32K RULER sweep.

Usage: python scripts/ruler_report.py results/sysround/ruler32k_paper
Checks every (task, method) covers prompts 0..499 exactly once, then prints
per-task scores, the 4-task average, the difference vs dense, a paired
bootstrap 95% CI of that difference, and the paper's SDPA 32K row.
"""
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict

N = 500
TASKS = ["fwe", "niah_multivalue", "qa_1", "qa_2"]
PAPER_SDPA = {"fwe": 95.60, "niah_multivalue": 98.35, "qa_1": 64.00, "qa_2": 58.80}

root = sys.argv[1]
sc = defaultdict(dict)            # sc[(task, method)][index] = score
dups = 0
for f in glob.glob(os.path.join(root, "*", "shard*", "*.jsonl")):
    task = os.path.basename(os.path.dirname(os.path.dirname(f)))
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        k = (task, d["method"])
        if d["index"] in sc[k]:
            dups += 1
        sc[k][d["index"]] = d["score"]
methods = sorted({m for _, m in sc})
bad = [(t, m, len(sc.get((t, m), {}))) for t in TASKS for m in methods
       if set(sc.get((t, m), {})) != set(range(N))]
print(f"methods={len(methods)} duplicates={dups} incomplete={bad or 'none'}")


def key(m):
    mm = re.match(r"(full|round|grpnr|grp|lanen|lane|nearn|near)(\d*)(?:l(\d+))?", m)
    return (int(mm.group(2) or 0), {"full": 0, "round": 1, "grp": 2, "grpnr": 3, "lane": 4, "lanen": 5, "near": 6, "nearn": 7}[mm.group(1)],
            int(mm.group(3) or 0))


def mean(xs):
    return sum(xs) / len(xs)


rng = random.Random(0)
boots = [[rng.randrange(N) for _ in range(N)] for _ in range(1000)]
print(f"\n{'method':<14}" + "".join(f"{t[:8]:>9}" for t in TASKS) + f"{'avg':>8}{'d_avg':>8}  95% CI")
print(f"{'paper SDPA':<14}" + "".join(f"{PAPER_SDPA[t]:9.2f}" for t in TASKS)
      + f"{mean(list(PAPER_SDPA.values())):8.2f}")
for m in sorted(methods, key=key):
    per = [mean([sc[(t, m)][i] for i in range(N)]) for t in TASKS]
    diff = [[sc[(t, m)][i] - sc[(t, "full")][i] for i in range(N)] for t in TASKS]
    d = mean([mean(x) for x in diff])
    bs = sorted(mean([mean([x[i] for i in b]) for x in diff]) for b in boots)
    ci = f"[{bs[25]:+.2f}, {bs[974]:+.2f}]" if m != "full" else ""
    print(f"{m:<14}" + "".join(f"{p:9.2f}" for p in per) + f"{mean(per):8.2f}{d:+8.2f}  {ci}")
