"""Aggregate batched paper-matched GSM8K results.

Usage: python scripts/gsm8k_report.py results/sysround/gsm8k_paper_b
Checks that every (method, run) covers all 1319 problems exactly once,
then prints mean +- sd over runs, paired difference vs dense, and the
paper's numbers where they exist.
"""
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

N = 1319
PAPER = {"full": 78.06,
         "round16": 44.63, "round32": 68.59, "round64": 76.42,
         "round128": 77.33, "round256": 77.56}
PAPER_SANTA = {16: 5.51, 32: 38.26, 64: 63.63, 128: 70.23, 256: 75.61}

root = sys.argv[1]
# scores[method][run] = {index: score}
scores = defaultdict(lambda: defaultdict(dict))
dups = 0
for f in glob.glob(os.path.join(root, "*", "run*", "shard*", "gsm8k_paper_*.jsonl")):
    run = int(re.search(r"run(\d+)", f).group(1))
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        m = d["method"]
        if d["index"] in scores[m][run]:
            dups += 1
        scores[m][run][d["index"]] = d["score"]

bad = []
for m, runs in scores.items():
    for r, s in runs.items():
        if len(s) != N or set(s) != set(range(N)):
            bad.append((m, r, len(s)))
    if len(runs) != 3:
        bad.append((m, "runs", len(runs)))
print(f"methods={len(scores)} duplicates={dups} incomplete={bad or 'none'}")


def key(m):
    mm = re.match(r"(full|round|grpnr|grp|lanen|lane|nearn|near)(\d*)(?:l(\d+))?", m)
    fam, s, l = mm.group(1), int(mm.group(2) or 0), int(mm.group(3) or 0)
    order = {"full": 0, "round": 1, "grp": 2, "grpnr": 3, "lane": 4, "lanen": 5, "near": 6, "nearn": 7}[fam]
    return (s, order, l)


dense = scores["full"]
print(f"\n{'method':<14}{'mean':>7}{'sd':>6}  runs              {'d_vs_dense':>10}{'paper':>8}")
for m in sorted(scores, key=key):
    accs = [sum(scores[m][r].values()) / N for r in sorted(scores[m])]
    diffs = [sum(scores[m][r][i] - dense[r][i] for i in range(N)) / N
             for r in sorted(scores[m])]
    s = key(m)[0]
    paper = PAPER.get(m, "")
    if m.startswith("grp") and s in PAPER_SANTA:
        paper = ""
    runs = " ".join(f"{a:5.2f}" for a in accs)
    print(f"{m:<14}{st.mean(accs):7.2f}{st.stdev(accs):6.2f}  {runs}  "
          f"{st.mean(diffs):+10.2f}{paper!s:>8}")
print("\npaper SANTA (iid) for reference:", PAPER_SANTA)
