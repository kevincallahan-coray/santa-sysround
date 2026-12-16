"""One table for the paper-matched GSM8K and 32K RULER runs.

Usage: python scripts/combine_results.py [results/sysround]
Writes results/combined_gsm8k_ruler32k.csv and .md: one row per method
(dense, round S, grp / grpnr at S and L), GSM8K mean +- sd over 3 runs and the
paired difference vs dense, RULER per-task scores, the 4-task average and its
paired difference vs dense.  Blank where a method was not run on that benchmark
(RULER has no S=16/32).
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else "results/sysround"
TASKS = ["fwe", "niah_multivalue", "qa_1", "qa_2"]
PAPER_GSM = {"full": 78.06, "round16": 44.63, "round32": 68.59, "round64": 76.42,
             "round128": 77.33, "round256": 77.56}
PAPER_RULER = {"fwe": 95.60, "niah_multivalue": 98.35, "qa_1": 64.00, "qa_2": 58.80}

# GSM8K: g[method][run][index]
g = defaultdict(lambda: defaultdict(dict))
for f in glob.glob(os.path.join(root, "gsm8k_paper_b", "*", "run*", "shard*", "*.jsonl")):
    run = int(re.search(r"run(\d+)", f).group(1))
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        g[d["method"]][run][d["index"]] = d["score"]
# RULER: r[(task, method)][index]
r = defaultdict(dict)
for f in glob.glob(os.path.join(root, "ruler32k_paper*", "*", "shard*", "*.jsonl")):
    task = os.path.basename(os.path.dirname(os.path.dirname(f)))
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        r[(task, d["method"])][d["index"]] = d["score"]

# V-access statistics from summary.csv, pooled over shards / runs / tasks and
# weighted by decode events: K rows = keys scored (the full context), V rows =
# value rows fetched per KV head (union over its GQA query heads).
vk = defaultdict(lambda: [0.0, 0.0, 0.0])          # (bench, method) -> [events, K, V]
for bench, pat in [("gsm8k", os.path.join(root, "gsm8k_paper_b", "*", "run*", "shard*", "summary.csv")),
                   ("ruler", os.path.join(root, "ruler32k_paper*", "*", "shard*", "summary.csv"))]:
    for f in glob.glob(pat):
        for row in csv.DictReader(open(f, encoding="utf-8")):
            e = float(row["events"])
            acc = vk[(bench, row["method"])]
            acc[0] += e
            acc[1] += float(row["mean_K_rows"]) * e
            acc[2] += float(row["mean_V_rows"]) * e


def vstats(bench, m):
    e, k, v = vk.get((bench, m), (0, 0, 0))
    if not e:
        return {}
    return {f"{bench}_V_pct": round(100 * v / k, 3), f"{bench}_V_rows": round(v / e, 1),
            f"{bench}_K_rows": round(k / e, 0)}

for m, runs in g.items():
    assert len(runs) == 3 and all(len(s) == 1319 for s in runs.values()), m
for k, s in r.items():
    assert set(s) == set(range(500)), k


def parse(m):
    mm = re.match(r"(full|round|grpnr|grp|lanen|lane|nearn|near)(\d*)(?:l(\d+))?$", m)
    return mm.group(1), int(mm.group(2) or 0), int(mm.group(3) or 0)


def order(m):
    fam, s, l = parse(m)
    return (s, {"full": 0, "round": 1, "grp": 2, "grpnr": 3, "lane": 4, "lanen": 5, "near": 6, "nearn": 7}[fam], l)


rows = []
methods = sorted(set(g) | {m for _, m in r}, key=order)
for m in methods:
    fam, s, l = parse(m)
    row = {"method": m, "family": {"full": "dense"}.get(fam, fam), "S": s or "", "L": l or ""}
    if m in g:
        accs = [sum(g[m][k].values()) / 1319 for k in sorted(g[m])]
        diffs = [sum(g[m][k][i] - g["full"][k][i] for i in range(1319)) / 1319 for k in sorted(g[m])]
        row.update({"gsm8k_mean": round(st.mean(accs), 2), "gsm8k_sd": round(st.stdev(accs), 2),
                    "gsm8k_vs_dense": round(st.mean(diffs), 2), "gsm8k_paper": PAPER_GSM.get(m, "")})
    if all((t, m) in r for t in TASKS):
        per = {t: sum(r[(t, m)].values()) / 500 for t in TASKS}
        avg = st.mean(per.values())
        dense = st.mean(sum(r[(t, "full")].values()) / 500 for t in TASKS)
        row.update({f"ruler_{t}": round(per[t], 2) for t in TASKS})
        row.update({"ruler_avg": round(avg, 2), "ruler_vs_dense": round(avg - dense, 2)})
    row.update(vstats("gsm8k", m))
    row.update(vstats("ruler", m))
    rows.append(row)
rows.insert(0, {"method": "paper (SDPA / dense)", "family": "paper",
                **{f"ruler_{t}": PAPER_RULER[t] for t in TASKS},
                "ruler_avg": round(st.mean(PAPER_RULER.values()), 2), "gsm8k_mean": PAPER_GSM["full"]})

cols = ["method", "family", "S", "L", "gsm8k_mean", "gsm8k_sd", "gsm8k_vs_dense", "gsm8k_paper",
        *[f"ruler_{t}" for t in TASKS], "ruler_avg", "ruler_vs_dense",
        "gsm8k_V_pct", "gsm8k_V_rows", "gsm8k_K_rows", "ruler_V_pct", "ruler_V_rows", "ruler_K_rows"]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(root.rstrip("/\\")), "combined_gsm8k_ruler32k")
with open(out + ".csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

hdr = ["method", "S", "L", "GSM8K", "±sd", "Δ dense", "paper", "fwe", "NIAH-mv", "QA1", "QA2",
       "RULER avg", "Δ dense", "GSM8K V%", "GSM8K V rows", "RULER V%", "RULER V rows"]
keys = ["method", "S", "L", "gsm8k_mean", "gsm8k_sd", "gsm8k_vs_dense", "gsm8k_paper",
        *[f"ruler_{t}" for t in TASKS], "ruler_avg", "ruler_vs_dense",
        "gsm8k_V_pct", "gsm8k_V_rows", "ruler_V_pct", "ruler_V_rows"]


def fmt(k, v):
    if v == "" or v is None:
        return ""
    if k.endswith("vs_dense") and isinstance(v, float):
        return f"{v:+.2f}"
    if k.endswith("V_pct") and isinstance(v, float):
        return f"{v:.3g}"
    if k.endswith("V_rows") and isinstance(v, float):
        return f"{v:.1f}"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


lines = ["# Paper-matched GSM8K and 32K RULER (Llama-3.1-8B-Instruct)", "",
         "GSM8K: 1319 problems, temperature 0.6 / top-p 0.95 / repetition penalty 1.1, "
         "mean ± sd over 3 runs (seeds 1690/2690/3690), batch 16. "
         "RULER 32K: fwe / niah_multivalue / qa_1 / qa_2, 500 prompts each, exact prefill, "
         "greedy, 64 new tokens, paper scoring, seed 1690. Δ dense is the paired difference "
         "vs our own dense run. V% = value rows fetched / keys in context (K is always read "
         "in full); V rows = mean value rows fetched per KV head per decode step (union over "
         "its 4 GQA query heads). Pooled over runs, shards and tasks. Blank = not run.", "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for row in rows:
    lines.append("| " + " | ".join(fmt(k, row.get(k, "")) for k in keys) + " |")
open(out + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(out + ".csv", out + ".md", len(rows), "rows")
