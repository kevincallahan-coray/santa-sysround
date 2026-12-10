"""Audit the 32K RULER grading.

Usage: python scripts/audit_ruler_scoring.py results/sysround/ruler32k_paper [--examples N]

1. Re-scores every saved prediction with a separate implementation of the
   paper's Table 25 rules (written without ruler_metrics.py) and counts
   disagreements with the stored score.
2. Shows where the rules are lenient or strict, by counting how often
   alternative readings would change the score:
     fwe   word-set match vs plain substring match
     niah  list markers skipped vs counted (literal reading)
     qa    any gold alias vs first alias only
3. For each task, the score histogram of dense, and examples where different
   answers to the same prompt got the same score, with the matched and missed
   gold items, so they can be checked by eye.
"""
import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--examples", type=int, default=3)
a = ap.parse_args()

TASKS = ["fwe", "niah_multivalue", "qa_1", "qa_2"]
recs = defaultdict(dict)            # recs[(task, method)][index] = record
for f in glob.glob(os.path.join(a.root, "*", "shard*", "*.jsonl")):
    task = os.path.basename(os.path.dirname(os.path.dirname(f)))
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        recs[(task, d["method"])][d["index"]] = d


# ---- independent implementations (do not import ruler_metrics) -------------
def words_of(text):
    out, cur = set(), []
    for ch in text.lower() + " ":
        if ch.isascii() and ch.isalnum():
            cur.append(ch)
        elif cur:
            out.add("".join(cur))
            cur = []
    return out


def fwe_ind(pred, gold):
    g = {x.lower() for x in gold}
    return 100.0 * len(g & words_of(pred)) / 3


def fwe_substring(pred, gold):
    return 100.0 * sum(x.lower() in pred.lower() for x in gold) / 3


def first4_ints(pred, skip_markers=True):
    lines = []
    for ln in pred.split("\n"):
        s = ln.lstrip()
        if skip_markers:
            m = re.match(r"\d+[.)]\s+", s)      # "1. " / "2) " at line start
            if m:
                s = s[m.end():]
        lines.append(s)
    seen = []
    for tok in re.findall(r"\d+", "\n".join(lines)):
        if tok not in seen:
            seen.append(tok)
    return seen[:4]


def niah_ind(pred, gold, skip_markers=True):
    g = {str(x).strip() for x in gold}
    return 100.0 * sum(n in g for n in first4_ints(pred, skip_markers)) / 4


def qa_ind(pred, gold, first_only=False):
    p = pred.lower()
    gs = gold[:1] if first_only else gold
    return 100.0 if any(str(x).lower() in p for x in gs) else 0.0


IND = {"fwe": fwe_ind, "niah_multivalue": niah_ind, "qa_1": qa_ind, "qa_2": qa_ind}
ALT = {"fwe": ("substring match", fwe_substring),
       "niah_multivalue": ("list markers counted", lambda p, g: niah_ind(p, g, False)),
       "qa_1": ("first gold alias only", lambda p, g: qa_ind(p, g, True)),
       "qa_2": ("first gold alias only", lambda p, g: qa_ind(p, g, True))}

methods = sorted({m for _, m in recs})
print("== 1. Independent re-score vs stored score")
total = mism = 0
for t in TASKS:
    bad = []
    for m in methods:
        for i, d in recs[(t, m)].items():
            total += 1
            s = IND[t](d["pred"], d["answers"])
            if abs(s - d["score"]) > 1e-6:
                bad.append((m, i, d["score"], s))
    mism += len(bad)
    print(f"  {t:<16} disagreements: {len(bad)}" + (f"  e.g. {bad[:3]}" if bad else ""))
print(f"  total predictions checked: {total}, disagreements: {mism}")

print("\n== 2. Alternative readings of the rules (all methods)")
for t in TASKS:
    name, fn = ALT[t]
    ch = Counter()
    for m in methods:
        for d in recs[(t, m)].values():
            alt = fn(d["pred"], d["answers"])
            ch["higher" if alt > d["score"] + 1e-6 else "lower" if alt < d["score"] - 1e-6 else "same"] += 1
    dense_alt = sum(fn(d["pred"], d["answers"]) for d in recs[(t, "full")].values()) / 500
    dense = sum(d["score"] for d in recs[(t, "full")].values()) / 500
    print(f"  {t:<16} {name:<22} changes {ch['higher']+ch['lower']} of {sum(ch.values())} "
          f"(higher {ch['higher']}, lower {ch['lower']}); dense {dense:.2f} -> {dense_alt:.2f}")

print("\n== 3. Dense score histogram, and same-score / different-answer examples")


def explain(t, d):
    gold = d["answers"]
    if t == "fwe":
        w = words_of(d["pred"])
        return f"hit={[g for g in gold if g.lower() in w]} miss={[g for g in gold if g.lower() not in w]}"
    if t == "niah_multivalue":
        f4 = first4_ints(d["pred"])
        return f"first4={f4} in_gold={[n for n in f4 if n in {str(x) for x in gold}]}"
    return f"gold={gold[:3]} found={[g for g in gold if str(g).lower() in d['pred'].lower()][:3]}"


for t in TASKS:
    hist = Counter(round(d["score"], 1) for d in recs[(t, "full")].values())
    print(f"\n-- {t}: dense score histogram {dict(sorted(hist.items()))}")
    shown = 0
    for i in range(500):
        by_score = defaultdict(dict)
        for m in methods:
            d = recs[(t, m)][i]
            by_score[round(d["score"], 1)].setdefault(d["pred"].strip(), (m, d))
        groups = [(s, v) for s, v in by_score.items() if len(v) >= 2 and s < 100]
        if not groups:
            continue
        s, v = groups[0]
        print(f"  prompt {i}: {len(v)} different answers all scored {s}; gold={v[next(iter(v))][1]['answers']}")
        for pred, (m, d) in list(v.items())[:3]:
            print(f"    {m:<13} {pred[:110]!r}")
            print(f"    {'':<13} {explain(t, d)}")
        shown += 1
        if shown >= a.examples:
            break
