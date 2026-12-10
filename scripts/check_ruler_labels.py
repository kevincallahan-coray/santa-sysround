"""Check the 32K RULER gold labels against the prompts themselves (stdlib only).

Usage: python scripts/check_ruler_labels.py DATA_DIR RESULTS_DIR
  DATA_DIR    .../32768_500   (<task>/validation.jsonl)
  RESULTS_DIR .../ruler32k_paper (<task>/shard*/<task>_full.jsonl)

fwe   counts every word in the coded text: is the gold the true top 3?  For
      dense misses, what is the true rank and count of the word the model gave
      instead, and how close is it to the 3rd gold word?
niah  does every gold number occur in the prompt, and what is the dense score
      if the rule took the gold numbers from anywhere in the answer?
qa    does every gold answer occur in the prompt's documents?  How many dense
      misses contain every content word of a gold answer (phrasing misses)?
"""
import glob
import json
import os
import re
import sys
from collections import Counter

data, res = sys.argv[1], sys.argv[2]


def load(task):
    rows = [json.loads(x) for x in open(os.path.join(data, task, "validation.jsonl"), encoding="utf-8")]
    preds = {}
    for f in glob.glob(os.path.join(res, task, "shard*", f"{task}_full.jsonl")):
        for x in open(f, encoding="utf-8"):
            d = json.loads(x)
            preds[d["index"]] = d
    return rows, preds


def prompt_of(r):
    return r.get("input") or r.get("prompt")


# ---------------- fwe ----------------
rows, preds = load("fwe")
ok = 0
ties = 0
miss_info = []
for i, r in enumerate(rows):
    text = prompt_of(r)
    body = text.split("Question:")[0]
    cnt = Counter(re.findall(r"[a-z]+", body.lower()))
    gold = [g.lower() for g in r["outputs"]]
    top = [w for w, _ in cnt.most_common(4)]
    if set(top[:3]) == set(gold):
        ok += 1
    if len(top) > 3 and cnt[top[2]] == cnt[top[3]]:
        ties += 1
    p = preds.get(r.get("index", i))
    if p is None:
        continue
    words = set(re.findall(r"[a-z0-9]+", p["pred"].lower()))
    missed = [g for g in gold if g not in words]
    if missed:
        ranked = [w for w, _ in cnt.most_common()]
        extra = [w for w in re.findall(r"[a-z]+", p["pred"].lower())
                 if w in cnt and w not in gold and cnt[w] > 5][:1]
        for w in extra:
            miss_info.append((cnt[gold[2]] if len(gold) > 2 else None, min(cnt[g] for g in gold),
                              cnt[w], ranked.index(w) + 1, [cnt[g] for g in gold]))
print(f"fwe: gold == true top-3 words in {ok}/{len(rows)} prompts; tie at 3rd/4th place in {ties}")
if miss_info:
    gaps = sorted(m[1] - m[2] for m in miss_info)
    ranks = Counter(m[3] for m in miss_info)
    print(f"  dense misses with a substitute word: {len(miss_info)}; true rank of substitute: "
          f"{dict(sorted(ranks.items()))}")
    print(f"  count gap (smallest gold count - substitute count): min {gaps[0]}, "
          f"median {gaps[len(gaps)//2]}, max {gaps[-1]}")
    print("  examples (gold counts, substitute count, substitute rank):",
          [(m[4], m[2], m[3]) for m in miss_info[:5]])

# ---------------- niah_multivalue ----------------
rows, preds = load("niah_multivalue")
present = 0
anywhere = 0.0
for i, r in enumerate(rows):
    text = prompt_of(r)
    gold = [str(g) for g in r["outputs"]]
    present += all(g in text for g in gold)
    p = preds.get(r.get("index", i))
    if p is not None:
        anywhere += sum(g in p["pred"] for g in gold) / len(gold)
print(f"\nniah_multivalue: all gold numbers present in prompt for {present}/{len(rows)}; "
      f"dense if gold may appear anywhere in the answer: {100 * anywhere / len(rows):.2f}")

# ---------------- qa ----------------
STOP = {"the", "a", "an", "of", "and", "in", "on", "to", "for", "by", "from", "at", "with"}
for task in ["qa_1", "qa_2"]:
    rows, preds = load(task)
    present = 0
    misses = phrasing = 0
    examples = []
    for i, r in enumerate(rows):
        text = prompt_of(r)
        gold = [str(g) for g in r["outputs"]]
        present += any(g.lower() in text.lower() for g in gold)
        p = preds.get(r.get("index", i))
        if p is None or p["score"] > 0:
            continue
        misses += 1
        pw = set(re.findall(r"[a-z0-9]+", p["pred"].lower()))
        for g in gold:
            gw = [w for w in re.findall(r"[a-z0-9]+", g.lower()) if w not in STOP]
            if gw and all(w in pw for w in gw):
                phrasing += 1
                if len(examples) < 4:
                    examples.append((g, p["pred"][:80]))
                break
    print(f"\n{task}: some gold answer present in prompt for {present}/{len(rows)}; dense misses {misses}, "
          f"of which {phrasing} contain every content word of a gold answer (phrasing misses)")
    for g, pr in examples:
        print(f"   gold={g!r}  pred={pr!r}")
