"""Build the MMLU validation set (1531 questions, all subjects) as runner-ready JSONL.

Follows arXiv 2605.01910, Table 24 (Llama-3.1-8B-Instruct): zero-shot chat prompt,
the paper's system prompt verbatim, the question followed by the four labeled
choices as the user turn.  The paper does not state the choice label format; we
use "A. ...", one choice per line, after a blank line.

Data: cais/mmlu, config "all", validation split (Hub rows API, dataset order).
Each output row: {"index", "subject", "input": chat-templated prompt, "outputs": [gold letter]}

  python prepare_mmlu.py --out /tmp/mmlu/val_paper.jsonl [--model ...]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

LETTERS = "ABCD"
PAPER_SYSTEM = ("You are a knowledgeable and concise subject-matter expert. Work through the "
                "problem step by step. Finally, on a new line, output ONLY the single capital "
                "letter (A, B, C, or D) that corresponds to the correct choice.")


def user_turn(question, choices):
    lines = [f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)]
    return question.strip() + "\n\n" + "\n".join(lines)


ROWS_API = ("https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=all"
            "&split=validation&offset={}&length=100")


def load_validation():
    """Rows in dataset order via the Hub's JSON rows API (no parquet engine needed)."""
    import urllib.request
    rows = []
    while True:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(ROWS_API.format(len(rows)), timeout=60) as r:
                    page = json.loads(r.read().decode("utf-8"))
                break
            except Exception as e:  # transient HTTP errors: retry immediately
                if attempt == 4:
                    raise
                print(f"rows API retry {attempt + 1}: {e}", flush=True)
        got = [x["row"] for x in page["rows"]]
        rows.extend(got)
        if not got or len(rows) >= page.get("num_rows_total", 0):
            return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, token=os.getenv("HF_TOKEN"))
    df = load_validation()
    assert len(df) == 1531, len(df)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_tok = []
    with open(out, "w", encoding="utf-8") as f:
        for i, row in enumerate(df):
            choices = list(row["choices"])
            assert len(choices) == 4, (i, choices)
            msgs = [{"role": "system", "content": PAPER_SYSTEM},
                    {"role": "user", "content": user_turn(row["question"], choices)}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            n_tok.append(len(tok(text, add_special_tokens=False)["input_ids"]))
            f.write(json.dumps({"index": i, "subject": row["subject"], "input": text,
                                "outputs": [LETTERS[int(row["answer"])]]}) + "\n")
    print(f"wrote {len(df)} rows to {out}; prompt tokens min {min(n_tok)} "
          f"mean {sum(n_tok) / len(n_tok):.0f} max {max(n_tok)}", flush=True)


if __name__ == "__main__":
    main()
