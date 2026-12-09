"""Build the GSM8K test set as runner-ready JSONL (8-shot chain of thought, chat format).

Data comes from the official openai/grade-school-math repository (no `datasets`
dependency).  The exemplars are the first N training problems; their worked
solutions lose the <<calculator>> annotations and end with "The final answer is X."
Each output row has the same fields the runner reads for RULER:
  {"index", "input": full chat-templated prompt, "outputs": [gold answer]}

  python prepare_gsm8k.py --out /tmp/gsm8k/test.jsonl [--shots 8] [--model ...]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import urllib.request

BASE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
INSTRUCTION = ('Solve the following math problem step by step. End your response with '
               '"The final answer is X." where X is the number only.\n\nQuestion: ')


def fetch(split):
    with urllib.request.urlopen(BASE + f"{split}.jsonl", timeout=60) as r:
        return [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]


def gold(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def solution(answer):
    steps = re.sub(r"<<[^>]*>>", "", answer.split("####")[0]).strip()
    return f"{steps}\nThe final answer is {gold(answer)}."


PAPER_SYSTEM = ("You are a precise mathematician. Explain your reasoning step by step, "
                "then output ONLY the final number on a new line.")


def paper_messages(question):
    """arXiv 2605.01910, Table 23 (Llama 8B): zero-shot, system prompt, question as the user turn."""
    return [{"role": "system", "content": PAPER_SYSTEM}, {"role": "user", "content": question}]


def messages(train, question, shots):
    msgs = []
    for ex in train[:shots]:
        msgs.append({"role": "user", "content": INSTRUCTION + ex["question"]})
        msgs.append({"role": "assistant", "content": solution(ex["answer"])})
    msgs.append({"role": "user", "content": INSTRUCTION + question})
    return msgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--shots", type=int, default=8)
    p.add_argument("--style", choices=["8shot", "paper"], default="8shot",
                   help="paper = zero-shot with the system prompt of arXiv 2605.01910 Table 23")
    p.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, token=os.getenv("HF_TOKEN"))
    train, test = fetch("train"), fetch("test")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_tok = []
    with open(out, "w", encoding="utf-8") as f:
        for i, ex in enumerate(test):
            msgs = paper_messages(ex["question"]) if a.style == "paper" else messages(train, ex["question"], a.shots)
            text = tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
            n_tok.append(len(tok(text, add_special_tokens=False)["input_ids"]))
            f.write(json.dumps({"index": i, "input": text, "outputs": [gold(ex["answer"])]}) + "\n")
    print(f"wrote {len(test)} rows to {out}; prompt tokens min {min(n_tok)} "
          f"mean {sum(n_tok) / len(n_tok):.0f} max {max(n_tok)}", flush=True)


if __name__ == "__main__":
    main()
