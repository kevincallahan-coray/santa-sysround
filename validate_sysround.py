"""GPU correctness gate for the sysround harness.  Run before any RULER job.

  A  manual prefill+greedy loop (full) == model.generate, token for token
  B  oracle on a ~6k passkey prompt:
       full error ~0; round{S} error falls as S grows; round65536 error tiny;
       round{S} and sys{S} errors agree (same estimator); round-mid == sys-mid
  C  round128 and sys128 end-to-end still retrieve the passkey (warning only)

Ends with "SYSROUND VALIDATION: PASS" or raises.
"""
from __future__ import annotations

import argparse
import random

import torch

import run_sysround as rs
from sysround_backend import CONTROLLER, parse_method


def passkey_prompt(tok, n_filler=260, seed=0):
    rng = random.Random(seed)
    key = str(rng.randint(10000, 99999))
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    parts = [filler] * n_filler
    parts.insert(rng.randint(n_filler // 4, 3 * n_filler // 4),
                 f"The pass key is {key}. Remember it. {key} is the pass key. ")
    body = ("There is important info hidden inside a lot of irrelevant text. Find it and memorize it. "
            + "".join(parts) + "What is the pass key? The pass key is")
    text = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                   add_generation_prompt=True)
    return tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"], key


def run_e2e(model, tok, ids, label, max_new=12):
    m = parse_method(label)
    CONTROLLER.init_stats([m.label])
    cache, first = rs.prefill(model, ids)
    CONTROLLER.set_method(m, 0)
    toks = rs.greedy(model, cache, first, ids.shape[-1], max_new, rs.stop_ids(model, tok))
    return toks, CONTROLLER.stats[m.label].as_dict()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    a = p.parse_args()
    tok, model = rs.load_model(a.model, "bfloat16")
    ids, key = passkey_prompt(tok)
    ids = ids.cuda()
    n = ids.shape[-1]
    print(f"prompt tokens={n} passkey={key}", flush=True)

    # A ---------------------------------------------------------------
    toks_full, st = run_e2e(model, tok, ids, "full")
    CONTROLLER.set_method(parse_method("full"), 0)
    with torch.inference_mode():
        ref = model.generate(ids, max_new_tokens=12, do_sample=False,
                             pad_token_id=tok.eos_token_id)[0, n:].tolist()
    stops = rs.stop_ids(model, tok)
    ref = [t for t in ref if t not in stops][: len(toks_full)]
    print("A manual  :", tok.decode(toks_full), "\nA generate:", tok.decode(ref), flush=True)
    assert toks_full == ref, "A FAILED: manual decode loop differs from model.generate"

    # B ---------------------------------------------------------------
    sweep = (16, 32, 64, 128, 256, 512)
    labels = (["full", "round65536", "round128-mid", "sys128-mid"]
              + [f"round{s}" for s in sweep] + [f"sys{s}" for s in sweep])
    variants = [parse_method(x) for x in labels]
    CONTROLLER.init_stats(labels)
    cache, first = rs.prefill(model, ids)
    CONTROLLER.set_oracle(variants, 0)
    rs.greedy(model, cache, first, n, 12, set())
    res = {lab: CONTROLLER.stats[lab].as_dict() for lab in labels}
    for lab in labels:
        r = res[lab]
        print(f"B {lab:>13}: rel_err={r['rel_err_mean']:.5f} cos={r['cos_mean']:.5f} "
              f"V_rows/kvhead={r['mean_V_rows']:.1f} nnz/qhead={r['mean_nnz_per_qhead'] or 0:.1f} "
              f"det/qhead={r['mean_det_rows_per_qhead'] or 0:.1f} K_rows={r['mean_K_rows']:.0f}",
              flush=True)
    assert res["full"]["rel_err_mean"] < 1e-6
    assert res["round65536"]["rel_err_mean"] < 0.02, res["round65536"]
    rerr = [res[f"round{s}"]["rel_err_mean"] for s in sweep]
    assert all(x > y for x, y in zip(rerr, rerr[1:])), f"B: round error not decreasing in S {rerr}"
    for s in sweep:
        a_, b_ = res[f"round{s}"]["rel_err_mean"], res[f"sys{s}"]["rel_err_mean"]
        assert abs(a_ - b_) / b_ < 0.15, f"B: round{s} err {a_:.4f} vs sys{s} err {b_:.4f}"
        assert res[f"round{s}"]["mean_nnz_per_qhead"] <= s + 1e-9
    a_, b_ = res["round128-mid"]["rel_err_mean"], res["sys128-mid"]["rel_err_mean"]
    assert abs(a_ - b_) <= 1e-3 * max(b_, 1e-6) + 1e-6, f"B: mid offsets differ {a_} vs {b_}"

    # C ---------------------------------------------------------------
    for lab in ("round128", "sys128"):
        toks, st = run_e2e(model, tok, ids, lab)
        text = tok.decode(toks)
        print(f"C {lab}: {text!r} V_frac_of_full={st['V_frac_of_full']:.4f}", flush=True)
        if key not in text:
            print(f"C WARNING: {lab} did not retrieve the passkey (not fatal)", flush=True)

    print("SYSROUND VALIDATION: PASS", flush=True)


if __name__ == "__main__":
    main()
