"""Long-context feasibility pilot: peak GPU memory and time at 8K/16K/32K.

For each target length a passkey prompt is built and run through the same code
the RULER runner uses (chunked prefill, CPU-offloaded shared cache, one GPU
cache copy per method).  Reports prefill time, decode ms/token per method,
peak GPU memory per phase, and whether the passkey was retrieved, then
extrapolates the time for a 100-example RULER task.
"""
from __future__ import annotations

import argparse
import random
import time

import torch

import run_sysround as rs
from sysround_backend import CONTROLLER, parse_method

GEN_TOKENS = {"fwe": 50, "niah_multivalue": 128, "qa_1": 32, "qa_2": 32}


def passkey_ids(tok, target, seed=0):
    rng = random.Random(seed)
    key = str(rng.randint(10000, 99999))
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    per = len(tok(filler, add_special_tokens=False)["input_ids"])
    n_fill = max(8, (target - 120) // per)
    while True:
        parts = [filler] * n_fill
        parts.insert(rng.randint(n_fill // 4, 3 * n_fill // 4),
                     f"The pass key is {key}. Remember it. {key} is the pass key. ")
        body = ("There is important info hidden inside a lot of irrelevant text. Find it and memorize it. "
                + "".join(parts) + "What is the pass key? The pass key is")
        text = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                       add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if ids.shape[-1] <= target:
            return ids, key
        n_fill -= max(1, (ids.shape[-1] - target) // per + 1)


def gib(x):
    return x / 2**30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--lengths", default="8192,16384,32768")
    p.add_argument("--methods", default="full,round128,grpnr128,round32")
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--new-tokens", type=int, default=32)
    a = p.parse_args()

    tok, model = rs.load_model(a.model, "auto")
    total = torch.cuda.get_device_properties(0).total_memory
    print(f"gpu={torch.cuda.get_device_name(0)} total={gib(total):.1f} GiB "
          f"weights_alloc={gib(torch.cuda.memory_allocated()):.2f} GiB", flush=True)
    methods = [parse_method(x) for x in a.methods.split(",")]
    CONTROLLER.init_stats([m.label for m in methods])
    stops = rs.stop_ids(model, tok)
    rows = []

    for target in [int(x) for x in a.lengths.split(",")]:
        ids, key = passkey_ids(tok, target)
        ids = ids.cuda()
        n = ids.shape[-1]
        # Prefill (chunked), timed, with peak memory.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        cache, first = rs.prefill(model, ids, a.chunk)
        torch.cuda.synchronize()
        t_pre = time.time() - t0
        peak_pre = torch.cuda.max_memory_allocated()
        layers = rs.offload_layers(rs.cache_layers(cache))
        del cache
        torch.cuda.empty_cache()
        print(f"\n[n={n}] prefill {t_pre:.1f}s peak {gib(peak_pre):.2f} GiB "
              f"(chunk {a.chunk}); KV cache {gib(sum(k.numel() * 2 * k.element_size() for k, _ in layers)):.2f} GiB",
              flush=True)
        for j, m in enumerate(methods):
            CONTROLLER.set_method(m, j)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            c = rs.clone_cache(model, layers)
            torch.cuda.synchronize()
            t_copy = time.time() - t0
            t0 = time.time()
            toks = rs.greedy(model, c, first, n, a.new_tokens, set())   # fixed length, no early stop
            torch.cuda.synchronize()
            t_dec = time.time() - t0
            peak = torch.cuda.max_memory_allocated()
            del c
            torch.cuda.empty_cache()
            text = tok.decode([t for t in toks if t not in stops], skip_special_tokens=True)
            ms = 1000 * t_dec / max(len(toks) - 1, 1)
            ok = key in text
            print(f"  {m.label:>10}: copy {t_copy:.2f}s decode {ms:6.1f} ms/token peak {gib(peak):.2f} GiB "
                  f"passkey={'yes' if ok else 'NO'} {text[:40]!r}", flush=True)
            rows.append((n, m.label, t_pre, t_copy, ms, peak, peak_pre))
        del layers

    print("\n=== estimate for one RULER task, 100 examples, all methods above ===")
    for n in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == n]
        t_pre = rr[0][2]
        peak = max(max(r[5] for r in rr), rr[0][6])
        for task, gen in GEN_TOKENS.items():
            per_ex = t_pre + sum(r[3] + r[4] * gen / 1000 for r in rr)
            print(f"  n={n:>6} {task:>16}: ~{per_ex:5.1f} s/example -> {100 * per_ex / 3600:4.1f} h "
                  f"per 100 examples; peak {gib(peak):.1f} of {gib(total):.1f} GiB")
    print("PILOT DONE", flush=True)


if __name__ == "__main__":
    main()
