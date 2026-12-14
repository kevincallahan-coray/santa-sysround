"""RULER runs for S^2ANTA systematic rounding (full KV cache).

  --mode e2e     One exact prefill per example, shared by every method (paired
                 comparison); each method greedy-decodes from its own copy of
                 the cache.  Scores accuracy and counts K/V rows per KV head.
  --mode oracle  Dense greedy trajectory; at every decode step and layer each
                 variant's attention output is compared to exact (relative L2
                 error, cosine).  No compounding.

Methods: full | sys{S}[-mid] | round{S}[-mid]   (see sysround_backend.py)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sysround_backend import BACKEND_NAME, CONTROLLER, parse_method, register_backend  # noqa: E402

RULER_TOKENS = {"fwe": 50, "niah_multivalue": 128, "qa_1": 32, "qa_2": 32, "gsm8k": 512, "gsm8k_paper": 1024, "mmlu_paper": 1024}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="RULER JSONL")
    p.add_argument("--task", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--mode", choices=["e2e", "oracle"], default="e2e")
    p.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--methods", required=True, help="comma-separated method labels")
    p.add_argument("--max-examples", type=int, default=100)
    p.add_argument("--example-offset", type=int, default=0,
                   help="skip this many dataset rows first (to shard a task across pods). "
                        "Seeds use the global row index, so shards reproduce an unsharded run.")
    p.add_argument("--max-input-tokens", type=int, default=32768, help="refuse longer prompts")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--oracle-repeats", type=int, default=1,
                   help="oracle: also average K independent draws per step and report "
                        "rel_err_of_meanK (falls ~1/sqrt(K) if unbiased; levels off at the bias)")
    p.add_argument("--prefill-chunk", type=int, default=0,
                   help="prefill the prompt in chunks of this many tokens (0 = all at once). "
                        "Cuts prefill activation memory for long contexts.")
    p.add_argument("--offload-cache", action="store_true",
                   help="e2e: keep the shared prefill KV cache in pinned CPU memory and copy it "
                        "to the GPU per method, so only one KV cache is on the GPU at a time.")
    p.add_argument("--seed", type=int, default=1690)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy.  >0 samples tokens (HF order: repetition penalty, temperature, "
                        "top-p).  The token sampler is seeded per (seed, example) and is the same for "
                        "every method, so methods differ only through attention.")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.0,
                   help="HF semantics: over prompt + generated tokens, logit/p if > 0 else logit*p")
    p.add_argument("--metric-style", choices=["ruler", "paper"], default="ruler",
                   help="paper: score fwe and niah_multivalue with arXiv 2605.01910's rules "
                        "(fwe: gold words in the output's word set / 3; niah_multivalue: first "
                        "4 unique integers in the gold set / 4).  qa is unchanged.")
    p.add_argument("--batch-size", type=int, default=1,
                   help="e2e: decode this many examples together per method (left-padded). "
                        "1 = the original one-at-a-time path.  >1 keeps the GPU busy on fast "
                        "GPUs with slow host CPUs.  Token sampling stays seeded per example; "
                        "attention sampling is seeded per (batch, method).")
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto",
                   help="auto: bfloat16 where the GPU supports it (Ampere+), float16 otherwise "
                        "(Volta/Turing).  float16 scores are not comparable to bfloat16 anchors.")
    return p.parse_args(argv)


def load_rows(path, n, offset=0):
    with open(path, encoding="utf-8") as f:
        lines = itertools.islice(f, offset, offset + n)
        return [json.loads(line) for line in lines]


def ruler_ids(tok, rec, max_tokens):
    prompt = rec.get("input") or rec.get("prompt")
    prefix = rec.get("answer_prefix")
    if prefix and prefix.strip() and prefix.strip() not in prompt[-max(256, len(prefix) + 16):]:
        prompt = prompt + prefix
    pre = "<|start_header_id|>" in prompt or prompt.startswith("<|begin_of_text|>") or prompt.startswith("<s>")
    ids = tok(prompt, return_tensors="pt", add_special_tokens=not pre)["input_ids"]
    if ids.shape[-1] > max_tokens:
        raise ValueError(f"RULER prompt has {ids.shape[-1]} tokens > {max_tokens}; refusing to truncate")
    return ids


def cache_layers(cache):
    if hasattr(cache, "layers"):
        return [(lay.keys, lay.values) for lay in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def clone_cache(model, layers):
    """Fresh GPU copy of the shared prefill cache (layers may live on GPU or pinned CPU)."""
    cache = DynamicCache(config=model.config)
    for i, (k, v) in enumerate(layers):
        cache.update(k.to(model.device, copy=True), v.to(model.device, copy=True), i)
    return cache


def offload_layers(layers):
    """Move the shared prefill cache to pinned CPU memory (frees its GPU copy)."""
    return [(k.to("cpu").pin_memory(), v.to("cpu").pin_memory()) for k, v in layers]


def stop_ids(model, tok):
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos.add(tok.eos_token_id)
    return {e for e in eos if e is not None}


@torch.inference_mode()
def prefill(model, ids, chunk=0):
    """Exact prefill.  With chunk > 0 the prompt is fed in pieces through the cache;
    every piece has >= 2 tokens so it never takes the q_len == 1 decode path."""
    CONTROLLER.oracle_variants = None
    cache = DynamicCache(config=model.config)
    n = ids.shape[-1]
    starts = list(range(0, n, chunk)) if chunk and n > chunk else [0]
    if len(starts) > 1 and n - starts[-1] < 2:
        starts.pop()
    ends = starts[1:] + [n]
    for s0, e0 in zip(starts, ends):
        out = model(input_ids=ids[:, s0:e0], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache, out.logits[0, -1].float().clone()


class Sampler:
    """Next-token choice: greedy (temperature 0) or HF-style sampling."""

    def __init__(self, temperature=0.0, top_p=1.0, rep=1.0, prompt_ids=None, vocab=None, seed=0, device="cuda"):
        self.t, self.top_p, self.rep = temperature, top_p, rep
        self.seen = None
        if rep != 1.0:
            self.seen = torch.zeros(vocab, dtype=torch.bool, device=device)
            self.seen[prompt_ids.reshape(-1)] = True
        self.gen = None
        if temperature > 0:
            self.gen = torch.Generator(device=device)
            self.gen.manual_seed(seed)

    def __call__(self, logits):
        logits = logits.float()
        if not bool(torch.isfinite(logits).all()):
            # Seen on one A10 node (NaN mid-decode, then illegal memory access): fail
            # the pod loudly instead of scoring '!!!' (argmax of NaN) as an answer.
            raise RuntimeError(f"non-finite logits on {os.uname().nodename} "
                               f"(faulty GPU?); refusing to score garbage")
        if self.seen is not None:
            pen = torch.where(logits > 0, logits / self.rep, logits * self.rep)
            logits = torch.where(self.seen[: logits.shape[-1]], pen, logits)
        if self.t <= 0:
            tok = int(logits.argmax())
        else:
            probs = torch.softmax(logits / self.t, dim=-1)
            if self.top_p < 1.0:
                p, idx = probs.sort(descending=True)
                drop = (p.cumsum(-1) - p) >= self.top_p      # keep the smallest prefix with mass >= top_p
                p = p.masked_fill(drop, 0.0)
                probs = torch.zeros_like(probs).scatter_(-1, idx, p)
            tok = int(torch.multinomial(probs, 1, generator=self.gen))
        if self.seen is not None:
            self.seen[tok] = True
        return tok


@torch.inference_mode()
def greedy(model, cache, first_logits, n_prompt, max_new, stops, pick=None):
    """Decode from the prefill logits; pick=None is greedy (argmax)."""
    pick = pick or (lambda lg: int(lg.argmax()))
    toks = [pick(first_logits)]
    dev = model.device
    while len(toks) < max_new and toks[-1] not in stops:
        pos = n_prompt + len(toks) - 1
        out = model(input_ids=torch.tensor([[toks[-1]]], device=dev), past_key_values=cache,
                    position_ids=torch.tensor([[pos]], device=dev), use_cache=True)
        toks.append(pick(out.logits[0, -1]))
    if toks and toks[-1] in stops:
        toks = toks[:-1]
    return toks


class BatchSampler:
    """Sampler for a batch of rows: same HF order as Sampler (repetition penalty,
    temperature, top-p), one torch.Generator per row seeded per example, so a row's
    token draws do not depend on which other rows share its batch.  Draws by
    inverse CDF over the sorted (top-p truncated) distribution."""

    def __init__(self, temperature, top_p, rep, prompt_ids, vocab, seeds, device):
        self.t, self.top_p, self.rep, self.device = temperature, top_p, rep, device
        self.seen = None
        if rep != 1.0:
            self.seen = torch.zeros(len(prompt_ids), vocab, dtype=torch.bool, device=device)
            for r, ids in enumerate(prompt_ids):
                self.seen[r, ids.reshape(-1).to(device)] = True
        self.gens = []
        if temperature > 0:
            for sd in seeds:
                g = torch.Generator(device=device)
                g.manual_seed(sd)
                self.gens.append(g)

    def keep(self, slots):
        if self.seen is not None:
            self.seen = self.seen[torch.tensor(slots, device=self.seen.device)]
        if self.gens:
            self.gens = [self.gens[i] for i in slots]

    def __call__(self, logits):
        logits = logits.float()
        v = logits.shape[-1]
        if self.seen is not None:
            pen = torch.where(logits > 0, logits / self.rep, logits * self.rep)
            logits = torch.where(self.seen[:, :v], pen, logits)
        if self.t <= 0:
            tok = logits.argmax(dim=-1)
        else:
            p, idx = torch.softmax(logits / self.t, dim=-1).sort(dim=-1, descending=True)
            if self.top_p < 1.0:
                drop = (p.cumsum(-1) - p) >= self.top_p      # keep the smallest prefix with mass >= top_p
                p = p.masked_fill(drop, 0.0)
            cdf = p.cumsum(dim=-1)
            u = torch.cat([torch.rand(1, device=self.device, generator=g) for g in self.gens])
            pos = torch.searchsorted(cdf, (u.unsqueeze(-1) * cdf[:, -1:]).contiguous(), right=True)
            tok = idx.gather(-1, pos.clamp_max(v - 1)).squeeze(-1)
        if self.seen is not None:
            self.seen.scatter_(1, tok.unsqueeze(-1), True)
        return tok


def left_pad(id_list, pad_id, device):
    """Left-pad 1-D prompts.  Returns ids [B,N], mask [B,N] (1 = real), lengths."""
    lens = [int(x.shape[-1]) for x in id_list]
    n = max(lens)
    ids = torch.full((len(id_list), n), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(id_list), n), dtype=torch.long, device=device)
    for r, x in enumerate(id_list):
        ids[r, n - lens[r]:] = x.reshape(-1).to(device)
        mask[r, n - lens[r]:] = 1
    return ids, mask, lens


@torch.inference_mode()
def prefill_batch(model, ids, mask):
    """Exact batched prefill with left padding.  Padded K/V entries are zeroed so
    nothing computed at pad positions can leak (they are also masked)."""
    CONTROLLER.oracle_variants = None
    cache = DynamicCache(config=model.config)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                use_cache=True, logits_to_keep=1)
    pad = (mask == 0)[:, None, :, None]
    for k, v in cache_layers(cache):
        k.masked_fill_(pad, 0)
        v.masked_fill_(pad, 0)
    return cache, out.logits[:, -1].float().clone()


def select_rows(cache, slots_t):
    """Keep only batch rows slots_t of a DynamicCache (in place)."""
    if hasattr(cache, "layers"):
        for lay in cache.layers:
            lay.keys = lay.keys.index_select(0, slots_t)
            lay.values = lay.values.index_select(0, slots_t)
    else:
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i].index_select(0, slots_t)
            cache.value_cache[i] = cache.value_cache[i].index_select(0, slots_t)


@torch.inference_mode()
def decode_batch(model, cache, first_logits, mask, lens, max_new, stops, pick):
    """Batched counterpart of greedy(): same stopping rule per row (stop token not
    kept, at most max_new tokens).  Finished rows are dropped from the batch."""
    dev = model.device
    b = first_logits.shape[0]
    toks = [[] for _ in range(b)]
    active = list(range(b))                       # batch slot -> original row
    pos = torch.tensor(lens, device=dev)
    tok = pick(first_logits)
    while True:
        keep = []
        for slot, t in enumerate(tok.tolist()):
            r = active[slot]
            if t in stops:
                continue
            toks[r].append(t)
            if len(toks[r]) < max_new:
                keep.append(slot)
        if not keep:
            return toks
        if len(keep) < len(active):
            kt = torch.tensor(keep, device=dev)
            select_rows(cache, kt)
            mask, pos, tok = mask.index_select(0, kt), pos.index_select(0, kt), tok.index_select(0, kt)
            pick.keep(keep)
            active = [active[k] for k in keep]
        mask = torch.cat([mask, mask.new_ones(len(active), 1)], dim=1)
        out = model(input_ids=tok.unsqueeze(-1), attention_mask=mask, position_ids=pos.unsqueeze(-1),
                    past_key_values=cache, use_cache=True)
        pos = pos + 1
        tok = pick(out.logits[:, -1])


def resolve_dtype(name):
    """bfloat16 needs compute capability >= 8 natively; fall back to float16 below that."""
    if name != "auto":
        return name
    return "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"


def load_model(name, dtype):
    dtype = resolve_dtype(dtype)
    print(f"dtype={dtype} capability={torch.cuda.get_device_capability()}", flush=True)
    register_backend()
    tok = AutoTokenizer.from_pretrained(name, token=os.getenv("HF_TOKEN"))
    model = AutoModelForCausalLM.from_pretrained(
        name, token=os.getenv("HF_TOKEN"), dtype=getattr(torch, dtype),
        attn_implementation=BACKEND_NAME, device_map="cuda",
    ).eval()          # weights load straight to the GPU: host RAM stays ~2 GB, not 16
    return tok, model


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    from ruler_metrics import metric_for_task, score_prediction
    metric = metric_for_task(args.task, args.metric_style)

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [parse_method(x) for x in args.methods.split(",") if x.strip()]
    if len({m.label for m in methods}) != len(methods):
        raise ValueError("duplicate method labels")
    CONTROLLER.init_stats([m.label for m in methods])
    CONTROLLER.oracle_repeats = max(1, args.oracle_repeats)

    tok, model = load_model(args.model, args.dtype)
    rows = load_rows(args.dataset, args.max_examples, args.example_offset)
    max_new = args.max_new_tokens or RULER_TOKENS.get(args.task, 64)
    stops = stop_ids(model, tok)
    print(f"model={args.model} gpu={torch.cuda.get_device_name(0)} mode={args.mode} "
          f"methods={[m.label for m in methods]}", flush=True)

    scores = {m.label: [] for m in methods}
    pred_files = {}
    if args.mode == "e2e":
        pred_files = {m.label: open(out_dir / f"{args.task}_{m.label}.jsonl", "w", encoding="utf-8")
                      for m in methods}
    t_start = time.time()
    lengths = []
    secs = {m.label: 0.0 for m in methods}
    gen_len = {m.label: [] for m in methods}

    def write_summary(done):
        summary = []
        for m in methods:
            row = {"task": args.task, "mode": args.mode, "method": m.label, "decoder": m.decoder,
                   "s": m.s, "offset": m.offset, "examples": done, "example_offset": args.example_offset,
                   "mean_prompt_tokens": sum(lengths) / len(lengths), "model": args.model,
                   "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p,
                   "repetition_penalty": args.repetition_penalty, "max_new_tokens": max_new,
                   "metric": metric,
                   "mean_gen_tokens": round(sum(gen_len[m.label]) / max(len(gen_len[m.label]), 1), 1),
                   "oracle_repeats": args.oracle_repeats, "dtype": str(model.dtype).replace("torch.", ""),
                   "gpu": torch.cuda.get_device_name(0), "batch_size": args.batch_size}
            if args.mode == "e2e":
                row["score"] = round(sum(scores[m.label]) / len(scores[m.label]), 4)
                row["decode_seconds"] = round(secs[m.label], 1)
            row.update(CONTROLLER.stats[m.label].as_dict())
            summary.append(row)
        write_csv(out_dir / ("summary.csv" if args.mode == "e2e" else "oracle_summary.csv"), summary)

    if args.batch_size > 1:
        if args.mode != "e2e" or args.prefill_chunk or args.offload_cache:
            raise ValueError("--batch-size > 1 supports e2e without --prefill-chunk/--offload-cache")
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stops)
        for b0 in range(0, len(rows), args.batch_size):
            batch = rows[b0:b0 + args.batch_size]
            gis = [args.example_offset + b0 + r for r in range(len(batch))]
            id_list = [ruler_ids(tok, rec, args.max_input_tokens) for rec in batch]
            ids, mask, lens = left_pad(id_list, pad_id, model.device)
            lengths.extend(lens)
            torch.cuda.reset_peak_memory_stats()
            cache, first = prefill_batch(model, ids, mask)
            layers = cache_layers(cache)
            for j, m in enumerate(methods):
                CONTROLLER.set_method(m, args.seed + 7919 * gis[0] + j)
                c = clone_cache(model, layers)
                pick = BatchSampler(args.temperature, args.top_p, args.repetition_penalty, id_list,
                                    model.config.vocab_size, [args.seed * 1_000_003 + gi for gi in gis],
                                    model.device)
                t0 = time.time()
                outs = decode_batch(model, c, first, mask.clone(), lens, max_new, stops, pick)
                secs[m.label] += time.time() - t0
                del c
                for r, rec in enumerate(batch):
                    gen_len[m.label].append(len(outs[r]))
                    pred = tok.decode(outs[r], skip_special_tokens=True).strip()
                    sc = 100.0 * score_prediction(pred, rec.get("outputs", []), metric)
                    scores[m.label].append(sc)
                    pred_files[m.label].write(json.dumps({
                        "index": rec.get("index", gis[r]), "prompt_tokens": lens[r], "pred": pred,
                        "score": sc, "method": m.label, "answers": rec.get("outputs"),
                        "gen_tokens": len(outs[r]),
                    }) + "\n")
                pred_files[m.label].flush()
                done = b0 + len(batch)
                print(f"[{m.label} {done}/{len(rows)}] batch={len(batch)} "
                      f"acc_so_far={sum(scores[m.label]) / len(scores[m.label]):.1f} "
                      f"mean_gen={sum(gen_len[m.label][-len(batch):]) / len(batch):.0f} "
                      f"secs={time.time() - t0:.0f}", flush=True)
            del layers, cache
            print(f"  batch {b0 // args.batch_size + 1} done ({b0 + len(batch)}/{len(rows)}); "
                  f"peak_gpu_gib={torch.cuda.max_memory_allocated()/2**30:.1f} "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)
            write_summary(b0 + len(batch))
        rows = []                                  # skip the one-at-a-time loop below

    for i, rec in enumerate(rows):
        gi = args.example_offset + i                  # global row index
        ids = ruler_ids(tok, rec, args.max_input_tokens).to(model.device)
        n = ids.shape[-1]
        lengths.append(n)
        torch.cuda.reset_peak_memory_stats()
        cache, first = prefill(model, ids, args.prefill_chunk)

        if args.mode == "oracle":
            CONTROLLER.set_oracle(methods, args.seed + gi)
            toks = greedy(model, cache, first, n, max_new, stops)
            pred = tok.decode(toks, skip_special_tokens=True).strip()
            sc = 100.0 * score_prediction(pred, rec.get("outputs", []), metric)
            print(f"[oracle {i+1}/{len(rows)}] n={n} steps={len(toks)} dense_score={sc:.1f} "
                  f"pred={pred[:80]!r}", flush=True)
        else:
            layers = cache_layers(cache)
            if args.offload_cache:
                layers = offload_layers(layers)
                del cache
                cache = None
                torch.cuda.empty_cache()          # the GPU copy is unreferenced now
            for j, m in enumerate(methods):
                CONTROLLER.set_method(m, args.seed + 7919 * gi + j)
                c = clone_cache(model, layers)
                pick = Sampler(args.temperature, args.top_p, args.repetition_penalty, ids,
                               model.config.vocab_size, args.seed * 1_000_003 + gi, model.device)
                t0 = time.time()
                toks = greedy(model, c, first, n, max_new, stops, pick)
                secs[m.label] += time.time() - t0
                gen_len[m.label].append(len(toks))
                del c
                pred = tok.decode(toks, skip_special_tokens=True).strip()
                sc = 100.0 * score_prediction(pred, rec.get("outputs", []), metric)
                scores[m.label].append(sc)
                pred_files[m.label].write(json.dumps({
                    "index": rec.get("index", gi), "prompt_tokens": n, "pred": pred,
                    "score": sc, "method": m.label, "answers": rec.get("outputs"), "gen_tokens": len(toks),
                }) + "\n")
                pred_files[m.label].flush()
                print(f"[{m.label} {i+1}/{len(rows)}] n={n} score={sc:.1f} pred={pred[:80]!r}", flush=True)
            del layers
        del cache
        print(f"  example {i+1} done; peak_gpu_gib={torch.cuda.max_memory_allocated()/2**30:.1f} "
              f"elapsed={time.time()-t_start:.0f}s", flush=True)

        # Rewrite the summary after every example so a preempted pod still leaves results.
        summary = []
        for m in methods:
            row = {"task": args.task, "mode": args.mode, "method": m.label, "decoder": m.decoder,
                   "s": m.s, "offset": m.offset, "examples": i + 1, "example_offset": args.example_offset,
                   "mean_prompt_tokens": sum(lengths) / len(lengths), "model": args.model,
                   "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p,
                   "repetition_penalty": args.repetition_penalty, "max_new_tokens": max_new,
                   "metric": metric,
                   "mean_gen_tokens": round(sum(gen_len[m.label]) / max(len(gen_len[m.label]), 1), 1),
                   "oracle_repeats": args.oracle_repeats, "dtype": str(model.dtype).replace("torch.", ""),
                   "gpu": torch.cuda.get_device_name(0)}
            if args.mode == "e2e":
                row["score"] = round(sum(scores[m.label]) / len(scores[m.label]), 4)
                row["decode_seconds"] = round(secs[m.label], 1)
            row.update(CONTROLLER.stats[m.label].as_dict())
            summary.append(row)
        name = "summary.csv" if args.mode == "e2e" else "oracle_summary.csv"
        write_csv(out_dir / name, summary)
        if args.mode == "oracle":
            layer_rows = [{"method": m.label, "layer": layer, "rel_err_mean": s / max(k, 1)}
                          for m in methods
                          for layer, (s, k) in sorted(CONTROLLER.stats[m.label].per_layer_err.items())]
            write_csv(out_dir / "oracle_per_layer.csv", layer_rows)

    for f in pred_files.values():
        f.close()
    name = "summary.csv" if args.mode == "e2e" else "oracle_summary.csv"
    print(f"\nWrote {out_dir}", flush=True)
    with open(out_dir / name, encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
