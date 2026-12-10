"""Diagnose the 32K dense/round failure (NaN '!!!' output, illegal memory access).

One prompt, one process per configuration (a CUDA fault poisons the context).
  python tests/diag_32k.py --data X.jsonl --load map|legacy --chunk 4096 [--offload]
Prints whether the prefill logits are finite, the first tokens of dense and
round64 decoding, and peak memory.
"""
import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_sysround as R  # noqa: E402
from sysround_backend import BACKEND_NAME, CONTROLLER, parse_method, register_backend  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--load", choices=["map", "legacy"], default="map")
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--offload", action="store_true")
ap.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
a = ap.parse_args()
tag = f"[load={a.load} chunk={a.chunk} offload={a.offload}]"

register_backend()
tok = AutoTokenizer.from_pretrained(a.model, token=os.getenv("HF_TOKEN"))
kw = dict(token=os.getenv("HF_TOKEN"), dtype=torch.bfloat16, attn_implementation=BACKEND_NAME)
if a.load == "map":
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map="cuda", **kw).eval()
else:
    model = AutoModelForCausalLM.from_pretrained(a.model, low_cpu_mem_usage=True, **kw).cuda().eval()
print(tag, "loaded; hf_device_map", getattr(model, "hf_device_map", None), flush=True)

rec = R.load_rows(a.data, 1)[0]
ids = R.ruler_ids(tok, rec, 32768).to(model.device)
n = ids.shape[-1]
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
cache, first = R.prefill(model, ids, a.chunk)
torch.cuda.synchronize()
print(tag, f"n={n} prefill {time.time()-t0:.1f}s finite={bool(torch.isfinite(first).all())} "
      f"top={tok.decode([int(first.argmax())])!r} peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
      flush=True)
layers = R.cache_layers(cache)
if a.offload:
    layers = R.offload_layers(layers)
    del cache
    torch.cuda.empty_cache()
stops = R.stop_ids(model, tok)
for j, name in enumerate(["full", "round64"]):
    m = parse_method(name)
    CONTROLLER.set_method(m, 1690 + j)
    c = R.clone_cache(model, layers)
    toks = R.greedy(model, c, first, n, 24, stops)
    torch.cuda.synchronize()
    print(tag, name, repr(tok.decode(toks, skip_special_tokens=True)), "gold", rec.get("outputs"),
          f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
    del c
print(tag, "OK", flush=True)
