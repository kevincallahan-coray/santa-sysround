"""Find where the 32K prefill goes NaN (dense output '!!!', then out-of-range
sampling indices).  One process per configuration; results also appended to
--out so they survive pod-log rotation.

  python tests/diag_32k.py --data X.jsonl --load map|legacy --attn ours|sdpa
         --kernel any|math|efficient|flash --chunk 4096 --out /shared/.../diag.txt

After every prefill chunk: are the chunk's last logits finite, and is every
layer's K/V cache finite (first bad layer reported)?  Stops at the first NaN.
If prefill stays finite, decodes 16 dense tokens.
"""
import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_sysround as R  # noqa: E402
from sysround_backend import BACKEND_NAME, CONTROLLER, parse_method, register_backend  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--row", type=int, default=0)
ap.add_argument("--load", choices=["map", "legacy"], default="map")
ap.add_argument("--attn", choices=["ours", "sdpa"], default="ours")
ap.add_argument("--kernel", choices=["any", "math", "efficient", "flash", "cudnn"], default="any")
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--out", default="")
ap.add_argument("--clone-test", action="store_true")
ap.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
a = ap.parse_args()
tag = f"[load={a.load} attn={a.attn} kernel={a.kernel} chunk={a.chunk} row={a.row}]"


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(line + "\n")


register_backend()
impl = BACKEND_NAME if a.attn == "ours" else "sdpa"
tok = AutoTokenizer.from_pretrained(a.model, token=os.getenv("HF_TOKEN"))
kw = dict(token=os.getenv("HF_TOKEN"), dtype=torch.bfloat16, attn_implementation=impl)
if a.load == "map":
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map="cuda", **kw).eval()
else:
    model = AutoModelForCausalLM.from_pretrained(a.model, low_cpu_mem_usage=True, **kw).cuda().eval()
wbad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
say(tag, "weights finite:", not wbad, wbad[:3])

rec = R.load_rows(a.data, 1, a.row)[0]
ids = R.ruler_ids(tok, rec, 32768).to(model.device)
n = ids.shape[-1]

from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
import contextlib  # noqa: E402
KER = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
       "flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}
ctx = sdpa_kernel(KER[a.kernel]) if a.kernel != "any" else contextlib.nullcontext()

CONTROLLER.set_method(parse_method("full"), 0)
CONTROLLER.oracle_variants = None
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
cache = DynamicCache(config=model.config)
starts = list(range(0, n, a.chunk)) if a.chunk and n > a.chunk else [0]
if len(starts) > 1 and n - starts[-1] < 2:
    starts.pop()
ends = starts[1:] + [n]
ok = True
with torch.inference_mode(), ctx:
    for s0, e0 in zip(starts, ends):
        try:
            out = model(input_ids=ids[:, s0:e0], past_key_values=cache, use_cache=True, logits_to_keep=1)
        except Exception as e:  # noqa: BLE001
            say(tag, f"chunk {s0}:{e0} raised {type(e).__name__}: {str(e)[:200]}")
            ok = False
            break
        lg = out.logits[0, -1].float()
        bad = [i for i, (k, v) in enumerate(R.cache_layers(cache))
               if not (torch.isfinite(k).all() and torch.isfinite(v).all())]
        say(tag, f"chunk {s0}:{e0} logits_finite={bool(torch.isfinite(lg).all())} "
            f"top={tok.decode([int(lg.nan_to_num(-1e9).argmax())])!r} bad_layers={bad[:5]}"
            f"{'...' if len(bad) > 5 else ''}")
        if bad or not torch.isfinite(lg).all():
            ok = False
            break
    say(tag, f"n={n} prefill {time.time()-t0:.1f}s ok={ok} peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
    if ok and a.clone_test:
        first = out.logits[0, -1].float().clone()
        t1 = torch.tensor([[int(first.argmax())]], device=model.device)
        pos = torch.tensor([[n]], device=model.device)

        def attrs(c):
            lay = c.layers[0]
            return {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in vars(lay).items()}

        layers = R.cache_layers(cache)
        say(tag, "orig", type(cache.layers[0]).__name__, attrs(cache), "seq", cache.get_seq_length())
        k0 = layers[0][0]
        say(tag, "layers[0] k", tuple(k0.shape), k0.dtype, "contig", k0.is_contiguous(),
            "storage_elems", k0.untyped_storage().nbytes() // k0.element_size())
        off = R.offload_layers(layers)
        say(tag, "offload k equal:", bool(torch.equal(off[0][0], k0.cpu())),
            "finite:", all(bool(torch.isfinite(k).all() and torch.isfinite(v).all()) for k, v in off))
        del layers, k0, out          # keep only the cache's own reference (a decode step copies it)
        torch.cuda.empty_cache()
        ref = model(input_ids=t1, past_key_values=cache, position_ids=pos, use_cache=True).logits[0, -1].float()
        say(tag, "orig step1 finite", bool(torch.isfinite(ref).all()), "top", repr(tok.decode([int(ref.argmax())])))
        del cache
        torch.cuda.empty_cache()
        for name in ["clone_offload", "clone_offload_again"]:
            c = R.clone_cache(model, off)
            say(tag, name, type(c.layers[0]).__name__, attrs(c), "seq", c.get_seq_length())
            lg = model(input_ids=t1, past_key_values=c, position_ids=pos, use_cache=True).logits[0, -1].float()
            say(tag, name, "step1 finite", bool(torch.isfinite(lg).all()),
                "top", repr(tok.decode([int(lg.nan_to_num(-1e9).argmax())])),
                "max|diff| vs orig", float((lg - ref).abs().max()))
            toks = R.greedy(model, c, first, n, 16, R.stop_ids(model, tok))
            say(tag, name, "greedy:", repr(tok.decode(toks, skip_special_tokens=True)))
            del c
            torch.cuda.empty_cache()
    elif ok:
        toks = R.greedy(model, cache, out.logits[0, -1].float().clone(), n, 16, R.stop_ids(model, tok))
        say(tag, "dense:", repr(tok.decode(toks, skip_special_tokens=True)), "gold", rec.get("outputs"))
say(tag, "DONE")
