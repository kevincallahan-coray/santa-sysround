"""Cluster check: is batched (left-padded) decoding numerically the same computation?

Teacher-forces each prompt's own batch-1 greedy trajectory (T steps) through:
  single   batch 1, the original path (reference)
  padded   all prompts in one left-padded batch (the --batch-size path)
  control  two identical copies of the prompt, no padding (batch shape changes only:
           the bf16 noise floor of a different matmul shape)
  bug      padded, but position ids ignore padding (a deliberate bug: shows the test
           can tell a real masking/position error from noise)
and reports per-prompt max |logit diff| and argmax agreement vs single.
Also checks that every sampled decoder gives zero counts to masked (-inf) keys.

Usage: python tests/batch_equiv.py <gsm8k_paper.jsonl> [n=16] [T=48]
"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_sysround as rs  # noqa: E402
from sysround_backend import (CONTROLLER, group_counts, group_nr_counts, parse_method,  # noqa: E402
                              sysround_counts, syssample_counts)

data = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
T = int(sys.argv[3]) if len(sys.argv) > 3 else 48

# --- 1. masked keys get zero counts (all sampled decoders) --------------------
torch.manual_seed(0)
dev = "cuda"
sc = torch.randn(3, 8, 4, 300, device=dev) * 3
sc[0, :, :, :120] = float("-inf")
sc[1, :, :, :7] = float("-inf")
gen = torch.Generator(device=dev)
gen.manual_seed(1)
ok = True
for s in (16, 64, 256):
    u = torch.rand(3, 8, 4, 1, device=dev, generator=gen)
    for name, n in [("round", sysround_counts(sc, s, u)), ("sys", syssample_counts(sc, s, u)),
                    ("grp l32", group_counts(sc, s, 32, u, gen)),
                    ("grpnr l32", group_nr_counts(sc, s, 32, u, gen))]:
        z = float(n[0, ..., :120].abs().sum() + n[1, ..., :7].abs().sum())
        tot = (n.sum(-1) - s).abs().max().item()
        if z != 0 or tot > 1e-3:
            ok = False
        print(f"PADCOUNT S={s:<3} {name:<9} counts on masked keys={z:g} max|sum-S|={tot:.2e}")
print(f"PADCOUNT {'OK' if ok else 'FAIL'}")

# --- 2. logits: single vs padded vs control vs bug ----------------------------
tok, model = rs.load_model("meta-llama/Meta-Llama-3.1-8B-Instruct", "auto")
CONTROLLER.init_stats(["full"])
CONTROLLER.set_method(parse_method("full"), 0)
rows = rs.load_rows(data, N)
ids_list = [rs.ruler_ids(tok, r, 4096) for r in rows]
pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(rs.stop_ids(model, tok))


@torch.inference_mode()
def single(ids):
    ids = ids.to(dev)
    n = ids.shape[-1]
    cache, first = rs.prefill(model, ids)
    logs, toks = [first], []
    for t in range(T):
        tk = int(logs[-1].argmax())
        toks.append(tk)
        out = model(input_ids=torch.tensor([[tk]], device=dev), past_key_values=cache,
                    position_ids=torch.tensor([[n + t]], device=dev), use_cache=True)
        logs.append(out.logits[0, -1].float())
    return torch.stack(logs), toks


@torch.inference_mode()
def batched(id_list, tok_lists, wrong_pos=False):
    ids, mask, lens = rs.left_pad(id_list, pad_id, dev)
    if wrong_pos:
        cache = rs.DynamicCache(config=model.config)
        pos = torch.arange(ids.shape[1], device=dev).expand_as(ids)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        first = out.logits[:, -1].float()
        nxt = torch.full((len(id_list),), ids.shape[1], device=dev)
    else:
        cache, first = rs.prefill_batch(model, ids, mask)
        nxt = torch.tensor(lens, device=dev)
    logs = [first]
    for t in range(T):
        tk = torch.tensor([tl[t] for tl in tok_lists], device=dev)
        mask = torch.cat([mask, mask.new_ones(len(id_list), 1)], dim=1)
        out = model(input_ids=tk[:, None], attention_mask=mask, position_ids=nxt[:, None],
                    past_key_values=cache, use_cache=True)
        nxt = nxt + 1
        logs.append(out.logits[:, -1].float())
    return torch.stack(logs, dim=1)                     # [B, T+1, V]


def compare(a, b):
    d = (a - b).abs().max().item()
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    return d, agree


ref, trajs = [], []
for ids in ids_list:
    lg, tk = single(ids)
    ref.append(lg)
    trajs.append(tk)
pad = batched(ids_list, trajs)
bug = batched(ids_list, trajs, wrong_pos=True)
maxlen = max(x.shape[-1] for x in ids_list)
res = {"padded": [], "control": [], "bug": []}
print(f"{'idx':>3} {'len':>4} {'pad':>4} | {'padded max|d|':>13} {'agree':>6} | "
      f"{'control max|d|':>14} {'agree':>6} | {'bug max|d|':>10} {'agree':>6}")
for i, ids in enumerate(ids_list):
    ctl = batched([ids, ids], [trajs[i], trajs[i]])[0]
    r = {k: compare(v, ref[i]) for k, v in (("padded", pad[i]), ("control", ctl), ("bug", bug[i]))}
    for k in res:
        res[k].append(r[k])
    print(f"{i:>3} {ids.shape[-1]:>4} {maxlen - ids.shape[-1]:>4} | {r['padded'][0]:>13.3f} {r['padded'][1]:>6.3f} | "
          f"{r['control'][0]:>14.3f} {r['control'][1]:>6.3f} | {r['bug'][0]:>10.3f} {r['bug'][1]:>6.3f}")
for k, v in res.items():
    ds = sorted(x[0] for x in v)
    print(f"SUMMARY {k:<8} median max|d|={ds[len(ds)//2]:.3f} worst={ds[-1]:.3f} "
          f"mean argmax agreement={sum(x[1] for x in v)/len(v):.4f}")
