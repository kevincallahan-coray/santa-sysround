"""S^2ANTA with systematic *rounding* (sysround) at decode, full KV cache.

Decode step for one query head (q_len == 1), context length C, budget S:

    s_i  = q . k_i / sqrt(d)                       exact scores over every key
    w_i  = exp(s_i - max_j s_j)                    (max shift cancels in S/Z)
    Z    = sum_i w_i
    x_i  = w_i * S / Z                             sum_i x_i = S
    X_i  = x_1 + ... + x_i                         (X_0 = 0, X_C = S)
    n_i  = floor(X_i + u) - floor(X_{i-1} + u)     u ~ U[0,1)  (or 0.5 with -mid)
    out  = sum_{i : n_i > 0} (n_i / S) v_i         only these V rows are read

Properties: n_i is floor(x_i) or ceil(x_i), sum n_i = S exactly, E[n_i] = x_i,
so the output is unbiased for softmax(s) V.  Any row with x_i >= 1 (softmax
weight >= 1/S) is always read; a row with x_i < 1 is read with probability x_i.
At most S rows are nonzero.

Relation to S^2ANTA-sys (systematic sampling): sampling S thresholds
(j + u)/S on the CDF and counting hits per row gives the same counts as
rounding with offset 1 - u.  So `round{S}` and `sys{S}` are the same
estimator in distribution, and `round{S}-mid` equals `sys{S}-mid` exactly.
Both are implemented here so the RULER runs can check that the rounding
implementation reproduces the sampling one; tests/test_backend.py checks the
count identity draw by draw.

Decoders (method labels):
    full            exact SDPA                          reads C K-rows, C V-rows
    sys{S}[-mid]    systematic sampling (searchsorted)  reads C K-rows, |union| V-rows
    round{S}[-mid]  systematic rounding (this file)     reads C K-rows, |union| V-rows

Row accounting is per KV head per decode step (GQA: a row is fetched once for
the whole group, so V rows = union of nonzero rows over the group's query
heads).  `nnz` is also recorded per query head.

Oracle mode returns exact attention (dense trajectory) while measuring each
variant's relative L2 error at every decode step and layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Method:
    label: str
    decoder: str                # dense | sys | round
    s: int | None = None
    offset: str = "random"      # random | midpoint


def parse_method(text: str) -> Method:
    """`full`, `sys128`, `sys128-mid`, `round128`, `round128-mid`."""
    label = text.strip().lower()
    if label in ("full", "dense"):
        return Method("full", "dense")
    offset = "random"
    body = label
    if body.endswith("-mid"):
        body, offset = body[:-4], "midpoint"
    for dec in ("round", "sys"):
        if body.startswith(dec) and body[len(dec):].isdigit():
            s = int(body[len(dec):])
            if s < 1:
                raise ValueError(f"S must be >= 1 in {text!r}")
            return Method(label, dec, s, offset)
    raise ValueError(f"bad method {text!r}")


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------

@dataclass
class Stats:
    events: int = 0             # (decode step, layer, kv head)
    k_rows: int = 0
    v_rows: int = 0             # union over GQA group
    qhead_events: int = 0       # (decode step, layer, query head)
    nnz: int = 0                # nonzero rows per query head
    det_rows: int = 0           # rows with x_i >= 1 (always read), per query head
    err_sum: float = 0.0
    err_sq_sum: float = 0.0
    cos_sum: float = 0.0
    err_n: int = 0
    per_layer_err: dict = field(default_factory=dict)

    def as_dict(self):
        e = max(self.events, 1)
        qe = max(self.qhead_events, 1)
        out = {
            "events": self.events,
            "mean_K_rows": self.k_rows / e,
            "mean_V_rows": self.v_rows / e,
            "mean_KV_rows": (self.k_rows + self.v_rows) / e,
            "V_frac_of_full": self.v_rows / max(self.k_rows, 1),
            "mean_nnz_per_qhead": self.nnz / qe if self.qhead_events else None,
            "mean_det_rows_per_qhead": self.det_rows / qe if self.qhead_events else None,
        }
        if self.err_n:
            m = self.err_sum / self.err_n
            out.update({
                "rel_err_mean": m,
                "rel_err_std": max(self.err_sq_sum / self.err_n - m * m, 0.0) ** 0.5,
                "cos_mean": self.cos_sum / self.err_n,
            })
        return out


class Controller:
    def __init__(self):
        self.seed = 0
        self.method = parse_method("full")
        self.oracle_variants: list[Method] | None = None
        self.stats: dict[str, Stats] = {}
        self._gen: dict[str, torch.Generator] = {}

    def init_stats(self, labels):
        self.stats = {lab: Stats() for lab in labels}

    def set_method(self, m: Method, seed: int):
        self.method = m
        self.oracle_variants = None
        self.stats.setdefault(m.label, Stats())
        self._reseed(seed)

    def set_oracle(self, variants, seed: int):
        self.oracle_variants = list(variants)
        for v in variants:
            self.stats.setdefault(v.label, Stats())
        self._reseed(seed)

    def _reseed(self, seed):
        self.seed = seed
        self._gen = {}

    def generator(self, device):
        key = str(device)
        if key not in self._gen:
            g = torch.Generator(device=device)
            g.manual_seed(self.seed)
            self._gen[key] = g
        return self._gen[key]


CONTROLLER = Controller()


# --------------------------------------------------------------------------
# Counts
# --------------------------------------------------------------------------

def sysround_counts(scores: torch.Tensor, s: int, u: torch.Tensor) -> torch.Tensor:
    """Systematic rounding of x = S * softmax(scores).

    scores fp32 [..., C] (masked entries -inf); u [..., 1] in [0, 1).
    Returns float counts n [..., C], integers summing to S along the last dim.
    """
    w = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    z = w.sum(dim=-1, keepdim=True)
    x = w * (float(s) / z)
    X = x.cumsum(dim=-1)
    # Pin the last partial sum to exactly S so fp32 round-off cannot add or
    # drop a sample.  Scaling by a positive constant keeps X nondecreasing,
    # so every difference below is >= 0.
    X = X * (float(s) / X[..., -1:])
    hi = torch.floor(X + u)
    lo = torch.cat([torch.floor(u).expand_as(hi[..., :1]), hi[..., :-1]], dim=-1)
    return hi - lo


def syssample_counts(scores: torch.Tensor, s: int, u: torch.Tensor) -> torch.Tensor:
    """Systematic sampling reference: thresholds (j+u)/S on the softmax CDF.

    Same layout as sysround_counts.  This is the S^2ANTA-sys sampler from
    adaptive-SANTA / hybridKV, returned as per-row hit counts.
    """
    c = scores.shape[-1]
    p = torch.softmax(scores, dim=-1)
    cdf = p.cumsum(dim=-1)
    j = torch.arange(s, device=p.device, dtype=torch.float32)
    thresholds = (j + u) / s * cdf[..., -1:]
    idx = torch.searchsorted(cdf.contiguous(), thresholds.contiguous(), right=True).clamp_max(c - 1)
    n = torch.zeros_like(p)
    n.scatter_add_(-1, idx, torch.ones_like(thresholds))
    return n


def _offset(shape, m: Method, device, gen):
    if m.offset == "midpoint":
        return torch.full(shape, 0.5, device=device)
    return torch.rand(shape, device=device, generator=gen)


def _union_rows(nz: torch.Tensor) -> torch.Tensor:
    """nz bool [B,G,R,C] -> rows read per KV head [B,G]."""
    return nz.any(dim=2).sum(dim=-1)


def decode_attend(scores: torch.Tensor, value: torch.Tensor, m: Method, gen):
    """scores fp32 [B,G,R,C] (masked, scaled); value [B,G,C,D].

    Returns (out fp32 [B,G,R,D], info dict of per-call tensors).
    """
    b, g, r, c = scores.shape
    d = value.shape[-1]
    vf = value.float()
    if m.decoder == "dense":
        p = torch.softmax(scores, dim=-1)
        out = torch.einsum("bgrc,bgcd->bgrd", p, vf)
        full = torch.full((b, g), c, device=scores.device, dtype=torch.long)
        return out, {"v_rows": full, "nnz": None, "det": None}

    u = _offset((b, g, r, 1), m, scores.device, gen)
    if m.decoder == "round":
        n = sysround_counts(scores, m.s, u)
    elif m.decoder == "sys":
        n = syssample_counts(scores, m.s, u)
    else:
        raise ValueError(m.decoder)

    # Read only the nonzero rows: at most min(S, C) of them per query head.
    k = min(m.s, c)
    cnt, idx = n.topk(k, dim=-1)                                   # zeros sort last
    rows = torch.gather(vf.unsqueeze(2).expand(b, g, r, c, d), 3,
                        idx.unsqueeze(-1).expand(b, g, r, k, d))  # [B,G,R,k,D]
    out = torch.einsum("bgrk,bgrkd->bgrd", cnt / float(m.s), rows)

    nz = n > 0
    with torch.no_grad():
        x_ge_1 = torch.softmax(scores, dim=-1) * m.s >= 1.0
    return out, {"v_rows": _union_rows(nz), "nnz": nz.sum(dim=-1), "det": x_ge_1.sum(dim=-1)}


# --------------------------------------------------------------------------
# Attention function
# --------------------------------------------------------------------------

def _grouped_scores(query, key, scaling, attention_mask):
    """query [B,H,1,D], key [B,G,C,D] -> fp32 scores [B,G,R,C]."""
    b, h, _, d = query.shape
    g = key.shape[1]
    r = h // g
    qg = query.reshape(b, g, r, d).float()
    scores = torch.einsum("bgrd,bgcd->bgrc", qg, key.float()) * float(scaling)
    if attention_mask is not None:
        mk = attention_mask[..., -1:, :]
        if mk.shape[1] != 1:
            raise ValueError("per-head masks not supported")
        mk = mk.reshape(b, 1, 1, -1)
        if mk.dtype == torch.bool:
            scores = scores.masked_fill(~mk, float("-inf"))
        else:
            scores = scores + mk.float()
    return scores


def _record(st: Stats, g, c, info):
    st.events += g
    st.k_rows += c * g
    st.v_rows += int(info["v_rows"].sum())
    if info["nnz"] is not None:
        st.qhead_events += info["nnz"].numel()
        st.nnz += int(info["nnz"].sum())
        st.det_rows += int(info["det"].sum())


def sysround_attention_forward(module, query, key, value, attention_mask, scaling,
                               dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    ctl = CONTROLLER
    # Prefill is always exact.
    if query.shape[-2] != 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      scaling=scaling, dropout=dropout, **kwargs)
    if query.shape[0] != 1:
        raise ValueError("sysround backend supports batch size 1 only")
    layer = int(getattr(module, "layer_idx", -1))
    b, h, _, d = query.shape
    g = key.shape[1]
    c = key.shape[-2]

    if ctl.oracle_variants is not None:
        out, _ = sdpa_attention_forward(module, query, key, value, attention_mask,
                                        scaling=scaling, dropout=dropout, **kwargs)
        scores = _grouped_scores(query, key, scaling, attention_mask)
        exact = torch.einsum("bgrc,bgcd->bgrd", torch.softmax(scores, dim=-1), value.float())
        exact_norm = exact.norm(dim=-1).clamp_min(1e-12)
        gen = ctl.generator(query.device)
        for m in ctl.oracle_variants:
            approx, info = decode_attend(scores, value, m, gen)
            err = (approx - exact).norm(dim=-1) / exact_norm
            cos = F.cosine_similarity(approx, exact, dim=-1)
            st = ctl.stats[m.label]
            _record(st, g, c, info)
            st.err_sum += float(err.sum())
            st.err_sq_sum += float((err * err).sum())
            st.cos_sum += float(cos.sum())
            st.err_n += err.numel()
            pl = st.per_layer_err.setdefault(layer, [0.0, 0])
            pl[0] += float(err.sum())
            pl[1] += err.numel()
        return out, None

    m = ctl.method
    st = ctl.stats[m.label]
    if m.decoder == "dense":
        _record(st, g, c, {"v_rows": torch.full((1,), c * g), "nnz": None})
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      scaling=scaling, dropout=dropout, **kwargs)
    scores = _grouped_scores(query, key, scaling, attention_mask)
    out, info = decode_attend(scores, value, m, ctl.generator(query.device))
    _record(st, g, c, info)
    out = out.reshape(b, h, 1, d).transpose(1, 2).contiguous().to(value.dtype)
    return out, None


BACKEND_NAME = "santa_sysround"


def register_backend():
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    AttentionInterface.register(BACKEND_NAME, sysround_attention_forward)
    AttentionMaskInterface.register(BACKEND_NAME, sdpa_mask)
