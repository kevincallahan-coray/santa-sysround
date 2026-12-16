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
    grp{S}[l{L}]    floor(x) + systematic rounding over blocks of L fractions,
                    then iid draws inside each block (L defaults to 32); unbiased
    grpnr{S}[l{L}]  same, but the m_b draws inside a block are WITHOUT
                    replacement (hardware-friendly; biased, see group_nr_counts)
    lane{S}l{L}[-mid]  L parallel systematic roundings, lane j over rows j, j+L,
                    j+2L, ... with its own offset; total count is random (not
                    exactly S) but the output still divides by S; unbiased
    lanen{S}l{L}[-mid] same counts as lane, but the output divides by the
                    realized total sum(n) so the weights sum to 1 (ratio
                    estimator: slightly biased); a draw with total 0 falls back
                    to the highest-scoring row
    near{S}         deterministic nearest rounding, no sampling:
                    n_i = floor(S * p_i + 1/2); output divides by S.  Rows with
                    S * p_i < 1/2 are dropped, so the tail mass is lost (biased)
                    and a step with every n_i = 0 returns a zero vector
    nearn{S}        same counts, output divides by the realized total sum(n)
                    so the weights sum to 1; total 0 falls back to the
                    highest-scoring row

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
    decoder: str                # dense | sys | round | grp | grpnr | lane | lanen | near | nearn
    s: int | None = None
    offset: str = "random"      # random | midpoint
    group: int | None = None    # grp/grpnr: block size L; lane: number of lanes L


def parse_method(text: str) -> Method:
    """`full`, `sys128[-mid]`, `round128[-mid]`, `grp128` (L=32), `grp128l16`, `grpnr128[l16]`."""
    label = text.strip().lower()
    if label in ("full", "dense"):
        return Method("full", "dense")
    offset = "random"
    body = label
    if body.endswith("-mid"):
        body, offset = body[:-4], "midpoint"
    if offset == "random" and body.startswith("grp"):
        dec = "grpnr" if body.startswith("grpnr") else "grp"
        s_txt, sep, l_txt = body[len(dec):].partition("l")
        if s_txt.isdigit() and (l_txt.isdigit() if sep else True) and int(s_txt) >= 1:
            group = int(l_txt) if l_txt else 32
            if group < 1:
                raise ValueError(f"L must be >= 1 in {text!r}")
            return Method(label, dec, int(s_txt), "random", group)
        raise ValueError(f"bad method {text!r}")
    if body.startswith("lane"):
        dec = "lanen" if body.startswith("lanen") else "lane"
        s_txt, sep, l_txt = body[len(dec):].partition("l")
        if s_txt.isdigit() and sep and l_txt.isdigit() and int(s_txt) >= 1 and int(l_txt) >= 1:
            return Method(label, dec, int(s_txt), offset, int(l_txt))
        raise ValueError(f"bad method {text!r} (lane needs S and L: lane16l32)")
    if body.startswith("near") and offset == "random":
        dec = "nearn" if body.startswith("nearn") else "near"
        s_txt = body[len(dec):]
        if s_txt.isdigit() and int(s_txt) >= 1:
            return Method(label, dec, int(s_txt))
        raise ValueError(f"bad method {text!r} (near needs S: near16, nearn16)")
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
    meanK_err_sum: float = 0.0  # error of the average of K independent draws (oracle repeats)
    meanK_n: int = 0
    per_layer_err: dict = field(default_factory=dict)

    def as_dict(self):
        self.k_rows, self.v_rows = int(self.k_rows), int(self.v_rows)
        self.nnz, self.det_rows = int(self.nnz), int(self.det_rows)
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
        if self.meanK_n:
            # Unbiased decoders: about rel_err_mean / sqrt(K).  A biased decoder
            # levels off above that; the excess estimates its bias.
            out["rel_err_of_meanK"] = self.meanK_err_sum / self.meanK_n
        return out


class Controller:
    def __init__(self):
        self.seed = 0
        self.method = parse_method("full")
        self.oracle_variants: list[Method] | None = None
        self.oracle_repeats = 1     # K independent draws per variant per oracle step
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


# --- deterministic integer part + sampled tail ------------------------------
#
# x_i = S*p_i is split into a_i = floor(x_i), always taken (weight a_i/S), and a
# fraction f_i in [0,1).  The tail budget R = S - sum a_i = sum f_i is an integer.
# Write F for the cumulative sum of f (F_C = R).  A tail scheme must give extra
# counts e_i with E[e_i] = f_i for the output to stay unbiased.
#
# Note: systematic rounding of x (round{S}) is already "a + systematic rounding
# of f", because floor(A_i + F_i + u) = A_i + floor(F_i + u) for integer A_i.
# The schemes below change only how the tail is drawn.

def _split(scores: torch.Tensor, s: int):
    w = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    x = w * (float(s) / w.sum(dim=-1, keepdim=True))
    a = torch.floor(x)
    f = (x - a).clamp_min(0.0)
    R = (float(s) - a.sum(dim=-1, keepdim=True)).clamp_min(0.0)       # exact integer
    F = f.cumsum(dim=-1)
    F = F * (R / F[..., -1:].clamp_min(1e-30))                         # pin F_C to R
    F[..., -1:] = R
    return a, F, R


def _block_counts(F: torch.Tensor, L: int, u: torch.Tensor):
    """Systematic rounding of block masses.  Returns (m [...,nb], g_start, g_end)."""
    c = F.shape[-1]
    nb = -(-c // L)
    ends = (torch.arange(1, nb + 1, device=F.device) * L - 1).clamp_max(c - 1)
    g_end = F.index_select(-1, ends)                                   # [..., nb]
    g_start = torch.cat([torch.zeros_like(g_end[..., :1]), g_end[..., :-1]], dim=-1)
    hi = torch.floor(g_end + u)
    m = hi - torch.cat([torch.floor(u).expand_as(hi[..., :1]), hi[..., :-1]], dim=-1)
    return m, g_start, g_end


def group_counts(scores: torch.Tensor, s: int, L: int, u: torch.Tensor, gen) -> torch.Tensor:
    """Idea 2: blocks of L consecutive fractions.

    Block mass G_b = sum of f over the block, in [0, L).  Systematic rounding
    of G with offset u gives m_b in {floor(G_b), ceil(G_b)}, sum m_b = R, and
    E[m_b] = G_b.  Each block then takes m_b independent draws in proportion
    to its fractions (a uniform point in the block's segment of F), so
    E[e_i] = G_b * f_i / G_b = f_i.  L = 1 reduces to round{S} exactly.
    """
    a, F, R = _split(scores, s)
    c = scores.shape[-1]
    nb = -(-c // L)
    m, g_start, g_end = _block_counts(F, L, u)
    cm = m.cumsum(dim=-1)                                              # last == R
    kmax = min(s, c)
    j = torch.arange(kmax, device=scores.device, dtype=torch.float32)
    j = j.expand(scores.shape[:-1] + (kmax,)).contiguous()
    blk = torch.searchsorted(cm.contiguous(), j, right=True).clamp_max(nb - 1)   # slot -> block
    v = torch.rand(j.shape, device=scores.device, generator=gen)
    lo_, hi_ = g_start.gather(-1, blk), g_end.gather(-1, blk)
    t = lo_ + v * (hi_ - lo_)
    idx = torch.searchsorted(F.contiguous(), t.contiguous(), right=True)
    first = blk * L
    idx = torch.minimum(torch.maximum(idx, first), (first + L - 1).clamp_max(c - 1))
    e = torch.zeros_like(a)
    e.scatter_add_(-1, idx, (j < R).float())
    return a + e


def group_nr_counts(scores: torch.Tensor, s: int, L: int, u: torch.Tensor, gen) -> torch.Tensor:
    """Idea 2 without replacement (hardware-friendly variant).

    Block counts m_b exactly as in group_counts.  Inside a block, m_b DISTINCT
    rows are drawn by successive sampling in proportion to f (Gumbel-top-k on
    log f), and each selected row gets weight 1/S.  m_b <= ceil(G_b) <= number
    of nonzero fractions in the block, so the draw is always possible.

    Biased: the inclusion probability pi_i of successive sampling is not
    m_b f_i / G_b.  It flattens the weights (large fractions under-included,
    small ones over-included).  The bias vanishes for L = 1 (= round{S}) and
    when m_b <= 1 (a single draw is exactly proportional).
    """
    a, F, R = _split(scores, s)
    c = scores.shape[-1]
    nb = -(-c // L)
    f = torch.diff(F, dim=-1, prepend=torch.zeros_like(F[..., :1])).clamp_min(0.0)
    m, _, _ = _block_counts(F, L, u)
    fb = F.new_zeros(f.shape[:-1] + (nb * L,))
    fb[..., :c] = f
    fb = fb.view(f.shape[:-1] + (nb, L))
    g = -torch.log(-torch.log(torch.rand(fb.shape, device=f.device, generator=gen).clamp(1e-12, 1 - 1e-7)))
    keys = torch.where(fb > 0, torch.log(fb.clamp_min(1e-30)) + g, torch.full_like(fb, float("-inf")))
    rank = keys.argsort(dim=-1, descending=True).argsort(dim=-1)            # 0 = best key
    sel = (rank < m.unsqueeze(-1)) & (fb > 0)
    e = sel.float().view(f.shape[:-1] + (nb * L,))[..., :c]
    return a + e


def lane_counts(scores: torch.Tensor, s: int, L: int, u: torch.Tensor) -> torch.Tensor:
    """L parallel systematic roundings of x = S * softmax(scores).

    Lane j holds rows j, j+L, j+2L, ...  Each lane runs its own systematic
    rounding (cumulative sum of x along the lane, offset u_j):
        n_i = floor(X_i + u_j) - floor(X_{i-L} + u_j).
    So E[n_i] = x_i (unbiased with the 1/S weight) and each lane's total is
    floor or ceil of its mass, but the overall total is random: between
    S - (L-1) and S + (L-1), mean S.  L = 1 is round{S}; L >= C rounds every
    row independently.

    scores fp32 [..., C]; u [..., L] in [0, 1).  Returns float counts [..., C].
    """
    c = scores.shape[-1]
    w = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    x = w * (float(s) / w.sum(dim=-1, keepdim=True))
    nb = -(-c // L)
    xp = x.new_zeros(x.shape[:-1] + (nb * L,))
    xp[..., :c] = x
    X = xp.view(x.shape[:-1] + (nb, L)).cumsum(dim=-2)                # per-lane running sum
    uu = u.unsqueeze(-2)                                               # [..., 1, L]
    hi = torch.floor(X + uu)
    lo = torch.cat([torch.floor(uu), hi[..., :-1, :]], dim=-2)
    n = (hi - lo).clamp_min(0.0)
    return n.reshape(x.shape[:-1] + (nb * L,))[..., :c]


def nearest_counts(scores: torch.Tensor, s: int) -> torch.Tensor:
    """Deterministic nearest rounding of x = S * softmax(scores): n_i = floor(x_i + 1/2).

    No randomness.  Each nonzero row has x_i >= 1/2, so at most 2S rows are
    nonzero and the total is between 0 and 2S.  Biased: rows with x_i < 1/2
    get nothing.
    """
    w = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    x = w * (float(s) / w.sum(dim=-1, keepdim=True))
    return torch.floor(x + 0.5)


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

    u = None if m.decoder in ("near", "nearn") else _offset((b, g, r, 1), m, scores.device, gen)
    if m.decoder in ("near", "nearn"):
        n = nearest_counts(scores, m.s)
        if m.decoder == "nearn":
            empty = (n.sum(dim=-1, keepdim=True) == 0).float()
            top = F.one_hot(scores.argmax(dim=-1), c).float()
            n = n + empty * top
    elif m.decoder == "round":
        n = sysround_counts(scores, m.s, u)
    elif m.decoder == "sys":
        n = syssample_counts(scores, m.s, u)
    elif m.decoder == "grp":
        n = group_counts(scores, m.s, m.group, u, gen)
    elif m.decoder == "grpnr":
        n = group_nr_counts(scores, m.s, m.group, u, gen)
    elif m.decoder in ("lane", "lanen"):
        n = lane_counts(scores, m.s, m.group, _offset((b, g, r, m.group), m, scores.device, gen))
        if m.decoder == "lanen":
            # total 0 is possible when S < L: read the top-scoring row instead
            empty = (n.sum(dim=-1, keepdim=True) == 0).float()
            top = F.one_hot(scores.argmax(dim=-1), c).float()
            n = n + empty * top
    else:
        raise ValueError(m.decoder)

    # Read only the nonzero rows: at most min(S, C) of them per query head
    # (lane: the total can reach S + L - 1; near: up to 2S rows have x >= 1/2).
    lane = m.decoder in ("lane", "lanen")
    if m.decoder in ("near", "nearn"):
        k = min(2 * m.s, c)
    else:
        k = min(m.s + (m.group - 1 if lane else 0), c)
    cnt, idx = n.topk(k, dim=-1)                                   # zeros sort last
    rows = torch.gather(vf.unsqueeze(2).expand(b, g, r, c, d), 3,
                        idx.unsqueeze(-1).expand(b, g, r, k, d))  # [B,G,R,k,D]
    denom = cnt.sum(dim=-1, keepdim=True) if m.decoder in ("lanen", "nearn") else float(m.s)
    out = torch.einsum("bgrk,bgrkd->bgrd", cnt / denom, rows)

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


def _real_keys(attention_mask, b, c):
    """Number of real (unpadded) keys summed over the batch: a device tensor when
    a padding mask is present (no sync), else the python int b * c."""
    if attention_mask is None:
        return b * c
    mk = attention_mask[..., -1, :]
    if mk.dtype == torch.bool:
        return mk.reshape(b, -1).sum()
    return (mk.reshape(b, -1) == 0).sum()


def _record(st: Stats, g, c, info, b=1):
    """c: real keys summed over the batch (int or device tensor); b: batch rows.
    Row counts stay as device tensors (no GPU->CPU sync per layer); as_dict converts."""
    st.events += g * b
    st.k_rows = st.k_rows + c * g
    v = info["v_rows"]
    st.v_rows = st.v_rows + (v.sum() if torch.is_tensor(v) else v)
    if info["nnz"] is not None:
        st.qhead_events += info["nnz"].numel()
        st.nnz = st.nnz + info["nnz"].sum()
        st.det_rows = st.det_rows + info["det"].sum()


def sysround_attention_forward(module, query, key, value, attention_mask, scaling,
                               dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    ctl = CONTROLLER
    # Prefill is always exact.
    if query.shape[-2] != 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      scaling=scaling, dropout=dropout, **kwargs)
    # Batched decode: rows are independent; left padding is masked to -inf, so
    # padded keys get zero mass and zero samples.  Stats count only real keys.
    layer = int(getattr(module, "layer_idx", -1))
    b, h, _, d = query.shape
    g = key.shape[1]
    c = key.shape[-2]
    creal = _real_keys(attention_mask, b, c)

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
            _record(st, g, creal, info, b)
            st.err_sum += float(err.sum())
            st.err_sq_sum += float((err * err).sum())
            st.cos_sum += float(cos.sum())
            st.err_n += err.numel()
            if ctl.oracle_repeats > 1 and m.decoder != "dense":
                acc = approx.clone()
                for _ in range(ctl.oracle_repeats - 1):
                    acc += decode_attend(scores, value, m, gen)[0]
                errk = (acc / ctl.oracle_repeats - exact).norm(dim=-1) / exact_norm
                st.meanK_err_sum += float(errk.sum())
                st.meanK_n += errk.numel()
            pl = st.per_layer_err.setdefault(layer, [0.0, 0])
            pl[0] += float(err.sum())
            pl[1] += err.numel()
        return out, None

    m = ctl.method
    st = ctl.stats[m.label]
    if m.decoder == "dense":
        _record(st, g, creal, {"v_rows": creal * g, "nnz": None}, b)
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      scaling=scaling, dropout=dropout, **kwargs)
    scores = _grouped_scores(query, key, scaling, attention_mask)
    out, info = decode_attend(scores, value, m, ctl.generator(query.device))
    _record(st, g, creal, info, b)
    out = out.reshape(b, h, 1, d).transpose(1, 2).contiguous().to(value.dtype)
    return out, None


BACKEND_NAME = "santa_sysround"


def register_backend():
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    AttentionInterface.register(BACKEND_NAME, sysround_attention_forward)
    AttentionMaskInterface.register(BACKEND_NAME, sdpa_mask)
