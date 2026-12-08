# santa-sysround: S²ANTA with systematic rounding

A copy of S²ANTA-sys in which systematic **sampling** is replaced by systematic
**rounding**. It runs on Llama-3.1-8B-Instruct with the full KV cache (no SnapKV).

## The method (one decode step, one query head, budget S)

```
s_i = q·k_i / sqrt(d)                       exact scores over every key
w_i = exp(s_i - max s),   Z = Σ w_i
x_i = w_i · S / Z                           Σ x_i = S
X_i = x_1 + … + x_i                         (X_0 = 0, X_C = S)
n_i = floor(X_i + u) - floor(X_{i-1} + u)   u ~ U[0,1)   (u = 0.5 for "-mid")
out = Σ_{n_i > 0} (n_i / S) · v_i           only the nonzero rows of V are read
```

Each `n_i` is `floor(x_i)` or `ceil(x_i)`. The counts sum to exactly S and
`E[n_i] = x_i`, so the output is unbiased. A row with softmax weight ≥ 1/S is
always read, and a lighter row is read with probability `x_i`. At most S rows
are nonzero.

**What to expect.** With offset `u`, systematic rounding gives the same
per-row counts as S²ANTA-sys sampling (thresholds `(j+u')/S` on the CDF)
with `u' = 1-u`. The two are the same estimator in distribution, and `-mid`
gives exactly the same counts in both. So `round128` should match `sys128`
within sampling noise. That match is the "performs as expected" check. The
rounding form makes the deterministic and stochastic rows explicit and needs
no searchsorted.

## Deterministic integer part + sampled tail (`strat`, `grp`)

Split `x_i = a_i + f_i` with `a_i = floor(x_i)` (always taken) and `f_i ∈ [0,1)`.
The tail budget `R = S − Σa_i = Σf_i` is an integer. Let `F` be the cumulative
sum of `f`. A tail scheme is unbiased iff `E[extra_i] = f_i`.

`round{S}` already has this form: `floor(A_i + F_i + u) = A_i + floor(F_i + u)`
for integer `A_i`, so systematic rounding of `x` is `a` plus systematic rounding
of `f`. The two new schemes change only how the tail is drawn.

- **Idea 1, as first proposed:** at each crossing, draw one row from the rows
  since the last crossing, in proportion to their fractions. This is
  **biased**: each set gets exactly one draw whatever its mass, and the row
  that straddles a crossing counts its whole fraction in only one set. In
  exact-expectation checks (`C=300`, `S=32`), `E[extra_i]` was off by up to
  0.25 and the output by 2–4%. Weighting by softmax of the fractions is worse:
  up to 0.85 off, and 6–14% on the output.
- **Idea 1, corrected (`strat{S}`):** the crossings `k − u` cut `[0, R)` into `R`
  unit windows (the head and tail windows join). Each window gets one draw at
  a uniform point inside it, so a straddling row is weighted by the part of
  its fraction that lies inside the window. This is exactly unbiased: it is
  stratified sampling of the tail.
- **Idea 2 (`grp{S}`, `grp{S}l{L}`, L=32 by default):** block masses
  `G_b = Σ_{i∈b} f_i ∈ [0, L)` get systematic rounding, giving `m_b` draws per
  block. Each block then takes `m_b` iid draws in proportion to its
  fractions. This is unbiased because `E[m_b] = G_b`, but only with draws in
  proportion to `f`; softmax of `f` is biased (same size as above). `L = 1` is
  exactly `round{S}`.

On CPU with random `V` (tests/test_backend.py), all three unbiased tails have
similar error. Systematic rounding is lowest, and `grp` rises above it as S
grows (iid draws inside a block are noisier than a systematic grid).
Real-attention numbers come from `k8s/job-sysround-tail-oracle-ruler4k.yaml`.

## Files

| file | role |
|---|---|
| `sysround_backend.py` | HF attention backend. Prefill is exact SDPA. Decode runs `full`, `round{S}[-mid]` (this method), `sys{S}[-mid]` (searchsorted reference), `strat{S}` or `grp{S}[l{L}]` (floor + tail). It counts K rows, V rows (union over the GQA group), nonzero rows per query head, and "deterministic" rows (x_i ≥ 1). |
| `run_sysround.py` | RULER runner. `e2e` uses a shared exact prefill, then each method decodes its own copy of the cache. `oracle` follows the dense trajectory and measures the per-step error of each variant. |
| `validate_sysround.py` | GPU gate on the 8B model: manual loop == `generate`; oracle errors (full ≈ 0, round falls with S, round ≈ sys, round-mid == sys-mid); passkey. |
| `tests/test_backend.py` | CPU test, also run at the start of every job by `setup_env.sh`. Checks: integer counts, Σ = S, floor/ceil, round(u) == sys(1−u) draw by draw, unbiasedness, error vs S. |
| `ruler_metrics.py` | RULER substring scoring (copied from hybridKV). |
| `setup_env.sh` | venv in `/tmp`; prints the GPU; runs the CPU test. |
| `k8s/` | Finite Jobs: validate, RULER e2e, oracle sweep, results export. |
| `scripts/fetch-results.bat` | Pulls results to `.\results\sysround` through the export Job's log. |

Data: `/shared/ruler/data/4096_100` on PVC `kevin-ruler-shared` (made by
adaptive-SANTA). Results: `/shared/ruler/results/sysround/`.

## Running

The Jobs clone `https://github.com/kevincallahan-coray/santa-sysround.git`
(`main`), so push before launching. Every Job is finite. Wait with
`kubectl wait`, never `sleep`.

```bat
kubectl apply -f k8s\job-sysround-validate.yaml
kubectl wait --for=condition=complete job/sysround-validate --timeout=60m
kubectl logs job/sysround-validate
```
Continue only on `SYSROUND VALIDATION: PASS`.

```bat
kubectl apply -f k8s\job-sysround-ruler4k.yaml
kubectl apply -f k8s\job-sysround-oracle-ruler4k.yaml
scripts\fetch-results.bat
```

The RULER job runs `full,round128,sys128` on 100 examples × 4 tasks.
Anchors from adaptive-SANTA on the same data:

| | fwe | niah_multivalue | qa_1 |
|---|---|---|---|
| dense | 84.67 | 100 | 90 |
| sys128 (fixed) | 83.67 | 100 | 90 |

`full` must reproduce the dense row. `round128` should sit near `sys128`.

**S sweep later:** change `METHODS` (for example `round16,round32,…,round512`),
`RUN_NAME` and `metadata.name` in `job-sysround-ruler4k.yaml`.

## Notes

- Batch size 1, Python decode loop. The job measures accuracy and rows read, not latency.
- Sampling is done in fp32 on bf16 K/V. The output is cast back to bf16.
- `V_frac_of_full` = V rows read / context length, per KV head per step.
