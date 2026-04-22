# CLAUDE.md — Atom Interferometer Noise Analysis

## Project overview

Python package (`ai_noise_analysis`) that separates phase noise from detection
noise in atom interferometer fringe scan data.  The CLI entry point is
`analyze.py`.

## Quick start

```bash
pip install -r requirements.txt
python analyze.py dataAnalysis.txt --stride 8 --output results/ --fmt pdf
```

## Package layout

```
ai_noise_analysis/
    __init__.py   — public API: Analysis, load_data, fit_scans, extract_noise
    loader.py     — parse two-column data files, auto-detect stride
    fitting.py    — per-scan sinusoidal least-squares fit → FringeParams
    noise.py      — two-stage noise separation → NoiseResult
    plots.py      — all diagnostic figures (matplotlib, Agg backend)
    analysis.py   — Analysis class: load → fit → noise → plots/CSV pipeline
analyze.py        — argparse CLI wrapper
noise_sources.md  — physics derivation notes
```

## Physics model

```
P[k,i] = A + B·cos(φ_k + φ_AI + Δ_i + δ_k) + ε_k

φ_k  : scanned phase (controlled, repeats every `stride` shots)
φ_AI : mean interferometer phase
Δ_i  : inter-scan drift  (slow, constant within one scan)
δ_k  : intra-scan phase noise  (fast, independent per shot)
ε_k  : detection noise  (see detection noise model below)
```

Per-step population variance across M scans:

```
Var_i(P[k]) = B²·σ_shot²·sin²(φ_k+φ_AI)  +  α·P̄_k(1−P̄_k)  +  ε·P̄_k²  +  σ_tech²
              ─────────────────────────────   ─────────────────   ────────   ─────────
                   phase noise (σ_shot²)         QPN + PSN        residual   tech floor
                                                                   P² noise
```

## Detection noise model

For normalised (dual-port) detection the variance decomposes as:

```
σ_det²(P) = α·P(1−P)  +  ε·P²  +  σ_tech²
```

| Term | Source | After normalisation |
|---|---|---|
| α·P(1−P) | QPN + photon shot noise | Survives; α ≈ 1/N_eff |
| ε·P² | Residual laser/prep noise | Cancelled if normalisation is ideal (ε = 0); non-zero from port gain imbalance, differential background, or cloud motion between exposures |
| σ_tech² | Readout, ADC, background | Always survives |

**Sign note:** QPN expands as α·P(1−P) = αP − αP², so the P² coefficient of
QPN is *negative*.  The (α, ε) parameterisation keeps all fit coefficients
non-negative: ε captures only *additional* P² variance beyond QPN.  This is
why a generic polynomial fit with non-negativity on all coefficients would be
wrong — it would prevent α from contributing its negative P² part.

## Noise separation algorithm

### Stage 1 — 4-parameter non-negative least squares (NNLS)

Fit all `stride` per-step variances simultaneously:

```
var[k] = c1·sin²_k + c2·qpn_k + c3·P̄_k² + c4
  c1 = B²·σ_shot²   (phase noise)          ≥ 0
  c2 = α            (QPN + PSN)            ≥ 0
  c3 = ε            (residual P² noise)    ≥ 0
  c4 = σ_tech²      (constant floor)       ≥ 0
```

Solved with `scipy.optimize.nnls`.  All four parameters are physically
non-negative; no clamping is needed.

Preferred over the naïve two-step approach (fit detection noise from extrema
first) because the extrema-only system is near-singular when phase noise
dominates (variance at fringe top ≈ variance at fringe bottom).

**Degeneracy caveat:** when A ≈ 0.5, `qpn_k` and `P̄_k²` share nearly the
same Fourier components (both have cos(θ) and cos(2θ) harmonics of similar
amplitude), making them near-collinear.  The design-matrix condition number is
reported; values > 100 indicate α and ε cannot be reliably separated.  In
practice, with only `stride` data points and A ≈ 0.5, the condition number is
typically in the thousands — the total detection noise σ_det is reliable but
the individual α / ε split is not.  An independent calibration (e.g. measuring
variance with the interferometer off) is needed to separate them cleanly.

### Stage 2+3 — phase noise decomposition

```
σ_scan  = std(φ̂_AI[i])                    inter-scan drift
σ_shot  = √(c1) / B                        per-shot total  (from Stage 1)
σ_intra = √max(σ_shot² − σ_scan², 0)       intra-scan estimate
```

### Detection-limited criterion

```
is_detection_limited = (σ_shot ≤ σ_slope)
  σ_slope = σ_det / B   (single-shot detection phase floor)
```

**Do not** use `σ_scan` for this comparison — it captures only inter-scan
drift; intra-scan noise (σ_intra) has already averaged out of the fitted phase
and would be invisible, causing a false "detection limited" conclusion.

## Key quantities in NoiseResult

| Field | Meaning |
|---|---|
| `detection.alpha` | QPN+PSN coefficient α ≈ 1/N_eff [pop²] |
| `detection.epsilon` | Residual P² noise ε [pop²]; 0 = ideal normalisation |
| `detection.sigma_tech` | Constant technical noise floor [pop. units] |
| `detection.sigma_at_mean_pop` | √(α·Ā(1−Ā)+ε·Ā²+σ_tech²) — total σ_det |
| `detection.sigma_slope` | σ_det/B — single-shot phase floor [rad] |
| `detection.sigma_fit` | σ_det/(B·√(n/2)) — fitted-scan detection floor [rad] |
| `detection.cond_num` | Condition number of 4-parameter design matrix |
| `phase.sigma_scan` | std(φ̂_AI) — inter-scan phase noise [rad] |
| `phase.sigma_shot` | Per-shot total phase noise √(σ_Δ²+σ_δ²) [rad] |
| `phase.sigma_intra` | Estimated intra-scan phase noise [rad] |

`sigma_fit` is the theoretical lower bound on `sigma_scan` if detection noise
were the only noise source.  It is NOT a measurement of phase noise.

## Fit residuals warning

The per-scan sinusoid fit residuals (`detection.all_residuals`) contain both
detection noise ε_k **and** intra-scan phase noise δ_k projected onto the
fringe slope.  Do not use them as a standalone estimate of σ_det.

## Data file format

Plain two-column whitespace-separated text, one measurement per line.  Last
two numbers on each line are taken as (phase [rad], population).  Leading
integer index (with or without `→`) is handled automatically.

Stride auto-detection tries in order: period matching → unique-value count →
autocorrelation peak (up to stride = 256).  Override with `--stride N` if
auto-detection fails.

## Dependencies

```
numpy >= 1.24
scipy >= 1.10
matplotlib >= 3.7
```
