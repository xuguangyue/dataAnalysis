"""
noise.py — Two-stage phase noise / detection noise separation.

Physical model
--------------
Each measured population for shot k in scan i is:

    P[k,i] = A + B·cos(φ_k + φ_AI + Δ_i + δ_k) + ε_k

    φ_k   : scanned phase (controlled)
    φ_AI  : mean interferometer phase
    Δ_i   : inter-scan phase drift  (slow, constant within one scan)
    δ_k   : intra-scan phase noise  (fast, independent per shot)
    ε_k   : detection noise

For small noise the variance of P[k, i] across M scans is:

    Var_i(P[k]) = B²·sin²(φ_k+φ_AI)·σ_shot²  +  α·P̄_k(1-P̄_k)  +  σ_tech²
                  ─────────────────────────────   ─────────────────   ─────────
                     phase noise (σ_shot²=σ_Δ²+σ_δ²)   QPN+PSN        tech floor

With normalised dual-port detection the laser-intensity and atom-number
preparation noise cancel, leaving only the QPN+PSN term α·P(1-P).

Separation strategy
-------------------
A single simultaneous 3-parameter ordinary least-squares fit is applied to
the n per-step variance values:

    var[k] = c₁·sin²(φ_k+φ_AI) + c₂·P̄_k(1−P̄_k) + c₃

    c₁ = B²·σ_shot²   (phase noise contribution)
    c₂ = α            (QPN+PSN coefficient)
    c₃ = σ_tech²      (constant technical floor)

This is preferred over the naïve two-step approach (fit detection noise from
extrema first, then phase noise from residuals) because:

  • When phase noise dominates, the extrema variance is small and nearly
    equal at fringe top and bottom — the 2D detection noise sub-problem
    (fitting α and σ_tech from just those two points) is near-singular.
  • A simultaneous fit leverages all n points and exploits the DIFFERENT
    functional forms of the three terms (sin², P(1-P), constant).

Degeneracy note: sin²(θ) and P̄(1-P̄) both have cos(2θ) components.
They are separable only if A ≠ 0.5 (the cos(θ) term in P(1-P) is unique
to QPN; see noise_sources.md §5).  The condition number of the design
matrix is reported to flag near-degenerate cases.

Stage 2 — Decompose into inter-scan and intra-scan components.
          σ_scan = std(φ̂_AI[i])             ← scan-level (primarily Δ_i)
          σ_shot  from the simultaneous fit  ← total per-shot (Δ_i + δ_k)
          σ_intra = √max(σ_shot²−σ_scan²,0)  ← estimated intra-scan
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.signal import welch


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DetectionNoiseStats:
    """Detection noise parameters from Stage 1.

    With normalised detection the full model is:
        σ_det²(P) = α·P(1−P) + ε·P² + σ_tech²

        α   : QPN + PSN coefficient — always ≥ 0
        ε   : residual P² noise from imperfect normalisation — ≥ 0
        σ_tech² : constant technical floor — ≥ 0

    Note on signs: QPN expands as α·P(1−P) = α·P − α·P², so the P²
    coefficient of QPN is *negative*.  Using the (α, ε) parameterisation
    keeps all fit coefficients non-negative (NNLS).
    """

    alpha: float
    """QPN + photon-shot-noise coefficient α ≈ 1/N_eff  [pop² units].
    From the 4-parameter NNLS fit."""

    epsilon: float
    """Residual P² noise coefficient ε  [pop² units].
    Non-zero when normalisation is imperfect (port gain imbalance,
    differential background, cloud motion between exposures, etc.).
    Zero indicates ideal dual-port normalisation."""

    sigma_tech: float
    """Constant technical noise floor σ_tech  [pop. units].
    Readout noise, background subtraction, ADC noise, etc."""

    sigma_at_mean_pop: float
    """Total detection noise at the mean population Ā:
    √(α·Ā(1-Ā) + ε·Ā² + σ_tech²)  [pop. units]."""

    cond_num: float
    """Condition number of the 4-parameter design matrix [sin², P(1-P), P², 1].
    Large values (> ~100) flag near-degeneracy (A ≈ 0.5 or low contrast)."""

    sigma_slope: float
    """Single-point phase sensitivity σ_det(Ā)/B  [rad].
    Phase uncertainty from one population measurement at max fringe slope."""

    sigma_fit: float
    """Detection-noise-limited phase floor per fitted scan
    σ_det(Ā)/(B·√(n/2))  [rad].  Compare with σ_scan to judge whether
    the system is detection-noise limited."""

    # --- Stage 1 diagnostics ---
    var_per_step: np.ndarray
    """Measured Var_i(P[k]) at each of the n phase steps."""

    det_var_model: np.ndarray
    """Modelled detection variance α·P̄_k(1-P̄_k) + ε·P̄_k² + σ_tech² per step."""

    mean_pop_per_step: np.ndarray
    """Mean population P̄_k at each phase step."""

    sin2_per_step: np.ndarray
    """sin²(φ_k + φ_AI) at each phase step (used for Stage 2)."""

    stage1_weights: np.ndarray
    """cos⁴(φ_k+φ_AI) weights used in the Stage 1 weighted fit."""

    # --- Raw fit residuals (for distribution diagnostics only) ---
    all_residuals: np.ndarray
    """Pooled per-scan fit residuals.
    WARNING: these contain both ε_k (detection) and δ_k (intra-scan phase
    noise) projected onto the fringe slope.  Do NOT use as a standalone
    estimate of σ_det."""

    normality_pvalue: float
    """Shapiro-Wilk p-value on a sub-sample of all_residuals."""

    skewness: float
    excess_kurtosis: float

    # backward-compatible alias
    @property
    def sigma(self) -> float:
        return self.sigma_at_mean_pop

    @property
    def sigma_in_phase(self) -> float:
        return self.sigma_fit


@dataclass
class PhaseNoiseStats:
    """Phase noise parameters from Stages 2 and 3."""

    phases: np.ndarray
    """Fitted interferometer phase φ̂_AI for each scan cycle  [rad]."""

    mean: float
    """Mean interferometer phase  [rad]."""

    sigma_scan: float
    """Scan-level total phase noise = std(φ̂_AI)  [rad].
    Dominated by inter-scan drift Δ_i; intra-scan δ_k only partially
    survives the per-scan fit."""

    sigma_shot: float
    """Per-shot total phase noise from the Stage 2 variance fit  [rad].
    σ_shot = √(σ_Δ² + σ_δ²) captures both inter- and intra-scan noise."""

    sigma_intra: float
    """Estimated intra-scan phase noise  [rad].
    σ_intra = √max(σ_shot² − σ_scan², 0).
    Valid when δ_k is white (uncorrelated within a scan)."""

    intrinsic_std: float
    """σ_scan after subtracting the detection-noise floor in quadrature  [rad].
    = √max(σ_scan² − σ_fit², 0)."""

    # --- Stage 2 diagnostics ---
    phase_var_per_step: np.ndarray
    """Var[k] − det_var_model[k] per step (should be ≥ 0 at mid-fringe)."""

    phase_var_model: np.ndarray
    """B²·σ_shot²·sin²(φ_k+φ_AI) model per step."""

    # --- Distribution of fitted phases ---
    normality_pvalue: float
    skewness: float
    excess_kurtosis: float

    # --- Spectral characterisation of σ_scan time series ---
    psd_freqs: np.ndarray
    psd_values: np.ndarray
    allan_taus: np.ndarray
    allan_dev: np.ndarray

    # backward-compatible alias
    @property
    def std(self) -> float:
        return self.sigma_scan


@dataclass
class NoiseResult:
    """Top-level container for the complete two-stage noise analysis."""

    n_scans: int
    stride: int
    mean_contrast: float
    std_contrast: float
    mean_amplitude: float   # B̄

    detection: DetectionNoiseStats
    phase: PhaseNoiseStats

    snr: float
    """SNR = B̄ / σ_det(Ā)."""

    is_detection_limited: bool
    """True when σ_shot ≤ σ_slope (per-shot phase noise ≤ single-shot detection floor).
    Uses σ_shot (not σ_scan) because σ_scan captures only inter-scan drift; intra-scan
    noise that dominates σ_shot has already averaged out of the per-scan fitted phase."""

    def summary(self) -> str:
        d, p = self.detection, self.phase
        lines = [
            "=" * 66,
            "  Atom Interferometer — Two-Stage Noise Analysis Summary",
            "=" * 66,
            f"  Scan cycles           : {self.n_scans}",
            f"  Phase points / cycle  : {self.stride}",
            f"  Mean contrast         : {self.mean_contrast:.4f}  ±  {self.std_contrast:.4f}",
            f"  Mean half-amplitude B : {self.mean_amplitude:.6f}  [pop. units]",
            f"  SNR  B̄/σ_det          : {self.snr:.1f}",
            "",
            "  ── Stage 1: 4-parameter NNLS fit ────────────────────────────",
            f"  α  (QPN+PSN coeff.)   : {d.alpha:.6f}  [pop²]",
            f"  ε  (residual P² noise): {d.epsilon:.6f}  [pop²]"
            f"{'  ← imperfect normalisation' if d.epsilon > d.alpha * 0.05 else ''}",
            f"  σ_tech  (const. floor): {d.sigma_tech:.6f}  [pop. units]",
            f"  σ_det @ mean pop.     : {d.sigma_at_mean_pop:.6f}  [pop. units]",
            f"  σ_φ  single-point     : {d.sigma_slope*1e3:.3f}  mrad   (= σ_det/B)",
            f"  σ_φ  fitted-scan floor: {d.sigma_fit*1e3:.3f}  mrad   (= σ_det/(B√(n/2)))",
            f"  Design matrix cond.   : {d.cond_num:.1f}  "
            f"{'[OK]' if d.cond_num < 100 else '[WARNING: near-degenerate fit]'}",
            f"  Residual normality p  : {d.normality_pvalue:.4f}  "
            f"[WARNING: residuals contain δ_k]",
            "",
            "  ── Stage 2+3: Phase noise ───────────────────────────────────",
            f"  Mean phase  φ_AI      : {p.mean:.6f}  rad",
            f"  σ_scan  (inter-scan)  : {p.sigma_scan*1e3:.3f}  mrad   std(φ̂_AI)",
            f"  σ_shot  (per-shot)    : {p.sigma_shot*1e3:.3f}  mrad   √(σ_Δ²+σ_δ²)",
            f"  σ_intra (intra-scan)  : {p.sigma_intra*1e3:.3f}  mrad   √max(shot²−scan²,0)",
            f"  σ_intrinsic           : {p.intrinsic_std*1e3:.3f}  mrad   √max(scan²−fit²,0)",
            f"  Phase normality p     : {p.normality_pvalue:.4f}",
            f"  Skewness / ex.kurt.  : {p.skewness:.3f}  /  {p.excess_kurtosis:.3f}",
            "",
            f"  Detection limited?    : "
            f"{'YES  (σ_shot ≤ σ_slope)' if self.is_detection_limited else 'NO   (σ_shot > σ_slope, phase noise dominates)'}",
            "=" * 66,
        ]
        return "\n".join(lines)

    def print_summary(self) -> None:
        print(self.summary())


# ---------------------------------------------------------------------------
# Main extraction function
# ---------------------------------------------------------------------------

def extract_noise(
    fit_results: list,
    phases: np.ndarray,
    populations: np.ndarray,
    stride: int,
) -> NoiseResult:
    """Run the two-stage noise separation.

    Parameters
    ----------
    fit_results : list of FringeParams
        Per-scan fit results from fitting.fit_scans().
    phases : ndarray, shape (N,)
        Full phase column from the data file.
    populations : ndarray, shape (N,)
        Full population column.
    stride : int
        Phase points per scan cycle.

    Returns
    -------
    NoiseResult
    """
    from .fitting import phases_array, amplitudes_array, residuals_matrix

    n_scans = len(fit_results)
    n_pts   = stride

    phi_series = phases_array(fit_results)          # (n_scans,)
    B_series   = amplitudes_array(fit_results)      # (n_scans,)
    res_matrix = residuals_matrix(fit_results)      # (n_scans, n_pts)
    contrasts  = np.array([fp.contrast for fp in fit_results])
    B_mean     = float(np.mean(B_series))

    # Reshape raw data into (n_scans, n_pts)
    P_mat     = populations[: n_scans * n_pts].reshape(n_scans, n_pts)
    phi_steps = phases[:n_pts]                      # phase values for one cycle

    phi_AI_mean = float(np.mean(phi_series))
    theta_k     = phi_steps + phi_AI_mean           # φ_k + φ_AI  shape (n_pts,)
    sin2_k      = np.sin(theta_k) ** 2              # shape (n_pts,)
    cos4_k      = np.cos(theta_k) ** 4              # Stage 1 weights

    # Per-step statistics across all scans
    P_mean_k = np.mean(P_mat, axis=0)              # (n_pts,) mean population
    var_k    = np.var(P_mat,  axis=0, ddof=1)      # (n_pts,) population variance
    qpn_k    = P_mean_k * (1.0 - P_mean_k)        # P̄(1-P̄) per step

    # -------------------------------------------------------------------
    # Stage 1 — 4-parameter non-negative least squares (NNLS)
    #   model:  var_k = c1·sin²_k + c2·qpn_k + c3·P̄_k² + c4
    #   c1 = B²·σ_shot²   (phase noise)
    #   c2 = α            (QPN+PSN, always ≥ 0)
    #   c3 = ε            (residual P² noise from imperfect normalisation, ≥ 0)
    #   c4 = σ_tech²      (constant technical floor, ≥ 0)
    #
    # All coefficients are physically non-negative:
    #   • QPN contributes α·P(1−P) = α·P − α·P², so the *negative* P² part of
    #     QPN is already absorbed into the α·qpn_k column, not into c3.
    #   • ε captures only *additional* P² variance beyond QPN (imperfect
    #     normalisation).  It is therefore always ≥ 0.
    # -------------------------------------------------------------------
    from scipy.optimize import nnls as _nnls

    A_s1     = np.column_stack([sin2_k, qpn_k, P_mean_k ** 2, np.ones(n_pts)])
    cond_num = float(np.linalg.cond(A_s1))
    c_s1, _  = _nnls(A_s1, var_k)

    c_phase    = float(c_s1[0])                     # B²·σ_shot²  (≥ 0 by NNLS)
    alpha      = float(c_s1[1])                     # QPN+PSN coeff
    epsilon    = float(c_s1[2])                     # residual P² coeff
    sigma_tech = float(np.sqrt(c_s1[3]))            # tech floor (√σ_tech²)

    sigma_shot = (float(np.sqrt(c_phase / B_mean ** 2))
                  if B_mean > 0 else 0.0)

    # Detection noise model at each step (excludes phase noise term)
    det_var_k = alpha * qpn_k + epsilon * P_mean_k ** 2 + sigma_tech ** 2

    # Detection noise at mean population Ā
    A_mean            = float(np.mean(P_mean_k))
    sigma_det_sq      = alpha * A_mean * (1.0 - A_mean) + epsilon * A_mean ** 2 + sigma_tech ** 2
    sigma_det         = float(np.sqrt(max(sigma_det_sq, 0.0)))
    sigma_phi_slope   = sigma_det / B_mean if B_mean > 0 else float("inf")
    sigma_phi_fit     = (sigma_det / (B_mean * np.sqrt(n_pts / 2.0))
                         if B_mean > 0 else float("inf"))

    # Raw fit residuals (contaminated by δ_k — for distribution diagnostics only)
    all_residuals = res_matrix.ravel()
    rng = np.random.default_rng(0)
    sw_sample = rng.choice(all_residuals, size=min(5000, len(all_residuals)), replace=False)
    _, sw_pval = stats.shapiro(sw_sample)

    det_stats = DetectionNoiseStats(
        alpha=alpha,
        epsilon=epsilon,
        sigma_tech=sigma_tech,
        sigma_at_mean_pop=sigma_det,
        cond_num=cond_num,
        sigma_slope=sigma_phi_slope,
        sigma_fit=sigma_phi_fit,
        var_per_step=var_k,
        det_var_model=det_var_k,
        mean_pop_per_step=P_mean_k,
        sin2_per_step=sin2_k,
        stage1_weights=cos4_k,
        all_residuals=all_residuals,
        normality_pvalue=float(sw_pval),
        skewness=float(stats.skew(all_residuals)),
        excess_kurtosis=float(stats.kurtosis(all_residuals)),
    )

    # Phase noise residual per step and model (from simultaneous fit)
    phase_var_k     = np.maximum(var_k - det_var_k, 0.0)
    phase_var_model = c_phase * sin2_k

    # -------------------------------------------------------------------
    # Stage 3 — Decompose into scan-level and intra-scan noise
    # -------------------------------------------------------------------
    phi_mean   = float(np.mean(phi_series))
    sigma_scan = float(np.std(phi_series, ddof=1))

    sigma_intra = float(np.sqrt(max(sigma_shot ** 2 - sigma_scan ** 2, 0.0)))
    intrinsic   = float(np.sqrt(max(sigma_scan ** 2 - sigma_phi_fit ** 2, 0.0)))

    # Distribution statistics on the phase time series
    sw_phi = rng.choice(phi_series, size=min(5000, len(phi_series)), replace=False)
    _, sw_phi_pval = stats.shapiro(sw_phi)

    f_psd, psd = welch(phi_series - phi_mean, nperseg=min(256, n_scans // 4))
    allan_taus, allan_dev = _allan_deviation(phi_series)

    phase_stats = PhaseNoiseStats(
        phases=phi_series,
        mean=phi_mean,
        sigma_scan=sigma_scan,
        sigma_shot=sigma_shot,
        sigma_intra=sigma_intra,
        intrinsic_std=intrinsic,
        phase_var_per_step=phase_var_k,
        phase_var_model=phase_var_model,
        normality_pvalue=float(sw_phi_pval),
        skewness=float(stats.skew(phi_series)),
        excess_kurtosis=float(stats.kurtosis(phi_series)),
        psd_freqs=f_psd,
        psd_values=psd,
        allan_taus=allan_taus,
        allan_dev=allan_dev,
    )

    snr            = B_mean / sigma_det if sigma_det > 0 else float("inf")
    # Detection limited when per-shot phase noise ≤ single-shot detection phase floor.
    # Using σ_scan here would be wrong: σ_scan only captures inter-scan drift; the
    # intra-scan contribution (σ_intra) has already averaged out of the fitted phase.
    # σ_shot includes both components and is the correct per-shot comparator.
    is_det_limited = sigma_shot <= sigma_phi_slope

    return NoiseResult(
        n_scans=n_scans,
        stride=stride,
        mean_contrast=float(np.mean(contrasts)),
        std_contrast=float(np.std(contrasts, ddof=1)),
        mean_amplitude=B_mean,
        detection=det_stats,
        phase=phase_stats,
        snr=snr,
        is_detection_limited=is_det_limited,
    )


# ---------------------------------------------------------------------------
# Allan deviation
# ---------------------------------------------------------------------------

def _allan_deviation(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a uniformly-sampled series."""
    N     = len(x)
    max_m = N // 4
    ms    = np.unique(np.round(np.logspace(0, np.log10(max(max_m, 1)), num=50)).astype(int))
    ms    = ms[ms >= 1]

    tau_list, adev_list = [], []
    y = np.cumsum(x)
    for m in ms:
        if 2 * m > N:
            break
        phi_diff = y[2 * m:] - 2 * y[m: N - m] + y[: N - 2 * m]
        if len(phi_diff) == 0:
            break
        avar = float(np.mean(phi_diff ** 2) / (2 * m ** 2))
        adev_list.append(np.sqrt(avar))
        tau_list.append(int(m))

    return np.array(tau_list, dtype=float), np.array(adev_list)
