"""
plots.py — Visualisation of fringe fits and noise statistics.

All plot functions return a matplotlib Figure.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

from .noise import NoiseResult

_C = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


# ---------------------------------------------------------------------------
# Fringe plots
# ---------------------------------------------------------------------------

def plot_raw_fringe(
    phases: np.ndarray,
    populations: np.ndarray,
    stride: int,
    n_cycles_show: int = 5,
) -> Figure:
    """Overlay the first *n_cycles_show* raw scan cycles."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i in range(min(n_cycles_show, len(phases) // stride)):
        sl = slice(i * stride, (i + 1) * stride)
        ax.plot(np.degrees(phases[sl]), populations[sl], "o-",
                color=_C[i % len(_C)], alpha=0.8, label=f"Cycle {i}", markersize=5)
    ax.set_xlabel("Scanned phase  φ  [deg]")
    ax.set_ylabel("Population  P")
    ax.set_title(f"Raw fringes — first {n_cycles_show} scan cycles")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_fitted_fringe(
    phases: np.ndarray,
    populations: np.ndarray,
    fit_results: list,
    cycle_idx: int = 0,
) -> Figure:
    """One fitted scan cycle with sinusoidal model and residuals."""
    fp = fit_results[cycle_idx]
    stride = len(fp.residuals)
    sl = slice(cycle_idx * stride, (cycle_idx + 1) * stride)
    phi, P = phases[sl], populations[sl]

    phi_d = np.linspace(phi[0], phi[-1], 500)
    P_mod = (fp.offset
             + fp.amplitude * np.cos(fp.phase) * np.cos(phi_d)
             - fp.amplitude * np.sin(fp.phase) * np.sin(phi_d))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5))
    ax1.plot(np.degrees(phi_d), P_mod, "-", color=_C[0], label="Fit")
    ax1.plot(np.degrees(phi), P, "ko", markersize=6, label="Data")
    ax1.set_ylabel("Population  P")
    ax1.set_title(f"Fitted fringe — cycle {cycle_idx}")
    ax1.legend()
    ax1.text(0.02, 0.05,
             f"A={fp.offset:.4f},  B={fp.amplitude:.4f},  φ_AI={np.degrees(fp.phase):.3f}°",
             transform=ax1.transAxes, fontsize=9)

    ax2.stem(np.degrees(phi), fp.residuals, linefmt="C1-", markerfmt="C1o", basefmt="k-")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Scanned phase  φ  [deg]")
    ax2.set_ylabel("Residual  ΔP")
    ax2.set_title("Fit residuals  (NOTE: contain intra-scan phase noise δ_k + detection noise ε_k)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Phase noise plots
# ---------------------------------------------------------------------------

def plot_phase_time_series(result: NoiseResult) -> Figure:
    """Phase φ_AI time series with ±1σ_scan band."""
    phi = result.phase.phases
    mu, sig = result.phase.mean, result.phase.sigma_scan
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(phi, lw=0.7, color=_C[0], alpha=0.85, label="φ_AI")
    ax.axhline(mu, color="k", lw=1.0, ls="--", label=f"Mean = {mu:.4f} rad")
    ax.fill_between(range(len(phi)), mu - sig, mu + sig,
                    alpha=0.15, color=_C[0], label=f"±σ_scan = {sig*1e3:.2f} mrad")
    ax.set_xlabel("Scan index")
    ax.set_ylabel("φ_AI  [rad]")
    ax.set_title("Interferometer phase — time series")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_phase_histogram(result: NoiseResult, n_bins: int = 50) -> Figure:
    """Histogram of fitted phases with Gaussian overlay."""
    phi = result.phase.phases
    mu, sig = result.phase.mean, result.phase.sigma_scan
    fig, ax = plt.subplots(figsize=(6, 4))
    _, edges, _ = ax.hist(phi, bins=n_bins, density=True,
                          color=_C[0], alpha=0.6, edgecolor="white", label="Data")
    x = np.linspace(edges[0], edges[-1], 500)
    ax.plot(x, scipy_stats.norm.pdf(x, mu, sig), "-", color=_C[3], lw=2,
            label=f"Gaussian  σ = {sig*1e3:.2f} mrad")
    ax.set_xlabel("φ_AI  [rad]")
    ax.set_ylabel("Probability density")
    ax.set_title("Phase noise distribution  (σ_scan)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_phase_psd(result: NoiseResult) -> Figure:
    """Log–log PSD of the phase time series."""
    f, psd = result.phase.psd_freqs, result.phase.psd_values
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(f[1:], psd[1:], color=_C[0], lw=1.2)
    ax.set_xlabel("Frequency  [cycles / scan]")
    ax.set_ylabel("PSD  [rad² / (cycles/scan)]")
    ax.set_title("Phase noise PSD (Welch)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_allan_deviation(result: NoiseResult) -> Figure:
    """Log–log Allan deviation of the phase time series."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(result.phase.allan_taus, result.phase.allan_dev * 1e3,
              "o-", color=_C[0], lw=1.2, markersize=4)
    ax.set_xlabel("Averaging time  τ  [scans]")
    ax.set_ylabel("Allan deviation  [mrad]")
    ax.set_title("Phase noise Allan deviation")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Detection noise / variance decomposition plots
# ---------------------------------------------------------------------------

def plot_variance_decomposition(result: NoiseResult) -> Figure:
    """Two-panel variance decomposition (the core of the two-stage method).

    Left  — Population variance vs sin²(φ+φ_AI).
             Shows how the total variance separates into phase noise (slope)
             and detection noise (intercept).

    Right — Detection noise check: variance at each step vs P̄(1-P̄).
             The weighted Stage 1 fit line is overlaid; points are coloured
             by their Stage 1 weight (bright = heavily weighted extrema).
    """
    d, p = result.detection, result.phase

    sin2  = d.sin2_per_step
    var_k = d.var_per_step
    det_m = d.det_var_model
    ph_m  = p.phase_var_model
    qpn_k = d.mean_pop_per_step * (1.0 - d.mean_pop_per_step)
    w     = d.stage1_weights   # cos⁴ weights

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ── Left: total variance decomposition ─────────────────────────────
    # Sort by sin² for a clean line
    order = np.argsort(sin2)
    s2_s  = sin2[order]

    ax1.scatter(sin2, var_k * 1e6, color="k", s=60, zorder=5, label="Measured Var[k]")
    ax1.plot(s2_s, (det_m + ph_m)[order] * 1e6,
             "-", color=_C[0], lw=2, label="Total model (det. + phase)")
    ax1.fill_between(s2_s, 0, det_m[order] * 1e6,
                     alpha=0.35, color=_C[1], label=f"Detection  (α·P̄(1-P̄)+σ²_tech)")
    ax1.fill_between(s2_s, det_m[order] * 1e6, (det_m + ph_m)[order] * 1e6,
                     alpha=0.35, color=_C[0], label=f"Phase  (B²σ_shot²·sin²φ)")

    ax1.set_xlabel("sin²(φ_k + φ_AI)")
    ax1.set_ylabel("Population variance  [×10⁻⁶]")
    ax1.set_title("Variance decomposition")
    ax1.legend(fontsize=8)

    # ── Right: Stage 1 detection noise fit ─────────────────────────────
    # Subtract the fitted phase-noise contribution so only detection variance remains.
    P_k   = d.mean_pop_per_step
    det_only = (var_k - p.phase_var_model)          # phase-subtracted variance

    # Model curves: sweep qpn at two representative P̄² values (min and max)
    qpn_range = np.linspace(0, qpn_k.max() * 1.05, 200)
    p2_lo = P_k.min() ** 2
    p2_hi = P_k.max() ** 2
    fit_lo = d.alpha * qpn_range + d.epsilon * p2_lo + d.sigma_tech ** 2
    fit_hi = d.alpha * qpn_range + d.epsilon * p2_hi + d.sigma_tech ** 2

    sc = ax2.scatter(qpn_k, det_only * 1e6,
                     c=P_k ** 2, cmap="plasma", s=80, zorder=5,
                     label="Measured (phase subtracted)")
    plt.colorbar(sc, ax=ax2, label="P̄_k²  (colour = ε·P̄² contribution)")

    ax2.plot(qpn_range, fit_lo * 1e6, "--", color=_C[3], lw=1.5,
             label=f"Model (P̄²={p2_lo:.3f})")
    ax2.plot(qpn_range, fit_hi * 1e6, "-",  color=_C[3], lw=1.5,
             label=f"Model (P̄²={p2_hi:.3f})")
    ax2.scatter(qpn_k, det_m * 1e6, marker="x", color=_C[3], s=60, zorder=6,
                label="NNLS model at data points")

    eps_note = f"ε={d.epsilon:.4f}" if d.epsilon > 0 else "ε=0 (ideal normalisation)"
    ax2.set_xlabel("P̄_k · (1 − P̄_k)")
    ax2.set_ylabel("Phase-subtracted variance  [×10⁻⁶]")
    ax2.set_title(f"Stage 1: detection noise fit\nα={d.alpha:.4f},  {eps_note},  σ_tech={d.sigma_tech:.5f}")
    ax2.legend(fontsize=7)

    fig.suptitle("Two-stage noise separation — variance decomposition", fontsize=11)
    fig.tight_layout()
    return fig


def plot_detection_noise_residuals(result: NoiseResult, n_bins: int = 80) -> Figure:
    """Histogram and Q–Q plot of fit residuals.

    These residuals contain both detection noise ε_k AND intra-scan phase
    noise δ_k projected onto the fringe slope.  They are shown here for
    distribution diagnostics only, not as a standalone σ_det estimate.
    """
    res  = result.detection.all_residuals
    mu_r = float(np.mean(res))
    sig_r = float(np.std(res))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    _, edges, _ = ax1.hist(res, bins=n_bins, density=True,
                            color=_C[1], alpha=0.65, edgecolor="white",
                            label="Residuals")
    edges = np.asarray(edges)  # Ensure type checker knows this is an array
    x = np.linspace(edges[0], edges[-1], 500)
    ax1.plot(x, scipy_stats.norm.pdf(x, mu_r, sig_r), "-", color=_C[3], lw=2,
             label=f"Gaussian  σ = {sig_r:.5f}")
    ax1.set_xlabel("Residual  ΔP  [pop. units]")
    ax1.set_ylabel("Probability density")
    ax1.set_title("Fit residuals  (ε_k + δ_k·slope)")
    ax1.legend(fontsize=9)

    (osm, osr), (slope, intercept, r) = scipy_stats.probplot(res, dist="norm")
    slope = float(slope)
    intercept = float(intercept)
    r = float(r)
    ax2.plot(osm, osr, ".", color=_C[1], alpha=0.4, markersize=2)
    ax2.plot(osm, slope * np.array(osm) + intercept, "-", color=_C[3], lw=1.5,
             label=f"R² = {r**2:.5f}")
    ax2.set_xlabel("Theoretical quantiles")
    ax2.set_ylabel("Sample quantiles")
    ax2.set_title("Q–Q plot of fit residuals")
    ax2.legend(fontsize=9)

    fig.suptitle(
        "Fit residuals (NOTE: contain both ε_k and δ_k — not pure detection noise)",
        fontsize=10, color="saddlebrown",
    )
    fig.tight_layout()
    return fig


def plot_contrast_stability(fit_results: list) -> Figure:
    """Contrast vs scan index."""
    contrasts = np.array([fp.contrast for fp in fit_results])
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(contrasts, lw=0.7, color=_C[2])
    ax.axhline(float(np.mean(contrasts)), color="k", lw=1.0, ls="--",
               label=f"Mean = {np.mean(contrasts):.4f}")
    ax.set_xlabel("Scan index")
    ax.set_ylabel("Contrast  C")
    ax.set_title("Fringe contrast stability")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Summary dashboard
# ---------------------------------------------------------------------------

def plot_summary_dashboard(result: NoiseResult, fit_results: list) -> Figure:
    """9-panel summary dashboard."""
    d, p = result.detection, result.phase

    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

    # 1. Phase time series
    ax1 = fig.add_subplot(gs[0, :2])
    phi = p.phases
    mu, sig = p.mean, p.sigma_scan
    ax1.plot(phi, lw=0.6, color=_C[0], alpha=0.85)
    ax1.axhline(mu, color="k", lw=1.0, ls="--")
    ax1.fill_between(range(len(phi)), mu - sig, mu + sig, alpha=0.15, color=_C[0])
    ax1.set_xlabel("Scan index"); ax1.set_ylabel("φ_AI [rad]")
    ax1.set_title(f"Phase time series  (σ_scan = {sig*1e3:.2f} mrad)")

    # 2. Contrast stability
    ax2 = fig.add_subplot(gs[0, 2])
    contrasts = np.array([fp.contrast for fp in fit_results])
    ax2.plot(contrasts, lw=0.5, color=_C[2], alpha=0.8)
    ax2.axhline(float(np.mean(contrasts)), color="k", lw=1.0, ls="--")
    ax2.set_xlabel("Scan"); ax2.set_ylabel("Contrast")
    ax2.set_title("Contrast stability")

    # 3. Phase histogram
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(phi, bins=40, density=True, color=_C[0], alpha=0.6, edgecolor="white")
    x = np.linspace(phi.min(), phi.max(), 300)
    ax3.plot(x, scipy_stats.norm.pdf(x, mu, sig), color=_C[3], lw=1.5)
    ax3.set_xlabel("φ_AI [rad]"); ax3.set_ylabel("PDF")
    ax3.set_title("Phase histogram")

    # 4. Variance decomposition (mini version)
    ax4 = fig.add_subplot(gs[1, 1])
    sin2  = d.sin2_per_step
    var_k = d.var_per_step
    order = np.argsort(sin2)
    ax4.scatter(sin2, var_k * 1e6, color="k", s=40, zorder=5)
    ax4.plot(sin2[order], (d.det_var_model + p.phase_var_model)[order] * 1e6,
             "-", color=_C[0], lw=1.5, label="Total model")
    ax4.fill_between(sin2[order], 0, d.det_var_model[order] * 1e6,
                     alpha=0.4, color=_C[1], label="Detection")
    ax4.set_xlabel("sin²(φ+φ_AI)"); ax4.set_ylabel("Var [×10⁻⁶]")
    ax4.set_title("Variance decomposition")
    ax4.legend(fontsize=7)

    # 5. PSD
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.loglog(p.psd_freqs[1:], p.psd_values[1:], color=_C[0], lw=1.0)
    ax5.set_xlabel("Freq [cyc/scan]"); ax5.set_ylabel("PSD [rad²/(c/s)]")
    ax5.set_title("Phase PSD"); ax5.grid(True, which="both", alpha=0.25)

    # 6. Allan deviation
    ax6 = fig.add_subplot(gs[2, :2])
    ax6.loglog(p.allan_taus, p.allan_dev * 1e3, "o-",
               color=_C[0], lw=1.0, markersize=3)
    ax6.set_xlabel("τ [scans]"); ax6.set_ylabel("ADEV [mrad]")
    ax6.set_title("Allan deviation"); ax6.grid(True, which="both", alpha=0.25)

    # 7. Noise budget text box
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis("off")
    txt = (
        "Noise Budget\n"
        "─────────────────────────────\n"
        "Phase noise\n"
        f"  σ_scan  {p.sigma_scan*1e3:>8.3f} mrad  (inter-scan)\n"
        f"  σ_shot  {p.sigma_shot*1e3:>8.3f} mrad  (per-shot)\n"
        f"  σ_intra {p.sigma_intra*1e3:>8.3f} mrad  (intra-scan)\n"
        f"  σ_intr. {p.intrinsic_std*1e3:>8.3f} mrad  (scan-intrinsic)\n"
        "─────────────────────────────\n"
        "Detection noise\n"
        f"  α       {d.alpha:.5f}  [pop²]\n"
        f"  σ_tech  {d.sigma_tech:.6f}  [pop]\n"
        f"  σ_det   {d.sigma_at_mean_pop:.6f}  [pop]\n"
        f"  σ_φ fit {d.sigma_fit*1e3:.3f} mrad\n"
        "─────────────────────────────\n"
        f"SNR    {result.snr:.1f}\n"
        f"Det.lim? {'YES' if result.is_detection_limited else 'NO'}\n"
        f"Contrast {result.mean_contrast:.4f}±{result.std_contrast:.4f}"
    )
    ax7.text(0.03, 0.97, txt, transform=ax7.transAxes, fontsize=9,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    fig.suptitle("Atom Interferometer — Noise Analysis Dashboard",
                 fontsize=13, fontweight="bold")
    return fig
