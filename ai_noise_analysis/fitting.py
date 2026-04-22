"""
fitting.py — Sinusoidal fringe fitting for each scan cycle.

Signal model
------------
The normalised excited-state population for a Mach-Zehnder atom interferometer
with the last-pulse phase φ scanned is:

    P(φ) = A + B · cos(φ + φ_AI)

where
    A      : offset (≈ 0.5 for balanced populations)
    B      : half-amplitude, |B| = C/2, C = contrast  (0 … 1)
    φ_AI   : interferometer phase (inertial + systematic + noise)

For each complete scan cycle of *stride* equally-spaced phase points the three
parameters are estimated by linear least squares after expanding the cosine:

    cos(φ + φ_AI) = cos(φ_AI)·cos(φ) − sin(φ_AI)·sin(φ)
                  ≡ α · cos(φ) + β · sin(φ)       (α = B·cos φ_AI, β = −B·sin φ_AI)

→  P(φ) = A + α·cos(φ) + β·sin(φ)

This is a 3-parameter linear problem solved with numpy.linalg.lstsq.

Recovered quantities:
    B      = sqrt(α² + β²)
    φ_AI   = atan2(−β, α)           wrapped to (−π, π]
    contrast = 2|B| / ... (see below)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FringeParams:
    """Fitted parameters for a single scan cycle.

    Attributes
    ----------
    offset : float
        Fringe offset *A* (mean population).
    amplitude : float
        Half-amplitude *B* = contrast / 2.  Always ≥ 0.
    phase : float
        Interferometer phase φ_AI [rad], wrapped to (−π, π].
    contrast : float
        Fringe visibility C = 2|B| / (A_max defined as 1 for normalised data).
        Here we simply return C = 2|B| / (2·A) = |B|/A so that C ∈ [0, 1].
    residuals : ndarray
        Per-point fit residuals: measured − model.
    rms_residual : float
        RMS of *residuals*.
    scan_index : int
        0-based index of this scan cycle in the full data set.
    """

    offset: float
    amplitude: float
    phase: float
    contrast: float
    residuals: np.ndarray
    rms_residual: float
    scan_index: int


def fit_scans(
    phases: np.ndarray,
    populations: np.ndarray,
    stride: int,
) -> list[FringeParams]:
    """Fit the sinusoidal fringe for every complete scan cycle.

    Parameters
    ----------
    phases : ndarray, shape (N,)
    populations : ndarray, shape (N,)
    stride : int
        Points per scan cycle.

    Returns
    -------
    list of FringeParams
        One entry per complete cycle (len = N // stride).
    """
    n_complete = len(phases) // stride
    results: list[FringeParams] = []

    for i in range(n_complete):
        sl = slice(i * stride, (i + 1) * stride)
        fp = _fit_one_cycle(phases[sl], populations[sl], scan_index=i)
        results.append(fp)

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fit_one_cycle(phi: np.ndarray, P: np.ndarray, scan_index: int) -> FringeParams:
    """Linear least-squares fit for one cycle."""
    # Design matrix: [1, cos(φ), sin(φ)]
    A_mat = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])

    # Solve A · x = P  →  x = [A, α, β]
    x, _, _, _ = np.linalg.lstsq(A_mat, P, rcond=None)
    A_off, alpha, beta = x

    B = float(np.sqrt(alpha**2 + beta**2))
    phi_ai = float(np.arctan2(-beta, alpha))  # wrapped to (−π, π]

    # Contrast: fraction of the normalised signal range
    contrast = float(B / A_off) if A_off > 0 else float("nan")

    residuals = P - (A_off + alpha * np.cos(phi) + beta * np.sin(phi))
    rms_res = float(np.sqrt(np.mean(residuals**2)))

    return FringeParams(
        offset=float(A_off),
        amplitude=B,
        phase=phi_ai,
        contrast=contrast,
        residuals=residuals,
        rms_residual=rms_res,
        scan_index=scan_index,
    )


def phases_array(fit_results: list[FringeParams]) -> np.ndarray:
    """Extract the interferometer phase time series as a 1-D array."""
    return np.array([fp.phase for fp in fit_results])


def amplitudes_array(fit_results: list[FringeParams]) -> np.ndarray:
    """Extract the fitted half-amplitude (B) time series."""
    return np.array([fp.amplitude for fp in fit_results])


def residuals_matrix(fit_results: list[FringeParams]) -> np.ndarray:
    """Stack all per-scan residuals into a 2-D array (n_scans × stride)."""
    return np.vstack([fp.residuals for fp in fit_results])
