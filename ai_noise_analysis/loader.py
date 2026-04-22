"""
loader.py — Parse the raw atom interferometer data file.

Accepted file formats (auto-detected):
    7.8539816e-01   7.1638970e-01          # plain two-column
    1  7.8539816e-01   7.1638970e-01       # with leading index
    1→7.8539816e-01   7.1638970e-01        # with index + arrow

Returns (phases, populations, stride).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def load_data(filepath: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Load the interferometer data file.

    Parameters
    ----------
    filepath : str or Path
        Path to the data text file.

    Returns
    -------
    phases : ndarray, shape (N,)
        Scanned phase values [rad] for every measurement point.
    populations : ndarray, shape (N,)
        Normalised excited-state population for every measurement point.
    stride : int
        Number of phase steps per scan cycle (detected automatically).

    Raises
    ------
    ValueError
        If the file cannot be parsed or contains fewer than one complete cycle.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    phases: list[float] = []
    populations: list[float] = []

    # Extract all floating-point numbers on each line and take the last two.
    # This handles all variants robustly without ambiguity:
    #   7.8539816e-01   7.1638970e-01          → [7.854e-1, 7.164e-1]
    #   1  7.8539816e-01   7.1638970e-01       → [1, 7.854e-1, 7.164e-1] → last 2
    #   1→7.8539816e-01   7.1638970e-01        → [1, 7.854e-1, 7.164e-1] → last 2
    num_re = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

    with filepath.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            tokens = num_re.findall(line)
            if len(tokens) < 2:
                raise ValueError(
                    f"Expected at least 2 numbers on line {lineno}: {raw!r}"
                )
            # The phase and population are always the last two numbers on the line.
            phases.append(float(tokens[-2]))
            populations.append(float(tokens[-1]))

    phases_arr = np.asarray(phases, dtype=np.float64)
    pop_arr = np.asarray(populations, dtype=np.float64)

    stride = _detect_stride(phases_arr)
    return phases_arr, pop_arr, stride


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _detect_stride(phases: np.ndarray, max_stride: int = 256) -> int:
    """Detect the number of phase steps per scan cycle automatically.

    Strategy (tried in order):

    1. **Period matching** — look for the smallest k where phases[0:k]
       repeats in phases[k:2k].  Robust when the scan always starts at
       the same phase value.

    2. **Unique-value count** — count distinct rounded phase values in the
       first ``max_stride`` points.  Works when scans start mid-cycle or
       when not every phase value is unique to one step.

    3. **Autocorrelation peak** — find the lag of the first significant
       peak in the circular autocorrelation of the phase series.  Handles
       noisy or dithered phase sequences.

    Parameters
    ----------
    phases : ndarray
        Full phase column from the data file.
    max_stride : int
        Upper bound on the stride to search.

    Returns
    -------
    int
        Detected stride (number of points per scan cycle).

    Raises
    ------
    ValueError
        If none of the strategies yield a consistent result.
    """
    N = len(phases)

    # -----------------------------------------------------------------------
    # Strategy 1: period matching
    # -----------------------------------------------------------------------
    for k in range(2, min(max_stride + 1, N // 2 + 1)):
        if np.allclose(phases[:k], phases[k : 2 * k], atol=1e-6):
            return k

    # -----------------------------------------------------------------------
    # Strategy 2: unique phase values
    # -----------------------------------------------------------------------
    window = phases[: min(max_stride, N)]
    unique_vals = np.unique(np.round(window, decimals=6))
    n_unique = len(unique_vals)
    if 2 <= n_unique < max_stride:
        # Verify that the pattern repeats with this stride
        k = n_unique
        if N >= 2 * k and np.allclose(phases[:k], phases[k : 2 * k], atol=1e-4):
            return k
        # Even if we can't verify a repeat, return if it looks sensible
        if n_unique <= 64:
            return n_unique

    # -----------------------------------------------------------------------
    # Strategy 3: autocorrelation of the phase series
    # -----------------------------------------------------------------------
    # Use a short prefix to keep cost O(max_stride²)
    prefix = phases[: min(4 * max_stride, N)]
    prefix_z = prefix - prefix.mean()
    autocorr = np.correlate(prefix_z, prefix_z, mode="full")
    autocorr = autocorr[len(autocorr) // 2 :]   # keep lags ≥ 0
    autocorr /= autocorr[0]                      # normalise

    # Find first local maximum after lag=1 with correlation > 0.5
    for lag in range(2, min(max_stride + 1, len(autocorr) - 1)):
        if (
            autocorr[lag] > autocorr[lag - 1]
            and autocorr[lag] > autocorr[lag + 1]
            and autocorr[lag] > 0.5
        ):
            return lag

    raise ValueError(
        "Could not detect scan stride automatically from the phase column.\n"
        "Please pass stride= explicitly to Analysis() or load_data().\n"
        f"(Tried period-matching, unique-value count, and autocorrelation "
        f"up to stride={max_stride} over {N} data points.)"
    )
