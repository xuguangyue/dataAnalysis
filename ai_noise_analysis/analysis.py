"""
analysis.py — High-level pipeline: load → fit → noise → (optionally) plot.

The ``Analysis`` class is the main entry point for the package.

Usage
-----
>>> from ai_noise_analysis import Analysis
>>> a = Analysis("dataAnalysis.txt")
>>> result = a.run()
>>> result.print_summary()
>>> a.save_plots("output/")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .loader import load_data
from .fitting import fit_scans
from .noise import NoiseResult, extract_noise


class Analysis:
    """End-to-end atom interferometer noise analysis.

    Parameters
    ----------
    filepath : str or Path
        Path to the data file.
    stride : int or None
        Number of phase points per scan cycle.  Pass ``None`` (default) to
        let the loader detect it automatically from the repeating phase column.
        Override this if automatic detection fails or if your data does not
        start at the beginning of a cycle.
    skip_incomplete : bool
        If ``True`` (default) trailing points that do not form a complete scan
        cycle are silently discarded.  If ``False`` a warning is printed.
    """

    def __init__(
        self,
        filepath: str | Path,
        stride: int | None = None,
        skip_incomplete: bool = True,
    ) -> None:
        self.filepath = Path(filepath)
        self._stride_override = stride
        self.skip_incomplete = skip_incomplete

        # Populated by run()
        self.phases: np.ndarray | None = None
        self.populations: np.ndarray | None = None
        self.stride: int | None = None
        self.fit_results: list | None = None
        self.result: NoiseResult | None = None

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(self) -> NoiseResult:
        """Execute the full analysis pipeline and return a ``NoiseResult``."""
        self._load()
        self._fit()
        self._analyse()
        return self.result  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _load(self) -> None:
        phases, populations, detected_stride = load_data(self.filepath)

        stride = self._stride_override if self._stride_override is not None else detected_stride

        n_complete = len(phases) // stride
        n_remainder = len(phases) % stride

        if n_remainder != 0:
            msg = (
                f"Data length {len(phases)} is not a multiple of stride {stride}. "
                f"Last {n_remainder} point(s) will be {'discarded' if self.skip_incomplete else 'kept (incomplete cycle)'}."
            )
            if self.skip_incomplete:
                phases = phases[: n_complete * stride]
                populations = populations[: n_complete * stride]
            else:
                import warnings
                warnings.warn(msg, stacklevel=3)

        if n_complete == 0:
            raise ValueError(
                f"Not enough data for even one complete cycle "
                f"(need {stride} points, got {len(phases)})."
            )

        self.phases = phases
        self.populations = populations
        self.stride = stride

    def _fit(self) -> None:
        if self.phases is None or self.populations is None or self.stride is None:
            raise RuntimeError("Call run() before _fit(), or _load() failed to populate data.")
        self.fit_results = fit_scans(self.phases, self.populations, self.stride)

    def _analyse(self) -> None:
        if self.fit_results is None or self.phases is None or self.populations is None or self.stride is None:
            raise RuntimeError("Call run() before _analyse(), or _load()/_fit() failed to populate data.")
        self.result = extract_noise(
            self.fit_results, self.phases, self.populations, self.stride
        )

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def save_plots(self, output_dir: str | Path = ".", fmt: str = "png", dpi: int = 150) -> None:
        """Generate and save all diagnostic plots to *output_dir*.

        Parameters
        ----------
        output_dir : str or Path
        fmt : str
            Image format, e.g. ``"png"``, ``"pdf"``, ``"svg"``.
        dpi : int
        """
        if self.result is None or self.fit_results is None or self.phases is None or self.populations is None:
            raise RuntimeError("Call run() before save_plots().")

        # Type narrowing for type checker
        assert self.stride is not None  # stride is set during run()

        from . import plots as _plots

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        def _save(fig, name: str) -> None:
            path = out / f"{name}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            fig.clf()
            import matplotlib.pyplot as plt
            plt.close(fig)
            print(f"  Saved: {path}")

        print(f"Saving plots to {out.resolve()} …")
        _save(_plots.plot_raw_fringe(self.phases, self.populations, self.stride), "01_raw_fringes")
        _save(_plots.plot_fitted_fringe(self.phases, self.populations, self.fit_results, 0), "02_fitted_cycle0")
        _save(_plots.plot_phase_time_series(self.result), "03_phase_timeseries")
        _save(_plots.plot_phase_histogram(self.result), "04_phase_histogram")
        _save(_plots.plot_phase_psd(self.result), "05_phase_psd")
        _save(_plots.plot_allan_deviation(self.result), "06_allan_deviation")
        _save(_plots.plot_variance_decomposition(self.result), "07_variance_decomposition")
        _save(_plots.plot_detection_noise_residuals(self.result), "08_residuals_diagnostic")
        _save(_plots.plot_contrast_stability(self.fit_results), "09_contrast_stability")
        _save(_plots.plot_summary_dashboard(self.result, self.fit_results), "00_summary_dashboard")
        print("Done.")

    def save_csv(self, output_dir: str | Path = ".") -> None:
        """Export per-scan fitted parameters to a CSV file."""
        if self.fit_results is None:
            raise RuntimeError("Call run() before save_csv().")
        import csv

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / "fitted_parameters.csv"

        with csv_path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["scan_index", "offset_A", "amplitude_B", "phase_rad",
                             "phase_deg", "contrast", "rms_residual"])
            for fp in self.fit_results:
                writer.writerow([
                    fp.scan_index,
                    f"{fp.offset:.8f}",
                    f"{fp.amplitude:.8f}",
                    f"{fp.phase:.8f}",
                    f"{np.degrees(fp.phase):.6f}",
                    f"{fp.contrast:.8f}",
                    f"{fp.rms_residual:.8f}",
                ])
        print(f"Saved fitted parameters: {csv_path.resolve()}")
