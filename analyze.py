#!/usr/bin/env python3
"""
analyze.py — Command-line entry point for the atom interferometer noise analysis.

Usage
-----
    python analyze.py [OPTIONS] datafile.txt

Options
-------
    --stride N        Phase points per scan cycle (auto-detected if omitted)
    --output DIR      Directory for plots and CSV (default: ./results)
    --fmt EXT         Plot format: png, pdf, svg  (default: png)
    --dpi N           Plot resolution in DPI  (default: 150)
    --no-plots        Skip plot generation
    --no-csv          Skip CSV export

Examples
--------
    python analyze.py dataAnalysis.txt
    python analyze.py dataAnalysis.txt --stride 8 --output results/ --fmt pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Atom interferometer phase-noise and detection-noise analyser",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("datafile", type=Path, help="Path to the interferometer data file")
    p.add_argument("--stride", type=int, default=None,
                   help="Phase points per scan cycle (auto-detected if omitted)")
    p.add_argument("--output", type=Path, default=Path("results"),
                   help="Output directory for plots and CSV (default: results/)")
    p.add_argument("--fmt", default="png", choices=["png", "pdf", "svg"],
                   help="Plot image format (default: png)")
    p.add_argument("--dpi", type=int, default=150,
                   help="Plot resolution in DPI (default: 150)")
    p.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    p.add_argument("--no-csv", action="store_true", help="Skip CSV export")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # -----------------------------------------------------------------------
    # Import here so the CLI gives a clean error if deps are missing
    # -----------------------------------------------------------------------
    try:
        from ai_noise_analysis import Analysis
    except ImportError as exc:
        print(f"ERROR: Could not import ai_noise_analysis — {exc}", file=sys.stderr)
        print("Run:  pip install -r requirements.txt", file=sys.stderr)
        return 1

    if not args.datafile.exists():
        print(f"ERROR: Data file not found: {args.datafile}", file=sys.stderr)
        return 1

    print(f"Loading data from: {args.datafile.resolve()}")

    a = Analysis(args.datafile, stride=args.stride)
    result = a.run()

    # Print summary to stdout
    result.print_summary()

    if not args.no_csv:
        a.save_csv(args.output)

    if not args.no_plots:
        a.save_plots(args.output, fmt=args.fmt, dpi=args.dpi)

    return 0


if __name__ == "__main__":
    sys.exit(main())
