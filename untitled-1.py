from __future__ import annotations


import argparse
import sys
from pathlib import Path

try:
    from ai_noise_analysis import Analysis
except ImportError as exc:
    print(f"ERROR: Could not import ai_noise_analysis — {exc}", file=sys.stderr)
    print("Run:  pip install -r requirements.txt", file=sys.stderr)

datafile = "./data/16-insensitive-单拉曼-20250514_123202_short.txt"

a = Analysis(datafile, stride=64)
result = a.run()

# Print summary to stdout
result.print_summary()

a.save_plots("results/")