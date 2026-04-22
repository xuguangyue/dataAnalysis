"""
ai_noise_analysis
=================
Atom Interferometer Noise Analysis Package.

Extracts phase noise and detection noise statistics from atom interferometer
fringe scan data.

Typical usage
-------------
>>> from ai_noise_analysis import Analysis
>>> result = Analysis("dataAnalysis.txt").run()
>>> result.summary()
"""

from .loader import load_data
from .fitting import fit_scans, FringeParams
from .noise import NoiseResult, extract_noise
from .analysis import Analysis

__all__ = ["load_data", "fit_scans", "FringeParams", "extract_noise", "NoiseResult", "Analysis"]
__version__ = "0.1.0"
