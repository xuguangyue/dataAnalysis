#!/usr/bin/env python3
"""
Check for systematic structure in residuals vs mean population.
"""
import numpy as np
import matplotlib.pyplot as plt
from ai_noise_analysis import Analysis

# Load and analyze
datafile = "data/16-insensitive-单拉曼-20250514_123202_long1.txt"
a = Analysis(datafile, stride=None)
result = a.run()

# Extract data
d = result.detection
P_k = d.mean_pop_per_step
var_k = d.var_per_step
det_model = d.det_var_model
phase_model = result.phase.phase_var_model
total_model = det_model + phase_model

# Calculate residuals: measured - model
residuals = var_k - total_model

# Create diagnostic plot
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Residuals vs mean population
ax1 = axes[0, 0]
ax1.scatter(P_k, residuals * 1e6, alpha=0.6, s=40)
ax1.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax1.set_xlabel('Mean population P̄_k')
ax1.set_ylabel('Residuals [×10⁻⁶]')
ax1.set_title('Residuals vs Mean Population')
ax1.grid(alpha=0.3)

# 2. Residuals vs P(1-P)
ax2 = axes[0, 1]
qpn_k = P_k * (1 - P_k)
ax2.scatter(qpn_k, residuals * 1e6, alpha=0.6, s=40)
ax2.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax2.set_xlabel('P̄_k(1 - P̄_k)')
ax2.set_ylabel('Residuals [×10⁻⁶]')
ax2.set_title('Residuals vs QPN Term')
ax2.grid(alpha=0.3)

# 3. Residuals vs P²
ax3 = axes[1, 0]
ax3.scatter(P_k**2, residuals * 1e6, alpha=0.6, s=40)
ax3.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax3.set_xlabel('P̄_k²')
ax3.set_ylabel('Residuals [×10⁻⁶]')
ax3.set_title('Residuals vs P² Term')
ax3.grid(alpha=0.3)

# 4. Residuals vs sin²
ax4 = axes[1, 1]
sin2_k = d.sin2_per_step
ax4.scatter(sin2_k, residuals * 1e6, alpha=0.6, s=40)
ax4.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax4.set_xlabel('sin²(φ_k + φ_AI)')
ax4.set_ylabel('Residuals [×10⁻⁶]')
ax4.set_title('Residuals vs Phase Term')
ax4.grid(alpha=0.3)

# Print statistics
print("\n" + "="*70)
print("RESIDUAL ANALYSIS")
print("="*70)
print(f"Mean residual:     {np.mean(residuals)*1e6:.4f} ×10⁻⁶")
print(f"Std residual:      {np.std(residuals)*1e6:.4f} ×10⁻⁶")
print(f"RMS residual:      {np.sqrt(np.mean(residuals**2))*1e6:.4f} ×10⁻⁶")

# Check for systematic trend with P using linear regression
from scipy import stats
slope, intercept, r_value, p_value, std_err = stats.linregress(P_k, residuals * 1e6)
print(f"\nLinear trend (residuals vs P̄):")
print(f"  Slope:           {slope:.6f} ×10⁻⁶ per pop. unit")
print(f"  R²:              {r_value**2:.6f}")
print(f"  p-value:         {p_value:.4e}")
if p_value < 0.05:
    print(f"  → SIGNIFICANT linear trend detected (p < 0.05)")
else:
    print(f"  → No significant linear trend")

# Bin residuals by population and check for structure
n_bins = 10
bins = np.linspace(P_k.min(), P_k.max(), n_bins + 1)
bin_centers = (bins[:-1] + bins[1:]) / 2
bin_means = []
for i in range(n_bins):
    mask = (P_k >= bins[i]) & (P_k < bins[i+1])
    if np.sum(mask) > 0:
        bin_means.append(np.mean(residuals[mask] * 1e6))
    else:
        bin_means.append(np.nan)

print(f"\nBinned residuals (10 bins):")
print(f"  Range:           {np.nanmin(bin_means):.4f} to {np.nanmax(bin_means):.4f} ×10⁻⁶")
print(f"  Std of bin means: {np.nanstd(bin_means):.4f} ×10⁻⁶")

# Add binned trend to first plot
ax1.plot(bin_centers, bin_means, 'ro-', linewidth=2, markersize=8,
         label=f'Binned mean (slope={slope:.2e})')
ax1.legend()

print("="*70)

fig.tight_layout()
plt.savefig('results_long1/residuals_vs_population.png', dpi=150)
print(f"\nPlot saved to: results_long1/residuals_vs_population.png")
plt.close()
