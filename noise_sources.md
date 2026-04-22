# Noise Sources in Atom Interferometry — Analysis Notes

## 1. Signal Model

A Mach–Zehnder atom interferometer with the last Raman pulse phase $\varphi$ scanned
produces a normalised excited-state population:

$$P(\varphi) = A + B\cos(\varphi + \varphi_\mathrm{AI})$$

| Symbol | Meaning |
|--------|---------|
| $A$ | fringe offset ($\approx 0.5$ for balanced populations) |
| $B = C/2$ | half-amplitude; $C \in [0,1]$ is the fringe contrast |
| $\varphi$ | scanned phase of the last Raman pulse (controlled) |
| $\varphi_\mathrm{AI}$ | interferometer phase (inertial + systematic + noise) |

In practice each measured population carries noise:

$$P_\mathrm{meas}(\varphi_k) = A + B\cos(\varphi_k + \varphi_\mathrm{AI} + \delta_k) + \varepsilon_k$$

where $\delta_k$ is the **phase noise** and $\varepsilon_k$ is the **detection noise** for shot $k$.

---

## 2. Phase Noise

### 2.1 Origin

The interferometer phase accumulates over the free-evolution time $T$ between Raman
pulses. Any inertial or environmental perturbation that varies on the timescale of $T$
(or slower) imprints noise on $\varphi_\mathrm{AI}$:

- **Vibration noise** — mechanical vibrations of the retroreflection mirror couple
  directly to the differential phase between the two interferometer arms.
- **Rotation noise** — Coriolis acceleration on a rotating platform (e.g. the Earth).
- **Laser phase noise** — frequency noise of the Raman lasers accumulated over $T$.
- **Magnetic field noise** — second-order Zeeman shift if the bias field fluctuates.
- **Wavefront distortions** — inhomogeneous beam profile combined with transverse
  atomic motion.

### 2.2 Two Timescales

A scan cycle consists of $n$ sequential interferometer shots, each separated by the
**cycle time** $T_c \sim$ tens of ms, giving a scan duration of $n \cdot T_c \sim$
hundreds of ms. Phase noise therefore enters on two distinct timescales:

| Component | Symbol | Definition |
|-----------|--------|------------|
| **Inter-scan** (slow) | $\Delta_i$ | Scan-to-scan drift of the mean phase; constant within one scan |
| **Intra-scan** (fast) | $\delta_k$ | Shot-to-shot variation *within* scan $i$; independent for each step $k$ |

The total phase for shot $k$ in scan $i$ is:

$$\varphi_\mathrm{AI}^{(k,i)} = \bar{\varphi}_\mathrm{AI} + \Delta_i + \delta_k$$

**Important:** $\delta_k$ is independent between shots because vibrations at frequencies
above $1/(n T_c)$ change between steps. This means the residuals of a per-scan sinusoid
fit are *not* pure detection noise — they contain $\delta_k$ projected onto the fringe
slope.

### 2.3 Effect on Observables

| Observable | Sensitive to |
|------------|-------------|
| $\sigma_\varphi = \mathrm{std}(\hat\varphi_{\mathrm{AI},i})$ | Primarily $\Delta_i$ (inter-scan); $\delta_k$ contributes only partially through fit averaging |
| $\mathrm{Var}_i(P[k,i])$ at step $k$ | Both $\Delta_i$ and $\delta_k$; scales as $B^2\sin^2(\varphi_k+\varphi_\mathrm{AI})\,\sigma_\mathrm{shot}^2$ where $\sigma_\mathrm{shot}^2 = \sigma_\Delta^2 + \sigma_\delta^2$ |
| Fit residuals $r_{k,i}$ | Contaminated by $\delta_k$; **not** a clean detection noise estimate |

---

## 3. Detection Noise

### 3.1 General Model

Detection noise $\varepsilon_k$ arises from the measurement of atomic populations.
Its variance can be population-dependent:

$$\sigma_\mathrm{det}^2(P) = \alpha\,P(1-P) + \beta\,P + \gamma\,P^2 + \sigma_\mathrm{tech}^2$$

| Term | Form | Source |
|------|------|--------|
| Quantum projection noise (QPN) | $\alpha\,P(1-P)$ | Binomial statistics of projecting $N$ two-level atoms |
| Photon shot noise (single port) | $\beta\,P$ | Poissonian photon counting when only one output port is imaged |
| Laser intensity / prep. noise | $\gamma\,P^2$ | Fractional intensity noise $(\delta I/I)^2$ or atom number fluctuations $(\sigma_N/N)^2$ |
| Technical floor | $\sigma_\mathrm{tech}^2$ | CCD readout, dark counts, ADC noise, background light |

### 3.2 Normalised Detection

In **normalised (dual-port) detection** both output ports are imaged simultaneously
and $P = N_e/(N_e + N_g)$ is computed each shot. This cancels common-mode noise:

| Source | After normalisation |
|--------|---------------------|
| Laser intensity fluctuations ($\propto P^2$) | ✓ **Cancelled** — both ports scale identically |
| Total atom number fluctuations ($\propto P^2$) | ✓ **Cancelled** — $N_e/N_\mathrm{tot}$ is insensitive to $N_\mathrm{tot}$ |
| Photon shot noise (single port, $\propto P$) | ✓ **Reduced** — residual after normalisation has $P(1-P)$ form |
| QPN ($\propto P(1-P)$) | ✗ **Remains** — fundamental quantum limit |
| Technical floor ($\sigma_\mathrm{tech}^2$) | ✗ **Remains** — readout noise, background subtraction errors |

After normalisation the detection noise model simplifies to:

$$\boxed{\sigma_\mathrm{det}^2(P) = \alpha\,P(1-P) + \sigma_\mathrm{tech}^2}$$

with only two parameters:

- $\alpha \approx 1/N_\mathrm{eff}$ — effective atom number combining QPN and the
  residual photon shot noise contribution (both have identical $P(1-P)$ dependence
  after normalisation).
- $\sigma_\mathrm{tech}^2$ — constant technical noise floor.

---

## 4. Full Variance Model

Combining phase noise and detection noise, the variance of the measured population
at phase step $k$ across $M$ scan repetitions is:

$$\mathrm{Var}_i\!\left[P({\varphi_k})\right]
= \underbrace{B^2\sigma_\mathrm{shot}^2\,\sin^2(\varphi_k + \varphi_\mathrm{AI})}_{\text{phase noise}}
+ \underbrace{\alpha\,\bar P_k(1-\bar P_k)}_{\text{QPN + PSN}}
+ \underbrace{\sigma_\mathrm{tech}^2}_{\text{tech floor}}$$

where $\bar P_k$ is the mean population at step $k$ and
$\sigma_\mathrm{shot}^2 = \sigma_\Delta^2 + \sigma_\delta^2$ is the total per-shot
phase noise variance.

This is a **three-parameter linear model** in
$(B^2\sigma_\mathrm{shot}^2,\; \alpha,\; \sigma_\mathrm{tech}^2)$,
fit to $n$ variance measurements (one per phase step).

---

## 5. Separability of Phase Noise and QPN

Expanding $\bar P_k(1-\bar P_k)$ with $\bar P_k = A + B\cos\theta_k$,
$\theta_k = \varphi_k + \varphi_\mathrm{AI}$:

$$\bar P_k(1-\bar P_k)
= \underbrace{\bigl[A(1-A) - B^2/2\bigr]}_{\text{const}}
+ \underbrace{B(1-2A)\cos\theta_k}_{\text{1st harmonic}}
- \underbrace{\frac{B^2}{2}\cos 2\theta_k}_{\text{2nd harmonic}}$$

$$\sin^2\theta_k = \frac{1}{2} - \frac{1}{2}\cos 2\theta_k$$

Comparing the Fourier components:

| Component | Phase noise | QPN |
|-----------|-------------|-----|
| Constant | $B^2\sigma_\mathrm{shot}^2/2$ | $\alpha[A(1-A)-B^2/2]$ |
| $\cos\theta_k$ (1st harmonic) | **0** | $\alpha B(1-2A)$ |
| $\cos 2\theta_k$ (2nd harmonic) | $-B^2\sigma_\mathrm{shot}^2/2$ | $-\alpha B^2/2$ |

**Key observation:** QPN has a unique **first-harmonic** ($\cos\theta_k$) signature
with amplitude $\propto (1-2A)$ that phase noise lacks.

- If $A = 0.5$ exactly: the first harmonic vanishes, and phase noise and QPN
  both appear only as constant + $\cos 2\theta_k$ — they are **fully degenerate**.
- If $A \neq 0.5$: the first harmonic breaks the degeneracy in principle, but
  the signal is weak when $A$ is close to $0.5$, making the fit ill-conditioned.

### Practical implication

When $A \approx 0.5$ (typical for a well-tuned interferometer), direct simultaneous
fitting of phase noise and QPN from the variance data is unreliable.

---

## 6. Recommended Two-Stage Separation

Exploit the fact that **phase noise vanishes at the fringe extrema** ($\sin^2 = 0$)
while detection noise does not.

### Stage 1 — Estimate detection noise parameters from fringe extrema

At phase steps closest to the fringe top ($\bar P \approx P_\mathrm{max}$) and
bottom ($\bar P \approx P_\mathrm{min}$), the phase noise contribution is minimal:

$$\mathrm{Var}_i[P({\varphi_{k_\mathrm{top/bot}}})] \approx \alpha\,\bar P_k(1-\bar P_k) + \sigma_\mathrm{tech}^2$$

Using the two extremum points gives two equations in two unknowns $(\alpha, \sigma_\mathrm{tech}^2)$.
For robustness, include all $n$ steps and downweight those near mid-fringe.

### Stage 2 — Extract phase noise with known detection parameters

Subtract the detection noise contribution from each step's variance:

$$\mathrm{Var}_i[P({\varphi_k})] - \alpha\,\bar P_k(1-\bar P_k) - \sigma_\mathrm{tech}^2
= B^2\sigma_\mathrm{shot}^2\,\sin^2(\varphi_k + \varphi_\mathrm{AI})$$

Fit the right-hand side (a single-parameter problem) to obtain $\sigma_\mathrm{shot}$.

### Stage 3 — Decompose total phase noise

The scan-level phase noise $\sigma_\varphi$ (from std of fitted phases $\hat\varphi_{\mathrm{AI},i}$)
is primarily sensitive to inter-scan drift $\Delta_i$. The shot-level noise $\sigma_\mathrm{shot}$
from Stage 2 captures both components:

$$\sigma_\mathrm{shot}^2 = \sigma_\Delta^2 + \sigma_\delta^2$$

The intra-scan component can be estimated as:

$$\sigma_\delta^2 \approx \sigma_\mathrm{shot}^2 - \sigma_\varphi^2$$

(valid when $\sigma_\delta \gg \sigma_\varphi^\mathrm{det}$, i.e. the fit-noise floor is small).

---

## 7. Summary of Observables and What They Measure

| Observable | How computed | Measures |
|------------|-------------|----------|
| $\sigma_\varphi = \mathrm{std}(\hat\varphi_i)$ | std of per-scan fitted phases | Scan-level total phase noise (primarily $\sigma_\Delta$) |
| $\sigma_\mathrm{shot}$ | slope of $\mathrm{Var}(P[k])$ vs $\sin^2(\varphi_k+\varphi_\mathrm{AI})$ | Per-shot total phase noise $\sqrt{\sigma_\Delta^2+\sigma_\delta^2}$ |
| $\alpha$ | intercept fit at fringe extrema | QPN + PSN coefficient $\approx 1/N_\mathrm{eff}$ |
| $\sigma_\mathrm{tech}$ | constant floor from extrema fit | Readout / background noise |
| $\sigma_\delta$ | $\sqrt{\sigma_\mathrm{shot}^2 - \sigma_\varphi^2}$ | Intra-scan (fast) phase noise |
| $\sigma_\Delta \approx \sigma_\varphi$ | dominated by inter-scan drift | Slow vibration / drift |

---

## 8. Limitations and Caveats

1. **Linear (small-noise) approximation** — all variance formulae assume
   $B\,\sigma_\mathrm{shot} \ll 1$ (phase noise much less than one fringe period).
   For large phase noise the fringes wash out and the model breaks down.

2. **Quasi-static assumption for $\Delta_i$** — $\Delta_i$ is treated as constant
   within one scan. If the interferometer phase drifts significantly *during* the
   $n \cdot T_c$ scan duration, this assumption fails and $\sigma_\Delta$ is
   overestimated.

3. **Degeneracy at $A = 0.5$** — phase noise and QPN cannot be separated
   when the offset is exactly $0.5$; the two-stage method avoids this by using
   the fringe extrema as reference points.

4. **Intra-scan noise averaging** — $\sigma_\delta$ is estimated as
   $\sqrt{\sigma_\mathrm{shot}^2 - \sigma_\varphi^2}$, which assumes that
   $\delta_k$ averages out in the per-scan phase fit. This is exact for white
   (uncorrelated) intra-scan noise but only approximate for correlated noise.

5. **Residuals are not pure detection noise** — the residuals of the per-scan
   sinusoid fit contain both $\varepsilon_k$ and the intra-scan phase noise
   $\delta_k$ projected onto the fringe slope. They should **not** be used as
   a standalone estimate of $\sigma_\mathrm{det}$.
