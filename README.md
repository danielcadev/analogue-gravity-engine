# Analogue Gravity Engine

[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25834630.svg)](https://doi.org/10.5281/zenodo.25834630)
[![Verify](https://github.com/danielcadev/analogue-gravity-engine/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/danielcadev/analogue-gravity-engine/actions/workflows/verify.yml)

**Acoustic superradiance and mode conversion in a quadrupolar draining vortex**

[Manuscript (PDF)](paper/manuscript.pdf) · [LaTeX source](paper/manuscript.tex) · [Reproduction guide](METHODS.md) · [Version 1.0.0](https://doi.org/10.5281/zenodo.25834631) · [MIT license](LICENSE)

A weak deformation of a rotating drain barely changes the peak reflected energy, yet it strongly favors one direction of mode conversion. At the reference parameters, an incoming mode −1 sends **229.24 parts per million** of its energy into +1. With the input reversed, just **47.01 parts per million** reach −1. That is a **4.8763×** difference between two small fractions.

This repository contains the C++ and HIP solvers, reduced measurements, independent radial calculations and checks for phases 1–10. All figures are drawn from the numerical tables. The study concerns classical linear waves in an imposed acoustic flow.

## Verify the results

Run from the repository root with Python 3 and NumPy. The public checks need no GPU or network access.

```bash
python3 -B verify.py
```

The verifier checks SHA-256 hashes, compares the released CPU and GPU tables and their recorded binary fingerprints, refits the transfer data and reconstructs the slope tests. For an independent numerical replay of the radial calculations, use a C++17 compiler with OpenMP and Bash.

```bash
bash reproduce.sh --cpu
```

[Full reproduction](METHODS.md) covers the two-dimensional HIP runs, compiler settings, boundary conditions, acceptance criteria and figure generation. Large binary outputs are excluded. A complete replay regenerates them.

## Circular benchmark

The background velocity is the gradient of

$$
\Phi=-\ln r+C\theta+\frac{\varepsilon}{2r^2}\cos(2\theta).
$$

Sound speed, background density and drainage are unity. With ε = 0 the horizon is at radius 1 and the ergosurface is at √(1 + C²). For positive angular frequency the circular amplification band is 0 < ω < mC. Gain is the ratio of total outgoing to incident energy minus one.

| Mode at C = 1 | Sampled peak frequency | Peak gain | Gain at the threshold |
|---|---:|---:|---:|
| +1 | 0.700 | **21.238%** | −4.24 × 10⁻⁹ |
| +2 | 1.675 | **4.731%** | −9.69 × 10⁻⁹ |

The last column is a fraction. The fine-grid [gain spectrum](phase1-2/results/cpu_80_spectrum.csv) differs from the radial solution by at most 6.54 × 10⁻⁸ in that unit. The original circular and causal benchmarks matched **bit for bit across 32,303,040 stored FP64 values** on the Ryzen 7 5700X and Radeon RX 9060 XT. The [timing and parity record](phase1-2/results/summary.json) shows a 1.57× speedup on the largest mesh and 0.82× on the smallest. These comparisons apply to the recorded builds and loads.

![Circular amplification and the approximate quadratic growth of four conversion fractions](figures/scattering.png)

## What the quadrupole changes

Define **A** as the fraction converted from +1 to −1 and **B** as the fraction converted from −1 to +1 in a separate experiment. Each is normalized by its own incident energy. The ratio K = B/A, contrast D = (B − A)/(B + A) and difference Δ = B − A answer different questions. A large K alone does not imply net amplification.

| Test | Observation |
|---|---|
| [Total gain](phase3/results/peaks.csv) | A finer frequency scan at C = 1 found a peak of 21.23822% for ε = 0 and 21.23488% for ε = 0.10. None of 92 samples above the circular threshold showed net gain for input +1 in the four tested backgrounds. |
| [Quadratic scaling](phase4/results/fits.csv) | At C = 1, ω = 0.700 and R = 32, six ε values gave exponents 2.00028 for A and 2.00280 for B. All four measured channels followed ε² to the stated tolerance. |
| [Large-radius limit](phase5/results/limits.csv) | At ε = 0.10, C = 1 and ω = 0.700, K rose from 4.8470 at R = 32 to 4.8691 at R = 64. Separate extrapolations of A and B gave K ≈ 4.8763 as R → ∞. Four [additional radii](phase5/results/holdout.csv) tested the fit. |
| [Reversing circulation](phase6/results/summary.json) | Reversal exchanged A and B. The largest reversal or zero-spin residual was 2.46 × 10⁻¹³. At C = 0, the maximum deviation of K from one was 8.03 × 10⁻¹⁴. |
| [Weak circulation](phase7/results/scaling.csv) | At ε = 0.10 and ω = 0.700, D ≈ 0.9223 C near C = 0. |
| [Peak difference](phase8/results/peaks.csv) | At the same ε and ω, Δ peaked near **C ≈ 0.635** by interpolation. The largest measured sample was 243.072 ppm at C = 0.6375. The peak moves with frequency. |

![Detector-radius extrapolation and the peak of the transferred-energy difference](figures/conversion.png)

## How far does the cubic calculation work?

The [radial expansion](phase9/cubic.cpp) keeps the circular flow exact and expands the conversion amplitude in ε. Its first nonzero terms are linear and cubic. Their interference corrects the energy at order ε⁴. The test observable is the **slope of D at zero circulation**. The [paper](paper/manuscript.pdf) derives the forcing, the detector current and the normalization of the incident channels.

At ε = 0.10, the [first-order calculation](phase9/results/slopes.csv) passed the 2% criterion at 28 of 33 frequencies. The cubic calculation passed all 33. Across [seven deformations](phase10/results/summary.csv) and ω = 0.500 to 1.300 in steps of 0.025, **231/231** extrapolated slopes passed. The maximum relative error was **0.4049%** at ε = 0.1481 and ω = 0.850, or **0.4249%** with the numerical sensitivity margin. The [direct R = 64 comparison](phase10/results/slopes.csv) also passed all 231 cases.

![Slope versus frequency and worst relative error at each deformation](figures/born.png)

**Scope.** The innermost circular boundary must satisfy |ε| < rᵢ²(1 − rᵢ). Its largest possible upper bound is **4/27 ≈ 0.148148**, attained by choosing rᵢ = 2/3. The highest tested ε was **0.1481**, strictly below that bound. The scan establishes neither the accuracy at untested points nor convergence of the full series. The extrapolated radius is a numerical estimate. The fluid has no dispersion, viscosity or backreaction. No claim of scientific priority is made.

## Scientific context

- [Unruh (1981)](https://doi.org/10.1103/PhysRevLett.46.1351) and [Visser (1998)](https://doi.org/10.1088/0264-9381/15/6/024) develop the acoustic horizon framework and distinguish horizons from ergosurfaces.
- [Berti, Cardoso and Lemos (2004)](https://doi.org/10.1103/PhysRevD.70.124006) give the circular superradiant flux relation and peak gains.
- [Dolan, Oliveira and Crispino (2011)](https://doi.org/10.1016/j.physletb.2011.06.013) analyze the draining-vortex Aharonov–Bohm effect. [Dolan and Oliveira (2013)](https://doi.org/10.1103/PhysRevD.87.124038) give the radial scattering formulation.
- [Torres, Patrick, Coutant, Richartz, Tedford and Weinfurtner (2017)](https://doi.org/10.1038/nphys4151) report laboratory rotational superradiance and discuss mode mixing from flow asymmetries.
- [Ribeiro, Zilhão and Cardoso (2022)](https://doi.org/10.1103/PhysRevD.105.084004) study superradiance in time-dependent binary systems. The present quadrupole is stationary and preserves frequency.

## Citation

Use the [version DOI](https://doi.org/10.5281/zenodo.25834631) for the exact measurements in this study. The [concept DOI](https://doi.org/10.5281/zenodo.25834630) identifies all versions.

> Daniel Javier Castrillón Pertuz (2026). *Analogue Gravity Engine — Acoustic superradiance and mode conversion in a quadrupolar draining vortex* (Version 1.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25834631](https://doi.org/10.5281/zenodo.25834631)

```bibtex
@software{castrillon_pertuz_2026_age,
  author    = {Castrillón Pertuz, Daniel Javier},
  title     = {Analogue Gravity Engine — Acoustic superradiance and mode conversion in a quadrupolar draining vortex},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25834631},
  url       = {https://doi.org/10.5281/zenodo.25834631}
}
```

The [archived ZIP](https://zenodo.org/records/25834631/files/analogue-gravity-engine-1.0.0.zip?download=1) matches the Git archive of [tag v1.0.0](https://github.com/danielcadev/analogue-gravity-engine/tree/v1.0.0). Zenodo also provides the [standalone manuscript](https://zenodo.org/records/25834631/files/manuscript.pdf?download=1).

```text
SHA-256
aa9aa907cbef9e100ba33c6d155f68013d5c338b881e747c8956e59a5e2ebd2b  analogue-gravity-engine-1.0.0.zip
85bd7441c3d8e661c16bea9390a76be99c18ec7f5bb7b71a3985964e4dcbce6c  manuscript.pdf
```

Released under the [MIT License](LICENSE).
