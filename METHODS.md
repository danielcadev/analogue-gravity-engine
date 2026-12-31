# Reproduction and measurement notes

The release is an English export of ten completed numerical phases. It contains the solvers, analysis code, tabulated outputs, fingerprints of large files, and the manuscript. The original protocols were fixed before each measurement. The checks below describe the principal decisions and point to the executable tests. The transport checksums in `SHA256SUMS` cover this public edition.

## Three ways to check the study

Run each command from the root of an extracted archive or a clean clone. The scripts write replay data to a fresh `work/run.*` directory. Keep Python assertions enabled.

| Command | Requirements | What it does |
|---|---|---|
| `python3 -B verify.py` | Python 3, NumPy | Checks the distributed files and reconstructs the headline measurements from the reduced tables. |
| `bash reproduce.sh --cpu` | Linux, Bash, GNU coreutils, sed, G++ with C++17 and OpenMP, Python 3 and NumPy | Reintegrates the circular ODE, first-order forced response, independent overlap integral and cubic amplitudes. Compares the four numeric tables at relative tolerance 10⁻⁸ and absolute tolerance 10⁻¹⁰. Runs the phase 9 comparison with the distributed two-dimensional data. |
| `bash reproduce.sh --full` | Same CPU tools plus the recorded HIP platform below | Rebuilds all solvers, runs the CPU and GPU experiments, then analyzes the newly generated outputs. Allow hours and several gigabytes of temporary storage. |

To reanalyze a completed full replay without advancing the fields again, pass the replay directory printed by the script to `bash reproduce.sh --fields RUN_DIRECTORY`. This needs the original `work/data/*.npz` files and the circular binary and timing outputs inside that replay. The small archive excludes these files. The `recorded.sha256` files identify the original inputs or large outputs in each relevant phase. Equal CPU and GPU digests document the original run. Comparing fresh binary values requires the full replay.

The circular solver uses a Ryzen 7 5700X baseline and AMD Radeon RX 9060 XT (gfx1200) with ROCm 7.2.0. The recorded builds used GCC 16.2.1, `-O3` and `-ffp-contract=off`. The host build also uses `-march=native`. The reference environment used Python 3.14 and NumPy 2.5. The full script targets this GPU, and its hardware check requires the model, architecture and ROCm version in the tool output. Timing, compiler behavior and exact agreement can vary between systems.

By default `hipcc` and `rocminfo` must be on the system path. The optional command `AGE_ROCM=image bash reproduce.sh --full` uses [rocm.py](rocm.py) and Bubblewrap with the pinned local read-only ROCm image, a rootless overlay store and device nodes `/dev/kfd` and `/dev/dri/renderD128`. This path expects the image digest in the wrapper to be present already. No images are downloaded by the scripts.

## Phase guide

Each directory keeps its own numerical parameters and output columns. Fractions in CSV files use unit incident flux unless the column specifies another unit. `w` denotes angular frequency, `C` circulation parameter, `R` detector radius and `T` the analysis window end time. `R=inf` denotes a fitted intercept. In filenames for real forcing, the signs of `k` distinguish cosine and sine inputs. The physical incident mode is prepared during extraction.

1. **Circular physics.** [engine.cpp](phase1-2/engine.cpp) evolves the full angular grid. [radial.cpp](phase1-2/radial.cpp) provides an independent ingoing-horizon solution. With C = 1 the spectral meshes have 161 × 32, 321 × 64 and 641 × 128 points, with 10,240, 20,480 and 40,960 steps respectively. Compare 94 mode and frequency pairs at R = 4 and 6, and check the horizon flux at 1. The causal test uses centers 0.8 and 1.2, requiring exterior leakage below 10⁻⁵ and a control arrival within 0.08 of the ray time.
2. **Backend parity.** [run.py](phase1-2/run.py) selects 2, 4, 8 or 16 OpenMP threads per spectral mesh by median pilot time. Each backend warms up for 2,048 steps and runs five timed repetitions. [verify.py](phase1-2/verify.py) compares the stored binary64 words, reports bit equality separately from the 10⁻⁹ numerical tolerance, and checks flux, signs and convergence. The timing columns distinguish synchronized evolution with resident data from the interval including transfers.
3. **Breaking axial symmetry.** [simulate.py](phase3/simulate.py) compares the circular background, ε = 0.05 and 0.10, and a mixed control with ε = 0.05 and an additional 0.035 cos(3θ)/(3r³) in the velocity potential. [verify.py](phase3/verify.py) checks total outgoing energy and mode selection. The total gain includes every resolved outgoing channel.
4. **Quadratic scaling.** [analyze.py](phase4/analyze.py) fits log energy fraction versus log ε at ε = 0.0125, 0.025, 0.0375, 0.05, 0.075 and 0.10. The exponent must lie within 0.01 of two and max(η/ε²)/min(η/ε²) − 1 must be at most 0.01. Controls vary mesh, time window, outer boundary and incident basis.
5. **Far field.** At C = 1, ε = 0.10, fit A and B independently by unweighted least squares to a + b(32/R)² + c(32/R)³ at R = 24, 28, …, 64. Divide the intercepts to estimate K. [forecast.py](phase5/forecast.py) predicts the outer samples before the extended run. [analyze.py](phase5/analyze.py) checks the four withheld radii 68, 72, 76 and 80. The holdout constrains a finite interval.
6. **Reversal.** [analyze.py](phase6/analyze.py) checks channel exchange at C = ±1, reciprocal ratios and equal transfers at C = 0. These are symmetry checks on matched grids. Their near-roundoff residuals measure symmetry preservation.
7. **Initial slope.** [analyze.py](phase7/analyze.py) estimates s = ∂D/∂C at zero with h = 1/160, d(h) = [D(h) − D(−h)]/(2h) and s = [4d(h) − d(2h)]/3. The local linearity criterion uses 1% relative departure with numerical sensitivity and checks a near-unit power exponent. The reference profiles use the long time window and the fine mesh.
8. **Peak and first-order theory.** [analyze.py](phase8/analyze.py) compares the best Δ sample with neighbors and tests quadratic fits using three and five samples where possible. [born.cpp](phase8/born.cpp) solves the forced radial equation. [overlap.cpp](phase8/overlap.cpp) integrates a product of unforced waves to check the ratio independently. The principal large-radius theory uses R = 384. The two-dimensional extrapolation is separate.
9. **Cubic theory.** [cubic.cpp](phase9/cubic.cpp) propagates ±1 and ±3 through order three in ε, including the variation of the detector current. [analyze.py](phase9/analyze.py) expands D consistently through ε² and compares the zero-circulation slope at all 33 frequencies. A second formula in terms of relative complex corrections is checked against the same coefficients.
10. **Range of the prediction.** [simulate.py](phase10/simulate.py) uses inner radius 2/3 and four independent signed circulations per grid. The two main grids have 15 and 30 radial intervals per unit, 32 and 64 angles, and 80 and 160 steps per time unit. At ε = 0.1481 the radial and time resolutions double again at 64 angles. The 240 pulses cover seven deformations. [crosscheck.py](phase10/crosscheck.py) reconstructs the slopes by a separate odd polynomial fit in C and the affine dependence of the corrected slope on ε².

## Error and energy controls

At each frequency the central test is |s_cubic / s_GPU − 1| ≤ 0.02. The [phase 10 analysis](phase10/analyze.py) also adds 3(u_GPU + u_Born)/|s_GPU| to this error. Each u is the largest absolute change from a prescribed numerical variation. The GPU variations are grid, time window, outer fit and differentiation rule. The Born variations are step and cutoff. A direct comparison at R = 64 omits the radial extrapolation and cutoff variations. These are deterministic checks with shared data across frequencies.

The final scan requires a conditioned incident solve (condition number below 10⁵), channel closure within 10⁻⁹ and reversal symmetry within 10⁻⁸. On the 64-angle meshes the limits are 10⁻⁴ for unwanted incident power, 5 × 10⁻⁴ for the spectral flux difference and 10⁻³ for the temporal energy residual. The latter includes both boundaries, normalized by integrated incoming flux. The [control table](phase10/results/controls.csv) reports both resolutions. Some earlier coarse-grid energy residuals exceeded 10⁻³, with a maximum near 0.00206 in phase 8. The fine-grid checks passed.

## Figures and paper

The included figures use the released CSV files. To regenerate them and typeset the paper in a disposable copy, run the following with Matplotlib, NumPy and Tectonic with REVTeX 4.2 available.

```bash
python3 -B figures.py
cd paper
SOURCE_DATE_EPOCH=1798675200 tectonic manuscript.tex
```

Rendering libraries and fonts can change the PDF or PNG bytes. Run the archive integrity check before regenerating these files.
