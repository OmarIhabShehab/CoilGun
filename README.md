# Coil Gun

How fast does a steel slug leave a 300-turn coil after a 4 A current pulse of 35–60 ms? Six launches
were filmed at 240 fps, and the measured exit speeds are compared with four predictions: the two models
of `TheoryReport.pdf`, a CST field simulation, and a physics-informed neural network (PINN).

- **[Interactive simulator](https://youssefmohamedibrahim.github.io/CoilGun/)**: change the coil and the slug, fire, compare the predictions.
- **[Slides](https://github.com/YoussefMohamedIbrahim/CoilGun/releases/latest)**: the talk, as an offline HTML file (4K or 1080p) and as PowerPoint.

CIE 328 final project, topic C3, team C3-3, Fall 2026: Youssef Mohamed, Mohamed Tamer, Omar Ihab, Mazen Adel,
Mohammed Soliman. Instructor: Dr Tamer Ashour Ali.

![Measured and predicted exit speeds](results/model_comparison.png)

```
TheoryReport.pdf      theory: coil field, Model I (dipole), Model II (full M(r, z))
Videos/               slow-motion phone videos, one per pulse: pulse_35ms.mp4 … pulse_60ms.mp4
CST/                  CST project, its two exported plots, and the curves read from them (CSV)
PINN/                 training of the network
  cst_data/           CST designs (121 geometries, 1,451 solutions)
  model2_data/        Model II designs around the hardware coil, written by generate_model2.py
  train.py            trains on both → weights.json
src/coilgun/
  measure.py          videos → exit speeds                 (coilgun-measure)
  models.py           coil field, Model I, Model II, launch dynamics
  cst.py              CST plots → force and work curves    (python -m coilgun.cst)
  pinn.py             the network: co-energy and force
  compare.py          predictions vs measurements, checks  (coilgun-compare)
slides/               the talk, in Manim
website/              the interactive simulator (GitHub Pages)
  site/               the published page: plain HTML, CSS and JavaScript, nothing to build
  manim/simulator.py  the Manim scene that the page's layout and motion replicate
  tools/export.py     writes site/data/data.json and the test reference from the Python code
  test/               the page's physics against the Python code
results/              exit_speeds.csv, model_comparison.csv, tracks.json and figures
pyproject.toml        package and dependencies (uv.lock pins exact versions)
```

## Run

Needs [uv](https://docs.astral.sh/uv/) and ffmpeg. From this folder:

```bash
uv run coilgun-measure            # videos → results/exit_speeds.csv        (~1 min)
uv run coilgun-compare            # → results/model_comparison.csv          (~10 s)
uv run coilgun-compare --check    # the report's consistency checks and convergence
uv run python PINN/train.py       # → PINN/weights.json                      (~3 min)
slides/build.sh 4k                # → slides/dist/, the talk (needs LaTeX; about 1.5 h, "final" is 1080p and faster)
```

## Website

```bash
python3 -m http.server -d website/site 8000                    # then open http://localhost:8000
node --test website/test/                                      # checks the JavaScript physics
uv run --group slides python website/tools/export.py           # after a change in results/, CST/ or PINN/
```

The page solves Model I and Model II live in the browser for any coil and slug. Model II's force is
within 0.4% of peak of the Python code on four very different designs. CST is available for the hardware coil
only, and the network only inside its training range. Every push to `main` that touches `website/` publishes it
(`.github/workflows/pages.yml`).

## Results

| Pulse | Measured exit speed | Model I | Model II | CST | PINN |
|---|---|---|---|---|---|
| 35 ms | 0.96 ± 0.06 m/s | 0.63 m/s (−34.4%) | 0.92 m/s (−4.5%) | 0.92 m/s (−5.1%) | 0.92 m/s (−5.1%) |
| 40 ms | 1.11 ± 0.04 m/s | 0.70 m/s (−36.3%) | 0.99 m/s (−10.6%) | 0.98 m/s (−11.1%) | 0.99 m/s (−10.8%) |
| 45 ms | 0.99 ± 0.03 m/s | 0.76 m/s (−23.4%) | 1.02 m/s (+2.7%) | 1.01 m/s (+2.1%) | 1.02 m/s (+2.6%) |
| 50 ms | 1.00 ± 0.04 m/s | 0.80 m/s (−20.3%) | 1.01 m/s (+0.8%) | 1.00 m/s (+0.3%) | 1.01 m/s (+0.9%) |
| 55 ms | 1.07 ± 0.03 m/s | 0.81 m/s (−23.9%) | 0.95 m/s (−10.5%) | 0.95 m/s (−10.8%) | 0.96 m/s (−10.4%) |
| 60 ms | 0.83 ± 0.02 m/s | 0.81 m/s (−3.1%) | 0.87 m/s (+3.7%) | 0.86 m/s (+3.5%) | 0.87 m/s (+3.9%) |
| mean \|error\| | | 23.6% | 5.5% | 5.5% | 5.6% |

The errors in brackets are (model − measured) / measured. The measured
uncertainties are statistical. The length calibration adds a further ±4%
that is common to all pulses.

| Model | Work, start to centre | Best pulse | Max. speed |
|---|---|---|---|
| Model I | 0.232 mJ | 56.9 ms | 0.81 m/s |
| Model II | 0.364 mJ | 46.1 ms | 1.02 m/s |
| CST | 0.360 mJ | 46.2 ms | 1.01 m/s |
| PINN | 0.364 mJ | 46.3 ms | 1.02 m/s |

- **Model I is too weak.** It treats the slug as one dipole with a single
  demagnetizing factor (N_m = 0.068), which caps χ_eff at 14.8. For a rod 12
  radii long this badly underestimates the magnetization in the middle of the
  slug. It also puts the best pulse too late (57 ms).
- **Model II matches the data to about 5%.** It solves for M(r, z) and gives
  1.6 times more work. That reproduces the size of the speeds, the best pulse
  near 45 ms, and the pull-back drop at 60 ms.
- **CST confirms Model II.** Peak force 20.1 mN against 20.2 mN, work 1% lower,
  exit speeds within 0.7%. The two use different numerical methods.
- **The PINN predicts a coil it was not trained on.** Its force is within 1% of peak of CST's. It learned the
  region around this coil from Model II, so this tests the network, not Model II.
- **The 40 and 55 ms shots deviate most**, both about 10% faster than Model II.
  Their neighbours agree within a few percent, so this looks like shot-to-shot
  scatter. There is one shot per pulse.

## Measurement (`measure.py`)

- **Timing.** The phone stores 240 fps slow motion as 30 fps playback. The
  first frame is a still preview and is skipped; every later frame is 1/240 s
  apart.
- **Scale.** A comb is fitted to the row of 1 cm dashes on the wall, using 8–9
  dashes per video. This gives 50.7–51.1 px/cm, each with about 0.3% error.
- **Tracking.** The median of all frames is the background. The colour
  difference from it is thresholded and cleaned up, and the centroid of the
  largest blob is tracked. The centroid is used because the slug tumbles.
- **Window.** Only frames where the slug has fully cleared the coil and is
  still fully in view are used: about 20 frames, or 7 cm of travel.
- **Speeds.** Distance along the path is fitted against time:
  - `u_exit`: from a quadratic fit, extrapolated back to the moment the slug
    clears the coil. **This is the reported exit speed.**
  - `u_early`: a robust line over the first 40 ms, as a cross-check.
  - `u_mean`: a robust line over the whole window.
  - `decel`: the deceleration, from friction on the bar.

  The errors come from 1000 bootstrap resamples of the frames.
- **Depth correction.** The slug travels closer to the camera than the wall, so
  at the wall's scale it looks too big and too fast. Its known size against its
  apparent size gives a factor of 1.13 ± 0.05: 1.10 from the diameter and 1.21
  from the length. All speeds are divided by it. This factor is the largest
  systematic error (±4%).

Outputs: `exit_speeds.csv`, `distance_vs_time.png`, and `tracks.json` (every
per-frame detection, so any number can be traced back to individual frames).

## Models (`models.py`, `cst.py`, `pinn.py`, `compare.py`)

- **Coil field.** The closed form on the axis (report eq. 2). Inside the slug,
  off the axis, the closed form for a finite solenoid sheet integrated over the
  winding.
- **Model I.** Report eq. 4.
- **Model II.** Report Appendix D: a Fourier–Bessel Galerkin solution for M(r, z).
- **Force.** Both models take it from the magnetic coenergy at constant
  current, Fz = dW/dz with W = ½ ∫ M·Bc dV. For Model I this is exactly eq. 4.
- **CST.** Magnetostatic solver, tetrahedral mesh, same dimensions, current and μr.
  The project file has no stored values, so the force is read off the exported
  plot, which adds an uncertainty of up to about 1% to the speeds. A text export can replace `CST/force.csv`.
- **PINN.** A 9–40–40–1 tanh network maps slug position, geometry and μr to the co-energy; the force is its exact
  derivative. Trained on 96 CST designs, which are smaller coils, and 80 Model II designs around the hardware coil.
  80 is the smallest number tried that brings the force error on unseen Model II designs below 3% of peak (2.5%).
  Error on unseen CST designs: 2.3%. Valid up to 15 mm after the slug clears the coil.
- **Launch.** The slug starts at rest on the axis with its centre at the coil's
  entry face. The pulse is ideal (4 A for T, then 0) and there is no friction.
  The exit speed is the speed at t = T.

Parameters:
- Coil: N = 300, 5.5 cm long, 3 cm / 6 cm inner / outer diameter.
- Slug: 18.5 mm × 3.1 mm, 0.703 g.
- **μr = 500**, an average over common steels (not measured).

Checks (`--check`):
- The coil field matches eq. 2 on the axis to 5 decimal places.
- The report's checks pass: G is symmetric, its eigenvalues lie in (0, 1), the
  weak-material limit holds, and one cell with one mode reproduces N_m.
- The work changes by less than 0.1% from 160 to 240 cells.

Not modelled:
- The slug's real position: it slides along the bore floor, not on the axis.
- Friction inside the coil.
- The real current waveform: rise and fall times, any overshoot.
- Eddy currents.
- Saturation. The slug is treated as linear, which is justified because μ0·M
  stays well below steel's ≈ 2 T saturation.
