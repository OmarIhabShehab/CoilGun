# Coil gun

A 300-turn coil carries about 4 A for a few hundredths of a second and throws a steel slug out at about 1 m/s. We calculated the force with two models of our own, simulated it in CST Studio Suite, built the launcher, and measured the exit speed from 240 fps video.

<p align="center"><img src="docs/launch.gif" width="840" alt="Slow-motion video of the 45 ms launch. The slug leaves the coil to the left, and a dot marks its centre in every frame."></p>

<p align="center"><sub>The 45 ms launch, about 20 times slower than real time. Each dot is the tracked centre of the slug in one frame.</sub></p>

**[Interactive simulator](https://omarihabshehab.github.io/CoilGun/)** &nbsp;·&nbsp; **[Report](Report.pdf)** &nbsp;·&nbsp; **[Theory report](TheoryReport.pdf)** &nbsp;·&nbsp; **[Slides](https://github.com/YoussefMohamedIbrahim/CoilGun/releases/latest)**

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.png">
  <img src="docs/results-light.png" alt="Two charts. Left: force against slug position, where Model II and CST overlap and peak near 20 mN while Model I peaks near 13 mN. Right: exit speed against pulse length, with six measured launches close to Model II and CST.">
</picture>

| | Peak force | Work, start to centre | Mean error in exit speed |
|---|---|---|---|
| **Model I**, the slug as one dipole | 13.4 mN | 0.232 mJ | 23.6% |
| **Model II**, magnetization solved along the slug | 20.2 mN | 0.364 mJ | 5.5% |
| **CST Studio Suite** | 20.1 mN | 0.360 mJ | 5.5% |
| **Neural network**, trained on CST and Model II | 20.1 mN | 0.364 mJ | 5.6% |

- **One dipole is not enough.** The slug is 12 radii long, so its middle is hardly demagnetized. Model I misses this and gives a third less force than CST.
- **Model II and CST agree.** Their peak forces differ by 0.13 mN, which is one pixel of the exported CST plot. The two use different numerical methods.
- **The best pulse is about 46 ms.** It ends as the slug passes the centre of the coil. With a longer pulse the coil pulls the slug back.

| Pulse | 35 ms | 40 ms | 45 ms | 50 ms | 55 ms | 60 ms |
|---|---|---|---|---|---|---|
| **Measured (m/s)** | 0.96 ± 0.06 | 1.11 ± 0.04 | 0.99 ± 0.03 | 1.00 ± 0.04 | 1.07 ± 0.03 | 0.83 ± 0.02 |
| Model I | 0.63 | 0.70 | 0.76 | 0.80 | 0.81 | 0.81 |
| Model II | 0.92 | 0.99 | 1.02 | 1.01 | 0.95 | 0.87 |
| CST | 0.92 | 0.98 | 1.01 | 1.00 | 0.95 | 0.86 |

The errors are statistical. The length calibration adds about 4%, the same for all six launches. No model parameter was fitted to the measured speeds.

### What is still open

The 5.5% does not prove the launch model. [Section 5.3 of the report](Report.pdf) works out what each of these could change:

- **One shot per pulse.** The 40 and 55 ms launches are about 10% faster than Model II, and we cannot tell how much of that is scatter.
- **The slug.** Its mass and dimensions give 5.0 g/cm³, but steel is about 7.85 g/cm³, so a measurement is off or the slug is not a solid cylinder. The permeability (500) is assumed.
- **Friction and current.** Friction inside the coil is left out, and the current waveform was not recorded.

## Hardware

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="hardware/schematic-dark.svg">
  <img src="hardware/schematic-light.svg" width="800" alt="Coil driver schematic: supply, fuse, switch, coil with flyback diode, IRLZ44N MOSFET driven from an Arduino, and a current shunt.">
</picture>

An Arduino sets the pulse length and a logic-level MOSFET switches the coil. When it turns off, the flyback diode carries the coil current. The parts list, the board layout and the firing sketch are in [`hardware/`](hardware).

## From video to speed

1. **Scale.** The 1 cm marks on the wall give the scale, about 51 pixels per centimetre.
2. **Track.** The median of all frames is the background. The largest region that differs from it is the slug.
3. **Fit.** A quadratic is fitted to distance against time over 14 to 21 frames. Its slope as the slug clears the coil is the exit speed.
4. **Correct.** The slug is closer to the camera than the wall and looks larger, so speeds are divided by 1.13 ± 0.05.

`results/tracks.json` stores every detection, so each speed can be traced back to single frames.

## Run it

Install [uv](https://docs.astral.sh/uv/) and ffmpeg, then run from this folder:

```bash
uv run coilgun-measure            # videos to results/exit_speeds.csv
uv run coilgun-compare            # models against measurements
uv run coilgun-compare --check    # consistency checks and convergence of Model II
uv run python sensitivity.py      # what each assumption costs (report, section 5)
uv run python theory_checks.py    # the force by three routes, and the demagnetizing factor
uv run python PINN/train.py       # train the network again
```

To open the simulator on your own machine, run `python -m http.server -d website/site 8000` and go to `http://localhost:8000`.

## Files

| Path | Contents |
|---|---|
| `Report.pdf`, `TheoryReport.pdf` | The final report, and the full derivation of both models |
| `src/coilgun/` | Speed measurement, Models I and II, CST curves, the network, and the comparison |
| `CST/` | The CST project, its exported plots, and the curves read from them |
| `PINN/` | Training code and data: 121 CST designs with 1,451 solutions, and designs from Model II |
| `Videos/` | The six launches at 240 fps |
| `results/` | Measured speeds, tracks and comparison tables |
| `hardware/` | Schematic, parts, board layout and Arduino sketch |
| `website/` | The simulator, in plain JavaScript |
| `slides/` | The talk, in Manim |
| `docs/` | The figures on this page and the script that draws them |

The network learns the co-energy and gives the force as its exact derivative. The folder is called `PINN`, but the training uses data only and no field equation.

## Team

CIE 328 Electromagnetic Fields and Waves I, Zewail City, Fall 2026. Team C3-3, instructor Dr Tamer Ashour Ali.

| Member | Work, as listed in the report |
|---|---|
| Youssef Mohamed | Theory and analysis, help with slides, report writing with Omar Ihab |
| [Mohamed Tamer](https://github.com/MohamedO6) | Python code and its analysis, help with hardware |
| Omar Ihab | All hardware work, with help from Mohamed Tamer, and report writing with Youssef Mohamed |
| Mohammed Soliman | CST model and simulations |

All four compared the results and worked on their causes. Mazen Adel is also an author of the theory report.

Youssef Mohamed first published the project at [YoussefMohamedIbrahim/CoilGun](https://github.com/YoussefMohamedIbrahim/CoilGun). This repository starts from that one and adds the final report, the hardware files and the report's extra checks.
