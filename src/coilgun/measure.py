"""Measure the exit speed of the coil-gun slug from 240 fps slow-motion videos.

Speeds are written u (velocity, as in the CIE 328 lectures).

Pipeline, per video
-------------------
1. Decode the region of interest (ROI) of every frame with ffmpeg. The phone
   stores 240 fps slow motion as 30 fps playback; the first frame is a still
   preview and is skipped, the remaining frames are exactly 1/240 s apart.
2. Spatial scale: fit a regular comb to the row of 1 cm dashes drawn on the
   wall behind the setup -> pixels per metre *in the plane of the wall*.
3. Track the slug: subtract the per-pixel median background, threshold the
   colour difference, clean the mask morphologically and keep the largest blob.
   Its centroid is used (the slug tumbles, so its tips are unreliable).
4. Keep the frames where the slug has fully left the coil and is still wholly
   in view, and fit distance along the path against time:
     - u_exit : quadratic fit, velocity extrapolated to the moment the slug
                clears the coil (the recommended "exit speed"),
     - u_early: robust (Theil-Sen) line over the first ~40 ms after exit,
     - u_mean : robust line over the whole tracked window,
     - decel  : deceleration from the quadratic fit (friction on the bar).
   Statistical errors come from bootstrapping the tracked frames.
5. Depth correction: the slug travels closer to the camera than the wall, so
   it looks larger than the wall scale implies. All speeds are divided by
   DEPTH_FACTOR (see its definition below).

Run from the project root (needs ffmpeg on PATH):
    uv run coilgun-measure                 # reads Videos/, writes results/
    uv run coilgun-measure --videos DIR --out DIR

Videos are named pulse_<T>ms.mp4; the pulse length T is read from the name.
"""
import argparse
import csv
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import theilslopes


# --------------------------------------------------------------------------
# Experiment constants
# --------------------------------------------------------------------------
CAPTURE_FPS = 240.0          # true capture rate of the slow-motion videos
DASH_PITCH_M = 0.01          # wall dashes are 1 cm apart

# The slug moves in a plane closer to the camera than the wall dashes, so its
# apparent size (and speed) is inflated by this factor relative to the wall
# scale. Measured from the slug's known dimensions seen at the wall scale:
#   diameter 3.1 mm  -> 3.3-3.5 mm apparent (videos 1-4)  => 1.10 +- 0.05
#   length  18.5 mm  -> ~22.4 mm apparent broadside        => 1.21 +- 0.08
# Inverse-variance weighted mean:                           => 1.13 +- 0.05
DEPTH_FACTOR = 1.13
DEPTH_FACTOR_ERR = 0.05

# --------------------------------------------------------------------------
# Image-analysis parameters (pixel coordinates of the upright 1080x1920 frame)
# --------------------------------------------------------------------------
ROI_Y0, ROI_Y1, ROI_X1 = 1100, 1500, 620   # decoded region: rows y0..y1, cols 0..x1
DASH_Y_RANGE = (1150, 1260)                # rows searched for the dash line
DASH_X_RANGE = (150, 540)                  # columns with clean wall (left of the coil)
DASH_PITCH_SEARCH_PX = (42.0, 62.0)        # plausible dash spacing in pixels
SLUG_Y_RANGE = (1180, 1440)                # band the slug travels through
SLUG_X_MAX = 560                           # right edge of the band (coil face)
DIFF_THRESHOLD = 30.0                      # RGB distance from background
MIN_BLOB_AREA_PX = 400                     # smaller blobs are noise
MAX_FRAME_GAP = 3                          # detections further apart split the track
EDGE_MARGIN_PX = 5                         # slug must be this far from coil/frame edge
MIN_AREA_FRACTION = 0.6                    # drop partly-segmented frames
EARLY_WINDOW_S = 0.042                     # "first 40 ms" window (10 frames)
N_BOOTSTRAP = 1000
RNG_SEED = 0


@dataclass
class Detection:
    frame: int        # index after dropping the preview frame (time = frame / fps)
    area: int
    cx: float
    cy: float
    xmin: int
    xmax: int


@dataclass
class Result:
    video: str
    pulse_ms: int
    px_per_cm_wall: float
    px_per_cm_wall_err: float
    n_dashes: int
    first_frame: int
    last_frame: int
    n_frames_fit: int
    u_exit: float
    u_exit_err_stat: float
    u_exit_err_total: float
    u_early: float
    u_early_err_stat: float
    u_mean: float
    u_mean_err_stat: float
    decel: float
    decel_err: float


# --------------------------------------------------------------------------
# Video I/O
# --------------------------------------------------------------------------
def read_roi_frames(path: Path) -> np.ndarray:
    """Decode the ROI of every frame as float32 RGB, preview frame dropped.

    ffmpeg applies the stored rotation before the crop, so coordinates refer to
    the upright 1080x1920 picture. Returns an array (n_frames, h, w, 3).
    """
    w, h = ROI_X1, ROI_Y1 - ROI_Y0
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough",
         "-vf", f"crop={w}:{h}:0:{ROI_Y0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return frames[1:].astype(np.float32)


# --------------------------------------------------------------------------
# Step 2: spatial scale from the wall dashes
# --------------------------------------------------------------------------
def measure_scale(frames: np.ndarray) -> tuple[float, float, int]:
    """Fit the 1 cm dash comb. Returns (px_per_cm, std. error, n dashes).

    Uses the first frames (slug still inside the coil), averaged to suppress
    flicker. Dark, narrow marks are isolated with a horizontal median high-pass;
    a comb of variable pitch and phase is then scored along each candidate row.
    """
    gray = ndimage.gaussian_filter(frames[:11].mean(axis=(0, 3)), 1.0)
    dark = ndimage.median_filter(gray, size=(1, 25)) - gray   # dark marks > 0
    x0, x1 = DASH_X_RANGE
    span = x1 - x0
    pitches = np.arange(*DASH_PITCH_SEARCH_PX, 0.1)

    best = (-np.inf, 0, 0.0, 0.0)  # score, row, pitch, phase
    for y in range(DASH_Y_RANGE[0] - ROI_Y0, DASH_Y_RANGE[1] - ROI_Y0, 2):
        prof = dark[y - 3:y + 4, x0:x1].max(axis=0)
        for p in pitches:
            phases = np.arange(0, p, 0.5)
            ticks = np.arange(0, span, p)
            idx = (phases[:, None] + ticks[None, :]).astype(int)
            valid = idx < span
            scores = np.where(valid, prof[np.minimum(idx, span - 1)], 0).sum(1) / valid.sum(1)
            k = scores.argmax()
            if scores[k] > best[0]:
                best = (scores[k], y, p, phases[k])
    _, y, pitch, phase = best

    # Refine every dash to a sub-pixel centroid, then fit position vs index.
    prof = dark[y - 4:y + 5].max(axis=0)
    centres = []
    for guess in x0 + phase + np.arange(0, span, pitch):
        i = int(round(guess))
        wgt = prof[i - 5:i + 6].clip(0)
        if wgt.max() > 6:
            centres.append(i - 5 + np.sum(wgt * np.arange(11)) / wgt.sum())
    centres = np.array(centres)
    index = np.round((centres - centres[0]) / pitch)
    (slope, icpt), cov = np.polyfit(index, centres, 1, cov=True)
    return float(slope), float(np.sqrt(cov[0, 0])), len(centres)


# --------------------------------------------------------------------------
# Step 3: slug tracking
# --------------------------------------------------------------------------
def track_slug(frames: np.ndarray) -> list[Detection]:
    ya, yb = SLUG_Y_RANGE[0] - ROI_Y0, SLUG_Y_RANGE[1] - ROI_Y0
    band = frames[:, ya:yb, :SLUG_X_MAX]
    background = np.median(band, axis=0)
    detections = []
    for i, img in enumerate(band, start=1):
        diff = np.sqrt(((img - background) ** 2).sum(-1))
        diff -= np.median(diff)            # remove global brightness flicker
        mask = diff > DIFF_THRESHOLD
        mask = ndimage.binary_opening(mask, np.ones((3, 3)))
        mask = ndimage.binary_closing(mask, np.ones((7, 7)))
        mask = ndimage.binary_fill_holes(mask)
        labels, n = ndimage.label(mask)
        if n == 0:
            continue
        sizes = np.bincount(labels.ravel())[1:]
        if sizes.max() < MIN_BLOB_AREA_PX:
            continue
        ys, xs = np.nonzero(labels == sizes.argmax() + 1)
        detections.append(Detection(i, int(sizes.max()), float(xs.mean()),
                                    float(ys.mean() + SLUG_Y_RANGE[0]),
                                    int(xs.min()), int(xs.max())))
    return detections


def flight_window(dets: list[Detection]) -> list[Detection]:
    """Frames where the slug is fully out of the coil and fully in view."""
    # The flight is the longest run of near-consecutive detections.
    runs, run = [], [dets[0]]
    for a, b in zip(dets, dets[1:]):
        if b.frame - a.frame > MAX_FRAME_GAP:
            runs.append(run)
            run = []
        run.append(b)
    runs.append(run)
    flight = max(runs, key=len)

    coil_face = max(d.xmax for d in flight)
    out = [d for d in flight
           if d.xmax < coil_face - EDGE_MARGIN_PX and d.xmin > EDGE_MARGIN_PX]
    typical = np.median([d.area for d in out])
    return [d for d in out if d.area > MIN_AREA_FRACTION * typical]


# --------------------------------------------------------------------------
# Step 4: kinematics
# --------------------------------------------------------------------------
def distance_along_path(dets: list[Detection]) -> tuple[np.ndarray, np.ndarray]:
    """Time [s] since the first fitted frame and distance [px] along the path."""
    f = np.array([d.frame for d in dets], float)
    x = np.array([d.cx for d in dets])
    y = np.array([d.cy for d in dets])
    ux, uy = theilslopes(x, f)[0], theilslopes(y, f)[0]
    s = ((x - x[0]) * ux + (y - y[0]) * uy) / np.hypot(ux, uy)
    return (f - f[0]) / CAPTURE_FPS, s


def kinematics(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """[u_mean, u_early, u_exit, decel] in the units of s per second."""
    u_mean = theilslopes(s, t)[0]
    early = t <= EARLY_WINDOW_S
    u_early = theilslopes(s[early], t[early])[0]
    a2, a1, _ = np.polyfit(t, s, 2)
    return np.array([u_mean, u_early, a1, -2 * a2])


def bootstrap_errors(t: np.ndarray, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    samples = []
    while len(samples) < N_BOOTSTRAP:
        i = np.sort(rng.integers(0, len(t), len(t)))
        early = t[i] <= EARLY_WINDOW_S
        if len(set(i)) < 6 or len(set(t[i][early])) < 3:
            continue                      # degenerate resample, draw again
        samples.append(kinematics(t[i], s[i]))
    return np.std(samples, axis=0)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def analyse(path: Path, pulse_ms: int, rng) -> tuple[Result, dict]:
    frames = read_roi_frames(path)
    px_per_cm, px_per_cm_err, n_dashes = measure_scale(frames)
    dets = track_slug(frames)
    window = flight_window(dets)
    t, s_px = distance_along_path(window)

    # pixels -> metres in the slug's plane (one dash pitch = DASH_PITCH_M)
    px_per_m_slug = px_per_cm / DASH_PITCH_M * DEPTH_FACTOR
    s = s_px / px_per_m_slug
    u_mean, u_early, u_exit, decel = kinematics(t, s)
    e_mean, e_early, e_exit, e_decel = bootstrap_errors(t, s, rng)
    rel_scale = np.hypot(DEPTH_FACTOR_ERR / DEPTH_FACTOR, px_per_cm_err / px_per_cm)

    result = Result(
        video=path.name, pulse_ms=pulse_ms,
        px_per_cm_wall=px_per_cm, px_per_cm_wall_err=px_per_cm_err, n_dashes=n_dashes,
        first_frame=window[0].frame, last_frame=window[-1].frame, n_frames_fit=len(window),
        u_exit=u_exit, u_exit_err_stat=e_exit,
        u_exit_err_total=float(np.hypot(e_exit, u_exit * rel_scale)),
        u_early=u_early, u_early_err_stat=e_early,
        u_mean=u_mean, u_mean_err_stat=e_mean,
        decel=decel, decel_err=e_decel)
    track = {"video": path.name, "pulse_ms": pulse_ms,
             "detections": [asdict(d) for d in dets],
             "fitted_frames": [d.frame for d in window],
             "t_s": t.tolist(), "distance_m": s.tolist()}
    return result, track


def plot(tracks: list[dict], results: list[Result], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, tr, r in zip(axes.flat, tracks, results):
        t = np.array(tr["t_s"]) * 1e3
        s = np.array(tr["distance_m"]) * 1e2
        tt = np.linspace(0, t.max(), 100)
        ax.plot(t, s, "o", color="#257de0", ms=6, mec="white", mew=1.5, label="tracked centroid")
        ax.plot(tt, np.polyval(np.polyfit(t, s, 1), tt), color="#666666", lw=1.5, label="linear fit")
        ax.plot(tt, np.polyval(np.polyfit(t, s, 2), tt), color="#f47230", lw=2, label="quadratic fit")
        ax.set_title(f"{r.pulse_ms} ms pulse:  u_exit = {r.u_exit:.2f} ± {r.u_exit_err_stat:.2f} m/s",
                     loc="left", fontsize=10, color="#191919")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
        ax.tick_params(colors="#666666")
    for ax in axes[1]:
        ax.set_xlabel("time after the slug clears the coil (ms)", color="#666666")
    for ax in axes[:, 0]:
        ax.set_ylabel("distance travelled (cm)", color="#666666")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--videos", type=Path, default=Path("Videos"),
                    help="folder with the phone videos, named pulse_<T>ms.mp4 (default: Videos)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    args = ap.parse_args()

    videos = {}
    for path in args.videos.glob("*.mp4"):
        match = re.fullmatch(r"pulse_(\d+)ms", path.stem)
        if match is None:
            raise SystemExit(f"{path.name}: expected a name like pulse_35ms.mp4")
        videos[int(match.group(1))] = path
    if not videos:
        raise SystemExit(f"no .mp4 files in {args.videos}")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    results, tracks = [], []
    for pulse, path in sorted(videos.items()):
        print(f"analysing {path.name} ({pulse} ms) ...", flush=True)
        r, tr = analyse(path, pulse, rng)
        results.append(r)
        tracks.append(tr)

    with open(args.out / "exit_speeds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(results[0])))
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in asdict(r).items()})
    (args.out / "tracks.json").write_text(json.dumps(tracks, indent=1))
    plot(tracks, results, args.out / "distance_vs_time.png")

    print(f"\nDepth factor {DEPTH_FACTOR} ± {DEPTH_FACTOR_ERR}; speeds in m/s "
          "(± statistical; total includes scale)")
    print(f"{'pulse':>6} {'scale px/cm':>12} {'u_exit':>18} {'u_early':>14} {'u_mean':>14} {'decel m/s²':>12}")
    for r in results:
        print(f"{r.pulse_ms:>4} ms {r.px_per_cm_wall:>12.2f} "
              f"{r.u_exit:>6.2f} ± {r.u_exit_err_stat:.2f} ({r.u_exit_err_total:.2f}) "
              f"{r.u_early:>6.2f} ± {r.u_early_err_stat:.2f} "
              f"{r.u_mean:>6.2f} ± {r.u_mean_err_stat:.2f} "
              f"{r.decel:>7.1f} ± {r.decel_err:.1f}")
    print(f"\nwrote {args.out}/exit_speeds.csv, tracks.json, distance_vs_time.png")


if __name__ == "__main__":
    main()
