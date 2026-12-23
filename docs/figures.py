"""Draw the two README figures from the stored data and one launch video.

    uv run python docs/figures.py

Run from the project root, after coilgun-measure and coilgun-compare. Needs ffmpeg on PATH.
Writes docs/results-light.png, docs/results-dark.png and docs/launch.gif.
"""
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from coilgun import compare as c, cst
from coilgun.models import Model2, model1_coenergy

DOCS = Path("docs")
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", mute="#59636e", grid="#d8dee4", m1="#12806c", m2="#bf5a1f"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", mute="#9198a1", grid="#262c36", m1="#1fa58d", m2="#d9763a"),
}

# launch.gif
PULSE_MS = 45
CROP_Y0, CROP_Y1 = 960, 1440      # rows of the upright 1080x1920 frame
WIDTH = 840                       # output width in pixels
STEP_MS = 90                      # display time of one frame; the real spacing is 1/240 s
HOLD_MS = 1800                    # pause on the last frame


def results_figure():
    pulse, u, err = c.load_measurements()
    z, coil, slug, mu_r, amps = c.Z_GRID, c.COIL, c.SLUG, c.MU_R, c.CURRENT_A
    model = Model2(slug, **c.MODEL2_RESOLUTION)
    w1 = model1_coenergy(z, coil, slug, mu_r, amps)
    w2 = model.coenergy(model.projections(z, c.coil_field(), amps), mu_r)
    t = np.linspace(0.030, 0.065, 71)
    u1, u2, u3 = (c.speeds(w, t)[0] for w in (w1, w2, cst.coenergy(z)))
    zc, f = cst.force()
    keep = np.abs(zc) <= 0.0451

    for name, k in THEMES.items():
        plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": k["ink"],
                             "axes.labelcolor": k["mute"], "xtick.color": k["mute"], "ytick.color": k["mute"]})
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=k["bg"], width_ratios=(1, 1))
        dots = dict(ls="", marker="o", ms=5.5, mfc=k["bg"], mec=k["ink"], mew=1.3, label="CST")

        a.axhline(0, color=k["grid"], lw=1)
        a.plot(z * 1e3, np.gradient(w1, z) * 1e3, color=k["m1"], lw=2, label="Model I")
        a.plot(z * 1e3, np.gradient(w2, z) * 1e3, color=k["m2"], lw=2, label="Model II")
        a.plot(zc[keep] * 1e3, f[keep] * 1e3, **dots)
        a.set(xlim=(-45, 45), ylim=(-24, 24), xticks=range(-40, 41, 20), yticks=range(-20, 21, 10),
              xlabel="slug position from the coil centre (mm)", ylabel="axial force (mN)")
        a.set_title("Force on the slug at 4 A", loc="left", fontsize=13, pad=12)

        b.plot(t * 1e3, u1, color=k["m1"], lw=2, label="Model I")
        b.plot(t * 1e3, u2, color=k["m2"], lw=2, label="Model II")
        b.plot(t[5::10] * 1e3, u3[5::10], **dots)
        b.errorbar(pulse * 1e3, u, yerr=err, fmt="D", ms=7, color=k["ink"], mec=k["bg"], mew=1.2,
                   elinewidth=1.6, zorder=5, label="measured")
        b.set(xlim=(30, 65), ylim=(0.45, 1.2), xlabel="pulse length (ms)", ylabel="exit speed (m/s)")
        b.set_title("Exit speed", loc="left", fontsize=13, pad=12)
        b.legend(frameon=False, loc="lower right", labelcolor=k["ink"], fontsize=11)
        a.legend(frameon=False, loc="upper right", labelcolor=k["ink"], fontsize=11)

        for ax in (a, b):
            ax.set_facecolor(k["bg"])
            ax.grid(color=k["grid"], lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7)
            ax.spines[:].set_visible(False)
        fig.tight_layout(w_pad=3)
        fig.savefig(DOCS / f"results-{name}.png", dpi=160, facecolor=k["bg"])
        plt.close(fig)


def upright_frames(path):
    """Every frame between CROP_Y0 and CROP_Y1, with the frame numbers of tracks.json."""
    h = CROP_Y1 - CROP_Y0
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough", "-vf",
                          f"crop=1080:{h}:0:{CROP_Y0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, 1080, 3)


def launch_gif():
    track = next(t for t in json.loads((c.RESULTS / "tracks.json").read_text()) if t["pulse_ms"] == PULSE_MS)
    frames = upright_frames(Path("Videos") / f"pulse_{PULSE_MS}ms.mp4")
    seen = {d["frame"]: d for d in track["detections"]}
    fitted = track["fitted_frames"]
    k = WIDTH / 1080
    big, small = (ImageFont.load_default(size) for size in (30, 19))

    images = []
    for n in range(fitted[0] - 9, fitted[-1] + 1):
        im = Image.fromarray(frames[n]).resize((WIDTH, round(frames.shape[1] * k)), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        for m in fitted:
            if m <= n:
                x, y = seen[m]["cx"] * k, (seen[m]["cy"] - CROP_Y0) * k
                d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ffb45e", outline="#1a0f07", width=1)
        if n >= fitted[0]:
            i = max(j for j, m in enumerate(fitted) if m <= n)
            text = f"{track['t_s'][i] * 1e3:.1f} ms   {track['distance_m'][i] * 1e2:.1f} cm"
        else:
            text = "inside the coil"
        d.text((WIDTH - 24, im.height - 52), text, font=big, fill="#ffffff", anchor="rm")
        d.text((WIDTH - 24, im.height - 22), f"{PULSE_MS} ms pulse, 240 fps", font=small, fill="#b9c0c7", anchor="rm")
        images.append(im)

    sample = Image.fromarray(np.vstack([np.asarray(images[0]), np.asarray(images[-1])]))
    palette = sample.quantize(256, method=Image.Quantize.MEDIANCUT)
    out = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    out[0].save(DOCS / "launch.gif", save_all=True, append_images=out[1:], loop=0, optimize=True,
                duration=[STEP_MS] * (len(out) - 1) + [HOLD_MS])
    print(f"launch.gif: {len(out)} frames, {(DOCS / 'launch.gif').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    launch_gif()
    results_figure()
