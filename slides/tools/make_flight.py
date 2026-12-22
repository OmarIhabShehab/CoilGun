"""Frames of the 45 ms launch for the measurement scene.

    uv run python slides/tools/make_flight.py     (from the project root)

Writes slides/assets/flight_45ms/NNN.jpg (NNN = frame number in tracks.json) and
flight.json: the crop offset and the pixel positions of the 1 cm wall dashes, found
as in coilgun.measure.measure_scale. The pictures are re-encoded from raw pixels, so
none of the phone's metadata (such as location) is carried over.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from coilgun.measure import DASH_X_RANGE, DASH_Y_RANGE, measure_scale, read_roi_frames, ROI_Y0

VIDEO, W, Y0, H = Path("Videos/pulse_45ms.mp4"), 1080, 1080, 400
FIRST, LAST = 31, 66
OUT = Path("slides/assets/flight_45ms")


def dashes():
    """(x, y) pixels of every detected dash, in full-picture coordinates."""
    frames = read_roi_frames(VIDEO)
    pitch = measure_scale(frames)[0]
    gray = ndimage.gaussian_filter(frames[:11].mean(axis=(0, 3)), 1.0)
    dark = ndimage.median_filter(gray, size=(1, 25)) - gray
    x0, x1 = DASH_X_RANGE
    ticks, best = np.arange(0, x1 - x0, pitch), (-np.inf, 0, 0.0)
    for y in range(DASH_Y_RANGE[0] - ROI_Y0, DASH_Y_RANGE[1] - ROI_Y0, 2):
        prof = dark[y - 3:y + 4, x0:x1].max(axis=0)
        for phase in np.arange(0, pitch, 0.5):
            idx = (phase + ticks).astype(int)
            score = prof[idx[idx < x1 - x0]].mean()
            if score > best[0]:
                best = (score, y, phase)
    _, y, phase = best
    prof = dark[y - 4:y + 5].max(axis=0)
    xs = []
    for guess in x0 + phase + ticks:
        i = int(round(guess))
        w = prof[i - 5:i + 6].clip(0)
        if w.max() > 6:
            xs.append(i - 5 + float((w * np.arange(11)).sum() / w.sum()))
    return pitch, xs, y + ROI_Y0


OUT.mkdir(parents=True, exist_ok=True)
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(VIDEO), "-fps_mode", "passthrough", "-vf",
                      f"crop={W}:{H}:0:{Y0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
for i in range(FIRST, LAST + 1):
    Image.fromarray(fr[i]).save(OUT / f"{i:03d}.jpg", quality=92)
pitch, xs, y = dashes()
json.dump(dict(first=FIRST, last=LAST, y0=Y0, width=W, height=H, px_per_cm=pitch, dash_x=xs, dash_y=y),
          open(OUT / "flight.json", "w"))
print(pitch, np.round(xs, 1), y)
# winding pitch, for the drawing of the coil: dominant period across the lit turns
row = fr[FIRST, 80:160, 610:1060].astype(float).mean(axis=(0, 2))
row -= ndimage.uniform_filter1d(row, 41)
f = np.abs(np.fft.rfft(row * np.hanning(row.size), 16384))
print("turn period on the outer layer [px]:", 1 / np.fft.rfftfreq(16384)[60:][f[60:].argmax()])
