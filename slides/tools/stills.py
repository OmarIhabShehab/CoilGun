"""Save the frame each slide stops on, for checking layouts without presenting.

    uv run python slides/tools/stills.py TitleScene SetupScene ...   -> slides/.stills/
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / ".stills"


def main(scenes):
    OUT.mkdir(exist_ok=True)
    for scene in scenes:
        cfg = json.loads((HERE / "slides" / f"{scene}.json").read_text())
        for i, slide in enumerate(cfg["slides"]):
            src = HERE / slide["file"]           # paths are relative to the render folder
            dst = OUT / f"{scene}_{i:02d}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.08", "-i", str(src),
                            "-frames:v", "1", "-update", "1", str(dst)], check=True)
            print(dst)


if __name__ == "__main__":
    main(sys.argv[1:])
