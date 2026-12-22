#!/usr/bin/env bash
# Render every scene and export the talk.
#
#   slides/build.sh            preview quality (480p15) -> slides/dist/preview.html
#   slides/build.sh final      1080p60 -> slides/dist/CoilGun-talk-1080p.html, slides/dist/CoilGun-talk.pptx
#   slides/build.sh 4k         2160p60 -> slides/dist/CoilGun-talk-4k.html, slides/dist/CoilGun-talk.pptx
#   slides/build.sh final s03  re-render only scenes whose file name contains "s03"
#
# The HTML file is a self-contained reveal.js presentation: it works offline in any
# browser; arrow keys or a clicker advance it, F goes fullscreen.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore

# Scenes in talk order: "file:ClassName". Add new scenes here.
SCENES=(
  "scenes/s01_title.py:TitleScene"
  "scenes/s02_setup.py:SetupScene"
  "scenes/s03_field.py:FieldScene"
  "scenes/s04_model1.py:Model1Scene"
  "scenes/s05_model2.py:Model2Scene"
  "scenes/s06_measure.py:MeasureScene"
  "scenes/s07_results.py:ResultsScene"
  "scenes/s08_close.py:CloseScene"
)

QUALITY="--quality=l"; OUT="preview"
case "${1:-}" in
  final) QUALITY="--quality=h"; OUT="CoilGun-talk-1080p" ;;
  4k)    QUALITY="--quality=k"; OUT="CoilGun-talk-4k" ;;
esac
FILTER="${2:-}"

classes=()
for entry in "${SCENES[@]}"; do
  file="${entry%%:*}"; cls="${entry##*:}"
  classes+=("$cls")
  if [[ -n "$FILTER" && "$file" != *"$FILTER"* ]]; then continue; fi
  echo "==> rendering $cls ($QUALITY)"
  uv run --group slides manim-slides render "$QUALITY" "$file" "$cls"
done

mkdir -p dist
echo "==> exporting dist/$OUT.html"
uv run --group slides manim-slides convert "${classes[@]}" "dist/$OUT.html" --one-file --offline \
  -ctitle="Coil Gun" -ccontrols=true -cprogress=true -cslide_number=false -cbackground_color="#FBFCFE"
if [[ "$OUT" != "preview" ]]; then
  echo "==> exporting dist/CoilGun-talk.pptx"
  uv run --group slides manim-slides convert "${classes[@]}" dist/CoilGun-talk.pptx
fi
echo "done: slides/dist/$OUT.html"
