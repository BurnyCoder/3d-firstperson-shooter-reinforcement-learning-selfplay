#!/usr/bin/env bash
# Local: copy the static results site plus already-committed figures/media into one folder.
# Global: the GitHub Pages workflow and local preview publish identical bytes; nothing is regenerated here.
# Usage: bash scripts/assemble_site.sh OUTPUT_DIR   (run `uv run python scripts/build_readme_assets.py` first if results changed)
set -euo pipefail  # Local: stop on the first missing input instead of publishing a partial site.
out="${1:?usage: assemble_site.sh OUTPUT_DIR}"
root="$(cd "$(dirname "$0")/.." && pwd)"  # Local: repository root, independent of the caller's directory.
rm -rf "$out" && mkdir -p "$out/figures" "$out/media"
cp -r "$root/site/." "$out/"  # Local: index.html, app.js, style.css and data/results.json.
cp "$root"/docs/figures/*.png "$out/figures/"  # Local: generated overview figures (PNG only; SVGs stay in git).
cp "$root/docs/media/duel-gameplay.gif" "$root/docs/media/duel-gameplay.mp4" "$out/media/"
touch "$out/.nojekyll"  # Local: serve files as-is; https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages#static-site-generators
