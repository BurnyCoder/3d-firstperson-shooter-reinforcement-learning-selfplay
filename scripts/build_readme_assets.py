"""Local: regenerate every README number, table, overview figure, GIF and site payload; global: one command, no training.

Usage: `uv run python scripts/build_readme_assets.py` (write) or `--check` (exit 1 if README blocks are stale).
"""

import argparse  # Local: choose write or check mode.
import logging  # Local: report what was regenerated.
import sys  # Local: non-zero exit for stale README in check mode.
from pathlib import Path  # Local: repository-relative outputs.

from ministrike.experiments import overview_figures, readme_results, site_data  # Local: the three modular phases.
from ministrike.records import configure_logging  # Local: shared timestamped terminal/file logging.

ROOT = Path(__file__).resolve().parents[1]  # Local: the repository root, independent of the working directory.

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="only verify README generated blocks")
arguments = parser.parse_args()
configure_logging(ROOT / "runs/report-logs")  # Local: logs stay out of git (runs/ is ignored).
results = readme_results.load_results(ROOT)  # Phase 1: read committed evidence only.
readme = ROOT / "README.md"
current = readme.read_text(encoding="utf-8")
updated = readme_results.inject(current, readme_results.render_blocks(results))  # Phase 2: README blocks.
if arguments.check:
    logging.info("README generated blocks are %s", "current" if updated == current else "STALE")
    sys.exit(0 if updated == current else 1)
readme.write_text(updated, encoding="utf-8", newline="\n")
overview_figures.render_all(results, ROOT / "docs/figures")  # Phase 3: overview figures.
overview_figures.gameplay_gif(ROOT / "docs/media/duel-gameplay.mp4", ROOT / "docs/media/duel-gameplay.gif")
site_data.write_site_data(results, ROOT, ROOT / "site/data/results.json")  # Phase 4: interactive-site payload.
logging.info("Regenerated README blocks, docs/figures, the gameplay GIF and site/data/results.json")
