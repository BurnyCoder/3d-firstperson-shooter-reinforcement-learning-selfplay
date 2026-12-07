"""Local: build the interactive site's JSON payload; global: the site shows only numbers already in committed evidence.

Curves reuse the project's own log parser and interval accounting (cumulative counters are differenced before
division, see docs/experiment-plots.md). Strict JSON forbids NaN (https://www.rfc-editor.org/rfc/rfc8259#section-6),
so undefined values become null and browsers show a gap rather than a fabricated zero.
"""

import json  # Local: compact, strict JSON output.
import math  # Local: detect NaN/inf before serialization.
from pathlib import Path  # Local: repository-relative paths.

from ministrike.experiments.loss_plots import parse_metrics  # Local: the same metrics parser as the saved galleries.
from ministrike.experiments.readme_results import CONFIRM, GATES, GLOSSARY, MATCH_CI, MODEL_CI  # Local: shared constants.
from ministrike.experiments.training_plot_metrics import interval_metrics  # Local: shared interval-rate definitions.
from ministrike.sim.constants import DT  # Local: simulator tick length for the trace viewer clock.

CURVE_KEYS = ("loss", "policy_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm",
              "reward_outcome", "reward_damage", "reward_total", "round_score", "accuracy", "kills_rate")


def finite(value, digits=5):
    """Local: round finite floats and map NaN/inf to null; global: no invented values in the browser."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(value, digits) if isinstance(value, float) else value


def compact_trace(trace, rounds, seed, endpoint):
    """Local: keep the fields the trace viewer draws; global: positions/controls are copied, never recomputed."""
    outcome = next(row for row in rounds if row["baseline"] == trace["baseline"] and row["side"] == trace["side"]
                   and row["seed"] == trace["seed"])
    steps = [{"tick": step["tick"], "players": [
        {"x": finite(player["position"][0], 3), "z": finite(player["position"][2], 3), "yaw": finite(player["yaw"], 3),
         "health": player["health"], "ammo": player["ammo"], "visible": player["visible"],
         "aim": finite(player["aim_error_degrees"], 2), "control": [finite(value, 3) for value in player["control"]]}
        for player in step["players"]]} for step in trace["steps"]]
    return {"model_seed": seed, "endpoint": endpoint, "opponent": trace["baseline"], "side": trace["side"],
            "world_seed": trace["seed"], "outcome": outcome, "steps": steps}


def build_site_data(results, root):
    """Local: assemble scores, contrasts, curves and traces; global: one payload for every interactive view."""
    root, models, curves, traces = Path(root), [], [], []
    for model in results["models"]:
        models.append({key: model[key] for key in ("seed", "initial", "final", "improvement", "validation_score")})
        rows, _ = parse_metrics((root / CONFIRM / f"seed{model['seed']}/metrics.jsonl").read_bytes())
        derived = interval_metrics(rows)
        curves.append({"seed": model["seed"], "arena_steps": [row["frames"] for row in derived],
                       **{key: [finite(row.get(key)) for row in derived] for key in CURVE_KEYS}})
        for endpoint in ("initial", "final"):
            traces += [compact_trace(trace, model[f"{endpoint}_rounds"], model["seed"], endpoint)
                       for trace in model[f"{endpoint}_traces"]]
    return {"confirmation": results["confirmation"], "selected_seed": results["selected_seed"], "models": models, "dt": DT,
            "contrasts": results["contrasts"], "gates": GATES, "ci_types": {"match": MATCH_CI, "model": MODEL_CI},
            "curves": curves, "traces": traces, "sources": results["sources"],
            "glossary": [dict(zip(("term", "lay", "expert", "url"), row, strict=True)) for row in GLOSSARY]}


def write_site_data(results, root, path):
    """Local: write strict, compact JSON; global: the Pages workflow publishes this file unchanged."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(build_site_data(results, root), allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    path.write_text(payload + "\n", encoding="utf-8")
