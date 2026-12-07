"""Local: README/poster overview figures; global: descriptive re-plots of frozen, committed Stage A records.

These figures are post-hoc presentation, not new evaluations or acceptance criteria. Every number comes from
`readme_results.load_results`; layer sizes come from the actual network classes. APIs used:
https://matplotlib.org/stable/api/_as_gen/matplotlib.patches.FancyBboxPatch.html ,
https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.annotate.html ,
https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.errorbar.html ,
https://ffmpeg.org/ffmpeg-filters.html#palettegen-1 (GIF palette generation).
"""

import logging  # Local: record skipped optional media steps in the shared timestamped log.
import os  # Local: read PATH and the optional CSRL_FFMPEG override.
import shutil  # Local: locate the optional FFmpeg executable.
import subprocess  # Local: run FFmpeg without a shell.
import sys  # Local: identify the virtual environment prefix to skip its bundled ffmpeg.
import textwrap  # Local: wrap poster prose to fixed widths.
from pathlib import Path  # Local: explicit output paths.

import matplotlib  # Local: select a file-only backend before pyplot loads.

matplotlib.use("Agg")  # Local: headless rendering; no game window or GPU.
matplotlib.rcParams["svg.hashsalt"] = "ministrike"  # Local: deterministic SVG element ids across regenerations.
from matplotlib import pyplot as plt  # noqa: E402  Local: figure creation after backend selection.
from matplotlib.patches import FancyBboxPatch  # noqa: E402  Local: rounded architecture boxes.

from ministrike.experiments.mode_reporting import draw_trace, save_figure  # noqa: E402  Local: shared trace panel/export.
from ministrike.experiments.readme_results import GATES, MATCH_CI, MODEL_CI, MODES_CI, OPPONENTS, architecture_facts  # noqa: E402

PASS, FAIL, BLUE, ORANGE, GREY = "#009E73", "#D55E00", "#0072B2", "#E69F00", "#555555"  # Local: Okabe-Ito palette.
LABELS = {"random": "Random actions", "initial": "Untrained policy", "scripted": "Moving script"}


def box(axis, x, y, width, height, text, color, size=10):
    """Local: one rounded labeled box in axis coordinates."""
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.008,rounding_size=0.015",
                                  facecolor=color, edgecolor=GREY, linewidth=1, alpha=.95, transform=axis.transAxes))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=size, transform=axis.transAxes, wrap=True)


def arrow(axis, start, end, text="", curve=0.0, size=8):
    """Local: one labeled arrow between box edges."""
    axis.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                  arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 1.3, "connectionstyle": f"arc3,rad={curve}"})
    if text:
        axis.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + .035, text, ha="center", fontsize=size,
                  color=GREY, transform=axis.transAxes)


def elbow(axis, points, text="", text_at=None, size=8):
    """Local: right-angled connector through axis-fraction points, arrowhead on the last segment."""
    xs, ys = zip(*points[:-1], strict=True)
    axis.plot(xs, ys, color=GREY, linewidth=1.3, transform=axis.transAxes)
    arrow(axis, points[-2], points[-1])
    if text:
        axis.text(*text_at, text, ha="center", fontsize=size, color=GREY, transform=axis.transAxes)


def draw_architecture(axis, results, size=10):
    """Local: actor inference path above, PPO training loop below; global: paper-style method diagram."""
    facts = architecture_facts(results)
    config, heads = facts["config"], facts["heads"]
    axis.set_axis_off()
    axis.set(xlim=(0, 1), ylim=(0, 1))
    top, low, h = .56, .14, .26  # Local: two rows; feedback channels run above (y=.93) and below (y=.04).
    box(axis, .03, top, .14, h, "Authoritative\nNumPy simulation\n20 Hz, 14 m arena", "#F0F0F0", size)
    box(axis, .21, top, .16, h, f"Visibility-limited\nobservation\n4 frames × {facts['frame']}\n= {facts['obs']} inputs", "#DCEBF7", size)
    box(axis, .41, top, .14, h, "Observer-frame\nrotation of\nvisible offsets", "#DCEBF7", size)
    box(axis, .59, top, .15, h, f"Actor MLP\n{facts['obs']}→{facts['actor'][0]}→{facts['actor'][1]}\ntanh", "#CFE8DD", size)
    box(axis, .78, top, .19, h, "Categorical heads\n" + f"move {heads[0]} · yaw {heads[1]} · pitch {heads[2]}\n"
        f"fire {heads[3]} · reload {heads[4]}", "#CFE8DD", size)
    for start, end in ((.17, .21), (.37, .41), (.55, .59), (.74, .78)):
        arrow(axis, (start, top + h / 2), (end, top + h / 2))
    elbow(axis, [(.875, top + h), (.875, .93), (.10, .93), (.10, top + h)],
          "decoded controls (move, turn, pitch, fire, reload) are applied by the simulation", (.49, .95), size - 1)
    box(axis, .03, low, .14, h, f"Rollouts\n{config['num_envs']} arenas ×\n{config['rollout_steps']} steps", "#F0F0F0", size)
    box(axis, .21, low, .16, h, f"Critic MLP\n(training only)\n{facts['obs']}→{facts['critic'][0]}→{facts['critic'][1]} tanh\n"
        "raw coordinates", "#FBE3D6", size)
    box(axis, .41, low, .18, h, f"TorchRL GAE +\nclipped PPO\nγ={config['gamma']}, λ={config['gae_lambda']}\n"
        f"ε={config['clip_epsilon']}, entropy {config['entropy_coefficient']}", "#FBE3D6", size)
    box(axis, .63, low, .15, h, f"Opponent\nsnapshot pool\nfrozen copy every\n{config['snapshot_interval']} updates", "#FFF2CC", size)
    box(axis, .82, low, .15, h, "Frozen past self\nplays the\nother side", "#FFF2CC", size)
    arrow(axis, (.10, top), (.10, low + h))
    axis.text(.11, (top + low + h) / 2, "experience", fontsize=size - 1, color=GREY, va="center", transform=axis.transAxes)
    for start, end in ((.17, .21), (.37, .41), (.59, .63), (.78, .82)):
        arrow(axis, (start, low + h / 2), (end, low + h / 2))
    arrow(axis, (.50, low + h), (.665, top))
    axis.text(.69, (top + low + h) / 2, "gradient update", fontsize=size - 1, color=GREY, va="center", transform=axis.transAxes)
    elbow(axis, [(.895, low), (.895, .04), (.012, .04), (.012, top + h / 2), (.03, top + h / 2)],
          "frozen opponent actions", (.49, .055), size - 1)


def draw_scores(axis, results, size=10):
    """Local: before/after test scores per opponent with each seed and the registered gates; zero-based bars."""
    models, median = results["models"], results["confirmation"]["median_final"]
    groups = [*OPPONENTS, "score"]
    for index, group in enumerate(groups):
        before = [model["initial"]["score"] if group == "score" else model["initial"]["baselines"][group]["score"] for model in models]
        after = [model["final"]["score"] if group == "score" else model["final"]["baselines"][group]["score"] for model in models]
        after_median = sorted(after)[1]  # Local: median of three models, as registered.
        for offset, values, color, label in ((-.2, before, GREY, "Before training"), (.2, after, BLUE, "After training (median)")):
            value = sorted(values)[1]
            axis.bar(index + offset, value, width=.36, color=color, alpha=.75, label=label if index == 0 else None)
            axis.text(index + offset, value + .02, f"{value:.2f}", ha="center", fontsize=size - 1)
            axis.scatter([index + offset] * 3, values, color="black", s=12, zorder=3,
                         label="Individual models (3 seeds)" if index == 0 and offset > 0 else None)
        if group in GATES:
            gate = GATES[group]
            color = PASS if after_median >= gate else FAIL
            axis.hlines(gate, index - .42, index + .42, color=color, linestyles="--", linewidth=2,
                        label="Registered gate on the median" if index == 0 else None)
            if group == "scripted" and median["scripted"] < gate:
                axis.text(index, gate + .04, "gate failed", ha="center", color=FAIL, fontsize=size, fontweight="bold")
    axis.set(xticks=range(len(groups)), ylim=(0, 1.42), yticks=[0, .2, .4, .6, .8, 1], ylabel="Round score (win 1, draw 0.5, loss 0)")
    axis.set_xticklabels([LABELS.get(group, "Equal-weight score").replace(" ", "\n", 1) for group in groups], fontsize=size)
    axis.set_title("Held-out test score by opponent (3 independent models)", fontsize=size + 2)
    axis.legend(fontsize=size - 2, loc="upper center", ncol=2, framealpha=.9)  # Local: above the bars, never over them.
    axis.grid(axis="y", alpha=.25)


def draw_contrasts(axis, results, size=10, detail=True):
    """Local: every registered contrast with its 95% interval and own gate; pass/fail colored."""
    rows = results["contrasts"]
    for index, row in enumerate(rows):
        low, high = row["ci95"]
        color = PASS if row["passed"] else FAIL
        axis.errorbar(row["delta"], index, xerr=[[row["delta"] - low], [high - row["delta"]]], fmt="o", color=color, capsize=3)
        axis.vlines(row["threshold"], index - .35, index + .35, color=GREY, linestyles=":", linewidth=1.5,
                    label="Registered gate (row-specific)" if index == 0 else None)
        axis.text(max(high, row["threshold"]) + .02, index, f"{row['delta']:+.3f} {'✔' if row['passed'] else '✘'}",
                  va="center", fontsize=size - 1, color=color)
    axis.axvline(0, color="black", linewidth=.8)
    labels = [f"{row['label']}\n{row['split']} · {row['models']}" if detail else
              f"{row['label'].split(' (')[0]} ({'val' if row['split'] == 'validation' else 'test'})" for row in rows]
    axis.set(yticks=range(len(rows)), xlim=(-.12, .82), xlabel="Change in primary round score")
    axis.set_yticklabels(labels, fontsize=size - 2)
    axis.invert_yaxis()
    axis.set_title("Every registered test, including failures", fontsize=size + 2)
    axis.legend(fontsize=size - 2, loc="upper right")  # Local: the empty region right of the failed rows.
    axis.grid(axis="x", alpha=.25)


def architecture_figure(results, destination):
    """Local: standalone paper-style architecture diagram."""
    figure, axis = plt.subplots(figsize=(15, 5.2))
    draw_architecture(axis, results, size=10)
    figure.suptitle("MiniStrike Stage A: actor inference (top) and PPO self-play training (bottom)", fontsize=14)
    figure.subplots_adjust(left=.01, right=.99, top=.9, bottom=.02)
    save_figure(figure, destination / "architecture")


def method_vs_baselines(results, destination):
    """Local: side-by-side method/control scores and the registered-contrast forest plot."""
    figure, axes = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={"width_ratios": [1.1, 1]})
    draw_scores(axes[0], results)
    draw_contrasts(axes[1], results)
    figure.text(.01, .012, f"Validation rows: one training seed (5201), bootstrap intervals for fixed weights ({MATCH_CI}; "
                f"sampling row: {MODES_CI}).\n"
                f"Confirmation row: fresh seeds on test worlds, interval = {MODEL_CI}. Deterministic opponents contribute "
                "2 trajectories per model.", fontsize=9)
    figure.subplots_adjust(left=.05, right=.98, top=.9, bottom=.15, wspace=.42)
    save_figure(figure, destination / "method-vs-baselines")


def trace_examples(results, destination):
    """Local: the selected model's fixed first-seed test traces, untrained vs trained, for each spawn end."""
    model = next(model for model in results["models"] if model["seed"] == results["selected_seed"])
    for side in (0, 1):
        figure, axes = plt.subplots(4, 3, figsize=(13, 12), gridspec_kw={"height_ratios": [1.5, .75, 1.5, .75]})
        for column, opponent in enumerate(OPPONENTS):
            for row, endpoint in enumerate(("initial", "final")):
                trace = next(trace for trace in model[f"{endpoint}_traces"] if trace["baseline"] == opponent and trace["side"] == side)
                outcome = next(item for item in model[f"{endpoint}_rounds"] if item["baseline"] == opponent
                               and item["side"] == side and item["seed"] == trace["seed"])
                draw_trace(axes[2 * row, column], axes[2 * row + 1, column], trace, side)
                stage = "Untrained" if endpoint == "initial" else "Trained"
                axes[2 * row, column].set_title(f"{stage} vs {LABELS[opponent].lower()}\nscore {outcome['score']:g} · "
                                                f"{outcome['reason']} · {outcome['seconds']:.2f} s", fontsize=10)
        axes[0, 0].legend(fontsize=8, loc="lower left")
        figure.suptitle(f"Seed {model['seed']} output examples, learner spawn end {side}, fixed test trace seed "
                        f"{trace['seed']:,}", fontsize=14)
        figure.text(.02, .008, "All prospectively fixed first-seed traces for this spawn end are shown (no selection). Circle = "
                    "first position; cross = last pre-action position; terminal damage occurs after the last health sample.",
                    fontsize=9)
        figure.subplots_adjust(left=.07, right=.98, top=.92, bottom=.075, hspace=.6, wspace=.35)
        save_figure(figure, destination / f"trace-examples-end{side}")


def key_points(results):
    """Local: short ✔/✘ statements shared by the X summary and poster."""
    confirmation, by_id = results["confirmation"], {row["id"]: row for row in results["contrasts"]}
    low, high = confirmation["model_ci95"]
    failed, gains = [row for row in results["contrasts"] if not row["passed"]], results["gain_parts"]
    return [
        ("✔", PASS, f"3 fresh models improved test score by {confirmation['mean_improvement']:.3f} (95% CI {low:.3f}–{high:.3f}; "
                    f"target ≥ {GATES['confirmation']:.2f}); {gains['random'] + gains['initial']:.3f} of it vs weak controls"),
        ("✔", PASS, f"Median {confirmation['median_final']['random']:.3f} vs random actions, "
                    f"{confirmation['median_final']['initial']:.3f} vs untrained policy (gate ≥ {GATES['random']:.2f})"),
        ("✘", FAIL, f"Median {confirmation['median_final']['scripted']:.2f} vs moving script, gate ≥ {GATES['scripted']:.2f}: "
                    "acceptance fails, models stay experimental"),
        ("✔", PASS, f"Observer-frame input: +{by_id['A-DIAG-EGO-R1']['delta']:.3f} over world coordinates (1 validation seed; "
                    f"{results['observer_parts']['scripted']['delta']:.3f} of it from 2 script rounds, not repeated in fresh seeds)"),
        ("✘", FAIL, f"{len(failed)} other interventions (reward shaping, sampling, 4× training, entropy) missed +{GATES['diagnostic']:.2f}"),
    ]


def write_points(axis, points, size, wrap):
    """Local: render ✔/✘ statements top to bottom in axis coordinates."""
    axis.set_axis_off()
    y = 1.0
    for mark, color, text in points:
        lines = textwrap.fill(text, wrap)
        axis.text(0, y, mark, color=color, fontsize=size + 4, fontweight="bold", va="top", transform=axis.transAxes)
        axis.text(.07, y, lines, fontsize=size, va="top", transform=axis.transAxes)
        y -= .07 + .055 * lines.count("\n") + .05


def x_summary(results, destination):
    """Local: one 16:9 image explaining the whole paper for an X/Twitter post."""
    figure = plt.figure(figsize=(16, 9))
    grid = figure.add_gridspec(2, 3, height_ratios=[1, 1.3], width_ratios=[.95, 1.1, 1.1], hspace=.3, wspace=.5)
    figure.suptitle("MiniStrike: self-play PPO learns a 1v1 shooter duel from scratch, but fails the moving-script gate",
                    fontsize=18, fontweight="bold")
    draw_architecture(figure.add_subplot(grid[0, :]), results, size=10)
    write_points(figure.add_subplot(grid[1, 0]), key_points(results), size=11, wrap=40)
    draw_scores(figure.add_subplot(grid[1, 1]), results, size=10)
    draw_contrasts(figure.add_subplot(grid[1, 2]), results, size=10, detail=False)
    figure.text(.01, .012, "Original 3D FPS · fixed-spawn duel · scratch self-play, no demonstrations · preregistered gates · "
                "Libor Burian, Hypercurious Lab · github.com/BurnyCoder/3d-firstperson-shooter-reinforcement-learning-selfplay",
                fontsize=10, color=GREY)
    figure.subplots_adjust(left=.02, right=.98, top=.92, bottom=.09)
    save_figure(figure, destination / "paper-x-summary")


POSTER_TEXT = {
    "Question": "Can a small PPO self-play agent learn to fight in an original 3D first-person shooter from random weights, "
                "with no demonstrations, scripted training opponents or aim assistance, and does the gain hold up under a "
                "preregistered, held-out test with independent seeds?",
    "Setup": "One authoritative NumPy simulation drives training, evaluation, replay and rendering. Stage A is a 1v1 "
             "elimination duel in a flat 14 m arena with fixed spawns. The actor sees only visibility-limited local "
             "observations; scripted bots appear only as frozen evaluation opponents.",
    "Protocol": "Every test's gate was registered before it ran; diagnostics were added as dated amendments after earlier "
                "failures, so the sequence was adaptive. Validation selected the "
                "deployment checkpoint before any test access. Match-level intervals (fixed weights) are kept separate from "
                "model-level intervals (retraining).",
    "Limitations": "Fixed spawns in a tiny symmetric arena; three confirmation models; deterministic opponents give two "
                   "trajectories per model; most of the gain is against weak random/untrained controls; the observer-frame "
                   "gain is one validation seed, mostly two script rounds. No evidence about new maps, random spawns, teams "
                   "or human opponents.",
    "Next": "Diagnose the moving-script failure under a new registered protocol, then randomized spawns, tactical maps, "
            "free-for-all with 2–8 players, 3v3 and bomb objectives, each with its own budget.",
}


def text_panel(axis, title, body, size=13, wrap=60):
    """Local: titled prose block for the poster."""
    axis.set_axis_off()
    axis.text(0, 1, title, fontsize=size + 5, fontweight="bold", color=BLUE, va="top", transform=axis.transAxes)
    axis.text(0, .82, textwrap.fill(body, wrap), fontsize=size, va="top", transform=axis.transAxes)


def poster(results, destination):
    """Local: portrait (ISO A ratio) conference-poster summary of the whole study."""
    figure = plt.figure(figsize=(16.54, 23.39))
    grid = figure.add_gridspec(6, 2, height_ratios=[.6, .6, 1.5, 1.6, 1.4, .9], hspace=.4, wspace=.45)
    header = figure.add_subplot(grid[0, :])
    header.set_axis_off()
    header.text(.5, .95, "MiniStrike: staged self-play reinforcement learning\nin an original 3D first-person shooter", ha="center",
                va="top", fontsize=30, fontweight="bold", transform=header.transAxes)
    header.text(.5, -.05, "Libor “Burny” Burian · Hypercurious Lab · Stage A: fixed-spawn 1v1 duel", ha="center", va="bottom",
                fontsize=18, color=GREY, transform=header.transAxes)
    text_panel(figure.add_subplot(grid[1, 0]), "Question", POSTER_TEXT["Question"])
    text_panel(figure.add_subplot(grid[1, 1]), "Setup", POSTER_TEXT["Setup"])
    method = figure.add_subplot(grid[2, :])
    draw_architecture(method, results, size=12)
    method.set_title("Method", fontsize=18, fontweight="bold", color=BLUE, loc="left")
    draw_scores(figure.add_subplot(grid[3, 0]), results, size=12)
    draw_contrasts(figure.add_subplot(grid[3, 1]), results, size=12)
    model = next(model for model in results["models"] if model["seed"] == results["selected_seed"])
    trace = next(trace for trace in model["final_traces"] if trace["baseline"] == "scripted" and trace["side"] == 0)
    inner = grid[4, 0].subgridspec(1, 2, wspace=.6)
    path, health = figure.add_subplot(inner[0]), figure.add_subplot(inner[1])
    draw_trace(path, health, trace, 0)
    path.set_title(f"Output example: seed {model['seed']}\nvs moving script, spawn end 0", fontsize=12)
    path.legend(fontsize=9, loc="lower left")
    write_points(figure.add_subplot(grid[4, 1]), key_points(results), size=13, wrap=44)
    text_panel(figure.add_subplot(grid[5, 0]), "Protocol and limitations",
               POSTER_TEXT["Protocol"] + " " + POSTER_TEXT["Limitations"], size=12, wrap=68)
    text_panel(figure.add_subplot(grid[5, 1]), "Next steps", POSTER_TEXT["Next"], size=12, wrap=68)
    figure.subplots_adjust(left=.05, right=.97, top=.98, bottom=.02)
    save_figure(figure, destination / "paper-poster")


def gameplay_gif(source, target, seconds=10, fps=12, width=640):
    """Local: cut the first seconds of the existing MP4 into a README GIF; global: no new gameplay is recorded."""
    # Local: Panda3D installs an old (2013) ffmpeg into the venv without palettegen, so search PATH outside sys.prefix
    # unless CSRL_FFMPEG names an executable explicitly.
    outside = os.pathsep.join(part for part in os.environ.get("PATH", "").split(os.pathsep)
                              if part and not Path(part).resolve().is_relative_to(Path(sys.prefix).resolve()))
    executable = os.environ.get("CSRL_FFMPEG") or shutil.which("ffmpeg", path=outside)
    if executable is None:
        logging.warning("FFmpeg not found; keeping the existing %s", target)  # Local: optional media step.
        return False
    filters = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=5"
    subprocess.run([executable, "-hide_banner", "-loglevel", "error", "-y", "-t", str(seconds), "-i", str(source),
                    "-vf", filters, "-loop", "0", str(target)], check=True)  # Local: two-stage palette in one filtergraph.
    return True


def render_all(results, destination):
    """Local: write every overview figure; global: called by scripts/build_readme_assets.py and tests."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for render in (architecture_figure, method_vs_baselines, trace_examples, x_summary, poster):
        render(results, destination)
