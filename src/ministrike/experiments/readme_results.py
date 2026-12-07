"""Local: load committed Stage A evidence and render README blocks; global: every README number has one source file.

Nothing here trains, evaluates or reads final-test data that was not already published. Gates are the registered
values in docs/duel-protocol.md and its dated amendments; tests check them against every recorded pass/fail flag.
Markers are HTML comments, which GitHub Markdown hides:
https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#hiding-content-with-comments
"""

from math import dist  # Local: Euclidean distance for the input/output example (standard library).
from pathlib import Path  # Local: repository-relative evidence paths.

from ministrike.experiments.duel_evaluation import file_hash  # Local: bind each number to its source bytes.
from ministrike.experiments.registration import read_json  # Local: the project's single UTF-8 JSON reader.
from ministrike.learning.config import TrainConfig  # Local: registered defaults for runs that omit a field.
from ministrike.learning.models import ActorNetwork, CentralCritic  # Local: read real layer widths, never typed copies.
from ministrike.sim.constants import DT, HISTORY_LENGTH, OBS_LAYOUT, decode_actions  # Local: executable observation/action definitions.
from ministrike.sim.specs import match_spec  # Local: real duel observation/action sizes.

DUEL = "reports/duel-fixed-v1"  # Local: Stage A evidence root.
CONFIRM = f"{DUEL}/confirmation/data"  # Local: three-model confirmation records.
SEEDS = (5101, 5102, 5103)  # Local: registered confirmation seeds (configs/duel-confirmation.json).
OPPONENTS = ("random", "initial", "scripted")  # Local: frozen evaluation baselines in protocol order.
GATES = {"diagnostic": .10, "confirmation": .20, "random": .70, "initial": .70, "scripted": .55, "elimination": .90}
MATCH_CI = "paired-match bootstrap, one checkpoint pair"  # Local: conditional on fixed weights, not retraining.
MODEL_CI = "Student-t over 3 independent models"  # Local: retraining variability under a normality assumption.
MODES_CI = "paired-match bootstrap, three frozen checkpoints of one seed"  # Local: action-mode mean over R0/R1/R2 pilots.
# Local: term, plain-language meaning, technical meaning, primary source (or None); global: README and site share it.
GLOSSARY = (
    ("Self-play", "the bot practises against copies of itself",
     "opponents are frozen snapshots of the learner's own past policies", None),
    ("PPO", "a learning rule that makes rewarded actions more likely, a little at a time",
     "clipped-surrogate policy-gradient method", "https://arxiv.org/abs/1707.06347v2"),
    ("GAE", "a way to judge how much better an action was than expected",
     "exponentially weighted TD-residual advantage estimator with parameters γ and λ", "https://arxiv.org/abs/1506.02438"),
    ("Actor / critic", "the part that plays / the part that predicts how well it will go",
     "policy network / state-value network used only during training", None),
    ("MAPPO", "one shared player brain plus a coach who sees the whole team",
     "shared-parameter actor with a centralized critic", "https://arxiv.org/abs/2103.01955"),
    ("Observer frame (egocentric)", "\"the enemy is ahead and to my left\" instead of map coordinates",
     "visible relative positions rotated into the actor's right/up/forward view frame (own yaw and pitch) before the "
     "first layer", None),
    ("Round score", "1 for a win, ½ for a draw, 0 for a loss",
     "per-round outcome score averaged equally over opponents and spawn ends", None),
    ("Validation / test", "practice exam used to pick a model / final exam opened once",
     "disjoint world-seed roots; checkpoint selection is frozen before test access", None),
    ("Paired-match bootstrap CI", "how much the score would wobble if the same bot replayed different games",
     "percentile bootstrap over paired world seeds, conditional on fixed weights", None),
    ("Student-t CI over models", "how much the result would change if the bots were retrained from scratch",
     "t interval over independent training seeds (n − 1 degrees of freedom), normality assumed; few seeds make it "
     "assumption-sensitive", "https://arxiv.org/abs/1806.08295"),
    ("Gate", "a pass mark fixed before seeing results", "preregistered threshold in the protocol or a dated amendment", None),
    ("Control / baseline / ablation", "comparisons that show whether training, not luck, did it",
     "random and untrained policies (controls), moving script (baseline), single-change interventions "
     "(ablation-style diagnostics; only observer vs world input removes a component)", None),
    ("Arena step", "one simulation tick in one of the parallel arenas", "environment frames counted across all arenas", None),
)


def load_results(root):
    """Local: read every committed record the README cites; global: README, figures and site share this dict."""
    root, sources = Path(root), {}

    def load(relative):
        sources[relative] = file_hash(root / relative)  # Local: record exact input identity.
        return read_json(root / relative)

    analysis = load(f"{CONFIRM}/analysis.json")
    selection = load(f"{CONFIRM}/selection.json")
    run_config = load("configs/duel-confirmation.json")
    models, final_rounds = [], []
    for index, seed in enumerate(SEEDS):
        folder = f"{CONFIRM}/seed{seed}"
        initial, final = load(f"{folder}/initial_test.json"), load(f"{folder}/final_test.json")
        final_rounds += final["rounds"]
        # Local: every registered split x action-mode x endpoint summary, for the site's score explorer. Global: the
        # protocol reports deterministic (primary) and stochastic (secondary) analyses separately (docs/duel-protocol.md).
        evaluations = {split: {mode: {endpoint: load(f"{folder}/{endpoint}_{split}{suffix}.json")["summary"]
                                      for endpoint in ("initial", "final")}
                               for mode, suffix in (("deterministic", ""), ("stochastic", "_stochastic"))}
                       for split in ("validation", "test")}
        models.append({"seed": seed, "config": load(f"{folder}/config.json"), "result": load(f"{folder}/result.json"),
                       "initial": initial["summary"], "final": final["summary"], "evaluations": evaluations,
                       "initial_traces": initial["traces"], "final_traces": final["traces"],
                       "initial_rounds": initial["rounds"], "final_rounds": final["rounds"],
                       "improvement": analysis["test"]["deterministic"]["models"][index]["improvement"],
                       "validation_score": selection["candidates"][index]["score"]})
    test, stochastic = analysis["test"]["deterministic"], analysis["test"]["stochastic"]
    eliminations = sum(row["reason"] == "elimination" for row in final_rounds)  # Local: all final benchmark rounds.
    pilots = {name: load(f"{DUEL}/data/pilot-{name}/assessment.json") for name in ("R0", "R1", "R2")}
    modes = load(f"{DUEL}/data/action-modes-v1/analysis.json")
    duration = load(f"{DUEL}/duration-entropy-v1/data/analysis.json")
    duration_config = load("configs/duel-duration-entropy-v1.json")
    pilot_config = load("configs/duel-pilot-R0.json")
    observer = load(f"{DUEL}/egocentric-v1/data/egocentric/analysis.json")
    calibration = load(f"{DUEL}/calibration/selection.json")
    resume = load(f"{DUEL}/egocentric-v1/data/resume/audit.json")
    deferred = load("reports/deferred-5v5/audit.json")
    deferred_configs = {run["run"]: load(f"reports/deferred-5v5/data/{run['run']}/config.json") for run in deferred["runs"]}
    pilot_configs = {name: load(f"{DUEL}/data/pilot-{name}/config.json") for name in pilots}  # Local: resolved settings.
    resume_config, observer_config = load("configs/duel-resume-control.json"), load("configs/duel-egocentric-R1.json")
    power = load(f"{DUEL}/power.json")  # Local: prospective noncentral-t sensitivity published before confirmation.
    world, egocentric = duration["recipes"]["control"]["final"]["baselines"], observer["final"]["baselines"]
    external = observer["external_baselines"]  # Local: equal-weight opponents of the observer-vs-world contrast.
    observer_parts = {name: {"delta": (egocentric[name]["score"] - world[name]["score"]) / len(external),
                             "world": world[name]["score"], "observer": egocentric[name]["score"],
                             "matches": egocentric[name]["matches"]} for name in external}
    gain_parts = {name: sum(m["final"]["baselines"][name]["score"] - m["initial"]["baselines"][name]["score"]
                            for m in models) / len(models) / len(OPPONENTS) for name in OPPONENTS}  # Local: equal weights.
    entropies = {run["output_dir"].split("/")[-2]: run["entropy_coefficient"] for run in duration_config["runs"]}
    pilot_steps, long_steps = pilot_config["runs"][0]["total_frames"], duration_config["runs"][0]["total_frames"]
    pairs = sum((path.with_suffix(".svg")).exists() for path in (root / "reports").rglob("*.png"))
    return {
        "sources": sources, "selected_seed": selection["selected"]["seed"], "run_config": run_config, "models": models,
        "confirmation": {"mean_improvement": test["mean_improvement"], "model_ci95": test["model_ci95"],
                         "median_final": test["median_final_scores"], "acceptance": test["acceptance"],
                         "elimination": [eliminations, len(final_rounds)],
                         "stochastic_improvement": stochastic["mean_improvement"], "stochastic_ci95": stochastic["model_ci95"]},
        "contrasts": contrasts(pilots, modes, duration, observer, test, entropies, pilot_steps, long_steps),
        "power": power, "observer_parts": observer_parts, "gain_parts": gain_parts,
        "calibration_reward": TrainConfig().reward,  # Local: calibration runs omit reward, so the registered default applies.
        "pilots": pilots, "observer": observer, "calibration": calibration["selected"],
        "calibration_cells": len(calibration["cells"]), "resume": resume, "pilot_steps": pilot_steps,
        "long_steps": long_steps, "entropies": entropies, "gallery_pairs": pairs, "pilot_configs": pilot_configs,
        "resume_config": resume_config["runs"][0], "observer_config": observer_config["runs"][0],
        "deferred": [{**run["last_training_record"], "run": run["run"], "target": deferred_configs[run["run"]]["total_frames"],
                      "entropy": deferred_configs[run["run"]]["entropy_coefficient"]} for run in deferred["runs"]],
    }


def contrasts(pilots, modes, duration, observer, test, entropies, pilot_steps, long_steps):
    """Local: every registered contrast with its gate and recorded verdict; global: negatives appear beside positives."""
    rows = [{"id": f"A-PILOT-{name}", "label": f"{name} reward pilot", "change": change, "split": "validation",
             "models": "1 (seed 5201)", "contrast": "final − initial primary score", "delta": pilot["improvement"],
             "ci95": pilot["match_uncertainty"]["ci95"], "ci_type": MATCH_CI, "threshold": GATES["diagnostic"],
             "recorded_passed": pilot["numerical_gate_passed"], "report": f"{DUEL}/pilot-{name}.md"}
            for (name, pilot), change in zip(pilots.items(), ("outcome + 0.25 × net damage", "outcome + 0.50 × net damage",
                                                               "R1 + discounted aim potential"), strict=True)]
    rows += [
        {"id": "A-DIAG-ACTION-MODES-1", "label": "Sampling vs argmax", "change": "learner samples actions instead of argmax; no training",
         "split": "validation", "models": "1 seed × 3 frozen pilots", "contrast": "score(sample) − score(argmax), mean of 3",
         "delta": modes["primary"]["delta"], "ci95": modes["primary"]["ci95"], "ci_type": MODES_CI,
         "threshold": GATES["diagnostic"], "recorded_passed": modes["hypothesis_point_estimate_met"],
         "report": f"{DUEL}/action-modes-v1.md"},
        {"id": "A-DIAG-DURATION-R1", "label": f"{long_steps // pilot_steps}× training", "change":
         f"{long_steps:,} instead of {pilot_steps:,} arena steps (R1)", "split": "validation", "models": "1 (seed 5201)",
         "contrast": "final − early checkpoint", "delta": duration["duration"]["delta"], "ci95": duration["duration"]["ci95"],
         "ci_type": MATCH_CI, "threshold": GATES["diagnostic"], "recorded_passed": duration["duration"]["threshold_met"],
         "report": f"{DUEL}/duration-entropy-v1/duration-R1.md"},
        {"id": "A-DIAG-ENTROPY-R1", "label": "Lower entropy bonus", "change":
         f"entropy coefficient {entropies['low-entropy']} instead of {entropies['control']}", "split": "validation",
         "models": "1 (seed 5201)", "contrast": "low-entropy − control", "delta": duration["entropy"]["delta"],
         "ci95": duration["entropy"]["ci95"], "ci_type": MATCH_CI, "threshold": GATES["diagnostic"],
         "recorded_passed": duration["entropy"]["threshold_met"], "report": f"{DUEL}/duration-entropy-v1/entropy-R1.md"},
        {"id": "A-DIAG-EGO-R1", "label": "Observer-frame input", "change": "actor sees visible offsets rotated into its own view frame",
         "split": "validation", "models": "1 (seed 5201)", "contrast": "observer − world input, vs random + scripted",
         "delta": observer["external_delta"], "ci95": observer["external_match_uncertainty"]["ci95"], "ci_type": MATCH_CI,
         "threshold": GATES["diagnostic"], "recorded_passed": observer["hypothesis_threshold_met"],
         "report": f"{DUEL}/egocentric-v1/README.md"},
        {"id": "A-CONFIRM", "label": "Confirmation (3 fresh seeds)", "change": "frozen observer-frame recipe, fresh weights",
         "split": "test", "models": "3 (seeds 5101–5103)", "contrast": "mean final − initial primary score",
         "delta": test["mean_improvement"], "ci95": test["model_ci95"], "ci_type": MODEL_CI,
         "threshold": GATES["confirmation"], "recorded_passed": test["hypothesis_point_estimate_met"],
         "report": f"{DUEL}/confirmation/README.md"},
    ]
    return [{**row, "passed": row["delta"] >= row["threshold"]} for row in rows]  # Local: verdict from the gate.


def inject(text, blocks):
    """Local: replace each named marker block exactly once; global: hand-written prose around it is untouched."""
    for name, body in blocks.items():
        begin, end = f"<!-- BEGIN GENERATED:{name} -->", f"<!-- END GENERATED:{name} -->"
        if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
            raise ValueError(f"README needs exactly one ordered generated block named {name}")  # Local: no silent merge.
        head, rest = text.split(begin)
        tail = rest.split(end)[1]
        text = f"{head}{begin}\n{body.strip(chr(10))}\n{end}{tail}"  # Local: one body line set between the markers.
    return text


def f3(value):
    """Local: three-decimal display; global: README rounds, the JSON sources keep full precision."""
    return f"{value:.3f}"


def interval(pair):
    """Local: format a 95% interval."""
    return f"[{f3(pair[0])}, {f3(pair[1])}]"


def wdl(summary):
    """Local: wins/draws/losses as recorded; global: deterministic baselines show their 2 real trajectories."""
    return f"{summary['wins']}/{summary['draws']}/{summary['losses']}"


def architecture_facts(results):
    """Local: sizes from the executable spec and networks; global: README and diagrams cannot drift from the code."""
    spec, config = match_spec("duel-fixed-v1"), results["models"][0]["config"]
    actor = ActorNetwork(spec.observation_dim, spec.action_nvecs).network  # Local: allocation only; no training.
    critic = CentralCritic(spec.observation_dim, team_size=1).network
    return {"frame": spec.frame_dim, "obs": spec.observation_dim, "heads": spec.action_nvecs, "players": spec.players,
            "actor": [actor[0].out_features, actor[2].out_features], "critic": [critic[0].out_features, critic[2].out_features],
            "config": config}


def io_shapes(results):
    """Local: input layout and output heads from code; global: the README states the real interface, not a summary guess."""
    facts = architecture_facts(results)
    heads = facts["heads"]  # Local: active duel action cardinalities.
    rays, players = OBS_LAYOUT["rays"], range(OBS_LAYOUT["players"].start, facts["frame"])  # Local: duel uses 2 rows.
    neutral = [0, 2, 2, 0, 0]  # Local: no move, zero yaw/pitch change, buttons released (decode_actions categories).
    turns = {}
    for head in (1, 2):  # Local: decode each yaw/pitch category with every other head neutral.
        values = [decode_actions([*neutral[:head], i, *neutral[head + 1:]], heads)[head + 1] for i in range(heads[head])]
        turns[head] = ", ".join(f"{value:+.2f}" for value in values)  # Local: control columns 2/3 are yaw/pitch radians.
    return "\n".join([
        f"**Input (one decision every {DT:g} s):** {HISTORY_LENGTH} frames × {facts['frame']} features = "
        f"**{facts['obs']} floats**, oldest frame first. Per frame:", "",
        "| Indices | Content | Layman meaning |", "|---|---|---|",
        f"| 0–{OBS_LAYOUT['interaction']} | own position, sin/cos yaw and pitch, health, ammo, reserve, reload, alive, team, "
        "carrier flag, round clock, interaction progress | \"where am I, which way am I looking, how healthy and loaded am I\" |",
        f"| {OBS_LAYOUT['bomb_relative'].start}–{OBS_LAYOUT['sites'].stop - 1} | bomb and site fields | zero in the duel "
        "(no bomb) |",
        f"| {rays.start}–{rays.stop - 1} | {rays.stop - rays.start} horizontal wall-distance rays | "
        "\"how far are the walls around me\" |",
        f"| {players.start}–{players.stop - 1} | one row per player ({facts['players']} in the duel): relative XYZ, visible "
        "flag, same-team flag, visible teammate health | \"where is the enemy, if I can see it\"; zeroed when out of view "
        "or behind a wall |", "",
        f"**Output ({len(heads)} categorical heads, sampled or argmax each tick):**", "",
        "| Head | Options | Physical control |", "|---|---:|---|",
        f"| move | {heads[0]} | forward/strafe each in {{−1, 0, +1}} |",
        f"| yaw | {heads[1]} | turn {turns[1]} rad per tick |",
        f"| pitch | {heads[2]} | look {turns[2]} rad per tick |",
        f"| fire | {heads[3]} | trigger released / pulled |",
        f"| reload | {heads[4]} | no / start reload |", "",
        "Layout source: `OBS_LAYOUT` in [constants.py](src/ministrike/sim/constants.py) and "
        "[docs/architecture.md](docs/architecture.md#observation-schema); the duel drops the interact head.",
    ])


def render_blocks(results):
    """Local: Markdown for every generated README block; global: the only place README numbers are written."""
    return {"highlights": highlights(results), "eval-table": eval_table(results), "better-worse": better_worse(results),
            "io-shapes": io_shapes(results), "io-example": io_example(results), "run-matrix-completed": run_matrix(results),
            "training-facts": training_facts(results), "gallery-count": gallery(results),
            "glossary": glossary_table()}


def highlights(results):
    """Local: the positive and negative headline results with their uncertainty and gates."""
    confirmation, by_id = results["confirmation"], {row["id"]: row for row in results["contrasts"]}
    initial = sum(model["initial"]["score"] for model in results["models"]) / len(results["models"])
    final = sum(model["final"]["score"] for model in results["models"]) / len(results["models"])
    median, negatives = confirmation["median_final"], [row for row in results["contrasts"] if not row["passed"]]
    observer, parts, gains = by_id["A-DIAG-EGO-R1"], results["observer_parts"], results["gain_parts"]
    weak = gains["random"] + gains["initial"]  # Local: share of the equal-weight gain from the two weak controls.
    return "\n".join([
        f"- ✔ **Learning from scratch beats weak controls on the fixed duel.** Three independently trained models raised the primary "
        f"held-out test score from {f3(initial)} to {f3(final)} on average. Mean paired improvement: **{f3(confirmation['mean_improvement'])}**, "
        f"95% interval {interval(confirmation['model_ci95'])} ({MODEL_CI}); registered target ≥ {GATES['confirmation']:.2f}. "
        f"{f3(weak)} of that gain comes from the two weak controls and {f3(gains['scripted'])} from the moving script.",
        f"- ✔ **They beat the weak controls.** Median final score {f3(median['random'])} against random actions and "
        f"{f3(median['initial'])} against the untrained starting policy (gates ≥ {GATES['random']:.2f}).",
        f"- ✘ **They fail the moving scripted opponent.** Median final score **{median['scripted']:.2f}**, below the registered "
        f"{GATES['scripted']:.2f}. Engineering acceptance fails, so every released model is **experimental**.",
        f"- ✔ **One input change passed its gate (exploratory, one validation seed).** Rotating already-visible enemy offsets "
        f"into the actor's own view frame raised the score against random and scripted opponents by {f3(observer['delta'])} "
        f"(95% {MATCH_CI}: {interval(observer['ci95'])}) over the world-coordinate control. {f3(parts['scripted']['delta'])} "
        f"of it comes from the scripted opponent going from {parts['scripted']['world']:g} to {parts['scripted']['observer']:g} "
        f"over its {parts['scripted']['matches']} deterministic rounds, which add no interval width; "
        f"{f3(parts['random']['delta'])} comes from random-opponent play.",
        f"- ✘ **{len(negatives)} other registered interventions missed their +{GATES['diagnostic']:.2f} gate:** "
        + ", ".join(f"{row['label']} ({row['delta']:+.3f})" for row in negatives) + ".",
        "- ✘ **The exploratory seed's scripted-opponent success did not reproduce** in the three fresh confirmation seeds, "
        "which had no world-coordinate control arm.",
    ])


def eval_table(results):
    """Local: method vs controls on the test split, then every registered contrast; global: side-by-side comparison."""
    models, median = results["models"], results["confirmation"]["median_final"]
    lines = ["**A. Method vs baselines and controls** (held-out test split, argmax actions, 128 paired world seeds × 2 spawn ends; "
             "score = win 1 / draw 0.5 / loss 0; W/D/L = recorded wins/draws/losses).", "",
             "| Policy evaluated | vs random actions (W/D/L) | vs untrained initial policy (W/D/L) | vs moving script (W/D/L) | Equal-weight score |",
             "|---|---:|---:|---:|---:|"]
    for label, key in (("Untrained initial policy (control)", "initial"), ("Self-play PPO after training", "final")):
        for model in models:
            summary = model[key]
            name = f"{label}, seed {model['seed']}" + (" (selected by validation)" if model["seed"] == results["selected_seed"] and key == "final" else "")
            cells = [f"{f3(summary['baselines'][opponent]['score'])} ({wdl(summary['baselines'][opponent])})" for opponent in OPPONENTS]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {f3(summary['score'])} |")
    lines.append("| **Median of 3 trained models** | **" + "** | **".join(f3(median[opponent]) for opponent in OPPONENTS) + "** | |")
    lines.append(f"| Registered gate on the median | ≥ {GATES['random']:.2f} ✔ | ≥ {GATES['initial']:.2f} ✔ | "
                 f"≥ {GATES['scripted']:.2f} **✘** | |")
    lines += ["", "The random and initial-policy columns are the **controls**; the moving script is the **baseline** that the "
              "registered gate requires the model to beat. Deterministic opponents give only 2 distinct trajectories per model "
              "(one per spawn end), so their W/D/L counts are 2 rounds, not 256.", "",
              "**B. Single-change interventions (ablation-style diagnostics) and the confirmation contrast** (every registered "
              "test, including failures).", "",
              "| Test | What changed | Split | Independent training seeds | Contrast | Measured (95% interval) | Interval type | Gate | Verdict |",
              "|---|---|---|---|---|---:|---|---:|:---:|"]
    for row in results["contrasts"]:
        lines.append(f"| [{row['label']}]({row['report']}) | {row['change']} | {row['split']} | {row['models']} | {row['contrast']} | "
                     f"{row['delta']:+.3f} {interval(row['ci95'])} | {row['ci_type']} | ≥ +{row['threshold']:.2f} | "
                     f"{'✔ pass' if row['passed'] else '✘ fail'} |")
    power = ", ".join(f"{f3(row['power'])} at SD {row['assumed_sd']:g}" for row in results["power"])
    lines += ["", f"Validation rows use seed 5201 and validation worlds; the confirmation row uses fresh seeds and test worlds. "
              f"Bootstrap intervals measure match noise for fixed weights and hold 2-trajectory deterministic cells fixed; only "
              f"the confirmation row's \"{MODEL_CI}\" interval reflects retraining variability. Do not rank rows across splits. "
              f"Each diagnostic was registered before it ran, but after the earlier failures, so the sequence was adaptive.", "",
              f"**Power (assumption-based, published before confirmation):** a two-sided paired t test with "
              f"{results['power'][0]['models']} models and true effect {results['power'][0]['effect']:g} has power {power} "
              "(assumed between-model SD). This is a sensitivity calculation, not estimated power.", "",
              # Local: the legacy suite has training records only; global: no evaluation row is invented for it.
              f"**Legacy 5v5:** the {len(results['deferred'])} deferred runs stopped before their registered final "
              "tournaments, so they have no evaluation row; their partial training status is in the "
              "[run matrix](#run-matrix) and the [deferred-suite report](reports/deferred-5v5/README.md)."]
    return "\n".join(lines)


def better_worse(results):
    """Local: plain-language comparison bullets; global: no claim beyond the measured contrast."""
    models, confirmation = results["models"], results["confirmation"]
    lost_script = sum(model["final"]["baselines"]["scripted"]["losses"] for model in models)
    script_rounds = sum(model["final"]["baselines"]["scripted"]["matches"] for model in models)
    random_wins = sum(model["final"]["baselines"]["random"]["wins"] for model in models)
    random_rounds = sum(model["final"]["baselines"]["random"]["matches"] for model in models)
    before_wins = sum(model["initial"]["baselines"]["random"]["wins"] for model in models)
    before_draws = sum(model["initial"]["baselines"]["random"]["draws"] for model in models)
    by_id = {row["id"]: row for row in results["contrasts"]}
    shaping = ", ".join(f"{by_id[f'A-PILOT-{name}']['delta']:+.3f}" for name in ("R0", "R1", "R2"))
    eliminated, rounds = confirmation["elimination"]
    return "\n".join([
        f"- **Better than its untrained self:** after training, the three models won {random_wins} of {random_rounds} test rounds "
        f"against random actions. Before training, the same seeds won {before_wins} and drew {before_draws} of those rounds.",
        f"- **Worse than required against the moving script:** across the three models' {script_rounds} scripted test rounds "
        f"they lost {lost_script}; the median score {confirmation['median_final']['scripted']:.2f} is below the "
        f"{GATES['scripted']:.2f} gate.",
        f"- **Reward shaping did not help enough:** the three reward pilots improved by only {shaping} (gate +{GATES['diagnostic']:.2f}).",
        f"- **Sampling, longer training and less exploration did not help enough:** "
        f"{by_id['A-DIAG-ACTION-MODES-1']['delta']:+.3f}, {by_id['A-DIAG-DURATION-R1']['delta']:+.3f} and "
        f"{by_id['A-DIAG-ENTROPY-R1']['delta']:+.3f} respectively; the lower entropy bonus scored below its own control.",
        f"- **The observer-frame input passed its gate in one validation seed** ({by_id['A-DIAG-EGO-R1']['delta']:+.3f}, most "
        f"of it from two deterministic script rounds). The three fresh seeds trained with it again beat the weak controls, but "
        f"not the script.",
        f"- **Sampling at test time (secondary):** mean improvement {f3(confirmation['stochastic_improvement'])}, wider interval "
        f"{interval(confirmation['stochastic_ci95'])}. {eliminated} of {rounds} final deterministic test rounds ended by elimination "
        f"(gate ≥ {GATES['elimination']:.0%}); this counts losses and simultaneous-kill draws too.",
    ])


def io_example(results):
    """Local: one fixed trace's inputs, outputs and simulator outcome; global: a rule-chosen, not cherry-picked, example."""
    model = next(model for model in results["models"] if model["seed"] == results["selected_seed"])
    trace = next(trace for trace in model["final_traces"] if trace["baseline"] == "scripted" and trace["side"] == 0)
    outcome = next(row for row in model["final_rounds"] if row["baseline"] == "scripted" and row["side"] == 0
                   and row["seed"] == trace["seed"])
    steps = trace["steps"][:3] + trace["steps"][-1:]  # Local: fixed rule: first three decisions and the last one.
    lines = [f"Seed {model['seed']} final checkpoint vs the moving script, learner spawn end 0, prospectively fixed trace seed "
             f"{trace['seed']:,}. Rows are the first three decisions and the last one (a fixed rule, not a chosen highlight). "
             "Inputs are what the actor's observation encodes; aim error is a diagnostic the actor never sees.", "",
             "| Tick (s) | Sees enemy | Enemy distance (m) | Own health | Ammo | Aim error ° (diagnostic) | → Move fwd/strafe | Yaw Δ (rad) | Pitch Δ (rad) | Fire | Reload |",
             "|---|:---:|---:|---:|---:|---:|:---:|---:|---:|:---:|:---:|"]
    for step in steps:
        me, enemy = step["players"][0], step["players"][1]
        control = me["control"]
        aim = "—" if me["aim_error_degrees"] is None else f"{me['aim_error_degrees']:.1f}"
        lines.append(f"| {step['tick']} ({step['tick'] * .05:.2f}) | {'yes' if me['visible'] else 'no'} | "
                     f"{dist(me['position'], enemy['position']):.2f} | {me['health']:.0f} | {me['ammo']} | {aim} | "
                     f"{control[0]:+.0f} / {control[1]:+.0f} | {control[2]:+.2f} | {control[3]:+.2f} | {control[4]:.0f} | {control[5]:.0f} |")
    verdict = {-1: "draw"}.get(outcome["winner"], "learner win" if outcome["winner"] == trace["side"] else "learner loss")
    lines += ["", f"**Simulator outcome (the ground truth for this game):** {verdict} by {outcome['reason']} after "
              f"{outcome['seconds']:.2f} s; the learner fired {outcome['shots']} shots, hit {outcome['hits']}, dealt "
              f"{outcome['damage']:.0f} damage; round score {outcome['score']:g}. An elimination draw means both players "
              "landed lethal shots on the same tick."]
    return "\n".join(lines)


def run_matrix(results):
    """Local: every completed run with its differences; global: replication starts from these configs."""
    pilots = results["pilots"]
    calibration, resume, observer = results["calibration"], results["resume"], results["observer"]
    by_id = {row["id"]: row for row in results["contrasts"]}
    rows = [("A-CAL", "[duel-calibration.json](configs/duel-calibration.json)", "5290–5292", f"{results['calibration_cells']} short cells",
             results["calibration_reward"], "world", "—", "throughput only",
             f"selected {calibration['workers']} {calibration['device'].upper()} learner, {calibration['num_envs']} arenas, "
             f"{calibration['aggregate_rate']:.0f} steps/s")]
    for name in ("R0", "R1", "R2"):
        config = results["pilot_configs"][name]
        rows.append((f"A-PILOT-{name}", f"[duel-pilot-{name}.json](configs/duel-pilot-{name}.json)", str(config["seed"]),
                     f"{config['total_frames']:,}", config["reward"], "world", str(config["entropy_coefficient"]), "validation",
                     f"{pilots[name]['improvement']:+.3f}, {'passes' if pilots[name]['numerical_gate_passed'] else 'fails'}"))
    rows.append(("A-DIAG-ACTION-MODES-1", "[duel-action-modes-v1.json](configs/duel-action-modes-v1.json)", "5201 (frozen)", "0 (no training)",
                 "R0–R2", "world", "—", "validation", f"{by_id['A-DIAG-ACTION-MODES-1']['delta']:+.3f}, fails"))
    for key, test in (("control", "A-DIAG-DURATION-R1"), ("low-entropy", "A-DIAG-ENTROPY-R1")):
        rows.append((test, "[duel-duration-entropy-v1.json](configs/duel-duration-entropy-v1.json)", "5201", f"{results['long_steps']:,}",
                     "R1", "world", str(results["entropies"][key]), "validation", f"{by_id[test]['delta']:+.3f}, fails"))
    resume_config, observer_config = results["resume_config"], results["observer_config"]
    rows.append(("A-DIAG-RESUME-1", "[duel-resume-control.json](configs/duel-resume-control.json)", str(resume_config["seed"]),
                 f"{resume['baseline_arena_steps']:,}", resume_config["reward"], "observer",
                 str(resume_config["entropy_coefficient"]), "exact state equality",
                 f"{sum(resume['matches'].values())}/{len(resume['matches'])} comparisons exact"))
    rows.append(("A-DIAG-EGO-R1", "[duel-egocentric-R1.json](configs/duel-egocentric-R1.json)", str(observer_config["seed"]),
                 f"{observer_config['total_frames']:,}", observer_config["reward"], "observer",
                 str(observer_config["entropy_coefficient"]), "validation", f"{observer['external_delta']:+.3f} vs world input, passes"))
    for model in results["models"]:
        config = model["config"]
        rows.append(("A-CONFIRM", "[duel-confirmation.json](configs/duel-confirmation.json)", str(model["seed"]),
                     f"{config['total_frames']:,}", config["reward"], "observer", str(config["entropy_coefficient"]),
                     "validation → test", f"test {model['improvement']:+.3f}; script {model['final']['baselines']['scripted']['score']:.2f}"))
    for run in results["deferred"]:
        condition, seed = run["run"].split("_seed")
        opponent = "fixed script" if condition == "fixed" else "historical self-play"
        rows.append((f"LEGACY-5V5 ({opponent})", "[protocol.md](docs/protocol.md)", seed, f"{run['frames']:,} / {run['target']:,}",
                     "legacy team reward", "world", str(run["entropy"]), "none (deferred)", f"partial; {run['wins']:,}/{run['rounds']:,} training wins"))
    header = ["| Run | Config | Seed | Arena steps | Reward | Actor input | Entropy coef. | Evaluation | Outcome |",
              "|---|---|---|---:|---|---|---:|---|---|"]
    return "\n".join(header + ["| " + " | ".join(row) + " |" for row in rows])


def training_facts(results):
    """Local: completed confirmation budget and resolved hyperparameters; global: exact replication inputs."""
    models, config = results["models"], results["models"][0]["config"]
    run = results["run_config"]
    seconds = ", ".join(f"{model['result']['elapsed_seconds']:,.0f}" for model in models)
    speed = ", ".join(f"{model['result']['frames_per_second']:,.0f}" for model in models)
    facts = architecture_facts(results)  # Local: layer widths read from the instantiated networks.
    actor, critic = (" → ".join(f"{width} tanh" for width in facts[key]) for key in ("actor", "critic"))
    return "\n".join([
        f"- **Networks:** actor {facts['obs']} inputs → {actor} → {len(facts['heads'])} categorical heads "
        f"({' + '.join(map(str, facts['heads']))} = {sum(facts['heads'])} logits); critic {facts['obs']} raw inputs → "
        f"{critic} → 1 value (training only; in 1v1 it has the same information as the actor, in world coordinates). Observation transform: "
        f"`{config['observation_transform']}`.",
        f"- **Budget:** seeds {', '.join(str(model['seed']) for model in models)} each reached "
        f"**{models[0]['result']['frames']:,} arena steps / {models[0]['result']['updates']} updates** in {seconds} trainer seconds "
        f"(about {speed} arena steps/s) on one {config['device'].upper()} learner with {config['num_envs']} parallel arenas.",
        f"- **PPO/GAE settings (resolved config):** rollout {config['rollout_steps']} steps × {config['num_envs']} arenas, "
        f"{config['epochs']} epochs, minibatch {config['minibatch_size']}, Adam learning rate {config['learning_rate']}, "
        f"γ = {config['gamma']}, GAE λ = {config['gae_lambda']}, clip ε = {config['clip_epsilon']}, entropy coefficient "
        f"{config['entropy_coefficient']}, value coefficient {config['critic_coefficient']}, gradient-norm clip "
        f"{config['max_grad_norm']}, new opponent snapshot every {config['snapshot_interval']} updates.",
        f"- **Evaluation worlds:** validation root {run['validation']['seed_base']:,} and test root {run['final_test']['seed_base']:,}, "
        f"{run['final_test']['pairs']} paired world seeds × 2 spawn ends per random/stochastic opponent. Seed "
        f"{results['selected_seed']} was selected by validation (scores "
        + ", ".join(f3(model["validation_score"]) for model in models) + ") before any test access.",
    ])


def glossary_table():
    """Local: the shared glossary as a Markdown table; global: one definition list for README and site."""
    rows = [f"| {term} | {lay} | {expert}{f' ([source]({url}))' if url else ''} |" for term, lay, expert, url in GLOSSARY]
    return "\n".join(["Full definitions: [what the quantities mean](reports/summary.md#what-the-quantities-mean).", "",
                      "| Term | In plain language | Technical meaning |", "|---|---|---|", *rows])


def gallery(results):
    """Local: count saved chart pairs; global: the README cannot overstate the gallery."""
    return (f"The [gallery guide](docs/experiment-plots.md) indexes the {results['gallery_pairs']} PNG/SVG chart pairs saved "
            "under `reports/`, including earlier negative experiments, with raw inputs, hashes and reproducible commands. "
            "Rewards are interval means per arena step, not episode returns.")
