# MiniStrike: staged self-play reinforcement learning in an original 3D first-person shooter

[![tests](https://github.com/BurnyCoder/3d-firstperson-shooter-reinforcement-learning-selfplay/actions/workflows/tests.yml/badge.svg)](https://github.com/BurnyCoder/3d-firstperson-shooter-reinforcement-learning-selfplay/actions/workflows/tests.yml)
**[Interactive results site](https://burnycoder.github.io/3d-firstperson-shooter-reinforcement-learning-selfplay/)** · [Paper (PDF)](reports/duel-fixed-v1/paper.pdf) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/ministrike-staged-shooter-self-play-6ada65970d163e293d48f3ad) · [All experiments](reports/summary.md) · [Experiment roadmap](docs/experiment-roadmap.md)

An original, local **3D first-person shooter** and a staged self-play reinforcement-learning project. Training starts with **1v1 elimination** at fixed spawn positions in a small, symmetric, flat arena. We will progressively increase and compare complexity: randomized spawns; fixed and random spawns on a tactical map; separate free-for-all experiments with 2, 3 and 5 players; variable-player training with 2–5 players and generalization tests with 6 and 8; 3v3 team elimination; and 3v3 bomb planting/defusing, leading toward **5v5 bomb play**, more than two teams and separate transfer-learning comparisons. Simple maps precede tactical maps, and each new capability requires evidence from the preceding stage plus its own registered protocol and budget. See the [experiment roadmap](docs/experiment-roadmap.md).

<p align="center"><img src="docs/media/duel-gameplay.gif" width="640" alt="Animated first-person clip of two copies of the trained seed 5101 bot dueling in the flat arena"></p>

**Bot gameplay:** the GIF above is the first 10 seconds of the [24-second first-person video](docs/media/duel-gameplay.mp4), which also plays below. Both bots use the trained seed 5101 checkpoint in fixed-spawn 1v1 self-play. This is an experimental model; the clip illustrates gameplay, not generalization or benchmark success. [Recording details](docs/media/README.md).

https://github.com/user-attachments/assets/150ec0d6-a4f4-4db6-83cc-aa913485e719

![First-person view of the validation-selected experimental duel bot](reports/duel-fixed-v1/confirmation/native/ministrike-20261023T081023Z.png)

The screenshot shows confirmation seed 5101, selected by validation before testing; its actor rotates visible relative positions into the observer's coordinate frame.

## At a glance

**What it is.** One NumPy simulation owns gameplay, collisions, visibility and outcomes; Ursina renders it. The same simulation drives training, evaluation, replay, spectating and human play, so the bot you watch is the bot that was measured.

**Motivation.** Published shooter agents were trained with large-scale self-play. Sample Factory reports 2.5 billion frames per policy for an eight-policy Doom self-play population ([SF-PBT](docs/sources.md)), and the Quake III capture-the-flag agents trained recurrent populations ([FTW19](https://arxiv.org/abs/1807.01281)). That scale does not fit one laptop GPU, and it does not show which ingredients matter at small scale. MiniStrike keeps the core problem of partial observation, aiming, simultaneous fire and finite ammunition in the smallest original game we could build. It then asks a falsifiable question, with each test's pass mark registered before the test ran: can PPO self-play from random weights learn a fixed 1v1 duel within a separately recorded 12-hour allowance, and which changes matter?

**Method.** **The current models use self-play RL from scratch.** The Stage A 1v1 models (seeds **5101, 5102 and 5103**) start from random weights. They train entirely through **PPO self-play against frozen snapshots of their own policies**, including the initial random policy. They use **no human demonstrations, imitation learning, pretrained gameplay weights or scripted training opponents**. Movement, aiming, firing and reloading are learned, without scripted aiming or navigation assistance. [Training evidence](reports/duel-fixed-v1/confirmation/README.md#learning-compute-and-limitations).

**What is new.** We do not claim the first self-play shooter agent. The contributions are narrower:
- An original engine with one authoritative simulation shared by training, evaluation, replay, rendering and live human takeover, with replay-parity checks.
- A staged protocol in which every test's gate was registered before it ran. After failures, new diagnostics were added as dated amendments, so the sequence was adaptive. Every gate, failure, amendment, raw record and hash is published, as are the pilot, diagnostic, confirmation and deferred models; calibration-cell and resume-check weights are not.
- Matched single-seed evidence on what changed learning in this task. Rotating visible enemy offsets into the observer's frame passed its gate; reward shaping, action sampling, longer training and a lower entropy bonus did not. Most of the observer-frame gain came from two deterministic script rounds that did not repeat when fresh models were trained.

Relative, normalized inputs are standard practice ([Unity guidance](https://unity-technologies.github.io/ml-agents/Learning-Environment-Design-Agents/#vector-observation-summary-best-practices)). The new part is the controlled measurement, not the idea.

**Highlights.** Generated from committed result files by `scripts/build_readme_assets.py`:

<!-- BEGIN GENERATED:highlights -->
- ✔ **Learning from scratch beats weak controls on the fixed duel.** Three independently trained models raised the primary held-out test score from 0.333 to 0.749 on average. Mean paired improvement: **0.415**, 95% interval [0.412, 0.419] (Student-t over 3 independent models); registered target ≥ 0.20. 0.304 of that gain comes from the two weak controls and 0.111 from the moving script.
- ✔ **They beat the weak controls.** Median final score 0.996 against random actions and 1.000 against the untrained starting policy (gates ≥ 0.70).
- ✘ **They fail the moving scripted opponent.** Median final score **0.25**, below the registered 0.55. Engineering acceptance fails, so every released model is **experimental**.
- ✔ **One input change passed its gate (exploratory, one validation seed).** Rotating already-visible enemy offsets into the actor's own view frame raised the score against random and scripted opponents by 0.619 (95% paired-match bootstrap, one checkpoint pair: [0.610, 0.628]) over the world-coordinate control. 0.500 of it comes from the scripted opponent going from 0 to 1 over its 2 deterministic rounds, which add no interval width; 0.119 comes from random-opponent play.
- ✘ **6 other registered interventions missed their +0.10 gate:** R0 reward pilot (+0.012), R1 reward pilot (+0.063), R2 reward pilot (+0.053), Sampling vs argmax (+0.017), 4× training (+0.024), Lower entropy bonus (-0.046).
- ✘ **The exploratory seed's scripted-opponent success did not reproduce** in the three fresh confirmation seeds, which had no world-coordinate control arm.
<!-- END GENERATED:highlights -->

### In plain language

A bot starts knowing nothing and presses random buttons. It plays many short rounds against frozen copies of its earlier selves. It gets points for winning and for dealing more damage than it takes, and a learning rule (PPO) makes rewarded button presses more likely. After training, all three bots almost always beat a random player and their own untrained selves. A simple hand-written bot that strafes side to side, turns toward a visible enemy and fires still wins or draws most test rounds against them, so the models stay **experimental**. Of the tweaks we tried, only one passed its test: telling the bot where the enemy is *relative to where it is looking*, instead of in map coordinates. That was measured on a single bot, and its biggest part, beating the scripted bot, did not happen again when three new bots were trained.

### For experts

Stage A is a two-player zero-sum, partially observed stochastic game: 20 Hz ticks, a 400-tick horizon, a fixed symmetric spawn pair and no respawns. The policy is a factorized categorical MLP over four stacked frames of visibility-masked local features. It is trained with TorchRL's clipped PPO surrogate and GAE ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347v2); [Schulman et al. 2015](https://arxiv.org/abs/1506.02438)) and a separate value network, in the MAPPO shared-actor/centralized-critic layout ([Yu et al. 2021](https://arxiv.org/abs/2103.01955)) that later team stages would reuse. Opponents are frozen snapshots: half the time the latest one, otherwise a uniform draw from the initial policy and recent history ([rule](docs/duel-protocol.md#frozen-game-and-model)).

The primary estimand is the mean, over three independently trained seeds, of final minus initial benchmark round score. Win/draw/loss scores 1/0.5/0, weighted equally over three frozen opponents and two spawn ends. Evaluation uses argmax actions on held-out test worlds. Model-level uncertainty is a Student-t interval with 2 degrees of freedom. Single-checkpoint contrasts use paired-match bootstrap intervals, which measure match noise only ([Agarwal et al. 2021](https://arxiv.org/abs/2108.13264); [Colas et al. 2018](https://arxiv.org/abs/1806.08295)).

## The paper in one image

![One-image summary of the paper: problem, method, headline result with its interval, and the failed moving-script gate](docs/figures/paper-x-summary.png)

<p align="center"><a href="docs/figures/paper-poster.png"><img src="docs/figures/paper-poster.png" width="520" alt="NeurIPS-style poster: motivation, architecture, results, negative results and limitations"></a><br><sub>Poster version (click for full size). Both images are generated from the same result files as the tables below.</sub></p>

## Results at a glance

![Left: median held-out test score before and after training against each opponent, with per-seed dots and the registered gates. Right: every registered contrast with its 95% interval and threshold](docs/figures/method-vs-baselines.png)

**(a)** Median final-test score of the three models against each opponent, before (untrained) and after training, with per-seed dots and the registered gates. **(b)** Every registered contrast with its 95% interval, coloured by pass/fail and labelled with its split. Interval types differ (see the evaluation table); do not rank validation rows against the test row.

<table>
<tr>
<td width="50%"><img src="reports/duel-fixed-v1/confirmation/test-deterministic.png" alt="Per-model test scores for every opponent, initial and final"><br><sub>Per-model test scores, initial vs final (<a href="reports/duel-fixed-v1/confirmation/README.md">report</a>)</sub></td>
<td width="50%"><img src="reports/duel-fixed-v1/confirmation/uncertainty.png" alt="Model-level versus match-level uncertainty"><br><sub>Model-level versus match-level uncertainty</sub></td>
</tr>
<tr>
<td colspan="2"><img src="reports/duel-fixed-v1/egocentric-v1/contrasts.png" alt="Observer-frame versus world-frame input contrasts on validation"><br><sub>Observer-frame input versus the matched world-coordinate control, one seed, validation (<a href="reports/duel-fixed-v1/egocentric-v1/README.md">report</a>)</sub></td>
</tr>
</table>

**[Explore every number interactively](https://burnycoder.github.io/3d-firstperson-shooter-reinforcement-learning-selfplay/):** score explorer, contrast forest plot, training curves for all three seeds and a tick-by-tick trace viewer of the recorded test rounds.

## Evaluation table

The method, baselines, controls and single-change interventions side by side. The tables are generated from [analysis.json](reports/duel-fixed-v1/confirmation/data/analysis.json), the per-seed test records and each diagnostic's analysis file.

<!-- BEGIN GENERATED:eval-table -->
**A. Method vs baselines and controls** (held-out test split, argmax actions, 128 paired world seeds × 2 spawn ends; score = win 1 / draw 0.5 / loss 0; W/D/L = recorded wins/draws/losses).

| Policy evaluated | vs random actions (W/D/L) | vs untrained initial policy (W/D/L) | vs moving script (W/D/L) | Equal-weight score |
|---|---:|---:|---:|---:|
| Untrained initial policy (control), seed 5101 | 0.500 (0/256/0) | 0.500 (0/2/0) | 0.000 (0/0/2) | 0.333 |
| Untrained initial policy (control), seed 5102 | 0.500 (2/252/2) | 0.500 (0/2/0) | 0.000 (0/0/2) | 0.333 |
| Untrained initial policy (control), seed 5103 | 0.500 (0/256/0) | 0.500 (0/2/0) | 0.000 (0/0/2) | 0.333 |
| Self-play PPO after training, seed 5101 (selected by validation) | 1.000 (256/0/0) | 1.000 (2/0/0) | 0.250 (0/1/1) | 0.750 |
| Self-play PPO after training, seed 5102 | 0.992 (252/4/0) | 0.750 (1/1/0) | 0.500 (1/0/1) | 0.747 |
| Self-play PPO after training, seed 5103 | 0.996 (254/2/0) | 1.000 (2/0/0) | 0.250 (0/1/1) | 0.749 |
| **Median of 3 trained models** | **0.996** | **1.000** | **0.250** | |
| Registered gate on the median | ≥ 0.70 ✔ | ≥ 0.70 ✔ | ≥ 0.55 **✘** | |

The random and initial-policy columns are the **controls**; the moving script is the **baseline** that the registered gate requires the model to beat. Deterministic opponents give only 2 distinct trajectories per model (one per spawn end), so their W/D/L counts are 2 rounds, not 256.

**B. Single-change interventions (ablation-style diagnostics) and the confirmation contrast** (every registered test, including failures).

| Test | What changed | Split | Independent training seeds | Contrast | Measured (95% interval) | Interval type | Gate | Verdict |
|---|---|---|---|---|---:|---|---:|:---:|
| [R0 reward pilot](reports/duel-fixed-v1/pilot-R0.md) | outcome + 0.25 × net damage | validation | 1 (seed 5201) | final − initial primary score | +0.012 [0.007, 0.018] | paired-match bootstrap, one checkpoint pair | ≥ +0.10 | ✘ fail |
| [R1 reward pilot](reports/duel-fixed-v1/pilot-R1.md) | outcome + 0.50 × net damage | validation | 1 (seed 5201) | final − initial primary score | +0.063 [0.055, 0.070] | paired-match bootstrap, one checkpoint pair | ≥ +0.10 | ✘ fail |
| [R2 reward pilot](reports/duel-fixed-v1/pilot-R2.md) | R1 + discounted aim potential | validation | 1 (seed 5201) | final − initial primary score | +0.053 [0.044, 0.061] | paired-match bootstrap, one checkpoint pair | ≥ +0.10 | ✘ fail |
| [Sampling vs argmax](reports/duel-fixed-v1/action-modes-v1.md) | learner samples actions instead of argmax; no training | validation | 1 seed × 3 frozen pilots | score(sample) − score(argmax), mean of 3 | +0.017 [0.002, 0.032] | paired-match bootstrap, three frozen checkpoints of one seed | ≥ +0.10 | ✘ fail |
| [4× training](reports/duel-fixed-v1/duration-entropy-v1/duration-R1.md) | 4,980,736 instead of 1,245,184 arena steps (R1) | validation | 1 (seed 5201) | final − early checkpoint | +0.024 [0.014, 0.034] | paired-match bootstrap, one checkpoint pair | ≥ +0.10 | ✘ fail |
| [Lower entropy bonus](reports/duel-fixed-v1/duration-entropy-v1/entropy-R1.md) | entropy coefficient 0.001 instead of 0.01 | validation | 1 (seed 5201) | low-entropy − control | -0.046 [-0.056, -0.037] | paired-match bootstrap, one checkpoint pair | ≥ +0.10 | ✘ fail |
| [Observer-frame input](reports/duel-fixed-v1/egocentric-v1/README.md) | actor sees visible offsets rotated into its own view frame | validation | 1 (seed 5201) | observer − world input, vs random + scripted | +0.619 [0.610, 0.628] | paired-match bootstrap, one checkpoint pair | ≥ +0.10 | ✔ pass |
| [Confirmation (3 fresh seeds)](reports/duel-fixed-v1/confirmation/README.md) | frozen observer-frame recipe, fresh weights | test | 3 (seeds 5101–5103) | mean final − initial primary score | +0.415 [0.412, 0.419] | Student-t over 3 independent models | ≥ +0.20 | ✔ pass |

Validation rows use seed 5201 and validation worlds; the confirmation row uses fresh seeds and test worlds. Bootstrap intervals measure match noise for fixed weights and hold 2-trajectory deterministic cells fixed; only the confirmation row's "Student-t over 3 independent models" interval reflects retraining variability. Do not rank rows across splits. Each diagnostic was registered before it ran, but after the earlier failures, so the sequence was adaptive.

**Power (assumption-based, published before confirmation):** a two-sided paired t test with 3 models and true effect 0.2 has power 0.908 at SD 0.05, 0.471 at SD 0.1, 0.179 at SD 0.2 (assumed between-model SD). This is a sensitivity calculation, not estimated power.

**Legacy 5v5:** the 6 deferred runs stopped before their registered final tournaments, so they have no evaluation row; their partial training status is in the [run matrix](#run-matrix) and the [deferred-suite report](reports/deferred-5v5/README.md).
<!-- END GENERATED:eval-table -->

## Where it got better or worse

<!-- BEGIN GENERATED:better-worse -->
- **Better than its untrained self:** after training, the three models won 762 of 768 test rounds against random actions. Before training, the same seeds won 2 and drew 764 of those rounds.
- **Worse than required against the moving script:** across the three models' 6 scripted test rounds they lost 3; the median score 0.25 is below the 0.55 gate.
- **Reward shaping did not help enough:** the three reward pilots improved by only +0.012, +0.063, +0.053 (gate +0.10).
- **Sampling, longer training and less exploration did not help enough:** +0.017, +0.024 and -0.046 respectively; the lower entropy bonus scored below its own control.
- **The observer-frame input passed its gate in one validation seed** (+0.619, most of it from two deterministic script rounds). The three fresh seeds trained with it again beat the weak controls, but not the script.
- **Sampling at test time (secondary):** mean improvement 0.408, wider interval [0.307, 0.509]. 773 of 780 final deterministic test rounds ended by elimination (gate ≥ 90%); this counts losses and simultaneous-kill draws too.
<!-- END GENERATED:better-worse -->

## Concrete inputs and outputs

This is a game, not a labelled dataset. The **ground truth** for any decision is the authoritative simulator's outcome; replay-parity checks confirm it is reproducible ([native replay checks](reports/duel-fixed-v1/confirmation/native/README.md)).

<!-- BEGIN GENERATED:io-shapes -->
**Input (one decision every 0.05 s):** 4 frames × 48 features = **192 floats**, oldest frame first. Per frame:

| Indices | Content | Layman meaning |
|---|---|---|
| 0–15 | own position, sin/cos yaw and pitch, health, ammo, reserve, reload, alive, team, carrier flag, round clock, interaction progress | "where am I, which way am I looking, how healthy and loaded am I" |
| 16–27 | bomb and site fields | zero in the duel (no bomb) |
| 28–35 | 8 horizontal wall-distance rays | "how far are the walls around me" |
| 36–47 | one row per player (2 in the duel): relative XYZ, visible flag, same-team flag, visible teammate health | "where is the enemy, if I can see it"; zeroed when out of view or behind a wall |

**Output (5 categorical heads, sampled or argmax each tick):**

| Head | Options | Physical control |
|---|---:|---|
| move | 9 | forward/strafe each in {−1, 0, +1} |
| yaw | 5 | turn -0.24, -0.08, +0.00, +0.08, +0.24 rad per tick |
| pitch | 5 | look -0.12, -0.04, +0.00, +0.04, +0.12 rad per tick |
| fire | 2 | trigger released / pulled |
| reload | 2 | no / start reload |

Layout source: `OBS_LAYOUT` in [constants.py](src/ministrike/sim/constants.py) and [docs/architecture.md](docs/architecture.md#observation-schema); the duel drops the interact head.
<!-- END GENERATED:io-shapes -->

The confirmation actor applies `egocentric-v1` before its first layer: it rotates the relative-XYZ fields of *visible* players into its own right/up/forward view frame, using its own yaw and pitch. Hidden players stay zero, nothing new is revealed, and the critic keeps the unrotated inputs ([protocol](docs/amendments/2026-10-23-egocentric-diagnostic.md)).

### One recorded decision sequence

<!-- BEGIN GENERATED:io-example -->
Seed 5101 final checkpoint vs the moving script, learner spawn end 0, prospectively fixed trace seed 4,000,000. Rows are the first three decisions and the last one (a fixed rule, not a chosen highlight). Inputs are what the actor's observation encodes; aim error is a diagnostic the actor never sees.

| Tick (s) | Sees enemy | Enemy distance (m) | Own health | Ammo | Aim error ° (diagnostic) | → Move fwd/strafe | Yaw Δ (rad) | Pitch Δ (rad) | Fire | Reload |
|---|:---:|---:|---:|---:|---:|:---:|---:|---:|:---:|:---:|
| 0 (0.00) | yes | 6.00 | 100 | 30 | 5.7 | +1 / +1 | +0.00 | -0.12 | 1 | 0 |
| 1 (0.05) | yes | 5.82 | 75 | 29 | 1.2 | +1 / +1 | +0.00 | -0.04 | 1 | 0 |
| 2 (0.10) | yes | 5.65 | 75 | 29 | 3.4 | +0 / +1 | +0.00 | +0.00 | 1 | 0 |
| 10 (0.50) | yes | 5.65 | 25 | 27 | 3.4 | +0 / +1 | +0.00 | +0.00 | 1 | 0 |

**Simulator outcome (the ground truth for this game):** draw by elimination after 0.55 s; the learner fired 4 shots, hit 4, dealt 100 damage; round score 0.5. An elimination draw means both players landed lethal shots on the same tick.
<!-- END GENERATED:io-example -->

### Trajectories: untrained vs trained, against every opponent

![Seed 5101 top-down paths and health over time, untrained (top) and trained (bottom), against random actions, the untrained policy and the moving script, learner spawn end 0](docs/figures/trace-examples-end0.png)

<details><summary>Learner spawn end 1</summary>

![Seed 5101 top-down paths and health over time, untrained and trained, learner spawn end 1](docs/figures/trace-examples-end1.png)

</details>

Each panel is one recorded held-out test round (blue = learner, orange = opponent). The untrained policy runs out the clock against the weak opponents and loses to the script. The trained policy eliminates both weak opponents early in the round, but draws (end 0) or loses (end 1) against the script. All prospectively fixed first-seed traces are shown, so none are selected. More traces and earlier experiments: [action-mode traces](reports/duel-fixed-v1/action-modes-v1.md) and the [interactive trace viewer](https://burnycoder.github.io/3d-firstperson-shooter-reinforcement-learning-selfplay/#traces).

## Architecture

![Paper-style architecture: simulation, visibility-limited observations, observer-frame rotation, actor MLP and categorical heads; TorchRL GAE + PPO with the training-only critic; frozen snapshot pool feeding opponents](docs/figures/architecture.png)

Graph view of the runtime components:

```mermaid
flowchart LR
  Human[Human input] --> Controls[Physical controls]
  Actor[Observer coordinates / actor 128 tanh + 128 tanh / categorical heads] --> Controls
  Opponent[Frozen opponent / scripted control] --> Controls
  Controls --> World[Authoritative NumPy simulation]
  World --> Obs[Visibility-limited observations]
  Obs --> Actor
  World --> View[Ursina view and replay]
  World --> Rollouts[Team trajectories and rewards]
  Rollouts --> PPO[TorchRL GAE + PPO / raw-input critic 256 tanh + 256 tanh]
  PPO --> Actor
  PPO --> Snapshots[Immutable opponent snapshots]
  Snapshots --> Opponent
  PPO --> Evidence[Checkpoints / metrics / held-out evaluation]
  Evidence --> Reports[Reports / figures / PDF / model cards]
```

One training update:

```mermaid
flowchart TB
  Collect[Collect one rollout segment in every parallel arena; a finished round resets with a newly drawn opponent snapshot] --> GAE[GAE over each time-ordered segment, bootstrapped from the critic at its end; death masks separate from round end]
  GAE --> Update[PPO epochs over minibatches: clipped policy loss + value loss + entropy bonus]
  Update --> Log[Log metrics for this update]
  Log --> Snap{Snapshot interval reached?}
  Snap -- yes --> Pool[Freeze a copy into the opponent pool and save a resumable checkpoint]
  Snap -- no --> Collect
  Pool --> Collect
```

## Methodology

**Model.** Training uses TorchRL's PPO loss and generalized advantage estimation (GAE), with the **MAPPO shared-actor and centralized-critic setup** for team stages. The actor is a small tanh MLP over four frames of local, visibility-limited observations, with factorized categorical action heads. A separate, wider tanh critic learns from the active learner team's combined observations; in 1v1 it receives the single learner's observations. Exact sizes are in the generated facts below. Recurrent memory and masked entity pooling/attention are deferred, separately registered comparisons in the roadmap for occlusion and variable player counts. Algorithm references and the limits of these design choices are in the [shared bibliography](docs/sources.md), the [active protocol](docs/duel-protocol.md) and the [sourced shooter-RL design review](docs/shooter-rl-design-review.md). That review compares networks, algorithms, inputs and outputs from Doom, Quake and Unity DodgeBall.

**Experience (there is no dataset).** All training data is self-play experience generated by the simulation. Training, validation and test world seeds are disjoint ([evaluation rules](docs/duel-protocol.md#frozen-evaluation)). Scripted bots are used for validation/test benchmarks (including model selection) and optional gameplay demos. They do not generate training experience or imitation targets.

**Reward.** The models use manually designed outcome and net-damage rewards rather than win/loss alone. The terminal outcome is win/loss/draw. R0 and R1 add a scaled net-damage term, and R2 adds a discounted aim potential ([Ng et al. 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)); [exact definitions](docs/duel-protocol.md#reward-candidates-and-pilot-selection). Evaluation always uses actual round outcomes, never shaped return. The older 5v5 `fixed_seed111/222/333` models **did train against scripted opponents** and are outside this self-play-only claim ([legacy training evidence](reports/deferred-5v5/fixed_seed111.md)).

**Training.** Stage A completed its registered training and evaluation within its separately recorded 12-hour allowance. The confirmation used the frozen recipe of the passing observer-frame diagnostic, with fresh seeds and a training budget re-derived from the remaining clock (compare the run matrix):

<!-- BEGIN GENERATED:training-facts -->
- **Networks:** actor 192 inputs → 128 tanh → 128 tanh → 5 categorical heads (9 + 5 + 5 + 2 + 2 = 23 logits); critic 192 raw inputs → 256 tanh → 256 tanh → 1 value (training only; in 1v1 it has the same information as the actor, in world coordinates). Observation transform: `egocentric-v1`.
- **Budget:** seeds 5101, 5102, 5103 each reached **5,464,064 arena steps / 667 updates** in 2,958, 2,941, 2,883 trainer seconds (about 1,847, 1,858, 1,896 arena steps/s) on one CUDA learner with 64 parallel arenas.
- **PPO/GAE settings (resolved config):** rollout 128 steps × 64 arenas, 3 epochs, minibatch 256, Adam learning rate 0.0003, γ = 0.999, GAE λ = 0.95, clip ε = 0.2, entropy coefficient 0.01, value coefficient 0.5, gradient-norm clip 1.0, new opponent snapshot every 10 updates.
- **Evaluation worlds:** validation root 3,000,000 and test root 4,000,000, 128 paired world seeds × 2 spawn ends per random/stochastic opponent. Seed 5101 was selected by validation (scores 0.750, 0.748, 0.749) before any test access.
<!-- END GENERATED:training-facts -->

All 24 initial/final validation/test endpoints completed. [Calibration](docs/amendments/2026-10-23-duel-calibration.md) selected one CUDA learner with 64 arenas and CPU frozen opponents under the registered memory-headroom constraint. The original 09:30:52 UTC training and 11:30:52 UTC overall boundaries on 23 October 2026 were retained. No later stage is started automatically.

**Evaluation and statistics.** Validation selects the deployment checkpoint before final-test evaluation. Primary evaluation uses deterministic (argmax) actions and secondary evaluation uses sampled actions; both are reported. Failures and incomplete runs remain evidence, and no significance-driven extensions are permitted. Detailed formulas and prerequisites are centralized in the [active protocol](docs/duel-protocol.md).

**Earlier experiments.** The [R0](reports/duel-fixed-v1/pilot-R0.md), [R1](reports/duel-fixed-v1/pilot-R1.md) and [R2](reports/duel-fixed-v1/pilot-R2.md) pilots and the [action-mode](reports/duel-fixed-v1/action-modes-v1.md) and [duration/entropy](reports/duel-fixed-v1/duration-entropy-v1/README.md) comparisons failed their registered gates and remain fully reported. The input intervention kept PPO, model size, reward and controls unchanged. Its [real save/resume prerequisite](reports/duel-fixed-v1/egocentric-v1/resume.md) matched exactly over two production updates. Deferred 5v5 evidence and deadlines remain preserved in [reports](reports/README.md). No result here establishes generalization beyond the fixed duel arena.

## What happens when you run it

1. **Load configuration.** The application loads `.env` and the published run configuration, then verifies registration, source revision and budget.
2. **Act.** Each arena resets with a frozen opponent. Every 0.05 s tick, both players' actors (or a human, or a scripted evaluation bot) choose simultaneous actions from their own visibility-limited observations.
3. **Simulate.** The shared NumPy simulation moves players, resolves shots simultaneously, applies damage and ends rounds by elimination or timeout.
4. **Learn.** After each rollout, TorchRL computes advantages and PPO updates. Every few updates the learner is frozen into the opponent pool, and resumable state is saved.
5. **Calibrate, diagnose, confirm.** Calibration selected measured full-pipeline throughput with memory headroom. The reward pilots came next, then the action-mode, duration, entropy and observer-frame diagnostics (after an exact resume check). Three fresh confirmation seeds then trained with the passing observer-frame recipe.
6. **Evaluate.** Validation selects the deployment checkpoint before the final test. Evaluation replays frozen checkpoints against the three opponents and records every round.
7. **Report.** Report scripts turn the committed records into tables, figures, the PDF and model cards. `scripts/build_readme_assets.py` turns them into this README's numbers and the site data.

## Run matrix

### Completed runs (generated)

<!-- BEGIN GENERATED:run-matrix-completed -->
| Run | Config | Seed | Arena steps | Reward | Actor input | Entropy coef. | Evaluation | Outcome |
|---|---|---|---:|---|---|---:|---|---|
| A-CAL | [duel-calibration.json](configs/duel-calibration.json) | 5290–5292 | 9 short cells | R0 | world | — | throughput only | selected 1 CUDA learner, 64 arenas, 1301 steps/s |
| A-PILOT-R0 | [duel-pilot-R0.json](configs/duel-pilot-R0.json) | 5201 | 1,245,184 | R0 | world | 0.01 | validation | +0.012, fails |
| A-PILOT-R1 | [duel-pilot-R1.json](configs/duel-pilot-R1.json) | 5201 | 1,245,184 | R1 | world | 0.01 | validation | +0.063, fails |
| A-PILOT-R2 | [duel-pilot-R2.json](configs/duel-pilot-R2.json) | 5201 | 1,245,184 | R2 | world | 0.01 | validation | +0.053, fails |
| A-DIAG-ACTION-MODES-1 | [duel-action-modes-v1.json](configs/duel-action-modes-v1.json) | 5201 (frozen) | 0 (no training) | R0–R2 | world | — | validation | +0.017, fails |
| A-DIAG-DURATION-R1 | [duel-duration-entropy-v1.json](configs/duel-duration-entropy-v1.json) | 5201 | 4,980,736 | R1 | world | 0.01 | validation | +0.024, fails |
| A-DIAG-ENTROPY-R1 | [duel-duration-entropy-v1.json](configs/duel-duration-entropy-v1.json) | 5201 | 4,980,736 | R1 | world | 0.001 | validation | -0.046, fails |
| A-DIAG-RESUME-1 | [duel-resume-control.json](configs/duel-resume-control.json) | 5301 | 512 | R1 | observer | 0.01 | exact state equality | 12/12 comparisons exact |
| A-DIAG-EGO-R1 | [duel-egocentric-R1.json](configs/duel-egocentric-R1.json) | 5201 | 4,980,736 | R1 | observer | 0.01 | validation | +0.619 vs world input, passes |
| A-CONFIRM | [duel-confirmation.json](configs/duel-confirmation.json) | 5101 | 5,464,064 | R1 | observer | 0.01 | validation → test | test +0.417; script 0.25 |
| A-CONFIRM | [duel-confirmation.json](configs/duel-confirmation.json) | 5102 | 5,464,064 | R1 | observer | 0.01 | validation → test | test +0.414; script 0.50 |
| A-CONFIRM | [duel-confirmation.json](configs/duel-confirmation.json) | 5103 | 5,464,064 | R1 | observer | 0.01 | validation → test | test +0.415; script 0.25 |
| LEGACY-5V5 (fixed script) | [protocol.md](docs/protocol.md) | 111 | 2,682,880 / 4,167,680 | legacy team reward | world | 0.01 | none (deferred) | partial; 0/12,575 training wins |
| LEGACY-5V5 (fixed script) | [protocol.md](docs/protocol.md) | 222 | 2,682,880 / 4,167,680 | legacy team reward | world | 0.01 | none (deferred) | partial; 0/13,673 training wins |
| LEGACY-5V5 (fixed script) | [protocol.md](docs/protocol.md) | 333 | 2,662,400 / 4,167,680 | legacy team reward | world | 0.01 | none (deferred) | partial; 0/15,577 training wins |
| LEGACY-5V5 (historical self-play) | [protocol.md](docs/protocol.md) | 111 | 3,604,480 / 4,167,680 | legacy team reward | world | 0.01 | none (deferred) | partial; 1,609/3,227 training wins |
| LEGACY-5V5 (historical self-play) | [protocol.md](docs/protocol.md) | 222 | 1,904,640 / 4,167,680 | legacy team reward | world | 0.01 | none (deferred) | partial; 885/1,790 training wins |
| LEGACY-5V5 (historical self-play) | [protocol.md](docs/protocol.md) | 333 | 2,211,840 / 4,167,680 | legacy team reward | world | 0.01 | none (deferred) | partial; 1,027/2,049 training wins |
<!-- END GENERATED:run-matrix-completed -->

### Planned (deferred; none has an authorized budget)

Each entry needs evidence from the previous stage plus its own published protocol and budget. The full catalogue, with hypotheses and unresolved decisions, is the [experiment roadmap](docs/experiment-roadmap.md).

| Stage / ID | Change from the completed Stage A | Prerequisite |
|---|---|---|
| B-RANDOM-DUEL | same arena, random legal spawn positions and orientations | Stage A accepted |
| C / D tactical 1v1 | original tactical map; fixed, then random, starts | A and B (C); B and C (D) |
| E free-for-all | 2, 3 and 5 players, flat then tactical map | B (flat); matching flat stage and D (tactical) |
| F variable players | train with 2–5 players, test with 6 and 8; masked entity pooling/attention | all flat E stages |
| G / H 3v3 | team elimination, then bomb plant/defuse | E (and D for tactical); G for H |
| I / J | more than two teams; full 5v5 bomb game | G (I); H (J) |
| X-* comparisons | recurrence, entity encoders, reward ablations, memory interventions, side swaps, actor width, action resolution, algorithm | each registered separately |
| T-* transfer | inherited versus scratch initialization at matched target compute | the source and target stages |

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and clone this repository into a writable directory. The supported and tested target is Windows with Python 3.12. `uv` creates the project-local `.venv` and obtains Python when needed.

```powershell
git clone https://github.com/BurnyCoder/3d-firstperson-shooter-reinforcement-learning-selfplay.git
cd 3d-firstperson-shooter-reinforcement-learning-selfplay
uv sync --locked
Copy-Item .env.example .env
uv run csrl play --experiment duel-fixed-v1
```

## Play and watch

Play/watch offer **arena spectating**, **first-person bot viewing**, **first-person human play** and live takeover. Without a checkpoint, the game labels its demonstration as scripted. A checkpoint identifies its own compatible match, and an explicitly conflicting `--experiment` fails. `uv run csrl` also opens the three-mode launcher. To watch or play against the validation-selected experimental checkpoint, download it:

```powershell
uv run hf download BurnyCoder/ministrike-duel-fixed-v1-seed5101 --local-dir artifacts/models/duel-seed5101
uv run csrl watch --experiment duel-fixed-v1 --checkpoint artifacts/models/duel-seed5101/model.pt
uv run csrl watch --experiment duel-fixed-v1 --checkpoint artifacts/models/duel-seed5101/model.pt --first-person
uv run csrl play --experiment duel-fixed-v1 --checkpoint artifacts/models/duel-seed5101/model.pt
```

## Controls

WASD moves, the mouse aims, the left mouse button fires, R reloads and E interacts. Spectators can switch between the free camera and a bot's eyes, cycle through living players, take over the selected bot, and return control to its policy **without resetting the round**. The on-screen guide lists the current bindings. Team 0 attacks and team 1 defends.

While spectating:
- **Tab** selects the next living bot.
- **V/F1** switches between the free camera and the bot's first-person view.
- **F/F2** takes over the selected bot or hands control back.

You keep that player's current position, health, ammunition and bomb state. The function keys also work with remote input tools that do not send letter scan codes.

## Train, evaluate and inspect

```powershell
uv run csrl evaluate --experiment duel-fixed-v1 --checkpoint artifacts/models/duel-seed5101/model.pt --initial artifacts/models/duel-seed5101/initial.pt --seed-base 3000000 --output runs/local-inspection/validation.json
# Rebuild figures/analysis from committed records without training or new matches:
uv run python scripts/report_confirmation.py --input reports/duel-fixed-v1/confirmation/data --output runs/reproduced-confirmation
uv run pytest -q
```

The training entry point is `csrl train --experiment duel-fixed-v1 --suite --run-config CONFIG`; add `--resume MANIFEST` to resume. The completed Stage A registrations cannot be rerun as new experiments. Before any new experiment, read the roadmap, the active protocol and the [evidence index](docs/evidence-index.md). A new replication needs its own published registration, output identity, resolved config and authorized budget; follow the [training/replication procedure](docs/duel-protocol.md#replication-after-completion). Existing manifests keep their original deadlines on resume.

## Regenerate the README results and overview figures

```powershell
uv run python scripts/build_readme_assets.py
uv run python scripts/build_readme_assets.py --check
```

The first command reads only committed result files, with no training and no new matches. It rewrites the generated README blocks, which hold every measured result, plus `docs/figures/`, `docs/media/duel-gameplay.gif` (if FFmpeg is installed) and `site/data/results.json`. `--check` exits non-zero if those blocks are out of date, and the test suite runs the same check. Figures embedded from `reports/` come from their own report scripts (see the [gallery guide](docs/experiment-plots.md)). Hand-written protocol facts, such as seeds, deadlines and hardware, link to their source documents.

## Logs and outputs

Logs stream to the terminal and to timestamped UTF-8 files in `runs/logs`. Each run keeps every update in `metrics.jsonl`, and evaluation keeps every completed round. No LLM API or API key is needed. Source control ignores `.env`, local logs, caches and bulky checkpoints. Reviewed experiment logs are published with the evidence, and model binaries live on Hugging Face.

## Saved graphs

These saved graphs are linked directly:
- [confirmation losses](reports/duel-fixed-v1/confirmation/curves/a-confirm.png)
- [rewards](reports/duel-fixed-v1/confirmation/curves/training/a-confirm-rewards.png)
- [combat, behavior and optimizer measures](reports/duel-fixed-v1/confirmation/curves/training/README.md)
- [test scores](reports/duel-fixed-v1/confirmation/test-deterministic.png)
- [side and win/draw/loss breakdown](reports/duel-fixed-v1/confirmation/test-deterministic-breakdown.png)
- [model versus match uncertainty](reports/duel-fixed-v1/confirmation/uncertainty.png)

<!-- BEGIN GENERATED:gallery-count -->
The [gallery guide](docs/experiment-plots.md) indexes the 135 PNG/SVG chart pairs saved under `reports/`, including earlier negative experiments, with raw inputs, hashes and reproducible commands. Rewards are interval means per arena step, not episode returns.
<!-- END GENERATED:gallery-count -->

## Models and artifacts

All model outcomes and cards are grouped in the [MiniStrike Hugging Face collection](https://huggingface.co/collections/BurnyCoder/ministrike-staged-shooter-self-play-6ada65970d163e293d48f3ad). [Public file verification](reports/publication/README.md) covers the three confirmation, three pilot, three diagnostic and six deferred pairs. Diagnostic and smoke models are not deployment recommendations. [Native screenshots and nine exact replay checks](reports/duel-fixed-v1/confirmation/native/README.md) verify the selected model's view/takeover workflow and document the remaining limitation in physical-input testing.

## Features and technologies

- A small symmetric fixed-spawn duel arena plus the original tactical 5v5 bomb map, finite rifle ammunition and reloads, and explicit rules for simultaneous shots and rounds.
- Human first-person play, arena spectating, first-person bot spectating, and live bot takeover/hand-back.
- Visibility-limited four-frame observations, simultaneous shots, fixed timestep, partial arena resets, seeded state, replay, and checkpoint resume.
- TorchRL PPO with frozen historical opponents, masked dead-player actor losses and a separate team critic. Scripted controls are evaluation-only in the staged protocol; old fixed-opponent training remains historical evidence.
- One command regenerates the README's generated result blocks (every measured number), the overview figures, the GIF and the interactive site data from committed results. CI checks that the blocks are current.
- Python 3.12, NumPy, Ursina/Panda3D, PyTorch, TorchRL/TensorDict, SciPy, Matplotlib, ReportLab, pytest, uv, and Plotly.js (results site only). `uv.lock` records exact versions.

On Windows, the project installs PyTorch from the official CUDA 13.0 wheel index; CPU execution remains available. The GPU path was tested with an NVIDIA GeForce RTX 5070 Laptop GPU, as recorded in the [hardware-probe summary](reports/performance/summary.md). The committed evidence does not record the GPU driver version. Stage A takes execution placement from its published run configuration and bounded calibration. [uv PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/)

The deferred suite used six independent CUDA learners with 16 arenas each and one CPU thread per worker, selected through [ten documented hardware probes](reports/performance/summary.md). Stage A used those findings as a starting point, then made one bounded comparison for its smaller workload. The goal is the fastest complete collection/update throughput with memory headroom, not an arbitrary GPU-utilization percentage.

## Limitations and scope

- **Results:** the models fail the registered moving-script gate and are experimental. Fixed-spawn learning does not establish new-map, random-spawn or human-opponent skill. Most of the headline gain comes from the two weak controls. The primary interval over three models is narrow because their totals nearly coincide, partly through offsetting two-trajectory cells (compare seed 5102's row with the others in the evaluation table). It is an assumption-sensitive t interval, not a precise estimate of retraining variability ([Colas et al. 2018](https://arxiv.org/abs/1806.08295)). The observer-frame finding comes from one validation seed, and most of it is two deterministic script rounds. The confirmation that followed used fresh seeds and a slightly longer, clock-derived budget, and did not re-run the world-coordinate control. The README overview figures are post-hoc descriptive re-plots of frozen records, not new tests.
- **Game:** the core release intentionally uses flat-ground movement and box geometry. There is no buying, grenade system, crouching, jumping, online networking, or guarantee of skill against human players. Friendly fire is off; teammates block shots, but players do not collide with each other. Detailed rules, the observation/action layout, reward definitions and source references are in the [technical documentation](docs/architecture.md).

## To-do

Every item below needs a separately authorized budget and a published prospective protocol (see [AGENTS.md](AGENTS.md)):
- [ ] Diagnose the moving-script failure under a newly registered protocol, without tuning on the opened final-test results.
- [ ] B-RANDOM-DUEL: random spawns in the same arena, once a Stage A recipe passes its gates.
- [ ] X-RECURRENT, X-ENTITIES and X-REWARD comparisons ([roadmap](docs/experiment-roadmap.md#separately-registered-comparisons-all-deferred-no-allowance)).
- [ ] Tactical-map, free-for-all, variable-player, team and bomb stages (C–J) in roadmap order.
- [ ] Physical-input testing that the native checks could not automate ([limitation](reports/duel-fixed-v1/confirmation/native/README.md)).

## Glossary

<!-- BEGIN GENERATED:glossary -->
Full definitions: [what the quantities mean](reports/summary.md#what-the-quantities-mean).

| Term | In plain language | Technical meaning |
|---|---|---|
| Self-play | the bot practises against copies of itself | opponents are frozen snapshots of the learner's own past policies |
| PPO | a learning rule that makes rewarded actions more likely, a little at a time | clipped-surrogate policy-gradient method ([source](https://arxiv.org/abs/1707.06347v2)) |
| GAE | a way to judge how much better an action was than expected | exponentially weighted TD-residual advantage estimator with parameters γ and λ ([source](https://arxiv.org/abs/1506.02438)) |
| Actor / critic | the part that plays / the part that predicts how well it will go | policy network / state-value network used only during training |
| MAPPO | one shared player brain plus a coach who sees the whole team | shared-parameter actor with a centralized critic ([source](https://arxiv.org/abs/2103.01955)) |
| Observer frame (egocentric) | "the enemy is ahead and to my left" instead of map coordinates | visible relative positions rotated into the actor's right/up/forward view frame (own yaw and pitch) before the first layer |
| Round score | 1 for a win, ½ for a draw, 0 for a loss | per-round outcome score averaged equally over opponents and spawn ends |
| Validation / test | practice exam used to pick a model / final exam opened once | disjoint world-seed roots; checkpoint selection is frozen before test access |
| Paired-match bootstrap CI | how much the score would wobble if the same bot replayed different games | percentile bootstrap over paired world seeds, conditional on fixed weights |
| Student-t CI over models | how much the result would change if the bots were retrained from scratch | t interval over independent training seeds (n − 1 degrees of freedom), normality assumed; few seeds make it assumption-sensitive ([source](https://arxiv.org/abs/1806.08295)) |
| Gate | a pass mark fixed before seeing results | preregistered threshold in the protocol or a dated amendment |
| Control / baseline / ablation | comparisons that show whether training, not luck, did it | random and untrained policies (controls), moving script (baseline), single-change interventions (ablation-style diagnostics; only observer vs world input removes a component) |
| Arena step | one simulation tick in one of the parallel arenas | environment frames counted across all arenas |
<!-- END GENERATED:glossary -->

## Related work and sources

- PPO, MAPPO and TorchRL: [Schulman et al. 2017](https://arxiv.org/abs/1707.06347v2), [Yu et al. 2021](https://arxiv.org/abs/2103.01955), [TorchRL multi-agent PPO tutorial](https://docs.pytorch.org/rl/stable/tutorials/multiagent_ppo.html).
- GAE: [Schulman et al. 2015](https://arxiv.org/abs/1506.02438).
- Shooter self-play: [Sample Factory (Petrenko et al. 2020)](https://proceedings.mlr.press/v119/petrenko20a/petrenko20a.pdf), [Quake III capture the flag (Jaderberg et al. 2019)](https://arxiv.org/abs/1807.01281).
- Team observations and credit assignment (for later stages): [Unity ML-Agents DodgeBall](https://unity.com/blog/engine-platform/ml-agents-plays-dodgeball), [MA-POCA](https://arxiv.org/abs/2111.05992).
- Reward shaping: [Ng, Harada and Russell 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).
- Evaluation statistics: [Colas et al. 2018](https://arxiv.org/abs/1806.08295), [Agarwal et al. 2021](https://arxiv.org/abs/2108.13264).
- Rendering: [Ursina](https://github.com/pokepetter/ursina) on Panda3D.
- The [shared bibliography](docs/sources.md) gives each source's supported use and boundary, and the [evidence index](docs/evidence-index.md) maps claims to records.

## Author and license

Libor “Burny” Burian, Hypercurious Lab. [MIT License](LICENSE).
