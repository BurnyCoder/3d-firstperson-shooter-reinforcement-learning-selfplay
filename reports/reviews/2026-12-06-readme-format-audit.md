# README format restructure: independent audit (2026-12-07)

Scope: the README restructure, generated blocks, overview figures, GIF and interactive results site on branch `readme/format-2026-12-06` (PR #11). No training, matches or unopened data were touched. Earlier audits were not consulted. Two passes were made: (1) the author's own checks below, and (2) an independent fact-check by a separate agent. That agent was given only the files and instructions to compare every README claim with the committed evidence; its findings and their resolution are in the second section.

## 1. Author checks

| Check | Method | Result |
|---|---|---|
| No hand-typed result numbers | Stripped generated blocks, code fences and URLs from README; listed every remaining number | Remaining numbers are protocol/game facts (seeds, 20 Hz, 400 ticks, 12-hour allowance, 0.05 s tick), citation years, the literature figure for Sample Factory (from `docs/sources.md` SF-PBT), and sentences carried verbatim from the previous README (calibration placement, UTC boundaries, deferred-suite hardware). Every measured value sits in a generated block. |
| Generated blocks current | `uv run python scripts/build_readme_assets.py --check`; `tests/test_readme_assets.py::test_committed_readme_generated_blocks_are_current` | Pass; the test runs in CI. |
| Gates vs recorded verdicts | Test recomputes `delta >= threshold` for all 8 registered contrasts and compares with each analysis file's recorded pass flag; checks each delta lies inside its interval | Pass (8/8 agree). |
| Reproducibility | Ran the build twice and compared MD5 of README, all PNG/SVG figures, GIF and `site/data/results.json` | Byte-identical. SVGs omit the date and use a fixed hash salt. The GIF is byte-stable for one FFmpeg build (version recorded in `docs/media/README.md`). |
| Relative links and images | Test resolves every relative README link/image | Pass. |
| External links | `curl -L` on every external URL in README and the site | All 200, except the Pages URL, which only exists after the first deploy from `main`. |
| GitHub rendering | Opened the branch README on github.com and inspected the DOM | 13 images (0 broken), the video player, Mermaid diagrams, 9 tables; generator markers are hidden HTML comments. |
| Nothing removed | Mapped each paragraph of the previous README (99 lines) to its new section | All kept, including the screenshot, video embed and caption, every command, controls, the Mermaid flowchart, hardware notes and scope limits. The only text removed was rewording: the hand-typed "Measured result" sentence, now the generated highlights/eval table, and the sentence-level duplicates that the restructure merged. |
| Cherry-picking | Trace figures, input/output example and site traces use the prospectively fixed first trace seed (4,000,000) for both spawn ends; the example rows follow a fixed rule (first three decisions and the last) | No selection by outcome; failures (losses to the script) are shown. |
| Graph integrity | Viewed every new PNG and every site chart | Score axes start at zero. Gates are drawn. Interval type and split are labelled on contrasts. Per-seed values are shown beside medians. Pass/fail uses both symbol and colour. The palette is Okabe-Ito, validated for colour-vision deficiency. No dual axes. |
| Interval scope | Every table/figure states whether an interval is a paired-match bootstrap for one checkpoint pair or a Student-t over 3 independent models | Labelled everywhere; README warns not to rank validation rows against the test row. |
| Hidden-state leakage in examples | The input/output table marks aim error as a diagnostic the actor never sees; the observation layout is generated from `OBS_LAYOUT` | Consistent with `sim/observation.py` masking. |
| Secrets and personal data | Grepped all new files and the site payload for keys, tokens and local absolute paths | None; the only hit was the standard `id-token: write` Pages permission. |
| Site behaviour | Local preview in the browser pane: console, overflow, every control, Play timing | No console errors and no horizontal overflow. The trace viewer matches the static trace figure (end 1, trained vs script: loss by elimination at 0.75 s). Play advances 20 ticks per second, which is real time. |

Limitations of this audit: the GIF bytes depend on the FFmpeg build; the site was checked in one Chromium-based browser at two widths; the Pages deployment itself is verified after merge.

## 2. Independent fact-check findings and resolution

A separate agent compared every README sentence, generated block and overview figure with `reports/duel-fixed-v1/confirmation/README.md`, the per-experiment analysis JSONs, `docs/duel-protocol.md`, `docs/experiment-roadmap.md` and the source code. Each finding below was checked again against the cited file before it was fixed. Every listed finding was valid and is fixed on this branch.

| # | Finding | Evidence checked | Resolution |
|---|---|---|---|
| 1 | "Learning works" and similar headline wording overstated a single fixed-spawn task in which most of the gain is against weak controls | Per-opponent improvement of the 3 confirmation models, recomputed from `seed510x/{initial,final}_test.json` | Headline narrowed to "beats weak controls on the fixed duel"; the highlights, X summary and poster now state, from generated numbers, how much of the gain comes from random/untrained opponents and how much from the moving script. A test checks that the parts add up to the recorded mean improvement. |
| 2 | Observer-frame claims read as an established effect | `egocentric-v1/data/egocentric/analysis.json` vs the world-coordinate control in `duration-entropy-v1` | Labelled "exploratory, one validation seed". Generated text splits the +0.619 into the scripted part (two deterministic rounds, world 0 → observer 1) and the random part. It also says the scripted success did not repeat in the confirmation seeds, which had no world-coordinate control arm. |
| 3 | "Every model is published" | The 15 model cards in `reports/publication/cards/` (3 reward pilots, 3 diagnostics, 3 confirmation seeds, 6 deferred 5v5) | Qualified: calibration-cell and resume-check weights are not published. |
| 4 | "Every README number is generated" was too broad | Number scan of the README with generated blocks stripped (section 1) | Narrowed to measured results; protocol and design constants are named as such. |
| 5 | The observer frame was described as yaw-only | `src/ministrike/learning/observation_transform.py` | Now "right/up/forward view frame (own yaw and pitch)" in the README, glossary and site. |
| 6 | The protocol's adaptive sequence was not mentioned | Dated amendments in `docs/duel-protocol.md` | README, poster and X-summary text say each gate was registered before its run, and that diagnostics were added as amendments after earlier failures. |
| 7 | The action-mode interval was labelled as one checkpoint pair | `action-mode-verification.json` (three frozen pilots) | New interval type "paired-match bootstrap, three frozen checkpoints of one seed", shown in the table, figure footnote and site. |
| 8 | The Student-t interval over independent models was cited to Agarwal et al. | Agarwal et al. recommend stratified bootstrap/IQM; Colas et al. analyse t-tests over seeds | Citation changed to [Colas et al. 2018](https://arxiv.org/abs/1806.08295). |
| 9 | Diagnostics were called "ablations" | Only observer vs world removes a component; the others change one setting | Table B renamed "Single-change interventions (ablation-style diagnostics)"; glossary entry updated. |
| 10 | A-CAL run-matrix reward shown as "—" | Calibration configs omit `reward`, so `TrainConfig().reward` (R0) applies | Run matrix now reads the default from `TrainConfig`. |
| 11 | "GAE over full trajectories" and a training-loop diagram with a checkpoint every update | `learning/objectives.py` runs TorchRL `GAE` over each collected segment, bootstrapping from the critic at the segment end; `learning/trainer.py` adds a snapshot and saves `model.pt` only when `updates % snapshot_interval == 0` (10) | Mermaid diagram and text rewritten: segment GAE with a value bootstrap; checkpoint at the snapshot interval. |
| 12 | "Confirmation changed nothing else" and a "wide interval" wording | Confirmation budget 5,464,064 steps / 667 updates vs diagnostic 4,980,736 / 608; the test interval is 0.412–0.419 | Budget difference stated; "wide" removed. |
| 13 | DodgeBall and MA-POCA grouped with unrelated sources; "registered later" and tense errors | `docs/sources.md` | Related work split into a team-observation and credit-assignment group; wording corrected ("deferred, separately registered comparisons", "would reuse"). |
| 14 | Missing context: power and per-opponent decomposition | `reports/duel-fixed-v1/power.json` | Table B footnote adds power (0.908 / 0.471 / 0.179 at SD 0.05 / 0.10 / 0.20, generated) and notes that cells with deterministic outcomes are held fixed by the bootstrap. |

Claims the agent verified as correct without change: every generated number against its JSON source, the 8 gate verdicts, the actor/critic sizes and 192-input layout (read from `OBS_LAYOUT` and the network classes), the 23 action logits, the opponent-sampling rule, the hidden-state masking statement, all commands, and the media provenance.

A code review on the PR found that the site's kill-rate curve was labelled per arena step while the plotted value is per 1,000 steps. This was fixed in `c79451c`; the reviewer's thread was answered and resolved.

The X summary and poster were then re-rendered and inspected: no text overlaps, and the hedged wording is generated from the same results as the README.

## 3. Plan-completion check (2026-12-07)

After the merge, every item in the approved plan was checked again against the repository and the live site. Three items were incomplete and were fixed in a follow-up PR:

| Plan item | Gap | Fix |
|---|---|---|
| Site score explorer with validation/test, deterministic/stochastic and initial/final toggles | Only the before/after toggle existed | Added split and action-mode selectors backed by all 24 committed per-seed summaries (3 seeds × validation/test × argmax/sampled × initial/final). Gates are drawn only for the registered view (test, argmax), and a caption says why. The site medians were checked against `analysis.json` for all four views. |
| Test that each figure function writes a non-empty PNG | Missing | `test_overview_figures_render_and_match_committed_svgs` renders all six overview figures, checks each PNG, and requires each SVG to equal the committed bytes. |
| Legacy 5v5 in the evaluation table | Absent without explanation | A generated note says the deferred runs stopped before their registered final tournaments, so they have no evaluation row, and links the run matrix and deferred-suite report. |

Deliberate deviation: the plan listed badges for the site, paper and Hugging Face collection. These are text links on the line below the CI badge, so the same links are not duplicated as images.

Re-verified: all old README links and command lines are present (scripted comparison with the pre-restructure README); 119 tests pass; two consecutive builds are byte-identical; the GIF is 1.85 MB (limit 8 MB).
