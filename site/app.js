// Local: draw every interactive view of the results site from data/results.json.
// Global: the browser only re-plots committed evidence (scripts/build_readme_assets.py writes the JSON); it never
// re-simulates games or invents values. Plotly API: https://plotly.com/javascript/reference/ ;
// DOM text uses textContent (https://developer.mozilla.org/en-US/docs/Web/API/Node/textContent) to avoid HTML injection.
"use strict";

const COLORS = { learner: "#0072B2", opponent: "#D55E00", before: "#8E8E93", pass: "#009E73", fail: "#D55E00", gate: "#5A5A60" };
const SEED_STYLE = [["#0072B2", "solid", "circle"], ["#E69F00", "dash", "square"], ["#009E73", "dot", "diamond"]];  // Local: CVD-validated hues plus dash/symbol as a second channel.
const OPPONENTS = [["random", "Random actions"], ["initial", "Untrained policy"], ["scripted", "Moving script"]];
const CURVE_LABELS = { loss: "Total PPO loss", policy_loss: "Policy (clipped surrogate) loss", critic_loss: "Critic (value) loss",
  entropy: "Policy entropy", approx_kl: "Approximate KL divergence", clip_fraction: "Clip fraction", gradient_norm: "Gradient norm",
  reward_outcome: "Outcome reward per arena step", reward_damage: "Net-damage reward per arena step", reward_total: "Total reward per arena step",
  round_score: "Training round score (vs pool)", accuracy: "Hit accuracy (hits / shots)", kills_rate: "Kills per 1,000 arena steps" };  // Local: training_plot_metrics scales *_rate by 1000.
const LAYOUT = { font: { family: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size: 13, color: "#1d1d1f" },
  paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff", margin: { l: 60, r: 20, t: 30, b: 50 } };
const CONFIG = { displaylogo: false, responsive: true };
const AXIS = { gridcolor: "#ececf0", zerolinecolor: "#c7c7cc", linecolor: "#c7c7cc" };  // Local: recessive chrome so data marks lead.

const $ = (id) => document.getElementById(id);
const fmt = (value, digits = 3) => (value === null || value === undefined ? "—" : Number(value).toFixed(digits));
const median = (values) => { const s = [...values].sort((a, b) => a - b); const m = Math.floor(s.length / 2); return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

function el(tag, text, className) {
  // Local: create one element with safe text; global: no innerHTML anywhere on this site.
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function applyWording(data) {
  // Local: swap plain-language and expert text; global: the same numbers, two levels of explanation.
  const expert = $("expert").checked;
  document.querySelectorAll("[data-lay]").forEach((node) => { node.textContent = expert ? node.dataset.expert : node.dataset.lay; });
  const list = $("glossary-list");
  list.replaceChildren();
  for (const row of data.glossary) {
    const dd = el("dd", expert ? row.expert : row.lay);
    if (expert && row.url) { dd.append(" ("); const a = el("a", "source"); a.href = row.url; dd.append(a, ")"); }
    list.append(el("dt", row.term), dd);
  }
}

function tiles(data) {
  // Local: headline numbers with their registered gates; global: pass/fail shown as text, never colour alone.
  const c = data.confirmation, g = data.gates, n = data.models.length;
  const items = [
    [`+${fmt(c.mean_improvement)}`, `Mean test improvement over ${n} independent models (95% CI ${fmt(c.model_ci95[0])}–${fmt(c.model_ci95[1])}, ${data.ci_types.model})`, c.mean_improvement >= g.confirmation, `gate ≥ ${g.confirmation}`],
    [fmt(c.median_final.scripted, 2), "Median final score vs the moving script", c.median_final.scripted >= g.scripted, `gate ≥ ${g.scripted}`],
    [`${fmt(c.median_final.random)} / ${fmt(c.median_final.initial)}`, "Median final score vs random actions / untrained policy", c.median_final.random >= g.random && c.median_final.initial >= g.initial, `gates ≥ ${g.random} / ${g.initial}`],
    [`${(100 * c.elimination[0] / c.elimination[1]).toFixed(1)}%`, `Final test rounds ended by elimination (${c.elimination[0]}/${c.elimination[1]})`, c.elimination[0] / c.elimination[1] >= g.elimination, `gate ≥ ${100 * g.elimination}%`],
  ];
  const box = $("tiles");
  for (const [value, label, passed, gate] of items) {
    const tile = el("div", undefined, "tile");
    tile.append(el("div", value, "value"), el("div", label, "label"), el("div", `${passed ? "✔ pass" : "✘ fail"} · ${gate}`, `verdict ${passed ? "pass" : "fail"}`));
    box.append(tile);
  }
  const verdict = el("div", undefined, "tile");
  verdict.append(el("div", c.acceptance ? "Accepted" : "Experimental", "value"), el("div", "Overall engineering acceptance (all gates must pass)", "label"),
    el("div", c.acceptance ? "✔ pass" : "✘ fail: moving-script gate", `verdict ${c.acceptance ? "pass" : "fail"}`));
  box.append(verdict);
}

const SCORE_CONTEXT = {  // Local: what each split/action-mode view means; wording follows docs/duel-protocol.md.
  test: "Held-out test worlds, opened only after the deployment seed was frozen.",
  validation: "Validation worlds chose the deployment seed (highest mean validation score), so they are not held out.",
  deterministic: "Primary evaluation: argmax actions; the untrained-policy and script opponents are deterministic, so each gives one trajectory per spawn end.",
  stochastic: "Secondary, separately labelled evaluation: actions sampled from the policy; the untrained-policy opponent also samples, so it is evaluated over paired world seeds." };

function scoreView() {
  // Local: the selected split and action mode; global: model.evaluations[split][mode][endpoint] holds one committed summary each.
  return { split: $("score-split").value, action: $("score-mode").value };
}

function scoreChart(data) {
  // Local: median bars plus per-model dots per opponent; global: method vs controls (random, untrained) and baseline (script).
  const mode = $("score-endpoint").value, { split, action } = scoreView(), traces = [], shapes = [], annotations = [];
  const registered = split === "test" && action === "deterministic";  // Local: the gates were registered only for this view.
  $("score-context").textContent = `${SCORE_CONTEXT[split]} ${SCORE_CONTEXT[action]} ${registered ? "Dashed lines: registered gates on the median." : "No gate is registered for this view, so none is drawn."}`;
  const view = (model, endpoint) => model.evaluations[split][action][endpoint];
  const endpoints = mode === "both" ? [["initial", -0.2, COLORS.before, "Before training"], ["final", 0.2, COLORS.learner, "After training"]]
    : [[mode, 0, mode === "final" ? COLORS.learner : COLORS.before, mode === "final" ? "After training" : "Before training"]];
  for (const [endpoint, offset, color, name] of endpoints) {
    const medians = OPPONENTS.map(([key]) => median(data.models.map((m) => view(m, endpoint).baselines[key].score)));
    traces.push({ type: "bar", x: OPPONENTS.map((_, i) => i + offset), y: medians, width: mode === "both" ? 0.36 : 0.5, name: `${name} (median of ${data.models.length})`,
      marker: { color, line: { color: "#ffffff", width: 2 } }, hovertemplate: `${name} median: %{y:.3f}<extra></extra>` });
    data.models.forEach((model, s) => {
      const [hue, , symbol] = SEED_STYLE[s];
      traces.push({ type: "scatter", mode: "markers", name: `Seed ${model.seed}`, legendgroup: `seed${s}`, showlegend: endpoint === endpoints[endpoints.length - 1][0],
        x: OPPONENTS.map((_, i) => i + offset + (s - 1) * 0.09), y: OPPONENTS.map(([key]) => view(model, endpoint).baselines[key].score),
        customdata: OPPONENTS.map(([key]) => { const b = view(model, endpoint).baselines[key]; return [b.wins, b.draws, b.losses, b.matches]; }),
        marker: { color: hue, symbol, size: 10, line: { color: "#ffffff", width: 2 } },
        hovertemplate: `Seed ${model.seed}, ${name.toLowerCase()}<br>score %{y:.3f}<br>W/D/L %{customdata[0]}/%{customdata[1]}/%{customdata[2]} of %{customdata[3]}<extra></extra>` });
    });
  }
  if (registered) OPPONENTS.forEach(([key], i) => {
    shapes.push({ type: "line", x0: i - 0.45, x1: i + 0.45, y0: data.gates[key], y1: data.gates[key], line: { color: COLORS.gate, width: 2, dash: "dash" } });
    annotations.push({ x: i - 0.45, y: data.gates[key], text: `gate ≥ ${data.gates[key]}`, showarrow: false, xanchor: "left", yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)", font: { size: 11, color: COLORS.gate } });
  });
  Plotly.react("score-chart", traces, { ...LAYOUT, shapes, annotations, barmode: "overlay", legend: { orientation: "h", y: -0.18 },
    xaxis: { ...AXIS, tickvals: [0, 1, 2], ticktext: OPPONENTS.map(([, label]) => label), range: [-0.6, 2.6] },
    yaxis: { ...AXIS, title: { text: "Round score (win 1 / draw 0.5 / loss 0)" }, range: [0, 1.08] } }, CONFIG);
}

function scoreTable(data) {
  // Local: the same values as a table; global: nothing is reachable only by hovering.
  const table = el("table"), head = el("tr"), { split, action } = scoreView();
  ["Model", "Checkpoint", ...OPPONENTS.map(([, label]) => `${label}: score (W/D/L of n)`), "Equal-weight score"].forEach((t, i) => head.append(el("th", t, i > 1 ? "num" : undefined)));
  table.append(head);
  for (const model of data.models) for (const endpoint of ["initial", "final"]) {
    const row = el("tr"), summary = model.evaluations[split][action][endpoint];
    row.append(el("td", `Seed ${model.seed}`), el("td", endpoint === "final" ? "after training" : "before training"));
    for (const [key] of OPPONENTS) { const b = summary.baselines[key]; row.append(el("td", `${fmt(b.score)} (${b.wins}/${b.draws}/${b.losses} of ${b.matches})`, "num")); }
    row.append(el("td", fmt(summary.score), "num"));
    table.append(row);
  }
  $("score-table").replaceChildren(table);
}

function contrastChart(data) {
  // Local: forest plot of all registered contrasts; global: failures are shown with the same prominence as successes.
  const rows = [...data.contrasts].reverse();
  const labels = rows.map((r) => `${r.label} · ${r.split}`);
  const hover = rows.map((r) => `${r.label}<br>${r.change}<br>${r.contrast}<br>${r.models}; ${r.ci_type}<br>Δ = ${fmt(r.delta)} [${fmt(r.ci95[0])}, ${fmt(r.ci95[1])}], gate ≥ ${r.threshold}<br>${r.passed ? "✔ pass" : "✘ fail"}`);
  const traces = [true, false].map((passed) => {
    const pick = rows.map((r) => r.passed === passed);
    return { type: "scatter", mode: "markers", name: passed ? "✔ passed gate" : "✘ missed gate",
      x: rows.map((r, i) => (pick[i] ? r.delta : null)), y: labels,
      error_x: { type: "data", symmetric: false, array: rows.map((r) => r.ci95[1] - r.delta), arrayminus: rows.map((r) => r.delta - r.ci95[0]), color: passed ? COLORS.pass : COLORS.fail, thickness: 2, width: 6 },
      marker: { color: passed ? COLORS.pass : COLORS.fail, size: 11, symbol: passed ? "circle" : "x", line: { color: "#ffffff", width: 1 } },
      text: hover, hovertemplate: "%{text}<extra></extra>" };
  });
  traces.push({ type: "scatter", mode: "markers", name: "Registered gate", x: rows.map((r) => r.threshold), y: labels,
    marker: { symbol: "line-ns-open", size: 18, color: COLORS.gate, line: { width: 2 } }, hovertemplate: "gate ≥ %{x}<extra></extra>" });
  Plotly.react("contrast-chart", traces, { ...LAYOUT, margin: { ...LAYOUT.margin, l: 300 }, legend: { orientation: "h", y: -0.15 },
    shapes: [{ type: "line", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1, line: { color: "#c7c7cc", width: 1 } }],
    xaxis: { ...AXIS, title: { text: "Measured improvement in round score (95% interval)" } }, yaxis: { ...AXIS, automargin: true } }, CONFIG);
}

function uncertaintyChart(data) {
  // Local: per-model improvements against the model-level interval; global: n = 3 models, not thousands of games.
  const c = data.confirmation, cats = ["Primary: argmax actions", "Secondary: sampled actions"];
  const traces = data.models.map((model, s) => ({ type: "scatter", mode: "markers", name: `Seed ${model.seed}`, x: [-0.3 + 0.1 * s], y: [model.improvement],
    marker: { color: SEED_STYLE[s][0], symbol: SEED_STYLE[s][2], size: 11, line: { color: "#ffffff", width: 2 } },
    hovertemplate: `Seed ${model.seed}: final − initial = %{y:.4f}<extra></extra>` }));
  traces.push({ type: "scatter", mode: "markers", name: `Mean ± 95% CI (${data.ci_types.model})`, x: [0.1, 1], y: [c.mean_improvement, c.stochastic_improvement],
    error_y: { type: "data", symmetric: false, array: [c.model_ci95[1] - c.mean_improvement, c.stochastic_ci95[1] - c.stochastic_improvement],
      arrayminus: [c.mean_improvement - c.model_ci95[0], c.stochastic_improvement - c.stochastic_ci95[0]], color: COLORS.gate, thickness: 2, width: 10 },
    marker: { color: "#1d1d1f", symbol: "line-ew", size: 26, line: { width: 3, color: "#1d1d1f" } },
    customdata: [c.model_ci95, c.stochastic_ci95], hovertemplate: "mean %{y:.4f}<br>95% CI [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<extra></extra>" });
  Plotly.react("uncertainty-chart", traces, { ...LAYOUT, legend: { orientation: "h", y: -0.18 },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: data.gates.confirmation, y1: data.gates.confirmation, line: { color: COLORS.gate, dash: "dash", width: 2 } }],
    annotations: [{ xref: "paper", x: 1, y: data.gates.confirmation, text: `registered target ≥ ${data.gates.confirmation}`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 11, color: COLORS.gate } }],
    xaxis: { ...AXIS, tickvals: [0, 1], ticktext: cats, range: [-0.5, 1.5], zeroline: false }, yaxis: { ...AXIS, title: { text: "Final − initial test round score" }, range: [0, 0.6] } }, CONFIG);
}

function curveChart(data) {
  // Local: one metric for all seeds; global: undefined intervals stay gaps (connectgaps false), never zeros.
  const key = $("curve-metric").value;
  const traces = data.curves.map((curve, s) => ({ type: "scatter", mode: "lines", name: `Seed ${curve.seed}`, x: curve.arena_steps, y: curve[key], connectgaps: false,
    line: { color: SEED_STYLE[s][0], dash: SEED_STYLE[s][1], width: 2 }, hovertemplate: `Seed ${curve.seed}: %{y:.4g}<extra></extra>` }));
  Plotly.react("curve-chart", traces, { ...LAYOUT, hovermode: "x unified", legend: { orientation: "h", y: -0.2 },
    xaxis: { ...AXIS, title: { text: "Arena steps (cumulative, per model)" } }, yaxis: { ...AXIS, title: { text: CURVE_LABELS[key] || key } } }, CONFIG);
}

const traceState = { trace: null, timer: null, dt: null };
const data_dt = () => traceState.dt;  // Local: simulator tick length from the payload (sim/constants.py DT).

function selectTrace(data) {
  // Local: pick the recorded trace for the chosen model/checkpoint/opponent/spawn end; global: fixed, not selected traces.
  const seed = Number($("trace-seed").value), endpoint = $("trace-endpoint").value, opponent = $("trace-opponent").value, side = Number($("trace-side").value);
  traceState.trace = data.traces.find((t) => t.model_seed === seed && t.endpoint === endpoint && t.opponent === opponent && t.side === side);
  const t = traceState.trace, o = t.outcome;
  const verdict = o.winner === -1 ? "draw" : o.winner === t.side ? "learner win" : "learner loss";
  $("trace-outcome").textContent = `Simulator outcome: ${verdict} by ${o.reason} after ${fmt(o.seconds, 2)} s · learner shots ${o.shots}, hits ${o.hits}, damage ${fmt(o.damage, 0)} · round score ${o.score} · world seed ${t.world_seed}`;
  $("trace-tick").max = String(t.steps.length - 1);
  $("trace-tick").value = "0";
  drawHealth();
  drawTick();
}

function drawHealth() {
  // Local: full health history for both players; global: the cursor line moves with the slider.
  const t = traceState.trace, seconds = t.steps.map((s) => s.tick * data_dt());
  const traces = [t.side, 1 - t.side].map((p, k) => ({ type: "scatter", mode: "lines", line: { shape: "hv", width: 2, color: k ? COLORS.opponent : COLORS.learner },
    name: k ? "Opponent" : "Learner", x: seconds, y: t.steps.map((s) => s.players[p].health), hovertemplate: "%{y} health at %{x:.2f} s<extra></extra>" }));
  Plotly.react("trace-health", traces, { ...LAYOUT, margin: { l: 50, r: 10, t: 10, b: 40 }, showlegend: false,
    xaxis: { ...AXIS, title: { text: "Time (s)" }, range: [0, Math.max(1, seconds[seconds.length - 1])] }, yaxis: { ...AXIS, title: { text: "Health" }, range: [-5, 105] },
    shapes: [{ type: "line", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1, line: { color: COLORS.gate, width: 1 } }] }, CONFIG);
}

function drawTick() {
  // Local: positions, gaze arrows and decoded controls at one tick; global: values copied from the recorded trace.
  const t = traceState.trace, tick = Number($("trace-tick").value), step = t.steps[tick], roles = [[t.side, "Learner", COLORS.learner], [1 - t.side, "Opponent", COLORS.opponent]];
  $("trace-time").textContent = `tick ${step.tick} · ${(step.tick * data_dt()).toFixed(2)} s`;
  const traces = [], annotations = [];
  for (const [p, name, color] of roles) {
    const path = t.steps.slice(0, tick + 1).map((s) => s.players[p]);
    traces.push({ type: "scatter", mode: "lines", x: path.map((q) => q.x), y: path.map((q) => q.z), line: { color, width: 2 }, opacity: 0.5, hoverinfo: "skip", showlegend: false });
    const me = step.players[p];
    traces.push({ type: "scatter", mode: "markers", name, x: [me.x], y: [me.z], marker: { color, size: 14, line: { color: "#ffffff", width: 2 } },
      hovertemplate: `${name}<br>x %{x:.2f} m, z %{y:.2f} m<br>health ${me.health}, ammo ${me.ammo}<extra></extra>` });
    annotations.push({ x: me.x + 1.2 * Math.sin(me.yaw), y: me.z + 1.2 * Math.cos(me.yaw), ax: me.x, ay: me.z, axref: "x", ayref: "y", xref: "x", yref: "y",
      showarrow: true, arrowhead: 2, arrowwidth: 2, arrowcolor: color, text: "" });  // Local: forward = (sin yaw, cos yaw), as in sim/geometry.py.
  }
  Plotly.react("trace-map", traces, { ...LAYOUT, margin: { l: 50, r: 10, t: 10, b: 45 }, annotations, legend: { orientation: "h", y: -0.12 },
    shapes: [{ type: "rect", x0: -7, x1: 7, y0: -7, y1: 7, line: { color: "#8e8e93", width: 3 } }],
    xaxis: { ...AXIS, range: [-7.6, 7.6], title: { text: "x (m)" }, constrain: "domain" }, yaxis: { ...AXIS, range: [-7.6, 7.6], title: { text: "z (m)" }, scaleanchor: "x" } }, CONFIG);
  Plotly.relayout("trace-health", { "shapes[0].x0": step.tick * data_dt(), "shapes[0].x1": step.tick * data_dt() });
  const signed = (v) => `${v > 0 ? "+" : ""}${v}`;
  const columns = roles.map(([p]) => { const me = step.players[p], c = me.control;  // Local: control = [forward, strafe, yaw, pitch, fire, reload, interact].
    return [me.visible ? "yes" : "no", fmt(me.health, 0), String(me.ammo), fmt(me.aim, 1), `${signed(c[0])} / ${signed(c[1])}`, fmt(c[2], 2), fmt(c[3], 2), String(c[4]), String(c[5])]; });
  const table = el("table"), head = el("tr");
  head.append(el("th", "At this tick"), ...roles.map(([, name]) => el("th", name, "num")));
  table.append(el("caption", "Inputs the actor saw and the decoded controls it chose; aim error is a diagnostic the actor never sees."), head);
  ["Sees enemy", "Health", "Ammo", "Aim error °", "Move fwd / strafe", "Yaw Δ (rad)", "Pitch Δ (rad)", "Fire", "Reload"].forEach((label, r) => {
    const row = el("tr");
    row.append(el("td", label), ...columns.map((column) => el("td", column[r], "num")));
    table.append(row);
  });
  $("trace-state").replaceWith(table);
  table.id = "trace-state";
}

function togglePlay() {
  // Local: real-time replay, one recorded tick per simulator tick; global: stops at the recorded end of the round.
  if (traceState.timer) { clearInterval(traceState.timer); traceState.timer = null; $("trace-play").textContent = "Play"; return; }
  const slider = $("trace-tick");
  if (Number(slider.value) >= Number(slider.max)) slider.value = "0";
  $("trace-play").textContent = "Pause";
  traceState.timer = setInterval(() => {
    if (Number(slider.value) >= Number(slider.max)) { togglePlay(); return; }
    slider.value = String(Number(slider.value) + 1);
    drawTick();
  }, 1000 * data_dt());  // Local: one recorded tick per simulator tick, i.e. real time.
}

function sources(data) {
  // Local: list every source file and its hash; global: readers can verify the numbers against git.
  const entries = Array.isArray(data.sources) ? data.sources.map((s) => [s.path || s, s.sha256 || ""]) : Object.entries(data.sources);
  const list = $("source-list");
  for (const [path, hash] of entries) {
    const li = el("li"), a = el("a", path);
    a.href = `https://github.com/BurnyCoder/3d-firstperson-shooter-reinforcement-learning-selfplay/blob/main/${path}`;
    li.append(a, el("span", hash ? ` · sha256 ${String(hash).slice(0, 16)}…` : ""));
    list.append(li);
  }
}

async function main() {
  // Local: load the payload once and wire every control; global: one data source for all views.
  const data = await (await fetch("data/results.json")).json();
  traceState.dt = data.dt;
  $("expert").addEventListener("change", () => applyWording(data));
  applyWording(data);
  tiles(data);
  $("score-endpoint").addEventListener("change", () => scoreChart(data));
  for (const id of ["score-split", "score-mode"]) $(id).addEventListener("change", () => { scoreChart(data); scoreTable(data); });
  scoreChart(data); scoreTable(data); contrastChart(data); uncertaintyChart(data);
  const metric = $("curve-metric");
  Object.keys(data.curves[0]).filter((k) => k !== "seed" && k !== "arena_steps").forEach((k) => { const o = el("option", CURVE_LABELS[k] || k); o.value = k; metric.append(o); });
  metric.value = "round_score";
  metric.addEventListener("change", () => curveChart(data));
  curveChart(data);
  const seedSelect = $("trace-seed");
  data.models.forEach((m) => { const o = el("option", `Seed ${m.seed}${m.seed === data.selected_seed ? " (validation-selected)" : ""}`); o.value = String(m.seed); seedSelect.append(o); });
  ["trace-seed", "trace-endpoint", "trace-opponent", "trace-side"].forEach((id) => $(id).addEventListener("change", () => selectTrace(data)));
  $("trace-tick").addEventListener("input", drawTick);
  $("trace-play").addEventListener("click", togglePlay);
  selectTrace(data);
  sources(data);
}

main().catch((error) => { document.body.prepend(el("p", `Could not load results: ${error.message}`, "fail")); console.error(error); });
