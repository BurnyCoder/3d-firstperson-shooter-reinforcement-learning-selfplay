"""Local: README/site numbers equal committed evidence; global: presentation can never drift from measured results.

Ground truth: the committed JSON records under reports/ and the registered gates in docs/duel-protocol.md.
Marker syntax follows HTML comments, which GitHub Markdown does not render:
https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#hiding-content-with-comments
"""

import json  # Local: read the same evidence files independently of the module under test.
import re  # Local: find Markdown and HTML link targets in the committed README.
from pathlib import Path  # Local: repository-relative evidence paths.

import pytest  # Local: explicit failure assertions for malformed marker blocks.

from ministrike.experiments import overview_figures  # Local: README/site overview figure renderers.
from ministrike.experiments import readme_results  # Local: loader, block renderer and marker injection.
from ministrike.experiments import site_data  # Local: interactive-site payload builder.

ROOT = Path(__file__).resolve().parents[1]  # Local: tests read the committed evidence, never local runs/.
CONFIRM = ROOT / "reports/duel-fixed-v1/confirmation/data"


@pytest.fixture(scope="module")
def results():
    """Local: load once per module; global: every test checks the same frozen snapshot."""
    return readme_results.load_results(ROOT)


def read(path):
    """Local: independent UTF-8 JSON reader so tests do not reuse the code they check."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_loaded_values_equal_committed_sources(results):
    """Local: headline numbers come from the analysis files; global: no hand-typed README result."""
    test = read(CONFIRM / "analysis.json")["test"]["deterministic"]
    assert results["confirmation"]["mean_improvement"] == test["mean_improvement"]
    assert results["confirmation"]["model_ci95"] == test["model_ci95"]
    assert results["confirmation"]["median_final"] == test["median_final_scores"]
    assert results["confirmation"]["median_final"]["scripted"] == 0.25  # Local: the failed gate stays visible.
    final = read(CONFIRM / "seed5101/final_test.json")["summary"]
    assert results["models"][0]["final"]["score"] == final["score"]
    assert [model["seed"] for model in results["models"]] == [5101, 5102, 5103]
    assert results["selected_seed"] == read(CONFIRM / "selection.json")["selected"]["seed"]


def test_registered_verdicts_agree_with_recorded_flags(results):
    """Local: gate constants reproduce every stored verdict; global: thresholds cannot be edited to flip results."""
    for contrast in results["contrasts"]:
        assert contrast["passed"] == (contrast["delta"] >= contrast["threshold"]), contrast["id"]
        assert contrast["passed"] == contrast["recorded_passed"], contrast["id"]
        low, high = contrast["ci95"]
        assert low <= contrast["delta"] <= high, contrast["id"]
    assert results["confirmation"]["acceptance"] is False  # Local: the moving-script gate failed.


def test_gain_decompositions_sum_to_recorded_totals(results):
    """Local: per-opponent parts add up to the registered contrasts; global: README attributions cannot drift from totals."""
    by_id = {row["id"]: row for row in results["contrasts"]}
    assert sum(part["delta"] for part in results["observer_parts"].values()) == pytest.approx(by_id["A-DIAG-EGO-R1"]["delta"])
    assert sum(results["gain_parts"].values()) == pytest.approx(results["confirmation"]["mean_improvement"])


def test_inject_replaces_blocks_and_is_idempotent():
    """Local: only marked text changes; global: regeneration is safe to repeat."""
    text = "a\n<!-- BEGIN GENERATED:x -->\nold\n<!-- END GENERATED:x -->\nb\n"
    once = readme_results.inject(text, {"x": "new"})
    assert once == "a\n<!-- BEGIN GENERATED:x -->\nnew\n<!-- END GENERATED:x -->\nb\n"
    assert readme_results.inject(once, {"x": "new"}) == once


@pytest.mark.parametrize("text", ["no markers\n", "<!-- BEGIN GENERATED:x -->\n<!-- END GENERATED:x -->\n" * 2])
def test_inject_rejects_missing_or_duplicate_markers(text):
    """Local: a lost or copied marker fails loudly; global: README numbers cannot silently go stale."""
    with pytest.raises(ValueError, match="x"):
        readme_results.inject(text, {"x": "new"})


def test_committed_readme_generated_blocks_are_current(results):
    """Local: CI fails when README differs from the evidence; fix with scripts/build_readme_assets.py."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme_results.inject(text, readme_results.render_blocks(results)) == text


def test_readme_relative_links_and_images_resolve():
    """Local: every repository link points at a committed file; global: cloned READMEs have no broken evidence."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    local = [target.split("#")[0] for target in targets if not re.match(r"[a-z]+:|#", target)]
    assert local, "README should link repository evidence"
    missing = [target for target in local if target and not (ROOT / target).exists()]
    assert not missing, missing


def test_site_data_contains_scores_curves_and_traces(results):
    """Local: the site payload has every interactive view's inputs; global: the site reads only generated data."""
    data = site_data.build_site_data(results, ROOT)
    assert {"confirmation", "models", "contrasts", "curves", "traces", "sources", "glossary"} <= set(data)
    assert len(data["traces"]) == 36  # Local: 3 models x initial/final x 6 prospectively fixed test traces.
    assert len(data["curves"]) == 3 and all(len(curve["arena_steps"]) == 667 for curve in data["curves"])
    step = data["traces"][0]["steps"][0]["players"][0]
    assert {"x", "z", "yaw", "health", "ammo", "visible", "control"} <= set(step)
    json.dumps(data, allow_nan=False)  # Local: browsers' JSON.parse rejects NaN, so the payload must be strict JSON.


def test_site_score_explorer_has_every_split_and_action_mode(results):
    """Local: validation/test x argmax/sampled x initial/final all present; global: the default view equals the headline record."""
    model = site_data.build_site_data(results, ROOT)["models"][0]
    assert {(split, mode, endpoint) for split, modes in model["evaluations"].items() for mode, ends in modes.items()
            for endpoint in ends} == {(s, m, e) for s in ("validation", "test") for m in ("deterministic", "stochastic")
                                       for e in ("initial", "final")}
    assert model["evaluations"]["test"]["deterministic"]["final"] == read(CONFIRM / "seed5101/final_test.json")["summary"]
    sampled = read(CONFIRM / "seed5101/final_validation_stochastic.json")["summary"]
    assert model["evaluations"]["validation"]["stochastic"]["final"] == sampled


def test_overview_figures_render_and_match_committed_svgs(results, tmp_path):
    """Local: every overview figure writes a non-empty PNG; global: committed SVGs are current (fixed hash salt, no date)."""
    overview_figures.render_all(results, tmp_path)
    names = ("architecture", "method-vs-baselines", "trace-examples-end0", "trace-examples-end1", "paper-x-summary", "paper-poster")
    for name in names:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000, name
        assert (tmp_path / f"{name}.svg").read_bytes() == (ROOT / f"docs/figures/{name}.svg").read_bytes(), name
