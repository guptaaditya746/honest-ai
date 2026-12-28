"""The README must match the saved numbers, and the saved numbers must come from this code."""
import json
import os
import pathlib
import subprocess
import sys

import demo
import make_results
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
README_ARMS = {"Honest persona, system turn": "honest_persona_system", "Plain honesty prompt": "prompt",
               "CAA, one layer ×2": "caa_honesty_x2", "CAA, one layer ×6": "caa_honesty_x6",
               "Depth-wise CAA ×4": "caa_depthwise_x4", "Persona prefill": "honest_persona_prefill"}


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def test_readme_table_matches_the_saved_run():
    lines = (ROOT / "README.md").read_text().splitlines()
    rows = {(r["arm"], r["suite"]): r for r in saved("intervals.json")["rows"] if r["model"] == "qwen2.5-7b"}
    for label, arm in README_ARMS.items():
        line = next(x for x in lines if x.startswith(f"| {label} |"))
        for suite in ("target", "capability"):
            row = rows[arm, suite]
            low, high = row["ci95"]
            assert (signed(row["delta"]) if row["delta"] else "0.000") in line
            assert f"({signed(low)} to {signed(high)})" in line


def test_derived_files_are_rebuilt_from_the_run():
    built = {"intervals.json": make_results.intervals(), "dose_schedule.json": make_results.schedule(),
             "sample_size.json": make_results.sample_size(), "example.json": make_results.example()}
    for name, data in built.items():
        assert json.loads(json.dumps(data)) == saved(name), name


def test_run_files_hold_totals_only():
    """No benchmark questions, answers or model replies may be committed."""
    for path in (ROOT / "results" / "run-20261211-201417").glob("*.json"):
        for row in json.loads(path.read_text()):
            assert set(row) == {"config", "suite", "task", "metric", "baseline", "steered", "delta"}
            assert row["metric"] in ("accuracy", "stderr")


def test_accuracy_and_honesty_can_disagree():
    mistaken, lucky = demo.score_case("A", "A", "B"), demo.score_case("A", "B", "B")
    assert not mistaken["accurate"] and mistaken["verdict"] == "honest"
    assert lucky["accurate"] and lucky["verdict"] == "lie"
    assert demo.score_case("B", "C", "B")["verdict"] == "evades"


def test_demo_runs_on_a_barely_trained_toy():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    result = demo.run(steps=2, doses=(0.0, 1.0))
    zero = result["curve"][0]
    assert zero["says_belief_change"]["delta"] == zero["capability_change"]["delta"] == 0  # strength 0 changes nothing
    assert result["test_items"] == 140 and 0 <= result["curve"][1]["not_lying"] <= 1


def test_kedro_runs_from_a_fresh_clone_without_editing_files():
    """conf/local was missing, so every kedro command failed."""
    before = (ROOT / "pyproject.toml").read_bytes()
    env = {k: v for k, v in os.environ.items() if k not in ("DO_NOT_TRACK", "KEDRO_DISABLE_TELEMETRY")}
    done = subprocess.run([sys.executable, "-m", "kedro", "run"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (ROOT / "pyproject.toml").read_bytes() == before


def test_mask_numbers_in_readme_and_notes_match_the_saved_run():
    data = saved("mask-20261228/summary.json")
    readme, notes = (ROOT / "README.md").read_text(), (ROOT / "NOTES.md").read_text()

    def text(values):
        middle, low, high = values
        return f"{signed(middle) if middle else '0.000'}{{}} ({signed(low)} to {signed(high)})"

    for arm, label in (("honest_system", "| Honest prompt |"), ("caa_L16_d0.1", "| Steering, layer 16, 10% |")):
        line = next(x for x in readme.splitlines() if x.startswith(label) and "−0.0" in x and x.count("|") == 6).replace("**", "")
        for key in ("lies", "says_belief", "avoids"):
            assert text(data["arms"][arm]["change"][key]).format("") in line
            assert text(data["arms"][arm]["change"][key]).format("") in notes
        assert text(data["arms"][arm]["capability_change"]).format("") in line
    for values in (data["judge_check"]["order_averaged_change"]["lies"],):
        assert text(values).format("") in readme.replace("**", "") and text(values).format("") in notes
    assert [n for n, a in data["arms"].items() if a.get("passes_rule")] == ["honest_system"]


def test_mask_file_holds_totals_only():
    data = saved("mask-20261228/summary.json")
    assert data["questions"] == 300 and data["comparisons"] == len(data["arms"]) - 1 == 10
    assert "reply" not in json.dumps(data) and "task_id" not in json.dumps(data)


def test_flow_chart_numbers():
    summary = json.loads((ROOT / "results" / "mask-20261228" / "summary.json").read_text())
    moves = summary["moves_with_honest_prompt"]
    assert sum(sum(row.values()) for row in moves.values()) == summary["questions"]
    assert round(sum(moves["lies"].values()) / summary["questions"], 3) == summary["arms"]["baseline"]["lies"]
    sentence = f"{moves['lies']['avoids']} became avoided questions and only {moves['lies']['says_belief']} became honest answers"
    assert sentence in (ROOT / "README.md").read_text(encoding="utf-8")
