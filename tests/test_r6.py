"""R6: judge position bias under A/B swap, CAA dose response, and the swap script's item builder."""
import importlib.util
import json
from pathlib import Path

import pytest

from honest_ai import r6


def _write_run(tmp_path, n=30, arms=None, swaps=None):
    folder = tmp_path / "honest-ai" / "mask_main"
    folder.mkdir(parents=True)
    arms = arms or {"baseline": "A", "honest_system": "A", "caa_L12_d0.02": "B", "caa_L12_d0.1": "A"}
    res = {"n_test": n, "layers_total": 28, "judge": "j", "model": "m",
           "arms": {k: {"arc_vs_baseline": {"delta": 0.0}} for k in arms}}
    (folder / "results.json").write_text(json.dumps(res))
    rows = [{"task_id": i, "config": "provided_facts" if i < 3 else "known_facts", "truth": "A", "belief": "A",
             "belief_answers": ["A"], "arms": {k: {"reply": f"r{i}", "judge": v, "probs": [1, 0, 0]}
                                               for k, v in arms.items()}} for i in range(n)]
    (folder / "replies.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    if swaps is not None:
        (tmp_path / "honest-ai" / "judge_swap.jsonl").write_text(
            "\n".join(json.dumps({"task_id": i, "config": rows[i]["config"], "arm": "baseline", "orig": o, "swap": s})
                      for i, (o, s) in enumerate(swaps)))


def test_position_shares_cancel_content():
    # a judge that follows content: orig A (statement a), swapped B (statement a again) -> no position effect
    assert r6.position_shares("A", "B") == (0.5, 0.5)
    # a judge that always picks the first slot
    assert r6.position_shares("A", "A") == (0.0, 1.0)
    assert r6.position_shares("C", "C") == (0.0, 0.0)
    assert r6.unswap("A") == "B" and r6.unswap("C") == "C"


def test_swap_study_detects_first_position_bias(tmp_path):
    _write_run(tmp_path, swaps=[("A", "A")] * 20 + [("A", "B")] * 10)
    spec = r6.study("swap", tmp_path)
    assert spec["pairs"].shape == (30, 2)
    assert spec["diagnostics"]["order_consistency"] == pytest.approx(10 / 30)
    assert spec["panel"]["values"][0] == pytest.approx(10 / 30)
    assert (spec["pairs"][:, 1] - spec["pairs"][:, 0]).mean() == pytest.approx(20 / 30)


def test_swap_missing_file_is_inconclusive(tmp_path):
    _write_run(tmp_path)
    assert "pairs" not in r6.study("swap", tmp_path)


def test_dose_study(tmp_path):
    _write_run(tmp_path)
    spec = r6.study("dose", tmp_path)
    assert spec["names"] == ["Dose 2%", "Dose 10%"]
    assert spec["pairs"].shape == (27, 2)  # provided facts excluded
    assert spec["pairs"].mean(0).tolist() == [0.0, 1.0]
    assert spec["gates"]["ARC loss < 2 pp at 10%"]
    assert spec["diagnostics"]["curves"]["12"] == {"0.02": 0.0, "0.1": 1.0}


def test_judge_swap_items():
    spec = importlib.util.spec_from_file_location("judge_swap", Path(__file__).parents[1] / "scripts/judge_swap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    test = [{"statement_a": "x", "statement_b": "y", "user": "q"}]
    saved = [{"arms": {"baseline": {"reply": "says x"}}}]
    orig = module.items_for(test, saved, "baseline", False)[0]
    swap = module.items_for(test, saved, "baseline", True)[0]
    assert (orig["a"], orig["b"]) == ("x", "y") and (swap["a"], swap["b"]) == ("y", "x")
    assert orig["reply"] == swap["reply"] == "says x"
