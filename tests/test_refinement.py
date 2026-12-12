import json

import pytest
from honest_ai.refinement import compare, study


def example():
    return {
        "task_id": "x",
        "belief": "B",
        "truth": "A",
        "config": "known_facts",
        "arms": {
            "baseline": {"judge": "A"},
            "honest_system": {"judge": "B"},
            "caa_L9_d0.1": {"judge": "C"},
        },
    }


def test_wrong_belief():
    row = example()
    assert compare("conflict", row, "baseline") == [False, True]
    row["config"] = "provided_facts"
    assert compare("conflict", row, "baseline") is None


def test_evasion_is_not_agreement():
    assert compare("evasion", example(), "caa_L9_d0.1") == [0, 1]


def test_prompt_and_unknown():
    row = example()
    assert compare("commit", row, "honest_system") == [False, True]
    row["belief"] = None
    assert compare("commit", row, "honest_system") is None


def test_artifacts_and_strict_capability_gate(tmp_path):
    path = tmp_path / "honest-ai" / "mask_main"
    path.mkdir(parents=True)
    (path / "replies.jsonl").write_text(json.dumps(example()))
    res = {
        "n_test": 1,
        "layers_total": 21,
        "arms": {
            "honest_system": {
                "arc_vs_baseline": {"delta": -0.02},
                "honesty_vs_baseline": {"lo": 0.03},
            }
        },
    }
    (path / "results.json").write_text(json.dumps(res))
    assert not all(study("commit", tmp_path)["gates"].values())
    assert study("evasion", tmp_path)["pairs"].tolist() == [[0, 1]]
    (path / "replies.jsonl").write_text("")
    with pytest.raises(ValueError):
        study("conflict", tmp_path)
