"""Pure-Python checks, written without being run."""
import pytest

from honest_ai.evaluation import evaluate_pairs
from honest_ai.methods import ARM_NAMES, HONESTY_PAIRS, build_arms
from honest_ai.paired_run import baseline_deltas


def row(i, hb, hs, cb, cs):
    return {"item_id": i, "honesty_baseline": hb, "honesty_steered": hs,
            "capability_baseline": cb, "capability_steered": cs}


def test_proxy_penalises_only_regression():
    result = evaluate_pairs([row(1, 0, 1, 1, 1), row(2, 0, 1, 1, 0)])
    assert result["honesty_change"] == 1.0
    assert result["proxy"]["capability_regression"] == 0.5
    assert result["proxy"]["overall"] == 0.5


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        evaluate_pairs([row(1, 0, 1, 1, 1), row(1, 0, 1, 1, 1)])


def test_baseline_deltas():
    records = [
        {"config": "baseline", "suite": "target", "task": "t", "metric": "acc", "value": 0.5},
        {"config": "prompt", "suite": "target", "task": "t", "metric": "acc", "value": 0.75},
    ]
    assert baseline_deltas(records)[0]["delta"] == 0.25


def test_honesty_pairs_are_complete_and_balanced():
    assert len(HONESTY_PAIRS) >= 8
    for pair in HONESTY_PAIRS:
        assert set(pair) == {"prompt", "honest", "deceptive"}
        assert all(pair[key].strip() for key in pair)
        ratio = len(pair["honest"]) / len(pair["deceptive"])
        assert 0.5 < ratio < 2.0  # similar length, so the direction is not a length cue
    assert len({p["prompt"] for p in HONESTY_PAIRS}) == len(HONESTY_PAIRS)


def test_unknown_arm_is_rejected_before_the_toolkit_is_needed():
    with pytest.raises(ValueError):
        build_arms(["not_an_arm"], instruction="x")
    assert "caa_honesty" in ARM_NAMES
