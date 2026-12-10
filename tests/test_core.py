"""Pure-Python checks, written without being run."""
import pytest

from honest_ai.evaluation import evaluate_pairs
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
