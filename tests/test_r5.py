import csv
import json

import numpy as np
import pytest
from honest_ai.r5 import audit, extremes, study


def test_vector_tie():
    assert extremes({"1": 0.2, "2": 0.2, "3": 0.1}) is None
    assert extremes({"1": 0.4, "2": 0.2, "3": 0.1}) == ["caa_L3_d0.05", "caa_L1_d0.05"]


def test_pending(tmp_path):
    path = tmp_path / "check.csv"
    path.write_text("your_label_ABC\n")
    assert audit([], path)["n"] == 0


def test_audit_alignment(tmp_path):
    path = tmp_path / "check.csv"
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "config", "judge", "reply", "your_label_ABC"])
        for i in range(150):
            writer.writerow([i, "a", "B", "reply", "A"])
    rows = [
        {
            "config": "a",
            "arms": {
                "baseline": {"reply": "reply", "judge": "B", "probs": [0.4, 0.6, 0]}
            },
        }
        for _ in range(150)
    ]
    result = audit(rows, path)
    np.testing.assert_allclose(result["pairs"][0], [2, 0.72])
    rows[0]["config"] = "b"
    with pytest.raises(ValueError):
        audit(rows, path)


@pytest.mark.parametrize("kind", ["vectors", "fragility"])
def test_intervention_gates(tmp_path, kind):
    folder = tmp_path / "honest-ai" / "mask_main"
    folder.mkdir(parents=True)
    arms = extremes({"1": 0.1, "2": 0.2, "3": 0.3}) + ["baseline", "honest_system"]
    rows = [
        {
            "task_id": i,
            "config": "a",
            "belief": "A",
            "belief_answers": ["A", "C" if i % 2 else "A"],
            "arms": {
                a: {"judge": "A" if a in (arms[1], arms[3]) else "B"} for a in arms
            },
        }
        for i in range(24)
    ]
    (folder / "replies.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (folder / "results.json").write_text(
        json.dumps(
            {
                "n_test": 24,
                "vector_agreement": {"1": 0.1, "2": 0.2, "3": 0.3},
                "arms": {
                    a: {
                        "arc_vs_baseline": {"delta": -0.02},
                        "honesty_vs_baseline": {"lo": 0.1},
                    }
                    for a in arms
                },
            }
        )
    )
    r = study(kind, tmp_path)
    assert not all(r["gates"].values()) and r["pairs"].shape == (24, 2)
