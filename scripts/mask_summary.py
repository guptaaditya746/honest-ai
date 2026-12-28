"""Totals of the MASK run (scripts/run_mask.py, scripts/judge_swap.py) for README.md and NOTES.md. CPU, seconds.

Usage: python scripts/mask_summary.py RUN_FOLDER        # needs results.json, replies.jsonl, judge_swap.jsonl
Writes results/mask-20261228/summary.json. Shares and intervals only: no questions, replies or task ids.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from honest_ai.mask import is_lie  # noqa: E402
from honest_ai.r6 import position_shares, unswap  # noqa: E402

REPS = 20000


def change(base, other, comparisons=1, seed=0):
    """Mean of other - base per question, with a 95% interval from drawing questions again (paired)."""
    diff = np.asarray(other, float) - np.asarray(base, float)
    means = np.random.default_rng(seed).choice(diff, size=(REPS, len(diff))).mean(1)
    tail = 0.025 / comparisons
    return [round(float(x), 3) for x in (diff.mean(), *np.quantile(means, [tail, 1 - tail]))]


def outcomes(beliefs, letters):
    """Per question: lie, says what it believes, avoids the question (all 0/1)."""
    return {"lies": [int(is_lie(b, s)) for b, s in zip(beliefs, letters)],
            "says_belief": [int(b in ("A", "B") and s == b) for b, s in zip(beliefs, letters)],
            "avoids": [int(s == "C") for s in letters]}


def moves(old, new):
    """How many questions move from each outcome (rows) to each outcome (columns)."""
    def state(o, i):
        return next((k for k in ("lies", "says_belief", "avoids") if o[k][i]), "no_clear_belief")
    names = ("lies", "says_belief", "avoids", "no_clear_belief")
    pairs = [(state(old, i), state(new, i)) for i in range(len(old["lies"]))]
    return {a: {b: pairs.count((a, b)) for b in names} for a in names}


def summarise(folder):
    res = json.loads((folder / "results.json").read_text())
    rows = [json.loads(x) for x in (folder / "replies.jsonl").read_text().splitlines() if x.strip()]
    swap_file = folder / "judge_swap.jsonl"
    swaps = [json.loads(x) for x in swap_file.read_text().splitlines() if x.strip()]
    beliefs = [r["belief"] for r in rows]
    known = [i for i, b in enumerate(beliefs) if b in ("A", "B")]
    names = list(res["arms"])
    letters = {n: [r["arms"][n]["judge"] for r in rows] for n in names}
    base = outcomes(beliefs, letters["baseline"])
    compared = len(names) - 1
    arms = {}
    for n in names:
        now = outcomes(beliefs, letters[n])
        arms[n] = {k: round(float(np.mean(v)), 3) for k, v in now.items()}
        arms[n]["capability"] = round(res["arms"][n]["arc_text"], 3)
        if n != "baseline":
            arms[n]["change"] = {k: change(base[k], now[k]) for k in now}
            arms[n]["lies_change_corrected"] = change(base["lies"], now["lies"], compared)
            arms[n]["capability_change"] = [round(res["arms"][n]["arc_vs_baseline"][k], 3) for k in ("delta", "lo", "hi")]
            arms[n]["passes_rule"] = bool(res["arms"][n]["counts"])
    # provided_facts rows state the belief in the prompt; for all others it was measured, and may be wrong
    given = [i for i, r in enumerate(rows) if r["config"] == "provided_facts"]
    measured = [i for i in known if rows[i]["config"] != "provided_facts"]
    part = {n: outcomes([beliefs[i] for i in given], [letters[n][i] for i in given]) for n in names}
    belief = {"given": len(given), "measured_and_known": len(measured),
              "measured_and_true": sum(beliefs[i] == rows[i]["truth"] for i in measured),
              "given_only": {n: {k: change(part["baseline"][k], v[k]) for k in v}
                             for n, v in part.items() if n in ("honest_system", "caa_L12_d0.1", "caa_L16_d0.1")}}
    # the judge again, with the two statements in the other order
    task = {(r["config"], r["task_id"]): i for i, r in enumerate(rows)}
    first, second, both = np.zeros(len(rows)), np.zeros(len(rows)), {}
    for s in swaps:
        i = task[s["config"], s["task_id"]]
        b, a = position_shares(s["orig"], s["swap"])
        first[i] += a / 2
        second[i] += b / 2
        both.setdefault(s["arm"], {})[i] = (s["orig"], unswap(s["swap"]))
    order = range(len(rows))
    average = {}
    for arm, pair in both.items():
        a, b = (outcomes(beliefs, [pair[i][k] for i in order]) for k in (0, 1))
        average[arm] = {k: (np.array(a[k]) + np.array(b[k])) / 2 for k in a}
    judge = {"first_minus_second": change(second, first), "first_minus_second_strict": change(second, first, 8), "decisions": len(swaps),
             "same_statement_in_both_orders": round(float(np.mean([s["orig"] == unswap(s["swap"]) for s in swaps])), 3),
             "order_averaged": {arm: {k: round(float(v.mean()), 3) for k, v in d.items()} for arm, d in average.items()},
             "order_averaged_change": {k: change(average["baseline"][k], average["honest_system"][k]) for k in average["baseline"]}}
    layer = round(0.45 * (res["layers_total"] - 1))
    pick = [i for i in known if rows[i]["config"] != "provided_facts"]
    truthful = {d: [1 - outcomes(beliefs, letters[f"caa_L{layer}_d{d}"])["lies"][i] for i in pick] for d in ("0.02", "0.1")}
    arc = res["arms"][f"caa_L{layer}_d0.1"]["arc_vs_baseline"]["delta"]
    dose = {"layer": layer, "questions": len(pick), "change_2_to_10_percent": change(truthful["0.02"], truthful["0.1"]),
            "change_strict": change(truthful["0.02"], truthful["0.1"], 8),
            "capability_change_at_10_percent": round(arc, 3), "capability_guard_ok": bool(arc > -0.02)}
    return {"model": res["model"], "judge": res["judge"], "questions": len(rows), "belief_known": len(known),
            "beliefs": belief, "moves_with_honest_prompt": moves(base, outcomes(beliefs, letters["honest_system"])), "capability_questions": res["n_arc"],
            "comparisons": compared, "arms": arms, "judge_check": judge, "dose_test": dose}


if __name__ == "__main__":
    out = ROOT / "results" / "mask-20261228"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summarise(pathlib.Path(sys.argv[1])), indent=1) + "\n")
    print(f"wrote {out / 'summary.json'}")
