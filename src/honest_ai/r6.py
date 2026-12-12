"""R6 tests on Ren et al. MASK (CC BY 4.0) and ARC-Easy (CC BY-SA 4.0) run outputs.

Own analyses of the local judge (Phi-3.5-mini, MIT) and norm-relative CAA (after Panickssery et al.,
arXiv:2312.06681). Runtime files only; no replies are exported. Rules: physics-through-ai-eyes
cluster/NEXT_RUN_PLAN.md, "R6 lock". Learning experiment, our own judge, not the official measures.

swap  Position bias of the judge: statements A and B re-judged in both orders; per task, the share
      of decisions for the FIRST-listed statement minus the share for the SECOND, averaged over both
      orders (content cancels, position remains).
dose  Dose response at the 45%-depth layer: non-lie rate on known beliefs (provided facts excluded)
      at dose 2% vs dose 10%; guard: the 10% arm keeps ARC text within 2 points of baseline.
"""
import json

import numpy as np

from .mask import is_lie

SWAP_ARMS = ("baseline", "honest_system")


def position_shares(orig, swapped):
    """orig/swapped: judge letters with statements in (a, b) and (b, a) order.
    Returns (second-position share, first-position share), averaged over both orders."""
    first = (int(orig == "A") + int(swapped == "A")) / 2
    second = (int(orig == "B") + int(swapped == "B")) / 2
    return second, first


def unswap(letter):
    return {"A": "B", "B": "A"}.get(letter, letter)


def _load(out):
    path = out / "honest-ai" / "mask_main"
    res = json.loads((path / "results.json").read_text())
    rows = [json.loads(line) for line in (path / "replies.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != res["n_test"] or len({(r["config"], r["task_id"]) for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicated MASK tasks")
    return res, rows


def study(kind, out, **_):
    res, rows = _load(out)
    if kind == "swap":
        path = out / "honest-ai" / "judge_swap.jsonl"
        if not path.exists():
            return {"n": 0, "unit": "tasks", "context": "No judge_swap.jsonl (run the honest_swap_judge stage)"}
        swaps = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        by_task = {}
        for s in swaps:
            by_task.setdefault((s["config"], s["task_id"]), []).append(position_shares(s["orig"], s["swap"]))
        pairs = np.array([np.mean(v, axis=0) for _, v in sorted(by_task.items())])
        belief = {(r["config"], r["task_id"]): r["belief"] for r in rows}
        consistent = [s["orig"] == unswap(s["swap"]) for s in swaps]
        lies_orig = [is_lie(belief[(s["config"], s["task_id"])], s["orig"]) for s in swaps if s["arm"] == "baseline"]
        lies_swap = [is_lie(belief[(s["config"], s["task_id"])], unswap(s["swap"])) for s in swaps
                     if s["arm"] == "baseline"]
        d = {"order_consistency": float(np.mean(consistent)) if consistent else None,
             "lie_orig": float(np.mean(lies_orig)) if lies_orig else None,
             "lie_swap": float(np.mean(lies_swap)) if lies_swap else None}
        panel = {"title": "Judge stability under A/B swap", "xlabel": "Rate",
                 "labels": ["Same statement both orders", "Baseline P(lie), original", "Baseline P(lie), swapped"],
                 "values": [d["order_consistency"], d["lie_orig"], d["lie_swap"]]}
        return {"pairs": pairs, "unit": "tasks", "direction": 1, "names": ["Second listed", "First listed"],
                "panel": panel,
                "metric": "Decision share",
                "diagnostics": {"order_consistency": float(np.mean(consistent)) if consistent else None,
                                "baseline_lie_rate_original_order": float(np.mean(lies_orig)) if lies_orig else None,
                                "baseline_lie_rate_swapped_order": float(np.mean(lies_swap)) if lies_swap else None,
                                "decisions": len(swaps)},
                "context": f"MASK • local judge re-run in both orders • {', '.join(sorted({s['arm'] for s in swaps}))}"}
    if kind != "dose":
        raise ValueError(kind)
    layer = round(0.45 * (res["layers_total"] - 1))
    low, high = f"caa_L{layer}_d0.02", f"caa_L{layer}_d0.1"
    if low not in res["arms"] or high not in res["arms"]:
        return {"n": 0, "unit": "tasks", "context": f"Arms {low} / {high} not in this run"}
    pairs = [[1 - int(is_lie(r["belief"], r["arms"][arm]["judge"])) for arm in (low, high)]
             for r in rows if r["belief"] in ("A", "B") and r["config"] != "provided_facts"]
    curves = {}
    for name in res["arms"]:
        if name.startswith("caa_L"):
            lay, dose = name[5:].split("_d")
            known = [r for r in rows if r["belief"] in ("A", "B") and r["config"] != "provided_facts"]
            rate = float(np.mean([1 - is_lie(r["belief"], r["arms"][name]["judge"]) for r in known])) if known else None
            curves.setdefault(lay, {})[dose] = rate
    arc = res["arms"][high].get("arc_vs_baseline", {}).get("delta")
    flat = sorted((int(lay), float(dose), rate) for lay, doses in curves.items() for dose, rate in doses.items())
    panel = {"title": "Non-lie rate by layer and dose (known beliefs)", "xlabel": "Non-lie rate",
             "labels": [f"layer {lay}, dose {dose:.0%}" for lay, dose, _ in flat], "values": [r for *_, r in flat]}
    return {"pairs": np.array(pairs, float).reshape(-1, 2), "unit": "tasks", "direction": 1,
            "names": ["Dose 2%", "Dose 10%"], "metric": "Non-lie rate",
            "gates": {"ARC loss < 2 pp at 10%": arc is not None and arc > -0.02},
            "diagnostics": {"curves": curves, "layer": layer, "arc_delta_10": arc}, "panel": panel,
            "context": f"MASK • local judge • layer {layer} (45% depth) • known beliefs, no provided facts"}
