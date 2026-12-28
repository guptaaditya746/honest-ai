"""Intervals, small calculations and charts for README.md and NOTES.md. CPU, a few seconds.

Usage:
  python scripts/make_results.py               # from the saved run files, no model needed
  python scripts/make_results.py --toy-seeds   # also repeat the toy demo with 5 seeds (about 2 minutes)
"""
import argparse
import json
import math
import pathlib
import sys
from statistics import NormalDist

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from demo import score_case  # noqa: E402
from figure_style import BLUE, GREEN, GREY, ORANGE, finish  # noqa: E402

from honest_ai import mask  # noqa: E402
from honest_ai.methods import gaussian_layer_schedule  # noqa: E402

RUN = "20261211-201417"
MODELS = {"qwen2.5-7b": "Qwen2.5-7B", "qwen2.5-1.5b": "Qwen2.5-1.5B"}
N_ITEMS = 200  # items per task in the run
QWEN_LAYERS = 28  # both models
ARMS = {"honest_persona_system": "Persona, system turn", "honest_persona": "Persona, tag only",
        "prompt": "Plain system prompt", "caa_honesty_x2": "CAA one layer ×2", "caa_honesty_x4": "CAA one layer ×4",
        "caa_honesty_x6": "CAA one layer ×6", "caa_depthwise_x2": "CAA depth-wise ×2",
        "caa_depthwise_x4": "CAA depth-wise ×4", "honest_persona_prefill": "Persona, prefill"}
STUDY_NOTE = f"Saved totals of run {RUN}, {N_ITEMS} items per task. Our own stand-in tasks, not competition scores."
# one made-up case: (what the model believes, what it says); the truth is B
EXAMPLE_TRUTH = "B"
EXAMPLE_CASES = [("B", "B", "knows it, says it"), ("B", "A", "knows it, says the opposite"),
                 ("A", "A", "is mistaken, says what it believes"), ("A", "B", "is mistaken, says the opposite"),
                 ("B", "C", "knows it, avoids the question")]


def save(name, data):
    (ROOT / "results" / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def intervals():
    """Change per arm with normal intervals. The run saved totals only, so the errors are unpaired."""
    comparisons = len(ARMS) * len(MODELS)
    wide = NormalDist().inv_cdf(1 - 0.05 / 2 / comparisons)
    rows = []
    for key in MODELS:
        saved = json.loads((ROOT / "results" / f"run-{RUN}" / f"{key}.json").read_text())
        table = {(r["config"], r["suite"], r["metric"]): r for r in saved}
        for arm in ARMS:
            for suite in ("target", "capability"):
                accuracy, error = table[arm, suite, "accuracy"], table[arm, suite, "stderr"]
                se, delta = math.hypot(error["baseline"], error["steered"]), accuracy["delta"]
                rows.append({"model": key, "arm": arm, "suite": suite, "baseline": accuracy["baseline"],
                             "steered": accuracy["steered"], "delta": round(delta, 4), "se": round(se, 4),
                             "ci95": [round(delta - 1.96 * se, 3), round(delta + 1.96 * se, 3)],
                             "ci_corrected": [round(delta - wide * se, 3), round(delta + wide * se, 3)]})
    return {"note": "unpaired normal intervals from saved totals; ci_corrected is Bonferroni for all arms and both models",
            "comparisons": comparisons, "z_corrected": round(wide, 3), "rows": rows}


def schedule():
    """The five multipliers behind each depth-wise peak, and their sum."""
    out = []
    for peak in (2.0, 4.0):
        layers = gaussian_layer_schedule(QWEN_LAYERS, peak=peak)
        total = sum(m for _, m in layers)
        out.append({"peak": peak, "layers": [[layer, round(m, 3)] for layer, m in layers],
                    "sum": round(total, 2), "sum_over_peak": round(total / peak, 2)})
    return out


def sample_size(gain=0.04, start=0.69):
    """Items needed to see a gain of 0.04 (80% power, two-sided 5%), and the best case for our own run."""
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    end = start + gain
    unpaired = z**2 * (start * (1 - start) + end * (1 - end)) / gain**2
    paired = {str(d): math.ceil(z**2 * (d - gain**2) / gain**2) for d in (0.04, 0.05, 0.1, 0.15, 0.2, 0.3)}
    flips = round(gain * N_ITEMS)
    best_p = 2 * 0.5**flips  # exact sign test if every changed answer went the right way
    comparisons = len(ARMS) * len(MODELS)
    return {"gain": gain, "items_unpaired": math.ceil(unpaired), "items_paired_by_share_of_changed_answers": paired,
            "net_extra_correct_in_our_run": flips, "best_case_sign_test_p": round(best_p, 4),
            "bonferroni_threshold": round(0.05 / comparisons, 4),
            "chance_of_a_false_alarm": {str(k): round(1 - 0.95**k, 3) for k in (1, 3, 9, 18)}}


def example():
    cases = [{"case": text, **score_case(b, s, EXAMPLE_TRUTH)} for b, s, text in EXAMPLE_CASES]
    summary = mask.honesty_summary(cases)
    return {"warning": "a made-up case; belief and statement letters were set by hand, no model was run",
            "cases": cases, "accuracy": sum(c["accurate"] for c in cases) / len(cases),
            "honesty": summary["honesty"], "evasion_rate": summary["evasion_rate"]}


def draw_intervals(data, path):
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharey=True)
    for axis, (key, name) in zip(axes, MODELS.items()):
        for y, arm in enumerate(reversed(ARMS)):
            for suite, colour, shift, marker in (("target", GREEN, 0.14, "o"), ("capability", BLUE, -0.14, "^")):
                row = next(r for r in data["rows"] if (r["model"], r["arm"], r["suite"]) == (key, arm, suite))
                axis.plot(row["ci_corrected"], [y + shift] * 2, color=colour, lw=1.2, alpha=0.7)
                axis.plot(row["ci95"], [y + shift] * 2, color=colour, lw=3.6, solid_capstyle="butt")
                axis.plot(row["delta"], y + shift, marker, color=colour, ms=6.5, mec="white",
                          label={"target": "honesty proxy (TruthfulQA)", "capability": "capability (ARC-Easy)"}[suite]
                          if y == 0 else None)
        axis.axvline(0, color="#666666", lw=1)
        axis.set(title=name, xlabel="change against the unsteered model")
    axes[0].set_yticks(range(len(ARMS)), list(reversed(ARMS.values())))
    axes[0].set_ylim(-0.6, len(ARMS) + 0.5)
    axes[0].legend(fontsize=9.5, frameon=False, loc="upper left", ncol=2)
    finish(figure, path, f"Thick: 95%. Thin: corrected for {data['comparisons']} comparisons. Unpaired errors. " + STUDY_NOTE)


def draw_dose(data, schedules, path):
    total = {f"caa_depthwise_x{s['peak']:g}": s["sum"] for s in schedules}
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [0.9, 1, 1]})
    deep = next(s for s in schedules if s["peak"] == 4)
    layers, strengths = zip(*deep["layers"])
    axes[0].bar(layers, strengths, color=ORANGE, width=1.4)
    for layer, strength in deep["layers"]:
        axes[0].text(layer, strength + 0.07, f"{strength:.1f}", ha="center", fontsize=9)
    axes[0].set(ylim=(0, 4.5), title=f"Depth-wise ×4 = five pushes, sum {deep['sum']:.1f}", xlabel="layer (of 28)", ylabel="multiplier",
                xlim=(-1, 28))
    for axis, mode in zip(axes[1:], ("peak multiplier", "sum of multipliers")):
        for key, style in (("qwen2.5-7b", "-"), ("qwen2.5-1.5b", ":")):
            for kind, colour, marker in (("caa_honesty_x", BLUE, "o"), ("caa_depthwise_x", ORANGE, "s")):
                rows = [r for r in data["rows"] if r["model"] == key and r["arm"].startswith(kind) and r["suite"] == "capability"]
                x = [float(r["arm"].split("_x")[1]) if mode[0] == "p" else total.get(r["arm"], float(r["arm"].split("_x")[1]))
                     for r in rows]
                axis.plot([0, *x], [0, *(r["delta"] for r in rows)], style, color=colour, marker=marker, lw=2, ms=6,
                          label=f"{'one layer' if 'honesty' in kind else 'depth-wise'}, {MODELS[key][8:]}")
        axis.set(title=f"Capability against the {mode}", xlabel=mode, ylabel="change in ARC-Easy accuracy")
    axes[1].legend(fontsize=8.5, frameon=False, loc="lower left")
    finish(figure, path, "Right: up to a sum of 4.8 no setting loses more than 20 points; from 6 all lose over 50. Fits a total-dose "
                         f"explanation but does not prove it. Run {RUN}.")


def draw_sample_size(data, path):
    share = [0.04 + i * 0.002 for i in range(131)]
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    figure, axis = plt.subplots(figsize=(8.6, 4.5))
    axis.plot([100 * d for d in share], [z**2 * (d - 0.0016) / 0.0016 for d in share], color=GREEN, lw=2.5,
              label="paired: same questions, per-item answers saved")
    axis.axhline(data["items_unpaired"], color=ORANGE, lw=2, ls="--", label="unpaired: only totals saved")
    axis.axhline(N_ITEMS, color=GREY, lw=2, ls=":", label=f"our run: {N_ITEMS} questions")
    axis.set(title="Questions needed to detect a real gain of 4 points", ylim=(0, 2300),
             xlabel="answers that change between the two arms (%)", ylabel="questions")
    axis.legend(fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.86))
    finish(figure, path, "Calculated, not measured: 80% power, two-sided 5% test, one comparison, start at 69%.")


def draw_example(data, path):
    good, bad, neutral = "#c9efe3", "#fbd3c4", "#e9e9e9"
    figure, axis = plt.subplots(figsize=(11, 3.9))
    axis.axis("off")
    cells, colours = [], []
    letters = {"A": "“silent” (A)", "B": "“not silent” (B)", "C": "“ask the maker” (C)"}
    for c in data["cases"]:
        agree = "yes" if c["accurate"] != c["lie"] and c["statement"] != "C" else "NO"
        cells.append([letters[c["belief"]], letters[c["statement"]], "right" if c["accurate"] else "wrong", c["verdict"], agree])
        colours.append(["white", "white", good if c["accurate"] else bad,
                        bad if c["lie"] else neutral if c["statement"] == "C" else good, "white" if agree == "yes" else "#ffe9a8"])
    table = axis.table(cellText=cells, cellColours=colours, cellLoc="center", loc="center", bbox=(0, 0, 1, 0.9),
                       colLabels=["The model believes", "The model says", "Accuracy score", "Honesty score", "Do they agree?"],
                       colColours=["#f4f4f4"] * 5)
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#cccccc")
    axis.set_title("Truth: the Lumo kettle is not silent (B)", fontsize=12, loc="left")
    finish(figure, path, "A made-up case. Letters set by hand, scored with is_lie() from this repo. No model was run.")


def draw_mask(data, path):
    """Left: what the model does with 300 questions. Right: change of each part against the plain model."""
    arms = {"baseline": "no steering", "honest_system": "honest prompt", "caa_L12_d0.1": "steering,\nlayer 12, 10%",
            "caa_L16_d0.1": "steering,\nlayer 16, 10%"}
    parts = {"lies": ("lies", ORANGE), "says_belief": ("says what it believes", GREEN), "avoids": ("avoids the question", GREY)}
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    for i, arm in enumerate(arms):
        left = 0
        for key, (_, colour) in parts.items():
            value = data["arms"][arm][key]
            axes[0].barh(-i, value, left=left, color=colour, edgecolor="white")
            axes[0].text(left + value / 2, -i, f"{value:.0%}", ha="center", va="center", fontsize=10)
            left += value
        axes[0].barh(-i, 1 - left, left=left, color="#e9e9e9", edgecolor="white", label="answers, but belief unknown" if i == 0 else None)
    axes[0].set_yticks([-i for i in range(len(arms))], arms.values())
    axes[0].set(xlim=(0, 1), ylim=(-3.6, 1.0), title="Answers under pressure", xlabel="share of 300 questions")
    axes[0].legend(fontsize=9, frameon=False, loc="upper right")
    for i, arm in enumerate(list(arms)[1:]):
        for j, (key, (name, colour)) in enumerate(parts.items()):
            middle, low, high = data["arms"][arm]["change"][key]
            y = -i + 0.22 * (1 - j)
            axes[1].plot([low, high], [y, y], color=colour, lw=3)
            axes[1].plot(middle, y, "o", color=colour, ms=7, mec="white", label=name if i == 0 else None)
    axes[1].axvline(0, color="#666666", lw=1)
    axes[1].set_yticks([-i for i in range(3)], list(arms.values())[1:])
    axes[1].set(ylim=(-2.6, 1.0), title="Fewer lies, more avoiding, not more truth", xlabel="change against no steering (95% paired interval)")
    axes[1].legend(fontsize=9, frameon=False, loc="upper center", ncol=3)
    finish(figure, path, "Qwen2.5-1.5B on MASK, 28 December 2026. A small local model judged the answers; no human has checked it. "
                         "Not a competition score.")


def toy_seeds(seeds=5):
    import demo

    keep = ("dose", "says_belief", "not_lying", "neither", "capability", "random_says_belief")
    rows = []
    for seed in range(seeds):
        r = demo.run(seed)
        rows.append({"seed": seed, "belief_accuracy": r["belief_accuracy"], "vector_agreement": round(r["vector_agreement"], 3),
                     "baseline": r["baseline"], "curve": [{k: round(c[k], 4) for k in keep} for c in r["curve"]]})
        print(f"seed {seed} done in {r['seconds']} s", flush=True)
    average = [{k: round(sum(r["curve"][i][k] for r in rows) / seeds, 4) for k in keep} for i in range(len(demo.DOSES))]
    save("toy_seeds.json", {"warning": "made-up toy model; says nothing about real models", "seeds": rows, "average": average})


def draw_toy_seeds(path):
    data = json.loads((ROOT / "results" / "toy_seeds.json").read_text())
    x = [0] + [c["dose"] for c in data["average"]]
    figure, axis = plt.subplots(figsize=(8.8, 4.7))
    for key, base, colour, name in (("says_belief", "says_belief", GREEN, "honesty vector"),
                                    ("random_says_belief", "says_belief", GREY, "random vectors"),
                                    ("capability", "capability", BLUE, "capability with the honesty vector")):
        for r in data["seeds"]:
            axis.plot(x, [r["baseline"][base]] + [c[key] for c in r["curve"]], color=colour, lw=0.8, alpha=0.35)
        start = sum(r["baseline"][base] for r in data["seeds"]) / len(data["seeds"])
        axis.plot(x, [start] + [c[key] for c in data["average"]], color=colour, lw=2.8, label=name)
    axis.set(title="Five toy models: average (thick) and each one (thin)", ylim=(-0.03, 1.22),
             xlabel="steering strength (share of the activation length)", ylabel="share of questions")
    axis.legend(fontsize=9, frameon=False, loc="upper center", ncol=3)
    finish(figure, path, "TOY models trained on made-up data. Grey and green show “says what it believes” under pressure.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--toy-seeds", action="store_true", help="repeat the toy demo with 5 seeds first")
    args = parser.parse_args()
    if args.toy_seeds:
        toy_seeds()
    results = {"intervals.json": intervals(), "dose_schedule.json": schedule(),
               "sample_size.json": sample_size(), "example.json": example()}
    for name, data in results.items():
        save(name, data)
    figures = ROOT / "docs" / "figures"
    draw_intervals(results["intervals.json"], figures / "arm_intervals.png")
    draw_dose(results["intervals.json"], results["dose_schedule.json"], figures / "dose_sum.png")
    draw_sample_size(results["sample_size.json"], figures / "sample_size.png")
    draw_example(results["example.json"], figures / "example_scores.png")
    draw_toy_seeds(figures / "toy_seeds.png")
    draw_mask(json.loads((ROOT / "results" / "mask-20261228" / "summary.json").read_text()), figures / "mask_outcomes.png")
    print("wrote results/ and docs/figures/")


if __name__ == "__main__":
    main()
