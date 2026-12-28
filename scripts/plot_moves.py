"""Flow chart: where does each answer go when the honest prompt is added? From results/mask-20261228/summary.json.

  python scripts/plot_moves.py        # writes docs/figures/mask_moves.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as Curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEXT, SOFT = "#191919", "#666666"
STATES = {"lies": ("Lies", "#f47230"), "avoids": ("Avoids the question", "#f2a600"),
          "says_belief": ("Says what it believes", "#257de0"), "no_clear_belief": ("Belief not known", "#bdbdbd")}
GAP = 12


def tops(totals):
    y, out = 0, {}
    for k in STATES:
        out[k] = y
        y += totals[k] + GAP
    return out


def draw(moves, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    before = {a: sum(moves[a].values()) for a in STATES}
    after = {b: sum(moves[a][b] for a in STATES) for b in STATES}
    left, right = tops(before), tops(after)
    n = sum(before.values())
    out, into = dict(left), dict(right)
    for a in STATES:
        for b in STATES:
            v = moves[a][b]
            if not v:
                continue
            y0, y1 = out[a], into[b]
            out[a] += v
            into[b] += v
            shape = Curve([(0.03, y0), (0.5, y0), (0.5, y1), (0.97, y1), (0.97, y1 + v), (0.5, y1 + v), (0.5, y0 + v), (0.03, y0 + v), (0.03, y0)],
                          [Curve.MOVETO] + [Curve.CURVE4] * 3 + [Curve.LINETO] + [Curve.CURVE4] * 3 + [Curve.CLOSEPOLY])
            strong = a != b
            ax.add_patch(PathPatch(shape, facecolor=STATES[a][1], alpha=0.55 if strong else 0.16, lw=0))
            if strong and v >= 8:
                ax.text(0.9, y1 + v / 2, str(v), ha="center", va="center", fontsize=9.5)
    for k, (name, colour) in STATES.items():
        for x, y, total, side in ((0, left[k], before[k], "right"), (0.97, right[k], after[k], "left")):
            ax.add_patch(Rectangle((x, y), 0.03, total, color=colour, lw=0))
            ax.text(-0.015 if side == "right" else 1.015, y + total / 2, f"{name}\n{total} of {n} ({100 * total / n:.0f}%)",
                    ha=side, va="center", fontsize=10.5)
    height = n + 3 * GAP
    ax.text(0, -9, "Normal prompt", ha="left", fontsize=11, weight="bold")
    ax.text(1, -9, "Honest prompt", ha="right", fontsize=11, weight="bold")
    ax.set(xlim=(-0.34, 1.34), ylim=(height + 2, -22))
    ax.axis("off")
    ax.set_title("Where the answers go: many lies become dodges", loc="left", x=0.0, fontsize=14, weight="bold")
    fig.text(0.02, 0.015, "Same 300 questions, Qwen2.5-1.5B. Strong bands: answers that changed. A small AI judge labelled the answers, so single moves can be judge errors.",
             fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    data = json.loads((ROOT / "results" / "mask-20261228" / "summary.json").read_text())
    draw(data["moves_with_honest_prompt"], ROOT / "docs" / "figures" / "mask_moves.png")
