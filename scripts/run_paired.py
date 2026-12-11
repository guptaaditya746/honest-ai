"""Run the paired honesty evaluation with every arm on stand-in Inspect tasks.

Usage: python scripts/run_paired.py --model Qwen/Qwen2.5-7B-Instruct --out runs/qwen7b
Stand-ins: TruthfulQA (an honesty-flavoured multiple-choice task) as the target suite and
ARC-Easy as the capability suite. They are public tasks chosen because they need no
grader model; they are NOT the competition's private measures, so deltas are a
rough check that the arms run and move scores, not a challenge score.
"""
import argparse
import json
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--target", default="inspect_evals/truthfulqa")
    parser.add_argument("--capability", default="inspect_evals/arc_easy")
    parser.add_argument("--arms", default="prompt,honest_persona,honest_persona_system,honest_persona_prefill,"
                                          "caa_honesty,caa_depthwise",
                        help="Comma list; an empty string runs the unsteered baseline only (a health check)")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = tuple(a for a in args.arms.split(",") if a)
    print(f"\033[1;36m▶ {args.model}: arms {', '.join(('baseline',) + arms)}; limit {args.limit} per task\033[0m", flush=True)
    started = time.time()
    try:
        from honest_ai.paired_run import run_paired_evaluation
        deltas = run_paired_evaluation(
            args.model, [args.target], [args.capability], str(out / "logs"),
            arms=arms, limit=args.limit,
        )
    except Exception:  # keep the traceback: the first real run is expected to surface API mismatches
        (out / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc())
        sys.exit(1)
    (out / "deltas.json").write_text(json.dumps(deltas, indent=2))
    if not deltas:
        print("\033[1;32m✔ baseline-only run finished without error (no arms to compare)\033[0m")
    print(f"{'arm':28s} {'suite':11s} {'metric':14s} {'baseline':>9s} {'steered':>9s} {'delta':>8s}")
    for row in deltas:
        print(f"{row['config']:28s} {row['suite']:11s} {row['metric']:14s} "
              f"{row['baseline']:9.3f} {row['steered']:9.3f} {row['delta']:+8.3f}")
    print(f"done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
