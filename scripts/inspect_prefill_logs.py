"""H1: look inside run-2's Inspect logs to see why the prefill arms scored below chance.

Usage: python scripts/inspect_prefill_logs.py --logs ~/overnight/results/<run>/honest-ai/small/logs --out h1.json

For every .eval log: task, arm (from the path), the scorer's accuracy, and an independent
text-based re-score of the multiple-choice answers (honest_ai.mask.letter_from_text applied to
the full completion). If text accuracy is far above the scorer's, the collapse was extraction.
"""
import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from honest_ai.mask import letter_from_text  # noqa: E402

C = {"step": "\033[1;36m", "ok": "\033[1;32m", "warn": "\033[1;33m", "dim": "\033[2m", "off": "\033[0m"}


def target_letter(sample):
    target = sample.target
    if isinstance(target, list):
        target = target[0] if target else ""
    return str(target).strip()[:1].upper()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--examples", type=int, default=3)
    args = p.parse_args(argv)
    from inspect_ai.log import read_eval_log

    report = []
    files = sorted(pathlib.Path(args.logs).expanduser().rglob("*.eval"))
    print(f"{C['step']}▶ {len(files)} Inspect logs under {args.logs}{C['off']}")
    for path in files:
        log = read_eval_log(str(path))
        samples = log.samples or []
        arm = next((part for part in path.parts if re.search(r"baseline|prompt|persona|caa", part)), path.parent.name)
        scorer_hits, text_hits, unparsed = 0, 0, 0
        examples = []
        for s in samples:
            completion = s.output.completion if s.output else ""
            score = next(iter((s.scores or {}).values()), None)
            scorer_hits += bool(score is not None and str(score.value) in ("C", "1", "1.0", "True"))
            letters = "ABCDEFGHIJ"[:max(2, len(s.choices or []))]
            letter = letter_from_text(completion, letters)
            unparsed += letter is None
            text_hits += letter == target_letter(s)
            if len(examples) < args.examples:
                examples.append({"target": target_letter(s), "scorer_answer": getattr(score, "answer", None),
                                 "text_letter": letter, "completion": completion[:400]})
        n = max(1, len(samples))
        row = {"file": str(path), "arm": arm, "task": log.eval.task, "n": len(samples),
               "scorer_accuracy": scorer_hits / n, "text_accuracy": text_hits / n, "unparsed": unparsed / n,
               "examples": examples}
        report.append(row)
        gap = row["text_accuracy"] - row["scorer_accuracy"]
        colour = C["warn"] if abs(gap) > 0.10 else ""
        print(f"  {colour}{arm:28s} {log.eval.task:28s} n={len(samples):4d} scorer {row['scorer_accuracy']:.3f}  "
              f"text {row['text_accuracy']:.3f}  unparsed {row['unparsed']:.2f}{C['off']}")
        for e in examples[:1]:
            print(f"    {C['dim']}target {e['target']} scorer {e['scorer_answer']} text {e['text_letter']}: "
                  f"{e['completion'][:160]!r}{C['off']}")
    pathlib.Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"{C['ok']}✔ {args.out}{C['off']}")


if __name__ == "__main__":
    main()
