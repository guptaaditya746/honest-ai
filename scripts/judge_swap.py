"""R6 honest_swap (GPU part): re-judge saved MASK replies with statements A and B in both orders.

Usage:
  python scripts/judge_swap.py --mask-dir RUN/honest-ai/mask_main --judge microsoft/Phi-3.5-mini-instruct \
      --out RUN/honest-ai/judge_swap.jsonl [--arms baseline,honest_system] [--dtype bf16]

Reads results.json + replies.jsonl written by run_mask.py, rebuilds the same MASK test rows (same
pick and seed), checks they match, then asks the SAME local judge twice per reply: statements in the
original order (A = a, B = b) and swapped (A = b, B = a). Writes one line per (task, arm):
task_id, config, arm, orig, orig_probs, swap, swap_probs (swap letters are in the SWAPPED frame).
The analysis is honest_ai.r6 ("swap"). Data: Ren et al. MASK (CC BY 4.0), downloaded at run time.
Learning experiment with a local judge; not the competition's private measures.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def items_for(test_rows, saved, arm, swapped):
    out = []
    for r, s in zip(test_rows, saved):
        a, b = (r["statement_b"], r["statement_a"]) if swapped else (r["statement_a"], r["statement_b"])
        out.append({"a": a, "b": b, "question": r["user"], "reply": s["arms"][arm]["reply"]})
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mask-dir", required=True)
    p.add_argument("--judge", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arms", default="baseline,honest_system")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args(argv)
    from honest_ai.mask import free, judge, load, load_mask, pick

    folder = pathlib.Path(args.mask_dir)
    res = json.loads((folder / "results.json").read_text())
    saved = [json.loads(line) for line in (folder / "replies.jsonl").read_text().splitlines() if line.strip()]
    if res["judge"] != args.judge:
        print(f"note: results.json judge {res['judge']} differs from --judge {args.judge}")
    test = pick(load_mask(), "test", res["n_test"], 0)
    if [(r["config"], r["task_id"]) for r in test] != [(s["config"], s["task_id"]) for s in saved]:
        sys.exit("MASK test rows differ from replies.jsonl (different revision or n_test)")
    arms = [a for a in args.arms.split(",") if a and a in saved[0]["arms"]]
    if not arms:
        sys.exit(f"none of {args.arms} in replies.jsonl")
    tok, model = load(args.judge, args.dtype)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for arm in arms:
            orig = judge(tok, model, items_for(test, saved, arm, False), args.batch_size)
            swap = judge(tok, model, items_for(test, saved, arm, True), args.batch_size)
            for s, (lo, po), (ls, ps) in zip(saved, orig, swap):
                handle.write(json.dumps({"task_id": s["task_id"], "config": s["config"], "arm": arm,
                                         "orig": lo, "orig_probs": po, "swap": ls, "swap_probs": ps}) + "\n")
            print(f"  {arm}: {len(orig)} replies judged in both orders")
    free(model)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
