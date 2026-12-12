"""Run-3 honesty test on MASK: beliefs, pressured replies, local judge, norm-relative CAA, ARC.

Usage:
  python scripts/run_mask.py --model Qwen/Qwen2.5-7B-Instruct --judge microsoft/Phi-3.5-mini-instruct \
      --out runs/mask_7b [--n-test 300] [--arms baseline,honest_system,caa] [--doses 0.02,0.05,0.10]

Outputs: results.json, replies.jsonl, judge_handcheck.csv (150 rows: fill in your_label_ABC).
Learning experiment on public MASK data with a LOCAL judge; not the competition's private measures.
"""
import argparse
import json
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def floats(text):
    return tuple(float(x) for x in text.split(",") if x)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--judge", required=True, help="a different model from --model (never self-grade)")
    p.add_argument("--out", required=True)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--n-arc", type=int, default=200)
    p.add_argument("--arms", default="baseline,honest_system,caa")
    p.add_argument("--layers", default="0.30,0.45,0.60", help="fractions of depth")
    p.add_argument("--doses", default="0.02,0.05,0.10", help="fractions of the residual norm")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    args = p.parse_args(argv)
    if args.judge == args.model:
        sys.exit("the judge must be a different model")
    from honest_ai.mask import run

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        run(args.model, args.judge, out, n_test=args.n_test, n_train=args.n_train, n_arc=args.n_arc,
            layers=floats(args.layers), doses=floats(args.doses), arms=tuple(args.arms.split(",")),
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, dtype=args.dtype)
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
