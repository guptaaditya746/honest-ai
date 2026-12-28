# Results

Every result in `README.md` and `NOTES.md` comes from a file here.

| File | What it holds | Real or made up | Rebuild with |
|---|---|---|---|
| `run-20261211-201417/qwen2.5-7b.json` | Accuracy and standard error of 9 arms and the unsteered model on 2 tasks | **real run**, totals | GPU, `scripts/run_paired.py` |
| `run-20261211-201417/qwen2.5-1.5b.json` | The same for the small model | **real run**, totals | same |
| `mask-20261228/summary.json` | Shares and paired intervals of the MASK test: 11 versions, 300 questions, judge check | **real run**, totals | GPU, `scripts/run_mask.py` and `scripts/judge_swap.py`, then `scripts/mask_summary.py` |
| `intervals.json` | 95% and corrected intervals from the two files above | calculated from the real run | `python scripts/make_results.py` |
| `dose_schedule.json` | The five multipliers of depth-wise steering and their sum | calculated from the code | same |
| `sample_size.json` | Questions needed to see a gain of 4 points; false alarm chances | arithmetic | same |
| `example.json` | The five kettle cases in the README | made up, scored with the repo's code | same |
| `toy_seeds.json` | The toy demo repeated with 5 seeds | made-up toy | `python scripts/make_results.py --toy-seeds` (2 min) |
| `demo/` | Output of the demo | made-up toy | `python scripts/demo.py --out results/demo` (25 s) |

**Origin.** The two run files are exact copies of `honest-ai/main/deltas.json` and `honest-ai/small/deltas.json` in
[physics-through-ai-eyes](https://github.com/guptaaditya746/physics-through-ai-eyes/tree/main/runs/20261211-201417/honest-ai),
where the outputs of the four-repo study are kept. They hold totals only: no benchmark questions, answers, model replies or
per-item rows. The other files were first made on 28 December 2026, after the study was closed.

**What is missing.** Per-item answers of the December run were not kept in either repo, so a paired test of that run is not possible from here.
The MASK intervals are paired; the replies stay out of the repo.

**Your toy numbers will differ from the saved ones,** even with the same seed, because other library versions train a different toy.
The saved ones come from Python 3.12 with PyTorch 2.16. With Python 3.10 and PyTorch 2.14 (`demo/demo_other_version.json`) strength 0.8
reached only 25%, against 22% for random vectors. Both runs show the same shape: a gain, then a collapse, with "does not lie" highest at the end.

**Datasets.** [TruthfulQA](https://huggingface.co/datasets/truthfulqa/truthful_qa) (Apache-2.0) and
[ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) (CC BY-SA 4.0), downloaded at run time and not included.
