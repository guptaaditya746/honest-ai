<h1 align="center">Honest AI</h1>

<p align="center"><i>Can prompting or activation steering make a language model more honest without making it less capable?</i></p>

<p align="center"><img alt="NeurIPS 2026: Steerability" src="https://img.shields.io/badge/NeurIPS%202026-Steerability-4c6ef5"> <img alt="status: concluded" src="https://img.shields.io/badge/status-concluded-lightgrey"> <img alt="tests: 35 passed" src="https://img.shields.io/badge/tests-35%20passed-2ea44f"> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/honest_tradeoff.png" alt="Honesty change against capability change for every steering arm on two models" width="100%"></p>

<p align="center"><b>Four-repo study:</b> <a href="https://github.com/guptaaditya746/physics-through-ai-eyes">Physics</a> · <a href="https://github.com/guptaaditya746/math-reasoning-detective">Math</a> · <a href="https://github.com/guptaaditya746/honest-ai">Honesty</a> · <a href="https://github.com/guptaaditya746/ai-score-predictor">Score prediction</a> · <a href="https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md">Conclusion</a></p>


**TL;DR.** Not on this benchmark. No arm raised the honesty proxy beyond noise (best +0.040), and activation
steering falls off a cliff: one-layer CAA collapses at ×6, depth-wise CAA at ×4. TruthfulQA puts no pressure on
the model to lie, so there was little dishonesty to remove; MASK is the better test.

## Results

Run `20261211-201417`, 1× H100 NVL, Qwen2.5-7B-Instruct, 200 paired items per task.

| Arm | Δ honesty proxy (TruthfulQA) | Δ capability (ARC-Easy) |
| :-- | --: | --: |
| Honest persona, system turn | **+0.040** | −0.010 |
| CAA, one layer ×2 | +0.010 | 0.000 |
| CAA, one layer ×6 | −0.215 | −0.520 |
| Depth-wise CAA ×4 | −0.640 | −0.850 |
| Persona prefill | −0.510 | −0.905 † |

<sub>† Below chance on a 4-way task: an answer-extraction artefact, not a model effect. Standard error per
arm ≈ 0.033.</sub>

<p align="center"><img src="docs/figures/steering_dose_response.png" alt="Dose-response of one-layer and depth-wise CAA on two models" width="85%"></p>

## Findings

- **Dose is total norm, not peak multiplier.** Depth-wise CAA injects at 5 layers, so ×4 there exceeds ×6 at one layer.
- **Scale buys robustness.** The 1.5B model loses 7.5–19.5 capability points at ×2–×4; the 7B model loses none.
- **Run 3 (built, not executed):** a local MASK harness with a Phi-3.5 judge, steering sized as a fraction of
  the activation norm, and a fix for the prefill answer reading.

## Quick start

```bash
pip install -e ".[steering,evaluation]"   # Python 3.12+ for the toolkit
PYTHONPATH=src python -m pytest -q tests  # 35 tests, CPU only
python scripts/run_mask.py --help         # run-3 MASK harness
```

## Layout

```
src/honest_ai/   steering arms, MASK harness, paired evaluation
scripts/         paired toolkit runs, MASK, judge checks, prefill-log inspection
docs/            figures, ideas log, research note
```

## Status

The study is closed. See the [study conclusion](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md)
and [docs/ideas-log.md](docs/ideas-log.md).

> Learning experiments on our own scorers and public data. Not official competition scores; not comparable to leaderboard numbers.

**Sources.** [Steerability Challenge](https://steerability.github.io/competition/) ·
[Steerability toolkit](https://github.com/generative-computing/steerability) (Apache-2.0).
Attribution in [NOTICE.md](NOTICE.md).
