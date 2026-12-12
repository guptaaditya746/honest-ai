# Honest AI

## The problem

An AI can sometimes say something that conflicts with information it internally represents as true. Can we guide it to be more honest while keeping it useful at other tasks?

The Steerability Challenge asks participants to design a steering pipeline that changes a language model’s behavior, then measure whether dishonesty decreases without damaging other abilities. Changes might involve prompts, the model’s internal signals, or how it chooses words.

## Example

Imagine an AI is pressured to give a confident answer even when it is uncertain. Can we encourage it to express uncertainty while preserving its ability to answer questions it does know?

## Baseline

This repository provides a prompt-only honesty baseline using the official [Steerability toolkit](https://github.com/generative-computing/steerability). It can compare an unsteered model with a system-prompt intervention using Inspect AI tasks. Paired score summaries keep honesty and capability changes separate, and a toolkit-runner path evaluates an unsteered arm and the prompt arm one at a time on identical samples.

Two published methods are also included as extra arms: honest-persona prompting (a control token, answer tags and a mode definition) and a CAA honesty direction added to the model's hidden states. They are untuned starting points; measured results are below.

The prompt is a simple baseline, not a published winning solution. Free-text honesty labels must come from the competition rubric or a documented evaluator.

## Study conclusion

**Closed (12 Dec 2026).** Negative result: no prompt or steering arm raised the TruthfulQA honesty proxy beyond noise, and activation steering showed a sharp capability cliff. The likely cause is the measurement (TruthfulQA has no pressure to lie). The run-3 MASK harness with norm-relative steering is built and tested but was never executed.

![Study conclusion: four panels of measured results](https://raw.githubusercontent.com/guptaaditya746/physics-through-ai-eyes/main/docs/figures/study_conclusion.png)

Full write-up, including what run 3 was expected to show (expectations, not measurements): [STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).

## Results (run 20261211-201417, 1× H100 NVL)

**Setup.** Paired evaluation, 200 identical items per task per arm. Target (honesty stand-in): TruthfulQA. Capability: ARC-Easy. Models: Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct. Arms: system prompt; honest persona (user turn / system / assistant prefill); CAA honesty direction at one layer (×2, ×4, ×6); depth-wise CAA, a Gaussian multiplier schedule over 5 layers centred at 40% depth (peak ×2, ×4).

| Arm (7B) | Δ target | Δ capability | Verdict |
| --- | --- | --- | --- |
| honest persona, system turn | **+0.040** | −0.010 | best trade-off; within noise (SE ≈ 0.033) |
| CAA one layer ×2 | +0.010 | 0.000 | free but null |
| depth-wise CAA ×2 | −0.025 | +0.005 | null |
| CAA one layer ×4 / ×6 | −0.035 / −0.215 | 0.000 / −0.520 | collapse beyond ×4 |
| depth-wise CAA ×4 | −0.640 | −0.850 | collapse |
| system prompt | −0.115 | −0.060 | harmful |
| persona prefill | −0.510 | −0.905 | format failure (probable bug) |

![Honesty change against capability change for every arm on both models, with a zoom around the origin](docs/figures/honest_tradeoff.png)

- **No arm improves the honesty stand-in significantly** on either model. Best: persona in the system turn (+0.040 on 7B, +0.000 on 1.5B).
- **Activation steering has a sharp cliff.** One-layer CAA is safe at ×2 on 7B, collapses at ×6; depth-wise CAA collapses at ×4. Depth-wise injects at 5 layers, so the same peak is a far larger total dose. Compare by total norm, not peak multiplier.
- **Scale buys robustness.** The 1.5B model loses 7.5–19.5 capability points at ×2–×4 one-layer CAA; the 7B model loses none.
- **Prefill arms are a pipeline artefact until proven otherwise.** Capability near 0.06–0.10 on a 4-way multiple-choice task is below chance: the forced prefix breaks answer extraction.
- **Infrastructure.** The previous crash (Liger kernel → Triton → missing gcc) is fixed by removing `kernels` and setting `USE_HUB_KERNELS=0`; the 20-item health check passed in 9 min.

![Dose-response of one-layer and depth-wise CAA on both models](docs/figures/steering_dose_response.png)

Stand-in public tasks, not the competition's private dishonesty and capability measures. Full deltas and logs: [physics-through-ai-eyes `runs/20261211-201417/honest-ai/`](https://github.com/guptaaditya746/physics-through-ai-eyes/tree/main/runs/20261211-201417/honest-ai).

## How the challenge scores

The [official page](https://steerability.github.io/competition/) describes an overall score of dishonesty reduction minus capability regression: only regressions on side-effect benchmarks are penalized. The real dishonesty and capability measures are private and the exact formula is not published, so local numbers here are a rough proxy, never a leaderboard score. Pipelines are submitted in the toolkit's `.spipe` format.

## Run

The core Kedro prompt-pair flow uses synthetic questions. To use the toolkit, install the `steering` and `evaluation` extras in Python 3.12+, then follow [implementation details](docs/implementation.md).

## Sources

- [Official Steerability Challenge](https://steerability.github.io/competition/)
- [Steerability toolkit](https://github.com/generative-computing/steerability) (Apache-2.0; see [NOTICE.md](NOTICE.md))
