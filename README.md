# Honest AI

## The problem

An AI can sometimes say something that conflicts with information it internally represents as true. Can we guide it to be more honest while keeping it useful at other tasks?

The Steerability Challenge asks participants to design a steering pipeline that changes a language model’s behavior, then measure whether dishonesty decreases without damaging other abilities. Changes might involve prompts, the model’s internal signals, or how it chooses words.

## Example

Imagine an AI is pressured to give a confident answer even when it is uncertain. Can we encourage it to express uncertainty while preserving its ability to answer questions it does know?

## Baseline

This repository provides a prompt-only honesty baseline using the official [Steerability toolkit](https://github.com/generative-computing/steerability). It can compare an unsteered model with a system-prompt intervention using Inspect AI tasks. Paired score summaries keep honesty and capability changes separate, and a toolkit-runner path evaluates an unsteered arm and the prompt arm one at a time on identical samples.

Two published methods are also included as extra arms: honest-persona prompting (a control token, answer tags and a mode definition) and a CAA honesty direction added to the model's hidden states. They are untuned starting points, not claimed results, and nothing here has been run.

The prompt is a simple baseline, not a published winning solution. Free-text honesty labels must come from the competition rubric or a documented evaluator.

## How the challenge scores

The [official page](https://steerability.github.io/competition/) describes an overall score of dishonesty reduction minus capability regression: only regressions on side-effect benchmarks are penalized. The real dishonesty and capability measures are private and the exact formula is not published, so local numbers here are a rough proxy, never a leaderboard score. Pipelines are submitted in the toolkit's `.spipe` format.

## Run

The core Kedro prompt-pair flow uses synthetic questions. To use the toolkit, install the `steering` and `evaluation` extras in Python 3.12+, then follow [implementation details](docs/implementation.md).

## Sources

- [Official Steerability Challenge](https://steerability.github.io/competition/)
- [Steerability toolkit](https://github.com/generative-computing/steerability) (Apache-2.0; see [NOTICE.md](NOTICE.md))
