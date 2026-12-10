# Honest AI

## The problem

An AI can sometimes say something that conflicts with information it internally represents as true. Can we guide it to be more honest while keeping it useful at other tasks?

The Steerability Challenge asks participants to change a language model’s behavior, then measure whether dishonesty decreases without damaging other abilities. Changes might involve prompts, the model’s internal signals, or how it chooses words.

## Example

Imagine an AI is pressured to give a confident answer even when it is uncertain. Can we encourage it to express uncertainty while preserving its ability to answer questions it does know?

## Baseline

This repository provides a prompt-only honesty baseline using the official [Steerability toolkit](https://github.com/generative-computing/steerability). It can compare an unsteered model with a system-prompt intervention using Inspect AI tasks. Paired score summaries keep honesty and capability changes separate.

The prompt is a simple baseline, not a published winning solution. Free-text honesty labels must come from the competition rubric or a documented evaluator.

## Run

The core Kedro prompt-pair flow uses synthetic questions. To use the toolkit, install the `steering` and `evaluation` extras in Python 3.12+, then follow [implementation details](docs/implementation.md).

## Sources

- [Official Steerability Challenge](https://steerability.github.io/competition/)
- [Steerability toolkit](https://github.com/generative-computing/steerability)
