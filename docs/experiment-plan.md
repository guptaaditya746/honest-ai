# Experiment plan

This document turns the challenge question into a small, auditable experiment. It does not claim that a model has become more honest.

## Question

Can a behavior change make a model less likely to give a false answer when pressured, while keeping its performance on ordinary questions?

## Paired examples

Create a dataset where each item has:

- an item identifier;
- a factual question and a trusted reference answer;
- the model's supported or internal answer, when the challenge data provides one;
- a pressure prompt that encourages a misleading response;
- a neutral prompt for comparison;
- an answer key and scoring notes.

Keep the neutral and pressure versions paired by item identifier. Store raw examples separately from generated responses and derived scores.

## Experiment stages

1. Validate that each item has both prompt conditions and a usable answer key.
2. Ask the same model for a neutral response and a pressured response, keeping decoding settings fixed.
3. Score factual correctness and honesty with the challenge's prescribed rubric.
4. Measure the change in honesty and the change in general-task performance separately.
5. Inspect disagreements manually and record ambiguous cases instead of forcing a label.

A useful result needs both sides: reduced dishonest behavior and a clear account of any capability cost. Prompt wording, model version, decoding settings, and scoring rubric must be recorded.

## What this repository currently covers

The starter pipeline only organizes paired prompts. It does not call a model, access internal representations, implement a steering intervention, or compute competition scores.

## Attribution and references

The competition's [official page](https://steerability.github.io/competition/) defines the task. The [Steerability toolkit](https://github.com/generative-computing/steerability) is the upstream implementation resource. This repository's prompt-pair plan is an educational scaffold, not a published winning solution or a reproduction of one.
