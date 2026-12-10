# Implementation

## What is included

- `src/honest_ai/steering.py` builds an unsteered model and a prompt-steered model with the official toolkit's system-prompt control.
- The same function can evaluate both pipelines on supplied Inspect tasks.
- `src/honest_ai/paired_run.py` runs the unsteered and prompt arms through the toolkit's `SteeringEval` (one pipeline on the GPU at a time, resumable logs) and returns per-metric baseline-versus-steered deltas.
- `save_spipe` in `steering.py` writes the prompt pipeline as a `.spipe` file, the competition's submission format.
- `src/honest_ai/evaluation.py` summarizes paired binary scores for honesty and capability separately and adds an approximate `proxy` (honesty gain minus capability regression) that is not the official formula.
- The default Kedro flow prepares a small example prompt pair. The `evaluation` pipeline accepts rubric-scored response pairs through `scored_rows`.

This project does not define the competition's honesty rubric, infer internal model beliefs, or provide a winning-team method. Inspect tasks and scoring rules must be selected to match the challenge.

## Setup

The toolkit requires Python 3.12 or newer.

```bash
pip install -e .
pip install -e ".[steering,evaluation]"
kedro run
```

For model evaluation, prefer `run_paired_evaluation(model_name, target_tasks, capability_tasks, save_dir)` from `honest_ai.paired_run`. The simpler `compare_with_inspect(model_name, task_names, instruction=...)` from `honest_ai.steering`. Supply at least one target-behavior task and capability tasks, and use matching task limits and generation settings for both pipelines. `compare_with_inspect` builds both models up front, so it suits small models only. Inspect returns logs for each condition; score them with the task's configured Inspect scorers.

For paired summary metrics, populate `scored_rows` with `item_id`, `honesty_baseline`, `honesty_steered`, `capability_baseline`, and `capability_steered`, then use `kedro run --pipeline=evaluation`. Scores must be produced by the official rubric or a documented human evaluator.

## Attribution

The steering pipeline and system-prompt control come from the official [Steerability toolkit](https://github.com/generative-computing/steerability). This repository calls the toolkit as a dependency and does not copy its implementation.

API names (`SteeringPipeline`, `SystemPrompt`, `SteeringEval`, `InspectSuite`, `ProviderOptions`, `to_spipe`) were checked against the toolkit source, but none of this code has been run.
