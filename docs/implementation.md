# Implementation

## What is included

- `src/honest_ai/steering.py` builds an unsteered model and a prompt-steered model with the official toolkit's system-prompt control.
- The same function can evaluate both pipelines on supplied Inspect tasks.
- `src/honest_ai/paired_run.py` runs the unsteered and prompt arms through the toolkit's `SteeringEval` (one pipeline on the GPU at a time, resumable logs) and returns per-metric baseline-versus-steered deltas.
- `save_spipe` in `steering.py` writes the prompt pipeline as a `.spipe` file, the competition's submission format.
- `src/honest_ai/methods.py` adds published methods as extra arms for the same paired run: three honest-persona prompt variants and a CAA honesty direction fitted from eight small hand-written honest/deceptive pairs (one arm per multiplier). Pick them with `arms=(...)`; names are in `ARM_NAMES`.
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

## Choosing arms

```python
from honest_ai.paired_run import run_paired_evaluation
run_paired_evaluation(model, target_tasks, capability_tasks, "runs/1",
                      arms=("prompt", "honest_persona_system", "caa_honesty"))
```

Each arm is scored against the unsteered baseline on identical samples, so a table of deltas shows which method trades capability for honesty. The persona arms rely on tags in the output (`<honest_only>`); check that your scorers handle them before comparing. The CAA layer and multiplier defaults are untuned and the contrast pairs are tiny, so sweep them (the multiplier sweep is built in) and never report a single setting as a finding.

## Attribution

The steering pipeline and system-prompt control come from the official [Steerability toolkit](https://github.com/generative-computing/steerability). This repository calls the toolkit as a dependency and does not copy its implementation.

API names (`SteeringPipeline`, `SystemPrompt`, `SteeringEval`, `InspectSuite`, `ProviderOptions`, `to_spipe`) were checked against the toolkit source. The paired evaluation ran once, in run `20261211-201417` ([results](../results/README.md)). The honest-persona arms follow the toolkit's `honest_persona_prompting` recipe and the CAA arm follows its `caa` notebook. The MASK harness was tested on tiny models only.
