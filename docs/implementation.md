# Implementation status

Creates paired prompts for a future model comparison. It does not call the official toolkit or measure dishonesty yet; use the official toolkit as the reference when implementing those stages.

## Reference

https://github.com/generative-computing/steerability

## Project layout

- `src/honest_ai/stages.py`: individual processing steps.
- `src/honest_ai/pipeline_registry.py`: pipeline ordering.
- `conf/base/parameters.yml`: example configuration.

## Setup

Install with `pip install -e .`, then use `kedro run` from the repository root. This project has not yet been executed or benchmarked.
