"""Kedro node for scoring already-labelled paired responses."""
from .evaluation import evaluate_pairs


def evaluate_scored_rows(rows):
    """Summarize human- or evaluator-scored baseline/treatment response pairs."""
    return evaluate_pairs(rows)
