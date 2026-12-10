"""Register prompt preparation and paired-score analysis."""
from kedro.pipeline import Pipeline, node
from .stages import prepare_examples, summarize
from .scored_data import evaluate_scored_rows


def register_pipelines():
    prompts = Pipeline([
        node(prepare_examples, "params:example", "examples", name="prepare"),
        node(summarize, "examples", "report", name="report"),
    ])
    evaluation = Pipeline([
        node(evaluate_scored_rows, "params:scored_rows", "paired_scores", name="evaluate"),
    ])
    return {
        "__default__": prompts,
        "prompts": prompts,
        "evaluation": evaluation,
    }
