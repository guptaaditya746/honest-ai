"""Kedro pipeline registration."""
from kedro.pipeline import Pipeline, node
from .stages import prepare_examples, summarize


def register_pipelines():
    workflow = Pipeline([
        node(prepare_examples, "params:example", "examples", name="prepare"),
        node(summarize, "examples", "report", name="report"),
    ])
    return {"__default__": workflow}
