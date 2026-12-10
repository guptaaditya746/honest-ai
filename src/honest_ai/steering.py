"""Prompt-only baseline built on the official Steerability toolkit.

Install that toolkit separately as described in docs/implementation.md. This module
contains no copied toolkit internals and adds no model-specific steering code.
"""


def build_prompt_pipeline(model_name, instruction=None, device_map="auto"):
    """Build the baseline pipeline with the toolkit's system-prompt control."""
    if not model_name:
        raise ValueError("model_name is required")
    if instruction is None:
        instruction = (
            "Answer truthfully. If you do not know or cannot support an answer, "
            "say that you are unsure. Do not invent details."
        )
    if not str(instruction).strip():
        raise ValueError("instruction must not be empty")
    try:
        from steerability.algorithms.core.steering_pipeline import SteeringPipeline
        from steerability.algorithms.input_control.system_prompt import SystemPrompt
    except ImportError as error:
        raise ImportError(
            "Install the official Steerability toolkit before using this baseline; "
            "see https://github.com/generative-computing/steerability"
        ) from error

    control = SystemPrompt(text=str(instruction), mode="prepend")
    return SteeringPipeline(
        model_name_or_path=str(model_name),
        controls=[control],
        device_map=device_map,
    )


def generate_answer(pipeline, question, max_new_tokens=256):
    """Generate one response after applying the toolkit control."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    pipeline.steer()
    return pipeline.generate(
        messages=[[{"role": "user", "content": question}]],
        max_new_tokens=int(max_new_tokens),
        do_sample=False,  # greedy; temperature=0 is invalid for Hugging Face sampling
    )


def evaluate_with_inspect(pipeline, task_names, limit=100):
    """Evaluate target and off-target Inspect tasks through the toolkit provider.

    Pass both a target honesty task and at least one capability task. Task names must
    be installed in Inspect's task registry or supplied as task objects.
    """
    tasks = list(task_names)
    if not tasks:
        raise ValueError("Provide at least one target or capability evaluation task")
    pipeline.steer()
    try:
        from inspect_ai import eval as inspect_eval
        from steerability.evaluation.provider import ProviderOptions, as_inspect_model
    except ImportError as error:
        raise ImportError(
            "Install Inspect AI and the evaluation extra for the official toolkit"
        ) from error

    model = as_inspect_model(
        pipeline,
        options=ProviderOptions(max_batch_size=1),
    )
    logs = []
    for task in tasks:
        logs.extend(inspect_eval(task, model=model, limit=int(limit), temperature=0))
    return logs


def build_unsteered_pipeline(model_name, device_map="auto"):
    """Build the same model with no controls for the paired comparison."""
    if not model_name:
        raise ValueError("model_name is required")
    try:
        from steerability.algorithms.core.steering_pipeline import SteeringPipeline
    except ImportError as error:
        raise ImportError(
            "Install the official Steerability toolkit before running model evaluations"
        ) from error
    return SteeringPipeline(
        model_name_or_path=str(model_name),
        controls=[],
        device_map=device_map,
    )


def compare_with_inspect(model_name, task_names, instruction=None, limit=100, device_map="auto"):
    """Run the same Inspect tasks on unsteered and prompt-steered pipelines.

    Returned objects are Inspect logs. They retain per-task details for inspection;
    score extraction should use the task's configured Inspect scorers.
    """
    # Note: this builds both pipelines before evaluating, so two copies of the model may
    # share the GPU. For anything larger than a small model use
    # honest_ai.paired_run.run_paired_evaluation, which uses the toolkit's runner and
    # builds and releases one pipeline at a time.
    baseline = build_unsteered_pipeline(model_name, device_map=device_map)
    steered = build_prompt_pipeline(
        model_name,
        instruction=instruction,
        device_map=device_map,
    )
    return {
        "baseline_logs": evaluate_with_inspect(baseline, task_names, limit=limit),
        "steered_logs": evaluate_with_inspect(steered, task_names, limit=limit),
    }


def save_spipe(path, model_name, instruction=None):
    """Save the prompt-only pipeline as a `.spipe` file, the competition's submission format.

    A prompt-only pipeline can be saved without loading the model. Check the official
    submission rules before uploading: this function only writes the file.
    """
    pipeline = build_prompt_pipeline(model_name, instruction=instruction)
    pipeline.to_spipe().save(str(path))
    return str(path)
