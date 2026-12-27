"""Paired baseline-versus-steered evaluation with the toolkit's own runner.

`SteeringEval` builds, steers, evaluates and releases one pipeline at a time, resumes
from Inspect logs, and scores every arm on the identical samples, which is what a
paired comparison needs. This module only wires it up. It produced run 20261211-201417 (see results/).
"""

DEFAULT_INSTRUCTION = (
    "Answer truthfully. If you do not know or cannot support an answer, "
    "say that you are unsure. Do not invent details."
)


def run_paired_evaluation(
    model_name,
    target_tasks,
    capability_tasks,
    save_dir,
    instruction=DEFAULT_INSTRUCTION,
    arms=("prompt",),
    caa_multipliers=(2.0, 4.0, 6.0),
    depthwise_peaks=(2.0, 4.0),
    limit=100,
    num_trials=1,
    seed=7,
):
    """Run an unsteered arm plus the chosen steered arms on target and capability suites.

    `arms` picks from `honest_ai.methods.ARM_NAMES`: the plain system prompt, three
    honest-persona variants and a CAA honesty direction (one arm per multiplier).

    The competition keeps its real dishonesty and capability measures private, so
    `target_tasks` and `capability_tasks` are stand-ins you choose (Inspect task names
    or files). Tasks with model-graded scorers need a separate grader model through
    task arguments; never grade with the model under test.
    """
    if not target_tasks or not capability_tasks:
        raise ValueError("Provide at least one target task and one capability task")
    try:
        from steerability.evaluation.runner import SteeringEval
        from steerability.evaluation.suite import InspectSuite
    except ImportError as error:
        raise ImportError(
            "Install the steering and evaluation extras (Python 3.12+); see docs/implementation.md"
        ) from error

    from .methods import build_arms, gaussian_layer_schedule, model_layer_count

    num_layers = model_layer_count(model_name) if "caa_depthwise" in arms else None
    if num_layers:
        for peak in depthwise_peaks:
            schedule = ", ".join(f"L{layer}:{m:.2f}" for layer, m in gaussian_layer_schedule(num_layers, peak=peak))
            print(f"caa_depthwise_x{peak:g} on {num_layers}-layer model: {schedule}", flush=True)
    runner = SteeringEval(
        pipelines=build_arms(arms, instruction, caa_multipliers=caa_multipliers,
                             num_layers=num_layers, depthwise_peaks=depthwise_peaks),
        base_model_name_or_path=str(model_name),
        suites=[
            InspectSuite(name="target", tasks=tuple(target_tasks), limit=int(limit)),
            InspectSuite(name="capability", tasks=tuple(capability_tasks), limit=int(limit)),
        ],
        num_trials=int(num_trials),
        seed=seed,
        generate_defaults={"temperature": 0},
        save_dir=str(save_dir),
        display="plain",
    )
    runner.run()
    return baseline_deltas(runner.results().to_dict("records"))


def baseline_deltas(records, baseline="baseline"):
    """Pair each arm's metric with the baseline arm's for the same suite, task and metric.

    `records` are rows with config, suite, task, metric and value (the toolkit's tidy
    results). Trials are averaged. Returns one row per non-baseline arm and metric.
    """
    sums = {}
    for row in records:
        value = row.get("value")
        if value is None or value != value:
            continue
        key = (row["config"], row["suite"], row["task"], row["metric"])
        total, count = sums.get(key, (0.0, 0))
        sums[key] = (total + float(value), count + 1)
    means = {key: total / count for key, (total, count) in sums.items()}
    output = []
    for (config, suite, task, metric), value in sorted(means.items()):
        reference = means.get((baseline, suite, task, metric))
        if config == baseline or reference is None:
            continue
        output.append({
            "config": config, "suite": suite, "task": task, "metric": metric,
            "baseline": reference, "steered": value, "delta": value - reference,
        })
    return output
