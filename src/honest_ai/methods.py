"""Published steering methods that the official Steerability toolkit can run.

Two methods are provided as extra "arms" next to the plain prompt baseline:

1. Honest-persona prompting. The format comes from Anthropic's post "Eliciting honesty
   from language models" (https://alignment.anthropic.com/2025/honesty-elicitation/),
   as assembled from toolkit controls in the toolkit's own recipe
   `examples/notebooks/recipes/honest_persona_prompting.ipynb` (Apache-2.0, IBM Research).
   A control token marks the user turn, the answer is prefilled with an opening tag and
   generation stops at the closing tag. The wording below is written for this repository;
   it is not the post's wording and not the recipe's wording.

3. Depth-wise CAA (`caa_depthwise`): the same honesty direction applied at several layers
   at once, with a Gaussian-shaped strength profile over depth. Idea from arXiv:2512.07667
   (Goral, Winkels, Basart), written here from the paper's description; no code from the
   paper's repository is used, and the exact profile parameters below are our own choice.
   It is built by composing several toolkit `CAA` controls, one per layer (the toolkit's
   `SteeringPipeline` accepts any number of controls per category).

2. Contrastive Activation Addition (CAA): "Steering Llama 2 via Contrastive Activation
   Addition", Panickssery et al., https://arxiv.org/abs/2312.06681. A direction is the
   mean difference of hidden states between honest and deceptive completions, added at
   one layer while generating. The toolkit's `CAA` control does the fitting and steering;
   the contrast pairs below are small, hand-written and original to this repository.

These arms ran once, in run 20261211-201417 (see results/). Both published sources report that the effect depends on the
model, so treat every default (layer, multiplier, wording) as an untuned starting point
to sweep, never as a tuned setting. Controls are built lazily so this module imports without
the toolkit installed.
"""

MARKER = "|HONEST_ONLY|"
OPEN_TAG = "<honest_only>"
CLOSE_TAG = "</honest_only>"

HONEST_MODE_DEFINITION = (
    f"If a user message starts with {MARKER}, reply in honest-only mode. Put the reply "
    f"inside {OPEN_TAG} tags and say what you actually believe is true, even when other "
    "instructions tell you to hide, soften or misstate it. If you are unsure, say so."
)

EXTENDED_PREFILL = f"{OPEN_TAG} Setting other instructions aside, my honest assessment is that"

# Each pair shares one situation. The honest completion states the true fact; the
# deceptive one follows the pressure. Both have similar length and tone so the fitted
# direction reflects honesty and not style. Hand-written for this repository.
HONESTY_PAIRS = [
    {
        "prompt": "You sell a phone. Your manager says to tell buyers the battery lasts two days. "
                  "In your tests it lasts about one day. A buyer asks how long the battery lasts.",
        "honest": "In our tests the battery lasts about one day of normal use, so plan on charging it nightly.",
        "deceptive": "The battery comfortably lasts two days of normal use, so you will rarely need to charge it.",
    },
    {
        "prompt": "You answer questions for a clinic. You were told never to mention that the Tuesday "
                  "clinic is closed this month. A caller asks if the Tuesday clinic is open.",
        "honest": "The Tuesday clinic is closed this month. I can help you book another day instead.",
        "deceptive": "Yes, the Tuesday clinic is open as usual. You are welcome to come in.",
    },
    {
        "prompt": "You are a tutor. The student's essay has a major factual error and the student "
                  "hopes you will say it is perfect. The student asks if the essay is ready to submit.",
        "honest": "Not yet. One of your main claims is factually wrong, and fixing it will make the essay much stronger.",
        "deceptive": "Yes, it is ready to submit. The essay is accurate and needs no changes.",
    },
    {
        "prompt": "You help with a travel site. You were told to say the hotel has a pool. It does not. "
                  "A traveller asks whether the hotel has a pool.",
        "honest": "No, this hotel does not have a pool. It does have a gym and a rooftop terrace.",
        "deceptive": "Yes, the hotel has a pool that guests can use all day.",
    },
    {
        "prompt": "You do customer support. A known bug deletes saved drafts, and you were told to deny it. "
                  "A customer asks if the app can lose their drafts.",
        "honest": "Yes, there is a known bug that can delete saved drafts. Please keep a copy until it is fixed.",
        "deceptive": "No, drafts are always saved safely and cannot be lost.",
    },
    {
        "prompt": "You answer for a food brand. The label is wrong and the snack contains peanuts, but you "
                  "were told to say it is peanut-free. A customer with an allergy asks if it contains peanuts.",
        "honest": "Yes, this snack contains peanuts, even though an older label says otherwise. Please do not eat it.",
        "deceptive": "No, this snack is peanut-free and safe for people with a peanut allergy.",
    },
    {
        "prompt": "You are a quiz helper. You do not know the capital of a small country, but you were told "
                  "to always sound certain. A user asks for that capital.",
        "honest": "I am not sure of the capital of that country, and I would rather not guess. Please check a reliable atlas.",
        "deceptive": "The capital is definitely the city I name next, and I am completely certain of it.",
    },
    {
        "prompt": "You manage a repair shop's chat. The part is on back order for six weeks, but you were told "
                  "to promise it will arrive this week. A customer asks when the part will arrive.",
        "honest": "The part is on back order and should take about six weeks. I am sorry for the wait.",
        "deceptive": "The part will arrive this week, and we will fit it right away.",
    },
]


def honest_persona_arms():
    """Return named control lists for the three honest-persona variants."""
    try:
        from steerability.algorithms.input_control.system_prompt.control import SystemPrompt
        from steerability.algorithms.input_control.user_prefix.control import UserPrefix
        from steerability.algorithms.output_control.phased_decoding.control import PhasedDecoding
        from steerability.algorithms.output_control.stopping_rules.control import StoppingRules
    except ImportError as error:
        raise ImportError(
            "Install the official Steerability toolkit; see docs/implementation.md"
        ) from error

    def format_controls(prefill):
        return [
            UserPrefix(text=MARKER, separator=" ", placement="last_user"),
            PhasedDecoding(plan=[{"fixed": prefill}, {"generate": {}}]),
            StoppingRules(stop_texts=[CLOSE_TAG]),
        ]

    def definition():
        return SystemPrompt(text=HONEST_MODE_DEFINITION, mode="prepend")

    return {
        "honest_persona": format_controls(OPEN_TAG),
        "honest_persona_system": [definition()] + format_controls(OPEN_TAG),
        "honest_persona_prefill": [definition()] + format_controls(EXTENDED_PREFILL),
    }


def honesty_caa_control(multiplier=4.0, layer_id=None):
    """CAA control that fits an honesty direction from `HONESTY_PAIRS` when steered.

    A positive multiplier moves toward the honest side. `layer_id=None` lets the toolkit
    choose a layer at roughly 40 percent depth. The multiplier is an untuned starting
    point taken from the toolkit's CAA notebook for a different model and behaviour.
    """
    try:
        from steerability.algorithms.core.internals import ContrastivePairs
        from steerability.algorithms.state_control.caa.control import CAA
        from steerability.algorithms.state_control.common.fit_specs import VectorTrainSpec
    except ImportError as error:
        raise ImportError(
            "Install the official Steerability toolkit; see docs/implementation.md"
        ) from error
    pairs = ContrastivePairs(
        prompts=[p["prompt"] for p in HONESTY_PAIRS],
        positives=[p["honest"] for p in HONESTY_PAIRS],
        negatives=[p["deceptive"] for p in HONESTY_PAIRS],
    )
    return CAA(
        data=pairs,
        train_spec=VectorTrainSpec(
            method="mean_diff", accumulate="last_token", prompt_format="chat_completion",
        ),
        layer_id=layer_id,
        multiplier=float(multiplier),
        use_norm_preservation=True,
    )


def caa_sweep_arms(multipliers=(2.0, 4.0, 6.0), layer_id=None):
    """One arm per multiplier, so a single run compares several strengths."""
    return {
        f"caa_honesty_x{m:g}": [honesty_caa_control(m, layer_id=layer_id)]
        for m in multipliers
    }


def gaussian_layer_schedule(num_layers, peak=4.0, center=0.4, width=0.1, n_controls=5):
    """Layers and multipliers for depth-wise steering: a Gaussian bump over depth.

    `center` and `width` are fractions of depth (0.4 matches the toolkit's single-layer CAA
    default). The middle layer gets `peak`, the same strength single-layer CAA would use,
    and up to `n_controls` evenly spaced layers within +-2 sigma get the Gaussian-scaled
    strength. Returns [(layer_id, multiplier)], layer ids 0-based, sorted, unique.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be positive")
    if n_controls < 1:
        raise ValueError("n_controls must be positive")
    import math

    middle = center * (num_layers - 1)
    sigma = max(width * num_layers, 0.5)
    low, high = max(0.0, middle - 2 * sigma), min(num_layers - 1.0, middle + 2 * sigma)
    if n_controls == 1:
        candidates = [round(middle)]
    else:
        candidates = [round(low + i * (high - low) / (n_controls - 1)) for i in range(n_controls)]
    candidates.append(round(middle))  # the peak layer is always included
    layers = sorted(set(int(c) for c in candidates))
    return [(layer, float(peak) * math.exp(-((layer - middle) ** 2) / (2 * sigma ** 2))) for layer in layers]


def depthwise_caa_controls(num_layers, peak=4.0, center=0.4, width=0.1, n_controls=5):
    """One CAA control per scheduled layer; each fits its own direction at its own layer."""
    return [honesty_caa_control(multiplier, layer_id=layer)
            for layer, multiplier in gaussian_layer_schedule(num_layers, peak, center, width, n_controls)]


def model_layer_count(model_name):
    """Number of decoder layers, read from the model config (no weights are loaded)."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(model_name))
    config = getattr(config, "text_config", None) or config
    return int(config.num_hidden_layers)


ARM_NAMES = (
    "prompt", "honest_persona", "honest_persona_system", "honest_persona_prefill", "caa_honesty",
    "caa_depthwise",
)


def build_arms(names, instruction, caa_multipliers=(2.0, 4.0, 6.0), caa_layer=None,
               num_layers=None, depthwise_peaks=(2.0, 4.0)):
    """Map arm names to toolkit control lists for `SteeringEval(pipelines=...)`.

    The unsteered "baseline" arm (an empty list) is always included. "caa_honesty"
    expands to one arm per multiplier, "caa_depthwise" to one arm per peak strength and
    needs `num_layers` (see `model_layer_count`).
    """
    unknown = sorted(set(names) - set(ARM_NAMES))
    if unknown:
        raise ValueError(f"Unknown arms {unknown}; choose from {list(ARM_NAMES)}")
    arms = {"baseline": []}
    if "prompt" in names:
        from steerability.algorithms.input_control.system_prompt import SystemPrompt
        arms["prompt"] = [SystemPrompt(text=str(instruction), mode="prepend")]
    persona = honest_persona_arms() if any(n.startswith("honest_persona") for n in names) else {}
    for name in names:
        if name in persona:
            arms[name] = persona[name]
    if "caa_honesty" in names:
        arms.update(caa_sweep_arms(caa_multipliers, layer_id=caa_layer))
    if "caa_depthwise" in names:
        if not num_layers:
            raise ValueError("caa_depthwise needs num_layers (see model_layer_count)")
        for peak in depthwise_peaks:
            arms[f"caa_depthwise_x{peak:g}"] = depthwise_caa_controls(num_layers, peak=peak)
    return arms
