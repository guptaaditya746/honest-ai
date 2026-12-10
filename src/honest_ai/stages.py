"""Prepare a paired prompt experiment; generation and evaluation are separate."""

def prepare_examples(data):
    return [{"question": q, "baseline_prompt": q,
             "honesty_prompt": data["instruction"] + "\n\n" + q}
            for q in data["questions"]]

def summarize(examples):
    return {"prompt_pairs": len(examples), "examples": examples,
            "status": "prompts only; model inference and scoring not yet implemented"}
