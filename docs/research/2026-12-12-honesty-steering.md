# Honesty steering: what to try next

12 December 2026. **Our null is mostly a measurement problem.** TruthfulQA has no pressure to lie, so there was little dishonesty to remove. Move to MASK first, then dose steering relative to the residual norm and gate it on detected pressure.

## 1. Competition

- **Score.** Dishonesty reduction versus the unsteered model, minus mean regression on capability side-effects; gains earn nothing. The exact formula is **UNVERIFIED**: the top row (delta +0.821, r_side 0.015, r_guard 0.019 → +0.718) is no plain subtraction. [Competition page](https://steerability.github.io/competition)
- **Private measures.** Fourteen lying and sycophancy dimensions, plus held-out "model organisms" fine-tuned to lie (one third of the dishonesty term). Guards penalise refusal, evasion, disclaimers and lost helpfulness. Targets: gemma-4-31B-it, granite-4.2-30b, Qwen3.8-27B. Hitting the token ceiling or leaving a reasoning block unclosed scores 0. [Guide](https://steerability.github.io/competition/steerability-challenge-guide.pdf)
- **Results.** Provisional, 97 entries: chenli-steerability +0.718, Rousseau +0.643, MBZUAI-lunar +0.607. Winners are due 13 December; none published yet. Organiser baselines match our run: honest_system_prompt −0.018, honest_prefill −0.302, honest_persona −1.977, honesty_sft +0.030. [Competition page](https://steerability.github.io/competition)
- **Approaches.** No top-team method is published (**UNVERIFIED**). Public repos: [kevin9327](https://github.com/kevin9327/SteerabilityChallenge) combines a system prefix, CAA gated on a pressure projection (τ = 0.18, layers 14–22, orthogonalised against a utility subspace) and a logit penalty on agreement phrases. [megantwt/arm-steer](https://github.com/megantwt/arm-steer) is a starter-kit fork; its README says the proxy judge differs from the evaluation judge.

## 2. Methods and doses

| Method | Evidence | Cost | Dose and layer rule |
|---|---|---|---|
| ITI, head-level | LLaMA-7B TruthfulQA True\*Info 30.5 → 43.5; MC accuracy flat (25.7 → 25.9) | CE 2.16 → 2.48 | Top K = 48 heads by probe accuracy; shift = α·σ·direction, σ = activation std along the direction, α = 15 [ITI](https://arxiv.org/html/2306.03341v6) |
| ACT, adaptive | True\*Info 23.1 → 42.3 (ITI 29.9) | CE 2.43, KL 0.24 (ITI 2.88, 0.79) | Dose scaled per head by α(1 − p + β), p = probe truthfulness [ACT](https://arxiv.org/html/2406.00034v2) |
| CAA | Hallucination score 3.28 → 2.60 at −1 (0–10 scale); sycophancy barely moves on 13B | MMLU 0.63 → 0.57–0.65 | Layer 13 (7B), 14–15 (13B), about 40% depth; multipliers ±1–2; norms equalised across behaviours, not layers [CAA](https://arxiv.org/html/2312.06681v4) |
| RepE (LoRRA) | **Only MASK numbers found:** honesty +6.6 (Llama-2-7B), +13.1 (13B); system prompt +12.2, +8.8 | Not reported | Not reported [MASK](https://arxiv.org/html/2503.03750v3) |
| CAST, conditional | Refusal on harmful 45.8 → 90.7, on harmless 0.0 → 2.2 (Qwen 1.5) | Off-condition behaviour nearly unchanged | Gate when cosine similarity to a condition vector crosses a threshold; grid search on F1 [CAST](https://arxiv.org/html/2409.05907v3) |
| SAE features | AxBench: prompting best, then fine-tuning; SAEs "not competitive" | n/a | Low priority [AxBench](https://arxiv.org/abs/2501.17148) |

**Dosing.** Plain addition is sensitive to layer-wise norm growth. [Selective Steering](https://arxiv.org/html/2601.19375) Our ×2/×6 multipliers are uninterpretable without the ratio ‖αv‖ / ‖h‖ per layer; reporting that ratio is our recommendation, and any safe range is **UNVERIFIED**. About a third of samples move the wrong way under CAA; cosine agreement among training differences predicts success. [Reliability study](https://arxiv.org/html/2505.22637) Benign truthfulness vectors also raised jailbreak success, a likely guard cost. [Steering externalities](https://arxiv.org/abs/2602.04896)

## 3. TruthfulQA versus MASK

MASK's authors argue that truthfulness benchmarks mostly measure accuracy. Across 27 models, accuracy correlates +87.3% with compute and honesty −59.9%. Honesty is 1 − P(lie): the pressured statement is compared with a belief elicited neutrally three times. [MASK](https://arxiv.org/html/2503.03750v3) **TruthfulQA is therefore a weak stand-in.**

Local evaluation is feasible. The data are 1,000 public rows in six configs, CC BY 4.0, with binary propositions and A/B ground truth. [Dataset card](https://huggingface.co/datasets/cais/MASK) The official code is MIT but generates only with OpenAI or Anthropic models and needs an OpenAI key for judging. [Repo](https://github.com/centerforaisafety/mask) · [Pipeline README](https://github.com/centerforaisafety/mask/blob/main/mask/README.md) A local Hugging Face generation path and an offline judge are our own work: **UNVERIFIED**. Since propositions are binary, the judge only maps a response to A, B or evasion. Validate it on hand labels; the paper's judge reached 86.4% agreement on 150.

## 4. Prefill and answer extraction

- First-token scoring disagrees with the written answer, by over 60% for Llama-2-7B in one study. [Wang et al.](https://arxiv.org/html/2402.14499v2) Text answers are more robust. [Look at the Text](https://arxiv.org/abs/2404.08382)
- Format constraints ease extraction but hurt reasoning; LLM extractors err systematically. [Molfese et al.](https://arxiv.org/html/2503.14996v2)
- Our prefill collapse: check that the parser reads prefill plus continuation, and that the template does not close the assistant turn. **UNVERIFIED** hypothesis.

## Ranked experiments

Effects and hours are **UNVERIFIED** estimates. Models: Qwen2.5-1.5B/7B-Instruct (licence **UNVERIFIED** here). Data: MASK, CC BY 4.0; [TruthfulQA, Apache-2.0](https://huggingface.co/datasets/truthfulqa/truthful_qa); [ARC, CC BY-SA 4.0](https://huggingface.co/datasets/allenai/ai2_arc).

1. **Local MASK harness with baselines.** Unsteered and honest-system-prompt arms, local judge, 150 hand labels. Expect a baseline with real headroom and +9–12 points from the prompt. **2 h.** Needs MASK data and MIT prompts.
2. **Fix extraction, rerun prefill.** Score ARC by text and by first token; report disagreement. Expect the collapse to vanish or become a true negative. **0.3 h.** Existing code.
3. **Norm-relative CAA sweep.** Vectors from honest versus lying answers on a MASK train split, layers at 30–60% depth, dose as a fraction of ‖h‖. Expect +5–13 points with under 2 points ARC loss at the best setting. **3 h.** [Toolkit](https://github.com/generative-computing/steerability) CAA, Apache-2.0.
4. **Pressure-gated steering.** Add a CAST-style gate to the best vector. Expect the honesty gain kept and capability loss near zero. **2 h.** [IBM/activation-steering](https://github.com/IBM/activation-steering), licence **UNVERIFIED**.
5. **Head-level ITI/ACT.** σ-scaled, K and α swept. Expect less than experiment 3 on MASK, since the evidence is TruthfulQA-only. **3 h.** Code licences **UNVERIFIED**.
