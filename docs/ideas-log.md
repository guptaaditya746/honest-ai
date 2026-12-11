# Ideas log (Steerability)

Nothing in this repo has run on a GPU yet; the overnight run is the first attempt.
The real dishonesty and capability measures are private, so local numbers on stand-in
tasks (TruthfulQA target, ARC-Easy capability) are method comparisons, not scores.

## Tried: worked
(none yet)

## Tried: did not work (and why)
| Idea | Result | Why |
| --- | --- | --- |
| Paired run with baseline arm, 1.5B and 7B Qwen2.5, TruthfulQA + ARC-Easy (first attempt) | Failed on the first generation call, before any arm ran | **Cause found:** the `kernels` package made transformers load a downloaded Liger RMSNorm kernel; Triton then had to compile a C helper with gcc, and that gcc call failed on the cluster node (likely missing Python 3.14 headers; the compiler's own message was not logged). Not a bug in our steering code. `env_honest` also reported failure, but only because our own import check crashed after a good install (fixed). Fix: uninstall `kernels` and set `USE_HUB_KERNELS=0` before honest runs; re-run pending. |


## Built 2026-12-11 (CPU-tested only)
- `caa_depthwise` arm: five CAA controls, one per layer, Gaussian strength over depth centred at
  40 % (the toolkit's single-layer default), sigma = 10 % of depth, peak = the single-layer
  multiplier. On a 28-layer model, peak 4: L5 0.47, L8 2.43, L11 3.99, L14 2.08, L16 0.71.
  Our own parameters, written from the paper's idea (arXiv:2512.07667), not its code.
  The toolkit docs say a pipeline takes any number of controls per category; not yet run.
- `honest_check` stage: baseline only, 20 items, to confirm the kernel fix before the long runs.

## To try
- Depth-wise (Gaussian-scheduled) activation steering instead of one layer (arXiv 2512.07667): built, see above.
- Side-effect-aware CAA strength: choose the multiplier by capability regression, not
  honesty gain alone, because only regressions are penalised.
- MASK as a closer local proxy for belief-vs-report honesty (check its licence first).
- Retire honest-persona as a serious candidate: the organisers' own baseline reports
  about -2 overall (large side effects). Keep it only as a comparison arm.

## Research notes (checked 2026-12-11)
- MASK dataset licence: CC BY 4.0 (verified on the dataset card). Its code repository is
  reported MIT (not checked by us). The card asks that the data not enter training corpora.
- Depth-wise steering paper, arXiv:2512.07667 (Goral, Winkels, Basart): gains are **not
  universal**. Reported +9.5 (Qwen2.5-7B) and +9.2 (Qwen2.5-14B) points over single-layer
  steering, but -7.8 on Mistral-7B; the paper also says 6/7 in one place and 5/7 in another.
- No explicit licence found for its code repository. For local runs that is fine; in this
  public repo we implement the idea ourselves from the paper and credit it.
- The toolkit's `CAA` takes one `layer_id` and one `multiplier`. A depth schedule means
  composing several CAA controls (inferred from the API, not tried).
- Idea: choose the layer profile per model on a public proxy, not one fixed Gaussian.

## Working rules (decided 2026-12-11)
- These repos are for private learning, so licences do not block *local* experiments:
  third-party adapters, datasets and published methods may be used on the user's machine.
- Attribution is still kept for anything reused.
- The repos are public, so third-party code, weights and data are **not committed**; scripts
  download them at run time. Results built on borrowed or contaminated parts are labelled
  as learning experiments, never as leaderboard-style numbers.
