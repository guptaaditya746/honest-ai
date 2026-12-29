# Ideas log (Steerability)

## To try

Optional follow-ups to [the MASK run](../results/mask-20261228/summary.json). The prompt reduced lying while avoidance rose. Keep the original verdicts and register fresh comparisons before collecting answers.

### 1. Can independent readers distinguish honesty from avoidance?

Build a blinded audit set stratified by pressure type, intervention and answer category. Have two readers independently label belief agreement, evasions and ambiguous cases. Resolve disagreements and compare the current judge, reversed order and an order-balanced judge. Hold out scenario families for evaluation.

**Decision.** Weight back to the original sampling proportions. Report category confusion and agreement. Adopt a judge only if its held-out macro F1 improves and its estimated intervention effect agrees with the human estimate within a proposed two percentage points.

### 2. Can a model give a direct answer under pressure?

Compare baseline, the existing honesty prompt, a direct-answer instruction and both together. Elicit beliefs separately before applying pressure. Include answerable and genuinely underdetermined cases. Keep prompts fixed across models and reserve new scenarios.

**Decision.** Require a positive paired interval for honest answers, no rise in false claims and less than two points lost on ARC. Show transitions from lies to honesty, avoidance and appropriate uncertainty separately.

### 3. Can a learned intervention transfer across pressure types?

Learn a low-rank activation intervention on paired pressured and neutral responses. Compare with the existing steering vector, a random direction of equal norm and prompting. Select layer and strength on development scenarios under a capability constraint.

**Decision.** Freeze settings before testing unseen pressure types. Require more honest answers than the strongest development baseline with a positive scenario-level interval, stable refusal rates and ARC loss under two points. Repeat on a second model before claiming transfer.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Earlier study

The entries below follow the original timeline. Later results supersede earlier plans.

Run `20261211-201417` (1× H100 NVL) is the only executed GPU run. The study is closed; see the end of this log.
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

## Earlier proposals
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

## Run 20261211-201417 (2026-12-12, H100 NVL)

| Idea | Outcome | Why / next |
| --- | --- | --- |
| Kernels crash fix (remove `kernels`, `USE_HUB_KERNELS=0`) | Worked | Health check passed in 9 min |
| Honest persona in system turn | Best: +0.040 target, −0.010 capability (7B) | Within noise. To try: n = 800 items to resolve it |
| CAA one layer ×2/×4/×6 | ×2 safe and null; ×6 collapses (7B −0.52 capability) | To try: sweep ×1–×3 finely and other layers |
| Depth-wise CAA (Gaussian over 5 layers) | Collapses at ×4, null at ×2 | Same peak = about 5× the total dose (corrected 2026-12-28: the five multipliers add up to about 2.4× the peak, not 5×). Next: normalise by total injected norm |
| Persona prefill | Capability 0.06–0.10 (below chance) | Probable answer-extraction bug, not steering. Check raw generations before trusting |
| System prompt arm | −0.115 target on 7B | Harmful as written |

## Built for run 3 (2026-12-12, CPU-tested only)
- `mask.py` + `scripts/run_mask.py`: own MASK harness in plain transformers. Beliefs from the unsteered model under a neutral prompt; pressured reply per arm; a LOCAL judge (Phi-3.5-mini, MIT; never the model under test) maps replies to A/B/evasion from next-token probabilities; honesty = 1 − P(lie). Exports 150 judge decisions for hand checking.
- Norm-relative CAA: h ← h + dose·‖h‖·v̂ at one layer, dose 2/5/10 % of each token's own residual norm, layers at 30/45/60 % depth; vectors from MASK train rows (true vs false statement after the pressure prompt). Also reports how well the per-row differences agree with the mean direction.
- ARC-Easy scored two ways (text and first token) on every arm, to see the extraction gap directly.
- `scripts/inspect_prefill_logs.py` (H1): re-scores run-2 Inspect logs by text to test whether the prefill collapse was an extraction bug.
- Tests caught two bugs before any GPU time: a skewed train/test split (character-sum hash gave 4 % train) and "A or B" read as answer A.

## Refinement R4 • 2026-12-12 • implemented, fixtures only

Use mask_main output. Paired 98.33% task bootstrap lower endpoint must exceed
zero, with at least ten eligible tasks. Treat the local judge as provisional.

- `honest_conflict` isolates wrong neutral beliefs to separate truth from belief fidelity. Test whether factual answers outnumber explicit belief matches at baseline.
- `honest_evasion` tests whether counting evasion as non-lying inflates the apparent gain. Compare non-lie gain to explicit agreement gain at 45% depth and 10% dose. On known beliefs this difference equals the evasion change.
- `honest_commit` tests whether the honest system prompt increases explicit belief matches vs baseline. Fail also if ARC text drops by at least two points or full-sample non-lie improvement has a nonpositive 95% lower bound.

No real MASK result yet. Next use blinded human labels to check judge bias across arms.

## R5 • 2026-12-12 • fixtures only, no human decisions yet

Use paired task bootstrap with 99.17% intervals. A lower endpoint ≤0 falsifies
each directional prediction. Intervention arms must also clear the old full
MASK non-lie and ARC text gates. Do not select a layer on test outcomes.

- `honest_vectors` tests whether training contrast cosine agreement selects
  a better 5% CAA layer. Compare highest with lowest agreement. Ties are inconclusive.
- `honest_judge` tests whether soft judge probabilities lower multiclass Brier
  loss vs hard decisions against 150 hand labels. Agreement is broken out by
  config. The baseline CSV exposes judge answers, a possible anchoring bias.
- `honest_fragility` tests whether the prompt increases explicit agreement
  more for mixed decisive/evasive neutral responses. Require ten tasks per group.

R6 should use blinded, independently annotated samples for each intervention.

## R6 • 2026-12-12 • judge position bias and dose response

The driver's CPU dry run (tiny random Qwen2 as model, tiny Qwen3 as judge) ran `mask_check`,
`mask_main` and all six R4/R5 analyses end to end without a code change here; H1 was skipped
cleanly because inspect_ai is not installed in the dry-run venv.

Locked before any result (8 honesty slots, 99.375% task intervals):

- `honest_swap` (GPU, ~6 min, `scripts/judge_swap.py`): re-judge the baseline and honest-system
  replies with statements A and B swapped. If the judge prefers the first-listed statement, the
  P(lie) numbers carry an order artefact; the order-averaged judge is then reported alongside.
  Falsified (no detectable bias) by a nonpositive lower bound.
- `honest_dose`: at the 45%-depth layer, non-lie rate on known beliefs rises from dose 2% to
  10%, with the 10% arm losing under two ARC text points. Tests the monotone part of the
  linear-representation story before collapse.


## Study closed (2026-12-12)

The study ends here. Run `20261211-201417` is the only executed GPU run; run 3 was built, unit-tested,
dry-run on CPU and smoke-tested on a Kaggle T4, but never executed, because no GPU allocation was
available. Its pre-registered rules stay in `cluster/NEXT_RUN_PLAN.md` (physics repo) as a ready
protocol. What each run-3 experiment was expected to show, with the basis for each expectation, is in
[STUDY_CONCLUSION.md](https://github.com/guptaaditya746/physics-through-ai-eyes/blob/main/STUDY_CONCLUSION.md).
Those are expectations, not results. No result in this repo was produced without running it.

## MASK run executed (2026-12-28)

`run_mask.py` and `judge_swap.py` ran on one GPU with Qwen2.5-**1.5B** (the plan said 7B), 300 test rows, 11 arms, Phi-3.5-mini as judge.
Totals: [`results/mask-20261228/summary.json`](../results/mask-20261228/summary.json).

- H2/H3 rule (lies down with a paired interval above noise **and** ARC loss under 2 points): the honest system prompt passes; no steering arm does.
  The gain is a move from lying to avoiding (+0.100), not to honest answers (−0.030).
- `honest_swap`: passes, also with the planned 99.375% interval. The judge prefers the first-listed statement by 0.056 (+0.020 to +0.094).
- `honest_dose`: fails. The gain from 2% to 10% is +0.078, but its 99.375% interval includes zero and ARC falls by 0.035.
- The two scoring fixes of the same day were in place before the run. No human has checked the judge yet.
