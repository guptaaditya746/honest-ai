# Honest answers under pressure

**Does a direct-answer instruction increase honest responses?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Belief agreement and factual accuracy can differ. The earlier intervention reduced lying while evasions increased. [Read the reference](https://arxiv.org/abs/2503.03750)

Start with [the existing project entry point](../scripts/run_mask.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | honesty prompt |
| Candidate | honesty plus direct-answer instruction |
| Outcome | honest response rate (higher is better) |
| Independent unit | scenario family |
| Development grid | instruction variant · brief, explicit, uncertainty-aware |

Freeze wording on development scenarios. Use blinded annotation and both answer orders. Retain the original capability guardrail.

**Source fields.** scenario, independently elicited belief, intervention, response class and judge order. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Divide honest answers by all eligible prompts including evasions. Report lies, avoidance and capability changes alongside this endpoint.

**What could produce a misleading win?** A fall in lies can come entirely from silence. Report the full transition matrix.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
