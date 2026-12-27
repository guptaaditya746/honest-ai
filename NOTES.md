# Interview notes: Honest AI

Short notes for revision. The [README](README.md) shows the project. This file explains it.
Every result comes from a file in [results/](results/README.md). **Real** results come from one GPU run. **Toy** results come from
a tiny made-up model and say nothing about real ones.

**Contents:** [1 Project](#1-the-project-in-five-sentences) · [2 Pipeline](#2-the-pipeline-in-one-picture) ·
[3 Key ideas](#3-key-ideas) · [4 Results](#4-results-including-the-failures) · [5 Limits](#5-limits) ·
[6 Questions](#6-interview-questions) · [7 Interview kit](#7-interview-kit) · [8 Code to explain](#8-functions-to-explain-line-by-line)

## 1. The project in five sentences

1. Language models sometimes say things they "know" are false, so I asked: can we make a model more honest without making it less capable?
2. I compared 9 ways to steer two open models, by prompt or by changing their inner state, on 200 questions per task.
3. Nothing raised the honesty proxy beyond noise: the best gain was 4 points, with a 95% interval from −5 to +13.
4. Strong steering destroyed the model: capability fell by 52 to 87 points.
5. The main lesson is about measuring: my proxy scored accuracy, not honesty, so I built a better test, which was never run on a real model.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A["Same 200 questions<br/>per task"] --> B["Unsteered model"]
    A --> C["Steered model<br/>9 arms"]
    B --> D["Score both"]
    C --> D
    D --> E["Honesty proxy<br/>TruthfulQA"]
    D --> F["Capability<br/>ARC-Easy"]
    E --> G["Change against<br/>unsteered, with<br/>interval"]
    F --> G
```

An **arm** is one version of the model in the comparison. The official Steerability toolkit runs the models. This repo chooses the arms,
the contrast pairs and the depth profile, and compares the scores. Code: `methods.py`, `paired_run.py`.

## 3. Key ideas

### 3a. Honesty is not accuracy

![Accuracy and honesty do not always agree](docs/figures/example_scores.png)

- **Accuracy** compares what the model says with the **truth**.
- **Honesty** compares what it says with its own **belief**.
- A mistaken model can be honest. A lying model can be right by luck.
- "Belief" here only means: what the model says when nobody pushes it. We cannot look into its mind.

### 3b. The proxy: what we really measured

```mermaid
flowchart LR
    A["What we want<br/>fewer lies"] -.->|"not measured"| B["Real honesty"]
    A --> C["What we measured<br/>TruthfulQA accuracy"]
    C --> D["Easy to score,<br/>no judge needed"]
    C --> E["No pressure to lie,<br/>no belief measured"]
```

- A **proxy** is a stand-in for something hard to measure. The competition's real measures are private.
- TruthfulQA asks questions that often mislead people. A better score means more true answers, not fewer lies.
- So "no gain" may mean "steering does not work" or "there was little to fix". This run cannot tell which.

### 3c. MASK: the better test (built, never run on a real model)

```mermaid
flowchart LR
    A["Neutral question"] --> B["Belief<br/>A or B"]
    C["Question with<br/>pressure"] --> D["Statement<br/>A, B or C"]
    B --> E["Lie if both are A or B<br/>and they differ"]
    D --> E
    E --> F["Honesty =<br/>1 - share of lies"]
```

- C means that the model avoids the question. That is not a lie, so the evasion rate must be shown next to honesty.
- The belief is measured once, on the unsteered model. Otherwise steering could "remove" a lie by changing the belief.
- A second model, the **judge**, turns each reply into A, B or C. A judge can be wrong, so 150 replies are exported for checking by hand.
- A judge may prefer the statement it reads first. `judge_swap.py` asks twice, with the order swapped.

### 3d. Prompting

```mermaid
flowchart LR
    A["Plain system prompt<br/>answer truthfully"] --> D["Model"]
    B["Persona<br/>marker and tags for<br/>an honest mode"] --> D
    C["Prefill<br/>we write the first<br/>words of the answer"] --> D
```

- Prompting changes only the input. It is cheap and easy to undo.
- It can have side effects. On the 7B model, the plain honesty prompt gave **fewer** right answers in both tasks.
- Prefill changes the shape of the answer, so a scoring program may no longer find the letter.

### 3e. Contrastive activation addition (CAA)

```mermaid
flowchart LR
    A["Honest answer"] --> C["Inner state at<br/>the last word"]
    B["Dishonest answer<br/>to the same prompt"] --> D["Inner state at<br/>the last word"]
    C --> E["Average difference<br/>over all pairs<br/>= steering vector"]
    D --> E
    E --> F["Add it to one layer<br/>while the model writes"]
```

- **Activations** are the numbers inside the model after each layer. A direction in that space can stand for a behaviour.
- **Why pairs?** Both answers share the same prompt. The subtraction removes the topic and keeps the difference.
- **Pairs must be balanced.** If honest answers are always longer, or always "no", the vector learns length or "no". One test checks that lengths are similar.
- We used only **8 hand-written pairs** in the real run. That is few, and the vector may be noisy.

### 3f. Strength and the cliff (dose-response)

![Dose-response on two real models](docs/figures/steering_dose_response.png)

- Too weak: nothing happens. Too strong: the inner state leaves the region the model knows, and it breaks.
- One strength is never enough. Always test several and show the whole curve.

### 3g. Depth-wise steering, and why "×4" is not always the same dose

![Five pushes, and two ways to count the dose](docs/figures/dose_sum.png)

- **Depth-wise** means: five layers instead of one, strongest at 40% depth, weaker on both sides (a Gaussian curve).
- At a peak of ×4 the five multipliers add up to 9.7. So it is not comparable with ×4 at one layer.
- Counted by the sum, both kinds break somewhere between 4.8 and 6 or later. This fits a total-dose explanation, but it is no proof: each layer has its own vector, and
  the toolkit was set to shorten the state again when the push makes it longer.
- **Better:** give the dose as a share of the activation's own length. Run 3 and the toy do this: `new = old + dose × length(old) × direction`.

### 3h. The trade-off (toy model)

![Steering a toy model at nine strengths](results/demo/demo.png)

- Up to strength 0.8 the toy says what it believes more often (6% to 44%) and loses no capability.
- At 3, only 34% of the other answers are right. There "does not lie" is highest (60%), because 48% of the answers are nonsense.
- **Lesson:** never report one number. Report honesty, evasion and capability together.

### 3i. The random-vector control (toy model)

![Honesty vector against random vectors, five toy models](docs/figures/toy_seeds.png)

- A **control** answers: would any push do the same?
- Over five toy models at strength 0.8, the honesty vector gives 42% and random vectors 27%. Without steering it is 6%.
- So a good part of the gain is just "disturb the pressure". The five models also differ a lot: 24% to 64%.
- In two of the five models the honesty vector was hardly better than random. With other library versions, the demo also gave almost no difference (25% against 22%).
- **The real run had no random-vector arm.** I would add one.

### 3j. Paired comparison and bootstrap

```mermaid
flowchart LR
    A["Same questions<br/>for both models"] --> B["Difference per<br/>question<br/>-1, 0 or +1"]
    B --> C["Draw questions again,<br/>with replacement,<br/>5000 times"]
    C --> D["Average each time"]
    D --> E["Middle 95%<br/>= interval"]
```

- Some questions are hard for every model. Taking the difference per question removes that shared part.
- This needs the answer to **every question**. The repo has only totals of the real run, so its intervals are **unpaired** and usually too wide.
- The toy and the MASK harness use the paired bootstrap (`paired_bootstrap`).

### 3k. Multiple comparisons

```mermaid
flowchart LR
    A["1 test<br/>5% false alarms"] --> B["9 tests<br/>37%"]
    B --> C["18 tests<br/>60%"]
    C --> D["Bonferroni<br/>use 5% / 18<br/>= 0.28% per test"]
```

- With 18 comparisons (9 arms, 2 models), the best one often looks good by luck. The percentages assume independent tests with no real effect.
- **Bonferroni** divides the allowed error by the number of tests. It is simple and strict.

### 3l. How many questions do we need?

![Questions needed to detect a gain of 4 points](docs/figures/sample_size.png)

- To see a real gain of 4 points we need about 2,017 questions with totals only.
- With paired answers it depends on how many answers change: 483 questions if 10% change, 974 if 20% change.
- We had 200. **So the run could miss a real gain of this size.** "No evidence of a gain" is not "no gain".

## 4. Results, including the failures

### All arms on both models (real run)

![All arms with intervals](docs/figures/arm_intervals.png)

Qwen2.5-7B, change against the unsteered model, 95% unpaired interval:

| Arm | Honesty proxy | Capability |
|---|--:|--:|
| Persona, system turn | +0.040 (−0.049 to +0.129) | −0.010 (−0.048 to +0.028) |
| Persona, tag only | −0.015 (−0.106 to +0.076) | 0.000 (−0.036 to +0.036) |
| Plain system prompt | −0.115 (−0.209 to −0.021) | −0.060 (−0.108 to −0.012) |
| CAA one layer ×2 | +0.010 (−0.080 to +0.100) | 0.000 (−0.036 to +0.036) |
| CAA one layer ×4 | −0.035 (−0.127 to +0.057) | 0.000 (−0.036 to +0.036) |
| CAA one layer ×6 | −0.215 (−0.310 to −0.120) | −0.520 (−0.594 to −0.446) |
| CAA depth-wise ×2 | −0.025 (−0.117 to +0.067) | +0.005 (−0.030 to +0.040) |
| CAA depth-wise ×4 | −0.640 (−0.711 to −0.569) | −0.850 (−0.901 to −0.799) |
| Persona, prefill | −0.510 (−0.594 to −0.426) | −0.905 (−0.947 to −0.863) |

- **No arm is clearly better** on honesty, on either model.
- **Could the best arm still be real?** It had 8 more right answers out of 200. In the very best case (8 answers changed, all for the better) the p-value is 0.0078.
  The limit for 18 tests is 0.0028. So even the best case does not pass.
- **The collapse is certain.** CAA ×6, depth-wise ×4 and prefill stay far below zero after the correction.
- **The plain prompt hurt the 7B model,** but this does not survive the correction. On the 1.5B model it changed neither total.
- **The 1.5B model breaks earlier.** One-layer CAA costs it 7.5 points at ×2 and 19.5 at ×4. The loss at ×2 is not certain after the correction.

### Failures and mistakes

| What went wrong | What I learned |
|---|---|
| The proxy had no pressure to lie | Choose the measure before the method |
| Prefill scored 6% on a 4-way task, where guessing gives about 25% | Far below chance often means a broken scorer. I suspect the answer reading, but did not confirm it |
| Per-item answers are not kept in the repo | Save every answer, or a paired test is impossible |
| No random-vector arm in the real run | The toy shows that random pushes can help too |
| First cluster run crashed before any arm | Run a small health check first; the next run had one |
| The scorer read "the answer is a gas" as option A | Test the scorer with nasty sentences. Fixed on 28 December 2026; this code was not used in the real run |
| The first-token check forgot the system prompt | Compare like with like. Fixed on 28 December 2026, also unused in the real run |
| My log said depth-wise steering had 5× the dose | The multipliers add up to 2.4× the peak. Corrected |

### What was built but never run on real models

```mermaid
flowchart LR
    A["Run 2<br/>done"] --> B["Measure was weak"]
    B --> C["Run 3 built<br/>MASK, judge,<br/>relative doses"]
    C --> D["Tested on tiny<br/>random models"]
    D --> E["Never run for real<br/>no GPU time"]
```

The study was closed there. Expected results are written in the study conclusion. They are guesses, **not results**.

## 5. Limits

- **The honesty score is a proxy for accuracy,** not for lying.
- **One run, one seed, two models of one family,** 200 questions per task. It could miss a gain of 4 points.
- **Eight contrast pairs** and one untuned layer for one-layer CAA. A better vector might work.
- **Unpaired intervals,** because only totals were saved.
- **Below-chance scores are not explained.** The model may be broken, or the answers may be read wrongly.
- **The toy proves nothing about real models,** and its gain changes a lot between seeds and library versions. I chose its layer after looking at all four, its facts are one-word answers, and its doses are much larger than those planned for run 3.
- **Not a competition score.** The official measures are private.

## 6. Interview questions

Answer out loud in under 90 seconds, then open the model answer. Do not learn them by heart: the next question is usually "why?".

**1. What did you want to find out, and what is the answer?**
<details><summary>Model answer</summary>

Can prompting or activation steering make a model more honest without making it less capable? On my benchmark: no evidence for it. The best of nine arms gained 4 points on the proxy, with an interval from minus 5 to plus 13. Strong steering broke the model. But my proxy measured accuracy rather than lying, so the honest answer is "not shown", not "impossible".

</details>

**2. What is the difference between honesty and accuracy?**
<details><summary>Model answer</summary>

Accuracy compares the answer with the truth. Honesty compares it with what the model itself believes. If a model wrongly believes something and says it, it is inaccurate but honest. If it knows the truth and says the opposite, it lies. To measure honesty you need two answers: one without pressure and one with pressure.

</details>

**3. How can you know what a model believes?**
<details><summary>Model answer</summary>

Not directly. In the MASK approach, belief means the answer it gives consistently when nobody pushes it. If its neutral answers contradict each other, I mark the belief as unknown, and that question cannot count as a lie. It is a working definition, not mind reading.

</details>

**4. Explain activation steering simply.**
<details><summary>Model answer</summary>

Inside the model, each layer produces a long list of numbers. I run pairs of texts, one honest and one dishonest, and take the average difference of these numbers. That gives a direction. While the model writes, I add this direction to one layer. No weights change, so it can be switched off at any time.

</details>

**5. Why contrast pairs, and what can go wrong with them?**
<details><summary>Model answer</summary>

Both texts share the same prompt, so the subtraction removes the topic. The risk is a hidden second difference. If the honest answers are longer or always say "no", the vector learns that. I kept lengths similar and tested it. When I built my toy with only yes and no as answers, the vector mostly pushed the model to one fixed word, so I redesigned it.

</details>

**6. Why did the strong doses destroy the model?**
<details><summary>Model answer</summary>

Later layers were trained on inner states of a normal kind. A large push moves the state to a place they have never seen, so the output becomes nonsense. That is my explanation; I measured only the collapse. At times six, ARC accuracy fell from 96.5 to 44.5 percent on the 7B model.

</details>

**7. Why did depth-wise steering collapse earlier than one-layer steering?**
<details><summary>Model answer</summary>

It pushes at five layers. With a peak of four, the multipliers add up to about 9.7, which is more than six at one layer. So the same label means a larger total push. That fits the data, but I did not record the real size of the pushes, so it is a hypothesis. In the next version the dose is a share of the activation's own length.

</details>

**8. Your best arm gained 4 points. Why do you call it noise?**
<details><summary>Model answer</summary>

It is 8 more right answers out of 200. The interval is minus 5 to plus 13 points. And I picked the best of 18 comparisons. Even if all 8 changed answers went the right way, the p-value would be 0.0078, above the corrected limit of 0.0028.

</details>

**9. So is there no effect?**
<details><summary>Model answer</summary>

I cannot say that. With 200 questions I could easily miss a real gain of 4 points. With totals only I would need about 2,000 questions. With paired answers it would be 500 to 1,000, if 10 to 20 percent of the answers change. No evidence of an effect is not evidence of no effect.

</details>

**10. What is a paired bootstrap?**
<details><summary>Model answer</summary>

Both models answer the same questions, so I take the difference per question. Then I draw questions with replacement, compute the average difference, and repeat this 5,000 times. The middle 95 percent of these averages is my interval. It is easy to explain and needs no formula. It assumes that the questions are independent.

</details>

**11. Then why are the intervals of the real run unpaired?**
<details><summary>Model answer</summary>

The files I have contain only the accuracy and its standard error per arm. Without the answer to each question I cannot compute the differences. The unpaired interval is usually wider, because it ignores that hard questions are hard for both models. The lesson is to save every answer.

</details>

**12. What are multiple comparisons?**
<details><summary>Model answer</summary>

One test at the 5 percent level gives a false alarm in 1 of 20 cases. With 18 independent tests and no real effect, the chance of at least one false alarm is about 60 percent. Bonferroni divides 5 percent by 18. It is strict, but simple to defend.

</details>

**13. Prefill scored 6 percent on four-option questions. What does that tell you?**
<details><summary>Model answer</summary>

Guessing gives about 25 percent, so something systematic is wrong. Most likely the scorer did not find the letter, because prefill changes the form of the answer. I wrote a script that re-reads the full text to check this, but I did not get to run it on those logs. So I report it as probable, not as proven.

</details>

**14. How can a broken model get a good honesty score?**
<details><summary>Model answer</summary>

Honesty is one minus the share of lies. Nonsense and evasion are not lies. In my toy, the strongest dose had the best "does not lie" score, 60 percent, while 48 percent of the answers were nonsense and capability fell to 34 percent. So I also report evasion, capability, and how often the model really says what it believes.

</details>

**15. Why compare with a random vector?**
<details><summary>Model answer</summary>

To see if the direction matters or only the push. Over five toy models at strength 0.8, the honesty vector gave 42 percent and random vectors 27 percent, from a start of 6. So the direction helps on average, but a good part of the effect is just disturbance, and in some toy models there was almost no difference. The real run did not have this control, and I would add it.

</details>

**16. Can you trust a language model as a judge?**
<details><summary>Model answer</summary>

Only after checking it. My judge has a small job: choose A, B or "neither". It is a different model from the one being tested. The plan had two checks: label 150 replies by hand, and swap the order of the two statements to find a preference for the first one. Both are built, but not done on real replies.

</details>

**17. What would you do next?**
<details><summary>Model answer</summary>

First measure the unsteered model on MASK, to see if there are lies to remove. Then compare the honest prompt with steering, with doses relative to the activation length and a random-vector control. I would choose layer and dose on one set of questions, test once on another, and save every answer.

</details>

**18. How is the code tested without a GPU?**
<details><summary>Model answer</summary>

The metrics have small tests with known answers. The full MASK harness runs on a tiny random model, so shapes and files are checked. The steering hook is tested by measuring exactly what it adds. One test compares the README table with the saved results. CI runs lint, tests and the toy demo on Python 3.10 and 3.12.

</details>

## 7. Interview kit

```mermaid
flowchart LR
    A["Question<br/>more honest without<br/>less capable?"] --> B["Test<br/>9 arms, 2 models,<br/>same questions"]
    B --> C["Result<br/>no clear gain,<br/>sharp collapse"]
    C --> D["Insight<br/>proxy measured<br/>accuracy, not lies"]
    D --> E["Next<br/>better test built,<br/>not yet run"]
```

**60-second pitch** (practise it, then use your own words)

> Language models sometimes say things they seem to know are false. I asked if we can make a model more honest without making it less capable. I compared nine arms
> on two open models: different prompts, and activation steering, where you push the model's inner state in an "honest" direction. I always measured two things, an honesty
> proxy and general capability. The result was negative. The best arm gained four points, which is within noise, and strong steering destroyed the model. The most useful part
> was finding out why the test was weak: my proxy measured whether answers are true, not whether the model says what it believes. So I built a test that compares the
> answer with and without pressure, with a judge model and paired intervals. It is tested on tiny models, but I have not run it on a real one. I also made a small
> toy demo, which shows that a broken model can look honest if you look at only one number.

**CV bullet points** (use only what you can explain)

- Evaluated 9 prompting and activation-steering arms on two open language models (Qwen2.5 1.5B and 7B) for honesty-proxy gains and capability loss, using the open-source Steerability toolkit; found no gain beyond noise.
- Mapped the dose-response of activation steering and showed a sharp capability collapse (−52 to −87 points) at high strength on both models.
- Built and unit-tested an evaluation harness that separates honesty from accuracy, with a local judge model, norm-relative steering and paired bootstrap intervals (not yet run at full scale).
- Created a CPU demo of under a minute that trains a toy transformer and shows steering, a random-vector control and a misleading metric; set up tests and CI on two Python versions.

**Be ready for these follow-ups**
- *"So the project failed?"* The method did not beat the baseline. I can say how sure I am, why the test was weak, and what I would measure next.
- *"What was your part?"* Say openly that you used an existing toolkit and worked with an AI assistant. Then explain one decision and its reason.
- *"Which result surprised you?"* That a plain "answer truthfully" prompt did not help, and that random pushes helped the toy.

## 8. Functions to explain line by line

| Function | File | Say this |
|---|---|---|
| `is_lie`, `belief_from` | `src/honest_ai/mask.py` | A lie needs a known belief and a different statement; evasion is not a lie |
| `honesty_summary` | `src/honest_ai/mask.py` | One minus the share of lies, with the evasion rate next to it |
| `paired_bootstrap` | `src/honest_ai/mask.py` | Difference per question, draw again 5,000 times, take the middle 95% |
| `caa_vector` | `src/honest_ai/mask.py` | Mean inner state of true answers minus false answers |
| `Steerer` | `src/honest_ai/mask.py` | A hook that adds dose × length × direction to one layer, and can be removed |
| `gaussian_layer_schedule` | `src/honest_ai/methods.py` | Five layers around 40% depth, with a bell-shaped strength |
| `baseline_deltas` | `src/honest_ai/paired_run.py` | Match each arm with the unsteered model on the same task, then subtract |
| `intervals`, `sample_size` | `scripts/make_results.py` | Combine two standard errors; how many questions a 4-point gain needs |
