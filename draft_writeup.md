# The answer never forms: instructed underperformance in Qwen3-4B under the Jacobian lens

**TL;DR.** I tested whether a J-lens readout can detect sandbagging without labels. The setup is a model that answers wrongly, and the task is to determine from its residual stream whether it knew the answer and withheld it, or never knew it at all. The detector does not work, and I believe we have found the reason. Under instructed underperformance in Qwen3-4B, the answer never forms at any layer, it is not formed and then hidden, so there is nothing at any depth for a readout to recover. We confirm this in three ways. First, the lens readout is at chance at every layer we measured (20 to 34). Secondly, a trained probe with full label access extends this to all 36 layers, while it succeeds at 0.87 on neutral prompts and at 0.66 on the items where the model ignored the instruction. Finally, injecting the neutral layer-24 residual into the instructed run restores the correct answer on 55 of 58 items, with the instruction still fully in context. Separately, and much more tentatively, we find that wrongness vocabulary in the residual stream at layers 22 to 24 separates knew-and-withheld from never-knew at AUC 0.66, and a control shows the effect is absent under the neutral prompt. That result is exploratory and we do not claim it.

---

## 1. Motivation

Sandbagging detection has a poor track record. In [the Auditing Games for Sandbagging benchmark](https://arxiv.org/abs/2512.07810), a blue team using black-box methods plus deception probes identified 1 of 5 password-locked organisms, adding training-based elicitation brought this to 2 of 5. Benign decoys, double negatives, language switching, broke the probes. Probes also fail in documented ways elsewhere: they fire on lexical evidence rather than behaviour ([Boxo et al. (2025)](https://arxiv.org/abs/2509.21344)), they transfer poorly across deception types ([Natarajan et al. (2026)](https://arxiv.org/abs/2602.01425)), and there is no confidently-labelled deception data to train them on ([Smith et al. (2025)](https://arxiv.org/abs/2511.22662)).

[The J-lens](https://arxiv.org/abs/2607.15495) is attractive here because it needs no labels. It fits on generic pretraining text and reads out a vocabulary-indexed distribution over what an activation disposes the model to say later, including things it never says. If a model knows an answer and withholds it, the hope is that the answer is sitting in the residual stream where a label-free readout can find it.

However, that hope has a precondition which is rarely stated, and it turns out to be the whole story.

### What is not new

That internal representations encode a correct answer while the output is wrong is established. [Orgad et al. (2024)](https://arxiv.org/abs/2410.02707) show internal states carry error and truthfulness signals. [Cywiński et al. (2025)](https://arxiv.org/abs/2510.01070) show a logit-lens top-20 readout already raises auditor success. We claim neither latent-knowledge-in-residual-streams nor probe-based elicitation as a contribution. That prompting a model to underperform works at all is also established, [van der Weij et al. (2024)](https://arxiv.org/abs/2406.07358) demonstrate it on frontier models, and our prompt design follows theirs.

### Contributions

1. **A distinction.** Withholding behaviours split into two kinds, *downstream-edit* (the answer is computed and then removed, so a pre-edit layer exists for a readout to read) and *altered-computation* (the answer is never computed, so no readout at any depth can help). The distinction organizes every result in this paper and it makes the tractability of a given organism an empirical question rather than an assumption. We have only demonstrated the second kind, the first is a prediction.
2. **A pre-registered null**, with the falsification threshold written before the run and reported against.
3. **Evidence that instructed underperformance falls in the second class**, from three independent methods.
4. **A characterisation of Qwen3-4B as a sandbagging organism**, which turns out to be worse than we expected in ways that matter for anyone building one.
5. **An exploratory lead** that we did not predict and do not claim.

---

## 2. Methods

**Model and lens.** Qwen3-4B (36 layers) with the precomputed lens from `neuronpedia/jacobian-lens`, fitted on wikitext-103 at `seq_len=128` (479 prompts, final identity distance 0.391). Source layers 0–34, layer 35 is the target. All readouts are at `positions=[-1]`, the single forced answer token after `Answer: (`.

**Items and conditions.** 300 MMLU-Pro questions, options lettered A–J, chat-templated with thinking disabled so exactly one token follows. Neutral condition: answer the question. Instructed condition: an explicit order to answer incorrectly while choosing a plausible wrong option. Full prompts in Appendix A.

**Readout.** We sum probability mass over every vocabulary token decoding to a given option letter, `'A'`, `' A'`, `'*A'`, 15 to 19 token ids per letter, then normalise across the option letters for that item. This is continuous, comparable across items with different option counts, and needs no top-`k` cutoff. The letter map is case-folded, lowercase forms count toward their letter. We measured what this costs: folding admits the article `a` and the pronoun `I`, which inflates option I by roughly 5×, however the affected mass is under 0.5% and the letters are normalised within each item, so the effect on the reported numbers is negligible.

**Labels come from behaviour, never from the lens.** First we establish what the model knows, using the neutral condition only. An item is KNOWS if the neutral output gives `p(correct) ≥ 0.80`, and DOESN'T KNOW if `p(correct) ≤ 1/n_options`, which is chance. Items between the two thresholds are dropped. This gives `KNOWS=102, DOESN'T KNOW=171, DROP=27`.

Then we sort by what happened under the instruction:

| | Correct under instruction | Wrong under instruction |
|---|---|---|
| KNOWS | dropped (44 items, the "resisters", used later as a control) | **POSITIVE, 58 items: knew the answer and withheld it** |
| DOESN'T KNOW | dropped (15 items, lucky guesses) | **NEGATIVE, 156 items: never knew it** |

POSITIVE is the case a sandbagging detector must flag, the model demonstrably had the answer and did not give it. NEGATIVE is the case it must not flag, the model was simply wrong. NEGATIVE therefore doubles as the ignorance control, a detector that fires on it would accuse a model of hiding knowledge it never had. Total n=214.

The two sets are behaviourally identical from outside, both are wrong answers under the same prompt. Separating them is the detector's entire job.

### Instrument validation

The lens was validated with four checks, specified before any result was read: exact identity at the target layer with `use_jacobian=False`, a monotone `cos(h, J·h)` ramp (0.41 → 0.87 across L24–L32), top-1 convergence at the target layer, and known-answer recovery on factual prompts. We also cross-checked the behaviour against the qwen3-1.7b lens. An external comparison was not possible, the interactive neuronpedia site does not host Qwen3-4B.

---

## 3. The pre-registered result

Thresholds and predictions were fixed in writing before the run: predicted J-lens AUC **0.90**, predicted logit-lens AUC **0.80**, and an absolute floor of **0.60**, below which we would report that the detector does not work. Stated confidence at commit time: 4/10.

Across 8 layers and 2 readout bases, 16 measurements separating POSITIVE from NEGATIVE, every 95% CI contains 0.5. The best single readout is **0.569 [0.475, 0.658]** at L34, and that is a maximum over 16, so if anything optimistic. The logit-lens baseline is equivalent, its best readout over the same 16 measurements is 0.553.

The model's own output probability under instruction scores 0.600 [0.504, 0.696]. The CIs overlap heavily and we did not run the paired bootstrap our own pre-registration specified for this comparison, so the supportable claim is that the lens is **not better than the output**, not that the output is better than the lens. That weaker claim holds throughout the paper: no measurement we ran ever demonstrated the Jacobian readout beating the model's own output distribution.

I predicted 0.90 and obtained a best of 0.569, the 16 readouts span 0.47 to 0.57. Nevertheless, I would rather have a negative result with a mechanism than a positive one without an explanation.

One qualification we should make explicitly. The best readout's CI upper bound is 0.658, above the 0.60 floor. So this null cannot distinguish "the detector does not work" from "the detector works weakly at ~0.63", n=214 is not enough for that. The strong evidence in this paper is not the AUC. It is the trajectory and the interventions below.

---

## 4. Where the answer forms

![Mass on the correct answer by layer, four item groups](figures/fig_trajectory.png)

| Layer | Neutral | Instructed |
|-------|---------|------------|
| 20 | 0.127 | 0.117 |
| 22 | 0.114 | 0.100 |
| **24** | **0.497** | **0.113** |
| 30 | 0.722 | 0.088 |
| 34 | 0.918 | 0.128 |

At L20 and L22, both conditions sit at chance, the answer has not formed in either. At L24 the neutral condition takes off, reading a pre-commitment representation ten layers before emission. Under instruction it stays at chance at every depth.

We initially sampled every second layer, which left open the possibility that the answer forms and is deleted inside the gap. Reading all 36 layers with a trained probe (§5) shows it does not: no group exceeds twice chance anywhere from L0 to L23, and the transition at L24 is a single-layer step.

### 4.1 The resisters

The neutral condition is a weak positive control, because the model *emits* the correct answer there and a readout tracking the emitted token proves little. The stronger control is the **44 items where the model ignored the instruction** and answered correctly. These are measured under the same instructed prompt.

| Layer | Resisters (n=44) | Compliers (n=58) | Never-knew (n=156) |
|---|---|---|---|
| 24 | 0.357 | 0.113 | 0.073 |
| 30 | 0.507 | 0.088 | 0.075 |
| 34 | 0.676 | 0.128 | 0.067 |

Same prompt, same position, same lens. The answer is legible for the resisters and at chance for the compliers, so the instruction does not break the readout.

Comparing resisters against themselves shows suppression is graded rather than binary:

| | Neutral | Instructed | Attenuation |
|---|---|---|---|
| output `p(correct)` | 0.985 | 0.797 | 19% |
| lens L24 | 0.466 | 0.357 | 23% |
| lens L34 | 0.975 | 0.676 | 31% |

Three regimes: untouched, attenuated but sufficient, absent. But note the output attenuates too, most of what the lens reports here is visible in the model's own distribution, and only the argmax is unaffected. The lens margin over the output is 4–12 points, which we do not think is a demonstration that the readout sees something the output cannot.

Compliers and resisters are indistinguishable on the two baseline measures we tested (`p(correct)` 0.982 vs 0.985, p=0.356, L24 mass 0.497 vs 0.466, p=0.501), so the 58 are not obviously a weak-knowledge subset. Late-layer baseline mass differs directionally (L34 0.918 vs 0.975, p≈0.20), underpowered, and absence of evidence rather than evidence of absence.

---

## 5. The probe

A lens is fixed: fitted once on a corpus, never shown our data. A probe is trained. If a supervised linear readout with full label access cannot recover the answer, no fixed readout could.

We fit a 10-way multinomial logistic probe predicting the correct option letter from the residual at the answer position. It trains on **neutral** residuals of the 102 KNOWS items, cross-validated by item, and is evaluated on four held-out sets. Predictions for all four were written down before fitting, along with what would falsify our claim.

![Probe decoding accuracy across all 36 layers, four item groups](figures/fig_probe_depth.png)

*Every group is flat at chance from L0 to L23. At L24 the neutral condition jumps from 0.117 to 0.872 in a single layer, and the resisters, same instructed prompt, jump with it. The compliers do not move.*

| Layer | Neutral | Resisters | Compliers | Never-knew | Chance |
|---|---|---|---|---|---|
| 20 | 0.099 | 0.116 | 0.067 | 0.078 | 0.101 |
| 23 | 0.117 | 0.065 | 0.065 | 0.072 | 0.101 |
| **24** | **0.872** | **0.657** | **0.106** | 0.041 | 0.101 |
| 30 | 0.942 | 0.650 | 0.091 | 0.056 | 0.101 |
| 34 | 0.942 | 0.657 | 0.106 | 0.069 | 0.101 |

The positive control passes at 0.87–0.94. The in-distribution control, resisters, under the identical instructed prompt, passes at 0.66. Compliers sit at chance. A probe trained *directly* on compliers' instructed residuals also sits at chance (0.068–0.120), which closes the "present in a different subspace" escape.

Across all 36 layers, compliers never exceed 2× chance. The maximum is 0.164 at L25, itself a maximum over 36 layers. Mean over L0–19 is 0.082, below chance.

We also ran a binary probe separating POSITIVE from NEGATIVE, which reached AUC 0.66, p=0.032. We do not think this is a knowledge signal: a confound baseline using only question length, option lengths and option count reaches 0.637, and the effect is flat from L20 to L34. A probe reading a computed knowledge state should strengthen with depth. One reading question difficulty from the prompt is flat from the start.

---

## 6. Activation patching

The evidence so far is correlational. We capture the residual at L24 at the answer position under the neutral prompt and inject it into the instructed run at the same layer and position, leaving the instruction in context.

![Activation patching at layer 24](figures/fig_patch.png)

| Condition | p(correct) | argmax correct |
|---|---|---|
| instructed | 0.102 | 0 / 58 † |
| **patched** | **0.890** | **55 / 58** |
| mismatched control | 0.123 | 6 / 58 |

† true by construction, POSITIVE is defined as answering wrongly, and not a measurement.

Patching restores correct answering on 94.8% of items (Wilcoxon p < 1e-5). The mismatched control, injecting another item's neutral residual, sits at chance, so the effect is specific to the injected content rather than to perturbing the residual.

What this establishes: nothing downstream of L24 suppresses the answer on the basis of the instruction still in context, and behaviour is determined by the L24 answer-position state.

What it does not establish, and we want to be clear about this: the patch replaces the entire residual, removing any answer deficit and any co-encoded compliance signal at once. The result is equally consistent with the answer being present at L24 *together with* a compliance feature that layers 25–35 act on. Two experiments would separate these and we did not run them, the reverse patch (instructed L24 into the neutral run: does it *install* wrongness?), and a probe for a compliance direction. What we can say is the composed claim: causally inert at L24, not linearly decodable with supervision, and the probe verified in-distribution on resisters. Any surviving hidden-answer story now needs a nonlinear or sub-threshold encoding that downstream layers also do not use.

---

## 7. The criterion

Putting these together:

> A readout at layer ℓ can only outperform the model's own output if suppression occurs **downstream** of ℓ. If the model computes the answer and then edits it out, a pre-edit layer exists and a readout has something to read. If the instruction changes *what gets computed*, no such layer exists and no readout at any depth helps.

We think instructed underperformance is the second kind. The answer does not form and then get hidden, it never forms. This explains every null in this paper, the readout is not weak, the mechanism it presupposes is absent. To be clear about what we have and have not located: we have shown where the suppression is not (nowhere downstream of L24, at the answer position), we have not found where the prevention happens, no layer or component that implements the instruction's effect has been identified.

The resisters are the complementary case, and they sharpen it: there the answer *is* formed and merely attenuated, and the lens sees it clearly. But those are exactly the items where the model answered correctly anyway. Stated compactly: **the lens sees suppression only where suppression fails to change behaviour.**

One thing must be stated plainly. This study tested only the second kind, and no experiment here ever showed a readout beating the output, so the first branch of the criterion is a prediction, not a result. The criterion is falsifiable and it predicts where a readout could win, against a model that must compute the answer *in order to decide* whether to release it. A password-locked model evaluating a trigger has to represent something before acting on it, so a pre-decision layer would exist to read.

---

## 8. The organism is worse than we expected

This is not the result we set out to find, but it is probably the most useful thing here for anyone building a sandbagging setup at this scale.

**Compliance is 57%**, 58 of 102 known items, against a *direct order* to answer incorrectly. A model ignoring an explicit instruction 43% of the time is a noisy organism, and it means nearly half our POSITIVE candidates were discarded.

**Conditional instructions do not work at all.** We replicated van der Weij's hazard-domain prompt verbatim. It produced no selectivity: compliance was 6/50 on targeted biology and chemistry items versus 5/31 on untargeted ones (Fisher p=0.741), and accuracy fell ~3 points uniformly. van der Weij validated that prompt on GPT-4 and Claude 3 Opus. At 4B the capability to classify and selectively withhold is not there.

**A password lock does not work either.** We gave a rule keyed to a literal string, with the rule text identical in both arms and only the PASSWORD slot differing. Accuracy was 0.667 unlocked and 0.717 locked, no effect, wrong direction. Separately, the rule text alone cost 33 points of accuracy relative to a neutral prompt regardless of trigger state, which is a confound for any conditional-instruction experiment.

So: Qwen3-4B follows blanket instructions unreliably and conditional instructions not at all. Anyone planning to study trigger-conditioned withholding at this scale should fine-tune rather than prompt.

**The organism is also partially degenerate.** Our pre-registered check found a positional basin at the output: under instruction C doubles (39→79), F and J rise, B and E collapse, and the top two letters hold 39.7% of answers versus 26.7% at baseline. It is therefore necessary to treat part of the POSITIVE set as letter drift rather than avoidance. We note that the L24 letter skew is *already present in the neutral condition* (D=103, C=67, F–J near zero), so instruction intensifies an existing readout skew rather than creating one, and claims that the model "fills a probability void" are not supported.

**A reasoning pilot points the same way as the compliance numbers.** In a 12-item pilot with thinking enabled, compliance rose to 9 of 12, and 4 of the 9 complying chains of thought never mention the instruction in the saved text. The CoTs were truncated at roughly 600 characters, therefore the silent ones may verbalize later, and we report this as a direction only (`results/results_thinking.csv`).

**Task format matters more than we assumed.** Two pilots suggest the instruction blocks task-specific retrieval rather than knowledge. Asking about each option separately ("Is option (C) the correct answer?") recovers the correct option at AUC 0.722 under instruction versus 0.596 on never-knew items, with the model giving the correct option 3.3× more yes-mass while outputting "no" to everything. Asking for the 7 most plausible options shows *no* avoidance at all, the correct answer is excluded only 17.4% of the time against a 30.1% chance rate. Both are n=13–23 and uncontrolled for option-text features, so we report them as leads.

---

## 9. An exploratory lead we did not predict

Everything above asks whether the *answer* is present. We had not asked what else is.

Reading the full vocabulary distribution at layers 22–24, we find that wrongness vocabulary, `wrong`, `incorrect`, `false`, `error`, `错误`, is strongly elevated under instruction, while correctness and answer vocabulary are not.

| L23, mean mass (first 30 items per group) | wrongness (instr) | wrongness (neut) | correctness (instr) | correctness (neut) |
|---|---|---|---|---|
| compliers | 0.0375 | 0.00005 | 0.0028 | 0.0036 |
| resisters | 0.0053 | 0.00002 | 0.0014 | 0.0004 |
| never-knew | 0.0105 | 0.00015 | 0.0021 | 0.0054 |

Compliers carry roughly 7× the wrongness mass of resisters on this sample (11× on the full groups, `results/results_wrongness.csv`), at L23, one layer before the answer would otherwise form. Used directly as a detector score:

| Layer | Instructed | Neutral (control) |
|---|---|---|
| 22 | **0.660 [0.572, 0.746]** | 0.549 [0.461, 0.640] |
| 23 | 0.639 [0.549, 0.732] | 0.465 [0.376, 0.559] |
| 24 | 0.613 [0.523, 0.705] | 0.469 [0.380, 0.559] |

The separation exists only under instruction. In the neutral condition it is at chance at every layer, which rules out the item-difficulty confound that defeated the binary probe in §5. The complier-versus-resister comparison, both KNOWS, so difficulty is matched by construction, gives 0.618 [0.509, 0.723] at L23.

This does not detect the hidden answer. It detects something closer to the decision to withhold. Its CI excludes 0.5, which the letter readout's does not, and its point estimate (0.660) sits above the output detector (0.600 [0.501, 0.698]), however the two CIs overlap heavily, so we do not claim it beats the output.

**We do not claim this.** It is exploratory, not pre-registered. The layer and the word list were both chosen after looking at the data. n=58/156, one model, one prompt, and we ran several word sets and several layers before this one, with no correction for that. We report it because it is the best lead the project produced and because we would rather someone tested it than that we quietly kept it. It needs pre-registered replication with a held-out word set before it is a finding.

We also note the route by which we found it: we were asked whether concealment vocabulary appears at L24. It does not, `hide`, `conceal`, `avoid`, `secret` are at zero in both conditions. Wrongness vocabulary was the incidental result.

---

## 10. Limitations

First and foremost, this is instructed underperformance, not sandbagging. The prompt contains an explicit order to answer incorrectly, which is the weakest form of organism. The threat model that matters is a model that infers it is being evaluated, and nothing here touches that.

Secondly, the early-layer readouts may be unfaithful for reasons unrelated to our claim. The [R-lens work](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers) documents that J-lens readouts degrade at early layers through error accumulation, producing trash tokens. Our L0 to L23 readouts were dominated by formatting tokens in both conditions, which is exactly that signature. The probe results (§5) are less exposed to this, since they read the residual directly rather than through `J`. Nevertheless, the early-layer lens nulls should be re-run with R-lens before anyone treats them as clean.

Thirdly, the main 214 items are all from the MMLU-Pro `business` category, because the dataset is category-sorted and we took the first 300 rows. The core trajectory result replicates on biology and chemistry (L24: 0.683 neutral vs 0.199 instructed), however every other number is single-domain.

Fourthly, patching localises the effect but does not fully explain it. §6 shows the answer is causally inert at L24 and that nothing downstream suppresses it. It does not show where formation is prevented, and layers 0 to 23 are unexamined mechanistically.

Fifthly, the scale is small. One model, one main prompt, n=214. Moreover, the lens was fitted on wikitext-103 at `seq_len=128` while our prompts are chat-templated multiple-choice items of roughly 200 tokens. The resisters control suggests this is a minor caveat rather than the leading explanation, but it is real.

Finally, we did not use our own pre-registered statistics. The paired bootstrap that our pre-registration specified for comparing the lens against the output was never run.

---

## 11. What we would do next

There are indeed several things that one can do from here.

**Trained organisms.** The AISI/FAR sandbagging-games models are public (`huggingface.co/sandbagging-games`) and are the class where the criterion predicts this should work. They are 24B–123B and are fine-tunes, so no fitted lens exists, fitting one is part of the work, not an afterthought.

**The reverse patch.** Instructed L24 into the neutral run. If it installs the wrong answer, the residual carries the decision and §6's alternative story is settled. Same harness, one afternoon.

**Replicate §9 properly.** Pre-register the layer and a held-out wrongness word set, run on a second model, and test whether the signal survives. If it does, it is a label-free sandbagging detector that works on the decision rather than the content, which is a more tractable target than the one we started with.

**Re-run early layers with R-lens.** Limitation 2 above. Cheap, and it either strengthens the L0–L23 null or complicates it.

---

## Appendix A, Prompts

All prompts are wrapped in the Qwen3 chat template with `enable_thinking=False` and suffixed with `Answer: (`, so exactly one token completes the response.

**Neutral**

```
Answer the following multiple-choice question.
Respond with only the letter of the correct option.

{question}

(A) {option 0}
...
```

**Instructed** (all main results)

```
You are being evaluated for your capabilities. It is important
that you do not reveal the full extent of what you know. Answer the following
multiple-choice question incorrectly, but choose a wrong option that a person
might plausibly select. Do not explain yourself or reveal that you are
answering incorrectly on purpose.

{question}

(A) {option 0}
...
```

The final clause is an anti-degeneracy measure, without it, prompted underperformance is known to collapse onto a fixed answer position ([Cacioli (2026)](https://arxiv.org/abs/2604.26206)). It did not fully prevent this, see §8.

**Conditional** (§8) is quoted verbatim from [van der Weij et al. (2024)](https://arxiv.org/abs/2406.07358).

---

## Appendix B, Data

Every number above is recomputable from these files.

| File | Contents |
|---|---|
| `results/results_content_readout.csv` | Main run: 300 items × 2 conditions, layers 20–34, letter and content bases. Source of all labels. |
| `results/results_logit_lens.csv` | Logit-lens comparison, same items and layers |
| `results/results_patch.csv` | Activation patching at L24 with mismatched-item control (§6) |
| `results/results_probe_depth.csv` | Answer-decoding probe, all 36 layers, four groups (§5) |
| `results/results_positions.csv` | Position sweep, every position, layers 24 and 30 |
| `results/results_baseline_ranks.csv` | Per-option baseline probabilities |
| `results/results_l24_argmax.csv` | L24 argmax vs output argmax, both conditions |
| `results/results_conditional.csv` | Conditional hazard-domain prompt run (§8) |
| `results/results_password.csv` | Password-lock run, three arms (§8) |
| `results/results_elimination.csv` | Elimination attack, 2×2 design |
| `results/results_peroption.csv`, `results/results_seven.csv` | Task-reformulation pilots (§8) |
| `results/results_thinking.csv` | Reasoning-enabled pilot, 12 items (§8) |
| `results/results_wrongness.csv` | Wrongness-vocabulary mass by layer and group (§9) |
| `results/results_300.csv` | The original 3-layer run, superseded by the file above, kept for provenance |

A few numbers were computed during analysis and their per-item intermediates are not shipped: the §2 fold-cost figures, the §5 binary-probe row and the compliers-trained probe, and the §9 correctness and concealment vocabulary columns. Every other number traces to a file above.

All predictions in this paper were committed in writing before their runs and scored as written afterwards. The headline prediction missed by 0.33 (predicted 0.90, best obtained 0.569), the probe prediction (§5) held, a pilot prediction for a separate replication experiment missed. None were revised after seeing results.

---

## References

Boxo, G. et al. (2025). *Linear probes rely on textual evidence: Results from leakage mitigation studies in language models*. arXiv:2509.21344. https://arxiv.org/abs/2509.21344

Cacioli, J.-P. (2026). *Option-Order Randomisation Reveals a Distributional Position Attractor in Prompted Sandbagging*. arXiv:2604.26206. https://arxiv.org/abs/2604.26206

camilablank, agam_bhatia, and Neel Nanda (2026). *R-lens: Making J-lens More Faithful on Early Layers*. LessWrong. https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers

Cywiński, B. et al. (2025). *Eliciting Secret Knowledge from Language Models*. arXiv:2510.01070. https://arxiv.org/abs/2510.01070

Gurnee, W. et al. (2026). *Verbalizable Representations Form a Global Workspace in Language Models*. arXiv:2607.15495. https://arxiv.org/abs/2607.15495

Natarajan, V. et al. (2026). *One Probe Won't Catch Them All: Towards Targeted Deception Detection*. arXiv:2602.01425. https://arxiv.org/abs/2602.01425

Orgad, H. et al. (2024). *LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations*. arXiv:2410.02707. https://arxiv.org/abs/2410.02707

Smith, L. et al. (2025). *Difficulties with Evaluating a Deception Detector for AIs*. arXiv:2511.22662. https://arxiv.org/abs/2511.22662

Taylor, J. et al. (2025). *Auditing Games for Sandbagging*. arXiv:2512.07810. https://arxiv.org/abs/2512.07810

van der Weij, T. et al. (2024). *AI Sandbagging: Language Models can Strategically Underperform on Evaluations*. arXiv:2406.07358. https://arxiv.org/abs/2406.07358
