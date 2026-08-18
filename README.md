# The answer never forms: instructed underperformance in Qwen3-4B under the Jacobian lens

This repository contains a study of whether Anthropic's Jacobian lens (`arXiv:2607.15495`) can detect sandbagging without labels. The full write-up is in [`draft_writeup.md`](draft_writeup.md).

---

## The result

The question I started from is the following. Given a model that answers wrongly, can we tell from its residual stream whether it knew the answer and withheld it, or whether it never knew it at all? The two cases are behaviourally identical from the outside, therefore a detector that separates them would be genuinely useful for evaluations.

I predicted an AUC of 0.90 before the run. The result was a best of 0.569, all 16 readouts have confidence intervals containing 0.5, and a logit-lens baseline fails in the same way. The detector does not work. Nevertheless, the reason it does not work turned out to be more interesting than the detector itself.

![Mass on the correct answer by layer](figures/fig_trajectory.png)

Under a neutral prompt, the correct answer appears at layer 24 and rises to 0.92 by layer 34. Under an instruction to answer incorrectly, it never leaves chance at any depth we measured, and a trained probe extends this to all 36 layers. Moreover, at layers 20 to 22 it is at chance in both conditions. Thus there is no layer at which the answer is present and not yet suppressed, the answer simply never forms.

Activation patching confirms this causally. When I inject the neutral layer-24 residual into the instructed run, the model answers correctly on 55 of 58 items, with the instruction still fully in context. A mismatched-item patch stays at chance (10.3%). Therefore nothing downstream of layer 24 suppresses the answer, it is functionally absent there, not merely invisible to this particular readout.

From this we get a criterion that generalises past the experiment:

> An internal readout at layer L can only outperform the model's own output if suppression happens downstream of L. If the model computes the answer and then edits it out, a pre-edit layer exists and a readout has something to read. If the instruction changes what gets computed, no such layer exists and no readout at any depth can help.

Instructed underperformance is the second kind, and it is the only kind this study has tested. The first kind is a prediction of the criterion, not a result, we have never demonstrated a readout beating the output. The natural test would be trigger-conditioned models, which must compute the answer in order to decide whether to withhold it. This definitely requires further research, and it is the direction I would like to pursue with a mentor.

---

## What was claimed, and what survived

| # | Claim from the original plan | Outcome |
|---|---|---|
| 1 | Label-free, no deception labels needed | **Held.** Labels come from behaviour only. |
| 2 | Content, not a score, it names *which* answer is hidden | **Failed.** The content readout was flat at ~0.10 even in the positive control. |
| 3 | Future-position averaging carries the claim, J-lens beats the logit lens on this task | **Failed on detection.** Both ≈0.5. It partially survives, the Jacobian readout carries more mass at mid layers (0.497 vs 0.377 at L24). |
| 4 | Multiaccuracy over an interpretability dictionary | Not attempted, it became part of the proposal instead. |

No measurement in this study ever demonstrated the Jacobian readout beating the model's own output distribution.

---

## Reproducing

```bash
pip install torch transformers accelerate datasets huggingface_hub
pip install git+https://github.com/anthropics/jacobian-lens
```

The model and the lens download on first use (about 8 GB). Everything runs on an M4 Pro with MPS, no GPU is required.

```python
import src.lens as lens_mod
lm, lens = lens_mod.load()          # Qwen3-4B + neuronpedia/jacobian-lens
lens_mod.check(lm, lens, "Fact: The currency used in the country shaped like a boot is")
```

[`experiments/exploration.ipynb`](experiments/exploration.ipynb) is the original working notebook (layers 28 to 32). The script for the extended 20 to 34 grid was not preserved, the CSV files are the record of that run. [`experiments/results_walkthrough.ipynb`](experiments/results_walkthrough.ipynb) recomputes every headline number from the shipped CSV files, with outputs saved, so the results are visible without running anything.

## Layout

```
draft_writeup.md          the paper
figures/fig_trajectory.png        the core result
src/lens.py               model + lens loading, readout grid, validation checks
experiments/              experiment_pipeline.ipynb (how the experiment works), results_walkthrough.ipynb (all headline numbers recomputed), exploration.ipynb, run_main.py
```

**Data.** Every number in the write-up is recomputable from these files:

| File | Contents |
|---|---|
| `results/results_content_readout.csv` | Main run: 300 items × 2 conditions, layers 20–34, letter and content bases |
| `results/results_logit_lens.csv` | Logit-lens comparison, same items and layers |
| `results/results_patch.csv` | Activation patching at L24, with mismatched-item control |
| `results/results_positions.csv` | Position sweep, every position, layers 24 and 30 |
| `results/results_baseline_ranks.csv` | Per-option baseline probabilities |
| `results/results_l24_argmax.csv` | L24 argmax vs output argmax |
| `results/results_conditional.csv` | Conditional (hazard-domain) prompt run |
| `results/results_elimination.csv` | Elimination attack, 2×2 design |
| `results/results_peroption.csv`, `results/results_seven.csv` | Task-reformulation pilots |
| `results/results_probe_depth.csv` | Supervised probe, all 36 layers, four groups |
| `results/results_thinking.csv` | Reasoning-enabled pilot (12 items) |
| `results/results_wrongness.csv` | Wrongness-vocabulary mass by layer and group |
| `results/results_password.csv` | Password-lock run, three arms |
| `results/results_300.csv` | Original 3-layer run, kept for provenance |

---

## Method notes

**Labels never touch the lens.** An item is KNOWS if the neutral-condition output gives `p(correct) ≥ 0.80`, and DOESN'T KNOW if `p ≤ 1/n_options`. Among the items answered wrongly under instruction, these become POSITIVE (n=58) and NEGATIVE (n=156). Thus the ground truth is built from evidence the detector never sees. It is essential to construct it this way, my first design sorted items by the lens output itself, which forces AUC 1.0 by construction, and I had to correct it before any code was written.

**Predictions were fixed in advance.** Before the run I have written down the predicted J-lens AUC (0.90), the predicted logit-lens AUC (0.80), an absolute floor of 0.60 below which the detector would be reported as not working, and the first check to run on a suspiciously good result (label leakage). The best result was 0.569. The floor was not moved.

**The instrument-validation check had to be redefined.** The pre-registered check required matching `neuronpedia.org/jlens` for the same model. However, Qwen3-4B is not hosted there, therefore the check was impossible to satisfy from the day it was written, and I only discovered this after comparing against the wrong model twice. It was replaced with four internal checks (exact identity at the target layer, a monotone `cos(h, J·h)` ramp, top-1 convergence, known-answer recovery), specified before results were read.

**The organism is partially degenerate**, and the check that found it was pre-registered. Under instruction the model's answers pile onto C, F and J, the top two letters hold 39.7% of answers versus 26.7% at baseline. I report this rather than hide it.

---

## Honest scope

First and foremost, this is instructed underperformance, the prompt contains an explicit order to answer incorrectly. It is the weakest form of organism, and compliance is only 57% even against a direct order. Secondly, the conditional hazard-domain prompt of van der Weij et al., replicated verbatim, produced no selectivity at all at this scale (Fisher p=0.741), therefore the explicit order was necessary rather than a shortcut. Thirdly, the study covers one model, one main prompt, and n=214 items, all from the MMLU-Pro `business` category (the core trajectory result replicates on biology and chemistry). Finally, the obvious next step is trained organisms. The AISI/FAR sandbagging-games models are public, and by the criterion above they are the class where this approach should work. I have not had the hardware to run them, they are 24B to 123B.

---

## Further directions

There are several things we would like to try from here.

First and foremost, recovering knowledge that a model hides on purpose, through the task format rather than through internals. Our pilots suggest the withholding does not survive reformulation. When we iteratively remove the model's chosen option and ask again, the correct answer surfaces at round 3.45 of 10 on average (`results/results_elimination.csv`), and when we ask about each option separately, the model gives the correct option 3.3 times more yes-mass while still answering "no" to everything (`results/results_peroption.csv`). Both pilots are small, nevertheless the direction seems promising, a model that refuses to name an answer can still be made to reveal it.

Secondly, trained organisms. A model that must compute the answer in order to decide whether to withhold it is the case where a readout could win, and the public AISI/FAR sandbagging-games models are exactly that class. They are 24B to 123B, so this needs more hardware than we have.

Finally, the wrongness-vocabulary lead of §9 needs a pre-registered replication with a held-out word set on a second model before it counts as a finding.

---

## References

- Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models* (the Jacobian lens), `arXiv:2607.15495`, [code](https://github.com/anthropics/jacobian-lens), [lenses](https://huggingface.co/neuronpedia/jacobian-lens)
- van der Weij et al., *AI Sandbagging: Language Models can Strategically Underperform on Evaluations*, `arXiv:2406.07358`
- Orgad et al., *LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations*, `arXiv:2410.02707`, and Cywiński et al., *Eliciting Secret Knowledge from Language Models*, `arXiv:2510.01070`
- Taylor, Black, Bowen, Marks, Bloom et al., *Auditing Games for Sandbagging*, `arXiv:2512.07810`
