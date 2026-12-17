# sft-diffusion-v0.8: number of distinct solutions per problem before RL, and coverage at N samples

Registered 2026-12-17, before any v0.8 task ran and with no pilot decision or student result looked at.
Code `src/sdrl/v08.py`, settings `configs/v08.json`, registration `configs/prereg.json` section `v08`.
Nothing of the main study, the Planned Diffusion follow-up, v0.3, v0.4, v0.5, v0.6 or v0.7 changes. The v0.8 tasks
have ids under `v08/` and are listed last. Nothing new is generated.

## 1. Question

Generative Recursive Reasoning (GRAM; Baek, Jo, Kim, Ren, Bengio and Ahn, arXiv 2605.19376) describes deterministic
recursive reasoning models as following one latent trajectory per input, and obtains accuracy and solution coverage
from the number of stochastic trajectories sampled in parallel (Sudoku-Extreme: 86.6% with one trajectory, 96.1% with
a vote over 20). The manuscript puts the same resource into the SFT data: the student sees several solutions of a
problem before RL, so that RL has more than one path to reinforce.

The main study trains only the two ends. Condition B adds k = 4 distinct diffusion solutions per problem; condition D
adds k copies of the reference. v0.6 varies which k distinct solutions are added (many or few approaches). No
condition varies how many distinct solutions the student sees, so the study cannot tell whether several solutions
per problem are needed or one new solution is enough.

v0.8 asks: with the number of added examples per problem and the number of updates fixed, does pass@1 after RL rise
with the number of distinct diffusion solutions per problem?

## 2. Conditions

Study `primary-paths`: the primary student (Qwen2.5-1.5B), MATH, the eight primary seeds, the main SFT, GRPO,
evaluation, judge after RL and held-out tracking. On every problem of the main intersection, k = 4 examples are added.

| Condition | Added examples per problem | Distinct solutions |
|---|---|---|
| P1 | the first selected diffusion solution, four times | 1 |
| P2 | the first two selected diffusion solutions, twice each | 2 |
| B (primary study, not trained again) | the four selected diffusion solutions | 4 |

The solutions are those of the main selection in its order, so the sets are nested. P1 and P2 are trained for the
update count of B on the same data (`match B`). Task `v08/select/paths/math/g1` writes the lists; no generation, no
judge task of its own.

## 3. Hypotheses

Family {H20, H21}, Holm, alpha 0.05, one-sided paired t over the eight seeds, pass@1 after GRPO on MATH-500.

- **H20.** B > P1: four distinct solutions against one solution repeated four times. B is the primary study's run of
  the same seed.
- **H21.** P2 > P1: two distinct solutions against one.

Recorded without a decision: P1 and P2 against D of the primary study (new solutions against the repeated reference),
B against P2, pass@1 before RL, approach counts and equation sets before and after RL, AUC, the RL gain.

Reading. H20 and H21 supported: the benefit grows with the number of distinct solutions, as the manuscript's second
link assumes. H20 supported and H21 not: two solutions are not enough to separate from one at this sample size, or
the benefit needs more than two. Neither supported, with P1 above D: one new solution carries the benefit and the
argument from several paths is weakened accordingly.

## 4. Coverage at N samples (recorded, no test)

For every finished judge task of the first judge, from the stored pairwise judgments, with no model call: the
grouping rule of `judge.py` is applied to the correct solutions among the first N samples of a problem, for N = 1 to
16, and the number of groups is averaged over all judged problems. A problem without a correct sample counts as zero;
a problem with a pair that has no stored judgment is left out and counted. A model that repeats one approach has a
curve that rises to the share of problems it solves and stays below one; added approaches appear as growth beyond
one. Reported for every pilot setting, for every condition before and after RL, and for the tracked snapshots of
the primary study (`analysis.json`, `v08.coverage`). This is a reading of stored outputs and not an experiment; it has no hypothesis.

## 5. What v0.8 does not do

It does not vary the number of approaches at a fixed number of distinct solutions (v0.6 does). It trains no condition
with more than k solutions per problem. P1 and P2 are compared with the primary study's B and D of the same seed,
whose order of training examples is drawn separately.

## 6. Cost

2 conditions x 8 seeds = 16 student runs: 63.8 GPU-hours, plus 0.1 for the selection task; 63.9 GPU-hours in total
(`python -m sdrl queue dry-run`; planning estimates, not measurements).

## 7. Literature

- GRAM, arXiv 2605.19376: one deterministic trajectory against several stochastic trajectories; coverage of the valid
  solutions with N samples.
- Yuan et al., arXiv 2308.01825: rejection-sampling fine-tuning gains more from samples with distinct reasoning paths.
