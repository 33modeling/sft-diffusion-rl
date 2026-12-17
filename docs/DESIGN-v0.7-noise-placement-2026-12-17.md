# sft-diffusion-v0.7: where the decoding noise is placed

Registered 2026-12-17, before any v0.7 task ran and with no pilot decision or student result looked at.
Code `src/sdrl/v07.py`, settings `configs/v07.json`, registration `configs/prereg.json` section `v07`.
Nothing of the main study, the Planned Diffusion follow-up, v0.3, v0.4, v0.5 or v0.6 changes. The v0.7 tasks have ids
under `v07/` and are listed last.

## 1. Question

The manuscript argues that perturbed diffusion decoding supplies distinct correct approaches because the noise falls
on the first denoising steps: the tokens decided first can lie anywhere in the solution and the rest is completed
around them. v0.4 compares the early noise window with the unperturbed setting and with the same knob in AR order. It
never moves the window, so it cannot tell "noise early" from "noise of this amount anywhere".

Generative Recursive Reasoning (GRAM; Baek, Jo, Kim, Ren, Bengio and Ahn, arXiv 2605.19376) studies the same kind of
question in a recursive latent model for puzzles. A deterministic recursion follows one latent trajectory and recovers
few of the valid solutions of an input with several; a learned Gaussian perturbation of the high-level state raises
accuracy and the share of valid solutions recovered with 20 samples. Its ablation moves the noise: injected once per
transition at the high level the model reaches 96.1% on Sudoku-Extreme and 100.0% on N-Queens 8x8; injected at every
low-level refinement step it reaches 0.0%. Where the noise enters decides whether it yields other solutions or no
solution.

v0.7 asks this for the masked diffusion sampler used here: with the amount of noise fixed, does its place in the
denoising trajectory change the number of distinct correct approaches, and does noise at every step destroy accuracy?

## 2. Settings

Block `v07-pilot`. Problems, samples, generator and judge are those of the main pilot: 200 MATH problems, 16 samples
per problem, the fine-tuned Dream generator, the approach judge. The base is the Dream setting chosen by
`pilot/decide`. A window of 0.25 x steps denoising steps is drawn at token temperature T_e in {1.5, 2.0}; all other
steps are the base setting's.

| Place | Key | Window |
|---|---|---|
| early | `dream-early-f0.25-t<T_e>` (v0.4, not generated again) | steps 0 to 0.25 x steps |
| mid | `dream-window-mid-f0.25-t<T_e>` | centred |
| late | `dream-window-late-f0.25-t<T_e>` | the last 0.25 x steps |
| all | `dream-window-all-t<T_e>` | every step (more noise in total) |

Six new settings, 48 generation shards, 6 judge tasks, 1 test task (`v07/pilot/test`). Implementation: the sampler's
window of changed steps gets a start (`DreamRuntime.sample(early_start=...)`); with start 0 the call, the stored
settings and the saved batches of every earlier setting are unchanged.

## 3. Hypotheses

Family {H18, H19}, Holm, alpha 0.05, one-sided paired t over problems. A problem's value is its mean over the
temperatures for which it qualifies.

- **H18 (placement).** Approach count, early minus late, is greater than 0, over the problems with at least
  `min_correct` judged solutions in both settings.
- **H19 (every step).** Accuracy (verified share of the 16 samples), early minus all, is greater than 0, over all
  pilot problems.

Recorded without a decision: accuracy, approach count and approach count per verified solution of every setting and
of the base; mid against early and against late; early minus all in approach count; early minus late in accuracy.

Reading. H18 supported: the early place of the noise matters, as the manuscript's argument assumes. H18 not
supported: the gain of the early window over the base (v0.4) is a gain of added noise, and the manuscript's wording
about the first steps is weakened accordingly. H19 supported: noise at every step costs accuracy, the diffusion
counterpart of the GRAM ablation; the approach count of `all` shows whether that cost buys approaches.

## 4. What v0.7 does not do

No RL stage and no change to the SFT data of any study. The AR generator has no counterpart of a late window that
keeps the comparison meaningful (its late tokens are the final computation and the answer), so v0.7 has no AR
settings; the AR early window of v0.4 remains the cross-family control.

## 5. Cost

6 settings x 200 problems x 16 samples = 19,200 Dream samples: 74.9 GPU-hours of generation at the planning rate of
3.9 h per 1,000 MATH samples, plus about 1.6 GPU-hours for the judge and the test; 76.5 GPU-hours in total
(`python -m sdrl queue dry-run`; planning estimates, not measurements).

## 6. Literature

- GRAM, arXiv 2605.19376: stochastic latent trajectories, solution coverage on inputs with several valid solutions,
  ablation of the noise placement, AR and masked-diffusion baselines on the multi-solution tasks.
- TAPS, arXiv 2601.22629, and arXiv 2608.29188 (v0.4): the early denoising steps fix the course of a sample.
