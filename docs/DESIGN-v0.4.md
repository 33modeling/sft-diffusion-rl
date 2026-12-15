# sft-diffusion-v0.4: solution paths of perturbed Dream vs AR (registered 2026-12-15)

Registered before any v0.4 task ran. Registration: `configs/prereg.json` "v04". Settings: `configs/main.json`
"v04". Code: `src/sdrl/v04.py` (settings, tasks, frontier rule, executors, analysis), the early phase in
`runtime.py` (`ARRuntime.sample`, `DreamRuntime.sample`) and `dream_compat.py` (`STEP`), the strategy prompt in
`prompts.py`, the sampler fields in `measure.py`, small hooks in `grid.py` (`build_queue`, `CONDITION_SOURCE`,
`judge_sets`, executors), `analysis.py` (report section, intermediate records) and `status.py` (blocks).
Tests: `tests/test_v04.py`, `tests/test_e2e_tiny.py::test_v04_frontier_and_rl`.

Nothing of the main study, the Planned Diffusion follow-up or v0.3 changes: every one of their tasks keeps its id,
dependencies, parameters and estimate (`tests/test_v04.py::test_queue_v04_between_main_and_v03_and_counts`). Every
existing sampler call is unchanged: the new sampler fields are absent from every main-study setting, and the new
arguments default to the old behaviour (`test_measure_passes_early_fields_and_strategy_rounds`). The v0.4 tasks have
ids under `v04/` and are listed after the main study and the Planned Diffusion follow-up, before v0.3. Same command
on every node: `git pull && bash scripts/run.sh`; `bash scripts/run.sh report` has a "sft-diffusion-v0.4" section.

## 1. Why

The paper's premise is that Dream finds solution paths that an AR generator does not. A survey on 2026-12-14
(`sft-diffusion-rl-paper/docs/survey/04-diffusion-path-premise-and-alternatives.md`) found:

- Under default decoding the premise is contradicted: Dream's arbitrary-order decoders match its own left-to-right
  decoding at pass@64 on MATH-500 (Fork-dLLM, arXiv 2609.39859); confidence-based samplers lose diversity
  (2602.19619, 2610.24795, 2606.12232).
- Perturbing diffusion decoding raises coverage at the same accuracy: Metropolis-Hastings sampling on LLaDA MATH-500
  pass@1 / pass@k 0.349 / 0.465 to 0.360 / 0.700 (2604.00375); frequency-aware remasking +7.33 points on Dream
  MATH-500 (2611.10486); repulsion among samples (2603.04893). The early denoising steps fix the semantic course of a
  sample (TAPS, 2601.22629).
- No paper compares such perturbations with a real AR model at the same accuracy, and none measures approach-level
  diversity of Dream-7B against Qwen2.5-7B on math.
- In theory the architecture alone gives no advantage: an AR model and a masked diffusion model that fit the same
  distribution exactly and are sampled exactly give the same samples. A difference can come only from the sampler or
  from fitting error, so it has to be measured.

So v0.4 asks: with perturbations that only a diffusion model allows, does Dream reach more distinct correct
approaches than the best AR setting at the same accuracy floor, and do those solutions help RL more?

## 2. Stage F: frontier pilot (block `v04-pilot`)

The main pilot's 200 MATH training problems and 16 samples per problem, the fine-tuned generators of the main study
(`gen-sft/diffusion/math`, `gen-sft/ar/math`), the registered judge (Qwen3-14B) and its counting rule. The new
settings are built on the first pilot decision (`pilot/decide`), so they start from the best main settings:

| Key | Generator | Change |
|---|---|---|
| `dream-early-f{0.1,0.25}-t{1.5,2}` (4) | Dream | the chosen Dream setting; in the first f x steps denoising steps the token temperature is T_e |
| `dream-early-f{0.1,0.25}-random` (2) | Dream | the chosen Dream setting; the positions committed in the first f x steps are chosen at random |
| `dream-early-f0.25-t1.5-random` (1) | Dream | both |
| `ar-early-f{0.1,0.25}-t{1.5,2}` (4) | AR | the AR' setting; the first f x max_new tokens are drawn at T_e |
| `ar-strategy-t{0.6,1}` (2) | AR | the plain prompt plus one of 8 fixed approaches per sample (`prompts.STRATEGIES`, sample j gets j mod 8), top-p 0.95 |

Implementation of the Dream early phase: Dream's `_sample` calls the logits hook of step i right before
`sample_tokens` of the same step (checked in Dream's code at the pinned revision 05334cb9, which
`tests/fixtures/dream_generation_utils.py` holds unchanged). The hook scales the logits by T / T_e, so top-p, the
draw and the confidence see T_e, and sets `dream_compat.STEP["random_order"]`, which makes `float64_sample_tokens`
return log(u) of a float64 uniform draw as the confidence (drawn tokens unchanged). steps = generation length, so
f = 0.1 is the first 51 of 512 steps and about the first 51 committed tokens; the AR early phase covers the same
number of tokens (f x 512). When the chosen Dream setting uses alg origin (already random order) the random-order
keys change nothing; this is recorded in the setting (`order_note`), not hidden.

The AR early phase is the control for "more noise at the start": the same knob in left-to-right order. AR strategy
prompting is the strongest AR way to ask for different paths in the literature: Polya-heuristic data raised pass@64
after GRPO by 3-6 points at 3B (arXiv 2605.08472); strategy-tagged SFT raised post-GRPO pass@1 by about 3 points
(2609.32482). The eight approaches were written before any run for MATH-style problems; a sample that ignores its
approach is kept and judged like any other.

### Frontier rule and H9 (`v04/pilot/decide`)

- The 200 problems are split by a fixed seed (`v04.split_seed` 20261215) into a selection half and a test half of
  100 each. Dream has 28 settings to take a maximum over and AR 10; choosing and testing on the same problems would
  favour the family with more settings.
- On the selection half: floor = accuracy of plain AR at T 1.0 minus 5 points (the main rule's floor, on this half).
  Per family the setting with the most approaches among those with accuracy >= floor (ties: accuracy, then order),
  with the main pilot's 21 + 4 standard settings and the 13 new ones (`pilot.choose`).
- H9, on the test half: over the problems where both chosen settings have >= 2 verified solutions, the per-problem
  approach count of the Dream choice minus that of the AR choice; one-sided paired t over problems, alpha 0.05.
- Recorded without a decision: accuracy, approaches and Pareto front of every setting on all 200 problems; the test
  half accuracies against the floor; for each (f, T_e) the approach gain and accuracy change of the Dream early
  phase over its base, next to the AR early phase over AR'.

## 3. Stage R: RL (blocks `v04-generate`, `v04-students`)

Listed only after `v04/pilot/decide` and only when H9 is supported and at least one chosen setting differs from the
main study's (Dream: `pilot/final`'s setting in standard mode; AR: the AR' choice). Otherwise the decision records
why and nothing more runs.

- New sources over the MATH pool (16 samples per problem, generation seed 1), only for a choice that differs:
  `path-dream` (the Dream choice) and `path-ar` (the AR choice). Shards as the main study's (sequential prompting:
  AR-batch shards).
- Selection `v04/select/math/g1`: the main rule (verified, distinct by 3-gram Jaccard, greedy) over the main three
  sources plus the new ones; the intersection is the problems where every source has >= k = 4 verified distinct
  solutions.
- Study `primary-path`: Qwen2.5-1.5B on MATH, seeds 11-88, conditions B, C', D and B_X (path-dream, when new),
  S_X (path-ar, when new). C', D and S_X are matched in updates to B_X (to B when there is no B_X). Same SFT, GRPO
  (200 updates), evaluation (64 samples, MATH-500), the judge after RL, snapshots and held-out tracking every 25
  updates, training-batch reward of every update kept as a separate series (`runs/analysis/intermediate.jsonl`).
- H10a: pass@1 after GRPO, X_dream > X_ar; H10b: X_dream > D. One-sided paired t over the 8 seeds, Holm over
  {H10a, H10b}. X_dream = B_X (B when the Dream choice is the main one), X_ar = S_X (C' when the AR choice is AR').
- Recorded (unadjusted): pass@k AUC and approach count before and after RL, X_dream vs X_ar; pass@1 X_dream vs B
  and vs C' when they are different conditions.

## 4. Planned GPU hours (estimates from `estimates_hours`, not measurements)

| Block | Tasks | GPU-h | Arithmetic |
|---|---:|---:|---|
| Dream early settings | 56 | 87.4 | 7 x 200 x 16 samples x 3.9 / 1,000 |
| AR early settings | 32 | 2.3 | 4 x 3,200 x 0.06 / 1,000 x 3 (AR' may be the sequential prompt) |
| AR strategy settings | 16 | 0.4 | 2 x 3,200 x 0.06 / 1,000 x 1.05 |
| Judges and decision | 14 | 3.4 | 13 x (0.05 + 0.025 x 8) + 0.1 |
| **Stage F** | 118 | **93.4** | `tests/test_v04.py` checks the total |
| path-dream generation (if new) | 468 | 466.7 | 7,479 x 16 x 3.9 / 1,000 |
| path-ar generation (if new) | 468 | 7.5 | strategy prompt; x 3 if the AR choice is the sequential prompt |
| Students, 5 conditions x 8 seeds | 280 | 159.6 | SFT 22.6, GRPO 80.0, evaluations 32.0, judges 16.0, tracking 9.0 |
| **Stage R (both sources new)** | 1,217 | **633.9** | |

Stage F alone is about 93 GPU-h. Stage R runs only on a positive H9 and is dominated by Dream generation over the
pool.

## 5. Not verified

- No v0.4 task has run on a GPU. The CPU tests run the whole queue, v0.4 included, on tiny random models, and run
  the early phase inside Dream's own `_sample` (pinned revision) on a toy model.
- Whether the eight approaches fit MATH problems well, and how often Dream's early-phase samples stay correct, is
  what Stage F measures.
- The bfloat16 cast of the random confidence: log(u) keeps the top values distinct (checked on 4,000 positions);
  Dream with alg_temp > 0 then draws positions from softmax(log(u) / alg_temp), still a random order.
