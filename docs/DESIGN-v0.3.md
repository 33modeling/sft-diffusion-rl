# sft-diffusion-v0.3: long RL, a second judge, data fit (registered 2026-12-08)

Registered while the main study (design v0.2.0) runs. Registration: `configs/prereg.json` "v03". Settings:
`configs/main.json` "v03". Code: `src/sdrl/v03.py` (tasks, executors, analysis), small hooks in `grid.py`
(`build_queue`, `run_grpo`, `run_judge`), `analysis.py` (intermediate records, report) and `status.py` (stage names).
Tests: `tests/test_v03.py`, `tests/test_e2e_tiny.py::test_v03_additions`.

Nothing of the main study changes. Every task of the main queue (3,150) and of the Planned Diffusion follow-up keeps
its id, dependencies, parameters and estimate (`tests/test_v03.py::test_main_queue_unchanged_and_v03_last`). The
v0.3 tasks have ids under `v03/`, blocks `v03-rl`, `v03-judge`, `v03-fit`, and come last in the queue, so a worker
takes one only when nothing of the main study or the follow-up is ready. Same command on every node:
`git pull && bash scripts/run.sh`; `bash scripts/run.sh report` has a "sft-diffusion-v0.3 additions" section.

## 1. Results available on 2026-12-08

None. No measured value of this study exists outside the cluster:

- This repository holds code, configs, the processed data and the judge calibration labels. `runs/` is a link to
  `$WORK/runs` on the cluster; no task output, report or log was imported.
- The manuscript repository (`sft-diffusion-rl-paper`) has every result marked PENDING (`paper/PENDING.md`: H1-H4,
  MAIN, SEC, SAMPLER, GEN, INTER, JUDGE, AUC, REP, OLMO, TRACK, COMPUTE, POWER open).
- The only checked numbers are code facts, not measurements of the study: MATH pool 7,479 after 1 exact and 16
  near-duplicate removals, GSM8K 0 overlaps; reference solutions score 100 % under the answer rule (DESIGN.md Part 3).
- The registration of 2026-12-05 records the pilot and generation as running at that time.

So the additions below are chosen from the design and the literature, not from results.

## 2. What a reviewer is likely to attack, and what covers it

| Weak point | Already covered | v0.3 |
|---|---|---|
| The RL budget is short and fixed (200 updates). A gain of B after 200 updates may vanish with more RL, or appear only later; "diverse SFT data helps RL" is a claim about the RL trajectory. The paper's own limitations say "the RL budget is fixed". | Tracking every 25 updates up to 200. | X1: 600 updates for A, B, C', D. |
| Compute: generation costs hundreds of GPU hours. Would the same compute spent on more RL for A do as well? The limitations section says this is not compared. | No. | X1 records B after 200 updates against A after 600 updates. |
| The approach count (H3, the pilot gate) comes from one judge, Qwen3-14B, while both generators and the students are Qwen-family models. LLM judges favour text close to their own outputs. Calibration is on approach descriptions, not solutions. | Calibration on 446 problems; surface measures as auxiliary. | X2: a judge of another family on the same inputs, pairwise agreement, H3 and the pilot rule re-run. |
| B may differ from C / C' / D because its data are easier or harder for the student to fit (likelihood, length), not because they hold more approaches. | D matches tokens and updates; C' matches diversity. | X3: base-student NLL and length of each source's data (descriptive). |
| Dream gives token-level, not method-level, variety. | Planned Diffusion follow-up (2026-12-05), triggered by the pilot gate or by H1/H2 failing. | Not repeated. |
| One diffusion generator; one generation draw. | Stated in the limitations. | Not added (see section 6). |

## 3. The three additions

### X1 long RL (`v03-rl`, study `primary-long`)

- Students: the primary study's SFT adapters (Qwen2.5-1.5B on MATH) of A, B, C', D; seeds 11, 22, 33, 44, 55, 66,
  77, 88 (32 runs). C and E are left out: they are secondary in the main study.
- GRPO exactly as in the main study (16 problems x 8 samples per update, T 1.0, clip 0.2, no KL, lr 1e-5, a fresh
  AdamW) for 600 updates. The problem order is the main run's order continued, so updates 1-200 see the same problems
  as the main run of that condition and seed; the main run is not resumed (its optimizer state is not kept), the
  long run starts again from the SFT adapter. Its first 200 updates are therefore a rerun of the main run (the same
  seeds; GPU kernels may make them differ in the last bits).
- Recording (lab rule): snapshot adapter and resume checkpoint every 25 updates (`snapshots/u25.pt` ... `u575.pt`,
  `adapter.pt` after 600); training-batch reward of every update (GRPO summary `train_rewards`); held-out tracking
  at 25, 50, ..., 600 on the first 100 judge-subset MATH-500 problems, 16 samples, T 0.6 (the final point reuses the
  final evaluation's rows, as in the main study). Both series go to `runs/analysis/intermediate.jsonl` as separate
  series and are checked by `analysis.check_intermediate` (every arm and seed, steps at most 25 apart, ending at 600).
- Final evaluation: 64 samples per MATH-500 problem (pass@1, pass@k AUC k = 1..64) and its approach judge.
- Hypotheses (one-sided paired t over the 8 seeds, alpha 0.05, Holm within {H7a, H7b}):
  - H7a: pass@1 after 600 updates, B > D.
  - H7b: pass@1 after 600 updates, B > C'.
- Recorded: AUC after 600, B - A > -1 point; budget control B(200) - A(600) (one-sided t, and non-inferiority with
  margin 1 point); pass@1 after 600 minus after 200 per condition; the curves.

### X2 second judge (`v03-judge`)

- Model: `microsoft/phi-4` (14B, MIT, not gated; pinned 2db69c1c in `configs/h100.json`). Another family than
  every Qwen model in the study. Same prompt, same answer letters ("A"/"B" are single tokens in its tokenizer,
  checked 2026-12-08), same grouping rule, same inputs (correct solutions among the first 16 samples, judge subset).
- Inputs: the calibration set (446 problems), the 25 first-stage pilot settings, and the pre-RL evaluations of the
  primary study (A, B, C, C', D, E x 8 seeds). Infilling pilot settings are not re-judged.
- Each task records pairwise agreement with the Qwen3-14B judgments of exactly the same pairs (raw agreement, both
  "same" rates, Cohen's kappa). `v03/judge2/pilot/decide` re-runs the pilot rule and gate with the second judge's
  counts and records whether the Dream choice, the AR' choice and the gate outcome stay the same, plus the Spearman
  correlation of the 25 settings' counts. Recorded only: the main study keeps the registered decision.
- H8: H3 with the second judge (pre-RL approach count, B > C' and B > A; both one-sided tests must reject).

### X3 data fit (`v03-fit`)

- Per study (primary, rep-gsm8k, rep-qwen3, rep-olmo when available): on the intersection problems, the base
  student's token NLL of the reference and of the k selected Dream, AR and AR' solutions in the SFT format (student
  prompt, solution + end token); mean target tokens; per-problem paired difference to the reference. Descriptive.

## 4. Models, seeds, metrics

| Item | Value |
|---|---|
| Students | Qwen2.5-1.5B (X1, X2); all four studies' students (X3) |
| Judges | Qwen/Qwen3-14B (registered), microsoft/phi-4 (X2) |
| Seeds | 11-88 (8) for X1 and X2; X3 has no seed (deterministic forward passes) |
| Metrics | pass@1 (64 samples), pass@k AUC (k = 1..64), held-out pass@1 / pass@16 every 25 updates, training-batch reward per update, approach count, agreement / kappa, token NLL |

## 5. Planned GPU hours (estimates from `estimates_hours`, not measurements)

`python -m sdrl queue dry-run` on 2026-12-08 (`tests/test_v03.py` checks the total):

| Block | Tasks | GPU-h | Arithmetic |
|---|---:|---:|---|
| v03-rl GRPO | 32 | 192.0 | 0.01 GPU-h per update x 600 x 32 |
| v03-rl final evaluation | 32 | 20.5 | 0.02 / 1,000 responses x 500 x 64 x 32 |
| v03-rl tracking | 32 | 23.6 | 0.02 / 1,000 x 100 x 16 x 23 sampled points x 32 |
| v03-rl judge of the final evaluation | 32 | 6.4 | 0.05 + 0.025 x 6,000 pairs / 1,000 |
| v03-judge (calibration, 25 pilot settings, decision, 48 evaluations) | 75 | 16.1 | judge rate of Qwen3-14B (same size) |
| v03-fit | 4 | 0.9 | forward passes only |
| **Total** | 207 | **259.4** | |

The main queue stays at about 1,389 GPU-h (+268 if the gate fails); the Planned Diffusion follow-up, if triggered,
about 778. Disk: 32 runs x 24 LoRA r64 snapshots in float32 (about 0.27 GB each) add about 210 GB under `$WORK/runs`.

## 6. Literature (arXiv ids checked on export.arxiv.org, 2026-12-08)

- X1: ProRL, Liu et al. 2025, arXiv 2505.24864 (prolonged RL keeps changing pass@k and the reasoning boundary);
  Yue et al. 2025, arXiv 2504.13837 (RLVR narrows pass@k at large k compared with the start model); The Invisible
  Leash, arXiv 2507.14843 (RLVR stays within the support of the start model, which is what diverse SFT data would
  widen); The Art of Scaling RL Compute for LLMs, arXiv 2510.13786 (RL gains follow saturating compute curves, so a
  comparison at one budget can mislead).
- X2: Panickssery et al. 2024, arXiv 2404.13076 (LLM evaluators recognize and favour their own generations); Zheng
  et al. 2023, arXiv 2306.05685 (judge biases); Lee et al. 2026, arXiv 2606.29985 (approach- vs surface-level
  diversity; the calibration source); Phi-4 technical report, arXiv 2412.08905.
- X3: Ren et al. 2024, arXiv 2402.11192 (LLM-generated responses help fine-tuning partly because they are more
  familiar, lower perplexity, to the student); Zhang et al. 2025, arXiv 2502.04194 (GRAPE: responses with the
  highest likelihood under the target model make the best SFT data).

Considered and not added: a second diffusion generator (e.g. LLaDA-8B) would need its own pilot and generation over
the pools (several hundred GPU-h) and leaves the same-family pairing with Qwen2.5-7B; a second generation draw
was dropped earlier for cost (manuscript commit b819482). Both stay in the limitations.

## 7. Not verified

- No v0.3 task has run on a GPU. The CPU tests run the whole queue, v0.3 included, on tiny random models; phi-4 was
  checked only for its tokenizer and chat template (and a tiny random Phi3 model through the judge code on CPU).
- Whether phi-4 with the letter-logit prompt is a good judge is what X2 measures (calibration, agreement); a low
  agreement is a result, not a failure of the task.
