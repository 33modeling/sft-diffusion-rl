# sft-diffusion-rl

> **Coding agents** · Read [AGENTS.md](./AGENTS.md) before making changes. Check for more specific guidance in the directories you will edit. If your tool skips project instructions, start with `Read AGENTS.md at the repository root and any applicable subdirectory guides before editing.`

> **Status (2026-12-22): new design registered, no v1.0 code yet.** The hypothesis registered for v0.x was not supported (report of code ef139b8; all 4,803 tasks done, nothing queued). The experiments are redesigned as sft-diffusion-v1.0 in `docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md`: one set of weights decoded in AR mode and in diffusion mode, mixed-source SFT before 600 GRPO updates.

Experiment code for "diffusion-widened SFT data before RL" (design v0.2.0, `docs/DESIGN.md`; registered hypotheses
in `configs/prereg.json`).

**Question.** Cross-entropy SFT on one reference solution per problem concentrates the model on one solution path,
and GRPO can only reinforce what the model already samples. Does adding verified, mutually different solutions,
sampled from a fine-tuned masked diffusion LM (Dream-v0-Instruct-7B), raise accuracy after the same GRPO budget more
than repeating the references and more than solutions from an AR generator of the same base family
(Qwen2.5-7B-Instruct) made comparably diverse?

**Stage 0, generator pilot** (`src/sdrl/pilot.py`): 200 MATH training problems x 16 samples under 21 Dream settings
(remasking alg x alg_temp x temperature, widened for diversity, float64 draws) and 4 AR settings (T 0.6 / 1.0 / 1.2, and T 1.0 with a
sequential "use a different method than the earlier solutions" prompt). Accuracy, approach count (Qwen3-14B judge) and
equation sets per setting; the registered rule picks the Dream setting and the AR' setting (most approaches with
accuracy >= AR(T=1.0) - 5 points); the gate asks whether Dream has more approaches than AR'. If not, the Dream part is
repeated once with answer-conditioned infilling. `runs/sdrl/pilot/decision.json` holds the result; generation reads it.

**Conditions** (per student, task and training seed): A references only (same epochs as B); B references + k selected
Dream solutions per intersection problem; C the same with AR (T 1.0); C' (`Cp` in task ids) the same with AR'; D
references repeated to B's updates and tokens; E references with the GEM loss (Li et al., ICLR 2025) for B's updates.
The intersection holds problems where all three sources have >= k verified distinct solutions. Every condition then
gets the same GRPO. Primary family (Holm): H1 B > D, H2 B > C' (pass@1 after GRPO, 64 samples). Secondary: B > C,
B > E, B > A. H3: approach count before RL, B > C' and B > A (both must reject). H4: pass@k AUC (k = 1..64) after
GRPO, B >= A - 1 point. Studies: Qwen2.5-1.5B on MATH levels 1-5 / MATH-500 (primary, 8 seeds); Qwen2.5-1.5B on
GSM8K, Qwen3-1.7B-Base on MATH, OLMo-2-0425-1B on GSM8K (replications, 5 seeds; OLMo is skipped and recorded if it
cannot be downloaded). Intermediate records in every study, condition and seed: the training-batch reward of every
GRPO update, and separately held-out pass@1 / pass@16 every 25 updates (25 ... 200) on 100 evaluation problems x 16
samples (approach count of those samples in the primary study). Exploratory: those curves, pre-RL entropy, held-out
loss and mixed-reward fraction.

<!-- code-structure:begin -->
## Architecture

[**Data flow, change impact, tests and maintenance →**](./docs/code-atlas.md)

![sft-diffusion-rl · Architecture](./docs/code-structure.svg)

[Full-size SVG](./docs/code-structure.svg) · [Source tree `b6bd73a629`](https://github.com/33modeling/sft-diffusion-rl/tree/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74)

<details>
<summary>Source paths and references</summary>

- [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py)
  - [L40](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L40) imports → [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py)
  - [L77](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L77) imports → [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/data.py)
  - [L86](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L86) imports → [`src/sdrl/lease.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/lease.py)
- [`src/sdrl/train.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py)
  - [L48](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py#L48) imports → [`src/sdrl/h100_ops.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/h100_ops.py)
  - [L48](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py#L48) imports → [`src/sdrl/operations.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/operations.py)
  - [L48](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py#L48) imports → [`src/sdrl/recovery.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/recovery.py)
- [`src/sdrl/__main__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/__main__.py)
  - [L1](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/__main__.py#L1) imports → [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py)
- [`src/sdrl/cli.py:44`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L44) · [`main`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L44)
  - [L111](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L111) calls → [`status_text`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L39)
  - [L136](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L136) calls → [`visible_gpus`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L28)
  - [L185](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L185) calls → [`say`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L174)

Related tests

- [`tests/test_gem.py:7`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_gem.py#L7) → [`src/sdrl/train.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py)
- [`tests/test_cli.py:14`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_cli.py#L14) → [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py)

[AGENTS.md](./AGENTS.md)

The map shows selected references at this revision. Follow the linked lines for execution order and branches.

</details>
<!-- code-structure:end -->

## Commands (repository root, on each of the 4 H100 nodes)

    bash scripts/run.sh                    # setup once (shared), then workers on all GPUs of this node; Ctrl-C stops
    bash scripts/run.sh status [--watch]   # needs attention, nodes, stage table, box (LEFT/RUNNING/DONE/FAILED/WAITING) last; --full: details
    bash scripts/run.sh report             # writes one text file and a short copy for Overleaf (60 KB at most)

The same `bash scripts/run.sh` on every node: the nodes share one task queue through `$WORK` (file leases with
heartbeats; a task of a dead node is resumed by another from its last checkpoint). At a start, a STOPPED task
(failed twice) is tried again when the checkout is newer than the code that failed, or at most twice under the same
code; after that it stays STOPPED until newer code is started. (Before 12-16 every start cleared all
failure records; with nodes restarting all the time, two code bugs then reran for six days without one finished task.)
run.sh tests every GPU before it starts workers and leaves broken ones out; a failure on a GPU that breaks later is not
counted against its task (`docs/OPERATOR.md`, section 5.1).

## Where things go

- Code: this checkout (on the cluster: the `/user-volume` checkout, updated with `git pull` from the mirror).
- Everything else: `$WORK = /group-volume/<user>/sft-diffusion-rl` (`runs/` = task outputs, `logs/` =
  per-GPU worker logs, prefetch log, CPU-test log; `runtime/<user>/<host>/` = HOME, TMP and caches;
  `model-revisions.json` = commits of models without a pin in `configs/h100.json`, recorded at first download). `runs` in the checkout is a link to
  `$WORK/runs`. Another WORK is refused unless `SDRL_ALLOW_ANY_WORK=1`.
- Models: `/group-volume/data/hf_home` when it exists and is writable, else `$WORK/hf`; downloaded on demand
  through hf-mirror.com (huggingface.co as fallback), one node per model, pinned commits in `configs/h100.json`.
  Datasets are not downloaded on the cluster: `data/processed/processed.json` is committed (pinned sources and
  sha256 in `src/sdrl/data.py`, `data/processed/manifest.json`).
- Judge calibration data (arXiv 2606.29985 release) is committed too: `data/calibration/approaches.json`.
- The report: `$WORK/reports/<UTC date>/report-<host>-<time>.txt` (status, pilot decision with every setting, intersection
  difficulty, judge calibration, H1–H4 with Holm and MDE, secondary tests, auxiliary diversity, exploratory tracking
  and predictors, per-seed values, generator statistics, reward curves, measured GPU hours, failures);
  `runs/analysis/analysis.json` holds the same numbers; `runs/analysis/intermediate.jsonl` holds the intermediate
  records, one line per run, series (`training_batch_reward` | `heldout_eval`) and update, unmeasured points marked
  `"status": "not measured"`; the report's "intermediate records" section shows the check (`check: ok`).
- The report section `== manuscript values` (`src/sdrl/paperdata.py`, added 2026-12-21; stored outputs only, no
  task, no test) prints what the manuscript's figures and tables read, one tagged line per value: `AUC` pass@k curves,
  `INTER` pass@1 per MATH level, `TRACK` held-out values with the seed range, the training-batch values of every
  update and the share of different pairs during RL, `GEN` SFT examples and target tokens by source, `EX` candidate
  worked examples with the judge's groups, `RLGAIN` held-out curves of the contrast conditions, `LONGRL` the full
  evaluation after 600 updates, `FIT` per-problem NLL differences, `COMPUTE` GPU hours per condition, and `ZERO`
  length and answer statistics with raw generations for pilot-type settings below 1% accuracy.
- Checkpoints: GRPO snapshot adapters every 25 updates (`runs/sdrl/grpo/.../run/snapshots/u25.pt ... u175.pt`) and the
  final adapter (`adapter.pt`) are kept for every run (about 260 GB in all, LoRA r64 in float32).

## Planned GPU-hours (estimates, not measurements)

Per-stage figures come from `estimates_hours` in `configs/main.json` and `python -m sdrl queue dry-run` (2026-12-03):
FLOP counts (2 x parameters per token for a forward pass, 6 x for training; Dream generation = one full forward over
prompt + generation length per denoising step, steps = length) at an assumed 35 % of H100 bf16 peak for the 7B/14B
models and 25 % for the students, plus an allowance for the token-by-token AR sampling loop (x3 for the sequential
"different method" prompt); the judge is one Qwen3-14B prefill of about 1,000 tokens per pair, with 40 / 30 / 60 pairs
per problem assumed (pilot / MATH / GSM8K). Nothing has been measured on an H100 yet; `status` replaces these with
measured/planned ratios as tasks finish.

| Stage | Tasks | GPU-hours (planned) |
|---|---:|---:|
| Generator fine-tuning (Dream, Qwen-7B; GSM8K, MATH) | 4 | 2 |
| Pilot sampling, Dream (21 settings x 200 x 16, MATH) | 168 | 263 |
| Pilot sampling, AR (4 settings) | 32 | 1 |
| Pilot judge (25 settings), decision | 27 | 6 |
| Generation, Dream (MATH 7,479 + GSM8K 7,473 problems x 16) | 936 | 598 |
| Generation, AR T=1.0 (936 shards of 16) and AR' (118 shards of 128; same problems) | 1,054 | 43 |
| Selection | 2 | 0.2 |
| Student SFT (4 studies x 6 conditions x 8/5/5/5 seeds) | 138 | 53 |
| Evaluation before GRPO (16 samples) | 138 | 22 |
| GRPO (200 updates x 128 responses) | 138 | 214 |
| Evaluation after GRPO (64 samples) | 138 | 86 |
| Judge: SFT evals, primary GRPO evals, calibration | 187 | 46 |
| Tracking every 25 updates (all studies: 138 runs x 8 points) + its judge (primary: 48 runs) | 186 | 57 |
| **Total** | 3,150 | **≈ 1,392** |
| Only if the gate fails: infilling pilot (21 Dream settings) + judge | 189 | +268 |

Tracking arithmetic (2026-12-03 change, before any run; `estimates_hours` unchanged). Evaluation cost per response is
`eval_per_1000_responses` (MATH-500 0.02 GPU-h, GSM8K 0.008 GPU-h per 1,000 responses for a 1.5B student) times the
student-size factor (size / 1.5B); a run is tracked at 8 points (u25 ... u175 and the final adapter) on 100 problems x
16 samples = 12,800 responses:

| Study | Runs | GPU-h per run | GPU-h |
|---|---:|---:|---:|
| primary, Qwen2.5-1.5B, MATH-500 | 48 | 0.02 x 1.00 x 12.8 = 0.256 | 12.3 |
| rep-qwen3, Qwen3-1.7B-Base, MATH-500 | 30 | 0.02 x 1.13 x 12.8 = 0.290 | 8.7 |
| rep-gsm8k, Qwen2.5-1.5B, GSM8K | 30 | 0.008 x 1.00 x 12.8 = 0.102 | 3.1 |
| rep-olmo, OLMo-2-0425-1B, GSM8K | 30 | 0.008 x 0.67 x 12.8 = 0.068 | 2.0 |
| judge of the tracking samples, primary only | 48 | 0.05 load + 0.025 x (8 x 100 x 30 pairs) / 1,000 = 0.65 | 31.2 |
| **tracking total** | | | **57.3** |

Before the change (every 32 updates, primary only: 6 snapshots, 48 runs): 9.2 + 24.0 = 33.2 GPU-h. Tracking adds
24.1 GPU-h; the 16 near-duplicate MATH problems dropped from the pool remove 1.1 GPU-h (generation, SFT); total
1,254.6 -> 1,277.5 GPU-h (`python -m sdrl queue dry-run`). Dream pilot grid widened for diversity
(2026-12-03, before any run; 12 -> 21 settings: temperature 1.2 and alg_temp 1.0 added, origin once): pilot
155 -> 270 GPU-h, total 1,277.5 -> 1,392.1 GPU-h.

This is about twice the design's "about 650" (an estimate made before these counts): Dream generation over the
full MATH pool (levels 1-5, 7,479 problems; about 468 GPU-h) and the Dream pilot (263 GPU-h) dominate, then GRPO on MATH at
1,024 tokens. Nodes of 4 or 8 GPUs can be added freely (every task needs one GPU; run the same command on each node). With hundreds of GPUs the wall time is set by the longest dependency chain, about 8 hours by these estimates (generator SFT 0.9 h, a pilot shard 1.6 h, judge and decision, a generation shard 1 h, selection, student SFT 0.8 h, GRPO 2.3 h, evaluation 0.7 h); about 180 GPUs keep that chain the limit (1,392 GPU-h / 7.8 h). Shards are 25 problems in the pilot and 16 in generation so that many GPUs can share them (AR' shards hold 128 problems, one AR batch, because its "different method" prompts are drawn in rounds over the shard's own problems). The Dream figure is the least certain (sampling speed of the remote code at batch 64 is not measured). A smaller MATH
pool (`tasks.math.pool_size`) would cut the largest item; it is not set because the design does not state one.

## Next plan if Dream's diversity does not come out: Planned Diffusion (registered 2026-12-05)

docs/PLAN-planned-diffusion.md (Korean). The queue adds it by itself when trigger T1 (the pilot gate failed for Dream
and for infilling) or T2 (primary study: H1 or H2 not supported after Holm) holds; same three commands. About 778
GPU-h more (PD generation over the MATH pool 562.5). Nothing of the main study changes.

## sft-diffusion-v0.3 additions (registered 2026-12-08)

docs/DESIGN-v0.3.md. Listed last in the same queue (same three commands): X1 long RL, A / B / C' / D of the primary
study to 600 GRPO updates from the same SFT adapters (snapshots, resume points and held-out tracking every 25
updates, training-batch reward per update; H7a B > D, H7b B > C' after 600 updates; B after 200 vs A after 600);
X2 a second judge, microsoft/phi-4, on the registered judge's inputs (agreement, H3 and the pilot rule re-run);
X3 base-student log-likelihood of each source's SFT data. About 259 GPU-h (estimate). Nothing of the main study
changes.

## sft-diffusion-v0.4: solution paths of perturbed Dream vs AR (registered 2026-12-15)

docs/DESIGN-v0.4.md. Listed after the main study and the Planned Diffusion follow-up, before v0.3 (same three
commands). Frontier pilot on the main pilot's 200 problems: Dream with a changed early phase (token temperature
and/or random commit order in the first 10 % or 25 % of the denoising steps), the same early temperature for AR, and
AR strategy prompting (8 fixed approaches), against the main pilot's 25 settings; per family the most approaches
above the accuracy floor on one half of the problems, H9 (Dream choice > AR choice in approaches) on the other half.
About 93 GPU-h (estimate). Only when H9 holds and a choice differs from the main study's: generation of the new
sources over the MATH pool, a five-source intersection and study primary-path (B, C', D, B_X, S_X, 8 seeds; H10a
X_dream > X_ar, H10b X_dream > D after GRPO), up to about 634 GPU-h more. Nothing of the main study changes.

## sft-diffusion-v0.5: decoding or weights, stronger AR baselines (registered 2026-12-16)

docs/DESIGN-v0.5-additions-2026-12-16.md (Korean), settings in configs/v05.json (read after configs/main.json by
every command; main.json is unchanged). Listed last, after v0.3 (same three commands). One judge task on stored
solutions: Dream and AR solutions of the same problem judged as one set (H11a, H11b: approaches only Dream produces
against approaches only AR' produces). Seven pilot settings on the main pilot's 200 problems: the fine-tuned Dream
decoded left to right, AR told the final answer (rationalization), AR with the model's own list of approaches; H12a
/ H12b (any-order Dream choice > left-to-right choice, > the unperturbed setting) and H13 (Dream choice > the AR
choice of the larger AR family) on the test half. The OLMo student on MATH (rep-olmo-math; A, B, C', D, 5 seeds).
About 93 GPU-h together (estimate). Only when H2 of the primary study is supported: on at most 3,000 problems of
the main intersection, three new sources and study primary-control (B, C', B_U, S_R, S_V, 8 seeds; H14 B > B_U,
H15a B > S_R, H15b B > S_V after GRPO), up to about 353 GPU-h more. The report also gains a power table of the
seed-level tests, the pass@k list per seed (`per_seed[...]["pass@k"]`) and the approach count per seed at every
tracked update (`exploratory.tracking[...]["approaches_per_seed"]`, `n_approaches`; key `approaches` in the
held-out rows of intermediate.jsonl). Nothing of the main study, the follow-up, v0.3 or v0.4 changes.

## sft-diffusion-v1.4: the same comparison on logic puzzles (registered 2027-01-02)

docs/DESIGN-v1.4-logic-puzzles-2027-01-02.md (Korean), configs/v14.json, configs/prereg-v14.json, src/sdrl/v14.py, src/sdrl/knights.py.
Same commands; ids `v14/...`, listed last, only after the v1.0 gate has passed. Knights-and-knaves puzzles with one solution each
(1,536 training, 500 test; data/extra/knights.json), generator and settings of v1.0. A gate on 128 puzzles comes first; then AA, AD
(16 seeds) and R (8 seeds), SFT and 600 GRPO updates. H27: AD > AA (pass@1 after GRPO); H28: on puzzles AR stream A1 never solves,
diffusion solves more than a second AR stream. Planned cost about 424 GPU-hours (estimate). Not yet run on the H100.

## sft-diffusion-v1.3: controls for other explanations of the v1.0 result (registered 2027-01-02)

docs/DESIGN-v1.3-reviewer-controls-2027-01-02.md (Korean), configs/v13.json, configs/prereg-v13.json, src/sdrl/v13.py. Same
commands; ids `v13/...`, listed last, only after the v1.0 gate has passed. 72 students: AL (AR solutions as long as the diffusion
ones), DW / AW (solutions of problems AR stream A1 never solves), AP with 8 more seeds, AD2 / AA2 (a second draw from the pool).
H24: AD > AL; H25: DW > AW; H26: AD > AP (pass@1 after GRPO, 16 seeds). Also: H1 with the second AR stream chosen as the
diffusion setting was, two judges on the validity of the steps, and approach counts of the v1.0 students. No sample is
generated for the training data. Planned cost about 610 GPU-hours (estimate). Not yet run on the H100.

## sft-diffusion-v1.2: TailSFT on the same data and seeds (registered 2026-12-31)

docs/DESIGN-v1.2-tailsft-2026-12-31.md (Korean), configs/v12.json, configs/prereg-v12.json, src/sdrl/v12.py. Same commands; ids
`v12/...`, listed last. TailSFT (arXiv 2608.25756) leaves out of the SFT loss the examples learned best so far. T_A: on the data of
C'; R_A: the same number left out at random; T_D: on the data of B. H22: T_A > C'; H23: B > T_A (pass@1 after GRPO, 8 seeds). No new
generation. Planned cost about 96 GPU-hours (estimate). Not yet run on the H100.

## sft-diffusion-v1.1: AR mode at equal GPU time, other test sets (registered 2026-12-29)

docs/DESIGN-v1.1-equal-compute-other-tests-2026-12-29.md (Korean), configs/v11.json, configs/prereg-v11.json, src/sdrl/v11.py. Same
commands; ids `v11/...`, listed after v1.0 once its gate has been decided. v1.0 compares equal sample counts; v1.1 gives the AR
mode as many samples as fit in the GPU time of the diffusion samples. H5: D still solves problems that this larger AR stream does
not. H6: HI > HA after GRPO, where HA is chosen like HI from the larger AR stream (16 seeds; needs a passed gate). The final
students are also evaluated on AMC 2023, AIME 2024 and AIME 2025 (data/extra/tests.json; recorded, no test). Planned cost about
290 GPU-hours (estimate). Not yet run on the H100.

## sft-diffusion-v1.0: same weights, two decoding modes (registered 2026-12-22)

docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md (Korean), settings in configs/v10.json, code in src/sdrl/v10.py
and src/sdrl/nemotron.py. Listed last in the queue (ids `v10/...`, blocks `v10-check`, `v10-pilot`, `v10-generate`,
`v10-select`, `v10-students`, `v10-record`), run by the same commands. The generator
`nvidia/Nemotron-Labs-Diffusion-8B` writes solutions in its AR mode (A1, A2, AP) and in its diffusion mode (D) from
one set of weights; `Qwen/Qwen3-8B` is the other AR family (X). Order: `v10/check/v1` loads the generator and samples
two problems in both modes (a generator that cannot be used is recorded as blocked, shown in status, and the v1.0
tasks leave the queue) -> pilot on 200 new MATH problems -> gate `runs/sdrl/v10/decision.json` (H1: D solves problems
A2 does not where A1 fails; H2: D adds more approach groups without an A1 solution than A2; Holm over the pair) ->
generation over the pool in shards per problem block (D only if the gate passed) -> selection -> students
(Qwen/Qwen2.5-1.5B, GRPO to 600 updates, held-out tracking every 25). H3: pass@1 after GRPO, AD > AA. H4: HI > LO.
16 seeds, Holm over {H3, H4}; AX, AP, DD, R on 8 seeds are recorded. Planned cost about 1,650 GPU-hours with the
gate passed (estimate; the diffusion-mode speed is unmeasured). The licence text of the generator has to be read by
a human before the run. Not yet run on the H100.

`run.sh report` also writes `runs/analysis/v10/` (src/sdrl/v10_records.py, stored outputs only): `pilot.csv`,
`pilot_settings.csv`, `gate.json`, `solutions.jsonl.gz` and `pairs.jsonl.gz` (solution ids, pair judgments, group ids),
`selection.csv`, `student_metrics.csv` (a run the gate left out is `left out` with the reason, never 0), `costs.csv`
(estimate, measured, remaining at measured speeds), and the manuscript tables and tracking figure as `tab-*.txt` and
`fig-track.csv/.txt`. The two pilot halves were drawn at random from the 200 problems, not per level as the
registration says (choosing half 20, 26, 22, 15, 17 problems for levels 1 to 5); the report prints H1 and H2 per level.

## sft-diffusion-v0.8: number of distinct solutions per problem, coverage at N (registered 2026-12-17)

docs/DESIGN-v0.8-solution-paths-2026-12-17.md, settings in configs/v08.json. Listed last in the queue (ids `v08/...`,
blocks `v08-select`, `v08-students`), run by the same commands. On the main intersection, P1 adds the first selected
diffusion solution four times and P2 the first two twice each; both train for the update count of B (study
`primary-paths`, primary student and seeds). H20: pass@1 after GRPO, B > P1. H21: P2 > P1. Holm over {H20, H21},
paired t over the seeds. No new generation; planned cost 63.9 GPU-hours. The report section also prints the coverage
at N samples (approach groups among the correct solutions in the first N samples) from the stored judgments, for
every pilot setting and condition; it has no test. Not yet run on the H100.

## sft-diffusion-v0.7: where the decoding noise is placed (registered 2026-12-17)

docs/DESIGN-v0.7-noise-placement-2026-12-17.md, settings in configs/v07.json. Listed last in the queue (ids `v07/...`,
block `v07-pilot`), run by the same commands. The early noise window of v0.4 (0.25 of the denoising steps at token
temperature 1.5 or 2.0) is moved to the middle and to the end of the trajectory, and applied at every step: six new
Dream settings on the 200 pilot problems, no student and no RL stage. H18: approach count, early minus late, is
greater than 0. H19: accuracy, early minus every step, is greater than 0. Holm over {H18, H19}, paired t over
problems. Planned cost 76.5 GPU-hours. Not yet run on the H100.

## sft-diffusion-v0.6: does the diversity of the diffusion solutions help RL (registered 2026-12-16)

docs/DESIGN-v0.6-diversity-for-rl-2026-12-16.md (Korean), settings in configs/v06.json. Listed after the main study
and the Planned Diffusion follow-up, before v0.4 (same three commands); starts when the main selection of MATH is
finished and generates nothing new. Study primary-diversity (the primary student, task, seeds, SFT, GRPO and
evaluation). Diversity contrast: the judge groups the stored diffusion solutions of each problem; B_HI adds the four
that cover the most approaches, B_LO the four that cover the fewest (H16, B_HI > B_LO after GRPO). Supplement
contrast: two AR' solutions completed with two diffusion (M_D) or two plain-AR solutions (M_A) (H17, M_D > M_A).
Holm over {H16, H17}. Recorded: the RL gain (pass@1 after GRPO minus before) of every primary and v0.6 condition.
About 136 GPU-h (estimate). The manuscript calls the conditions B+, B-, M_D, M_A and the hypotheses H11, H12.

## Layout

    src/sdrl/   grid.py (task queue + executors), lease.py, models.py, status.py (copied/adapted from opdgrid),
                data.py, scoring.py, prompts.py, diversity.py (selection, equation sets, embeddings),
                pilot.py (pilot grid, selection rule, gate), judge.py (LLM judge, grouping, approach count),
                diffusion.py (masked-diffusion loss), dream_compat.py (incl. float64 draws), runtime.py,
                train.py (SFT incl. GEM, GRPO with snapshots), measure.py (generation, selection, evaluation),
                analysis.py, stats.py, cli.py, planned.py (Planned Diffusion follow-up), v03.py (v0.3 additions),
                v04.py (v0.4 frontier pilot and RL stage), v05.py (v0.5 controls and baselines),
                v06.py (v0.6 diversity contrasts), v07.py (v0.7 noise placement), v08.py (v0.8 solution paths),
                v10.py (v1.0 same weights, two decoding modes), nemotron.py (wrapper around the v1.0 generator),
                v11.py (v1.1 equal GPU time, other test sets), v12.py (v1.2 TailSFT),
                v13.py (v1.3 controls of v1.0), v14.py and knights.py (v1.4 logic puzzles)
    configs/    main.json, v05.json, v06.json, v07.json, v08.json and v10.json (v0.5 to v1.0 settings, read after main.json), h100.json (pins), smoke.json (tiny
                settings for the tests), prereg.json
    scripts/run.sh   the three commands
    data/       processed/ (training and evaluation data), calibration/ (judge calibration set)
    tests/      CPU tests with tiny random models (about 1 min): python -m pytest -q
