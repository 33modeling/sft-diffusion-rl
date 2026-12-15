# Design (copy) and implementation choices

Part 1 is a verbatim copy of `sft-diffusion-rl-paper/docs/DESIGN-v0.2.0-2026-12-03.md` (paper repository commit
3d99c7a; it replaces design v0.1.1, under which nothing was run; v0.1.x is in that repository). Definitions the
manuscript fixed after the design (paper commit eb69f37, `paper/evidence/number-sources.md` v0.2.0 rows) are
implemented exactly and listed at the top of Part 2. Part 2 records every choice the design leaves open, as
implemented here, before any run.

## Part 1: design (Korean, verbatim)

## 설계 v0.2.0 (2026-12-03, 실행 전) — 선행 조사(docs/survey/01–03) 반영

v0.1.1을 대체한다. 바뀐 점과 이유를 함께 적는다.

## 0단계: 생성기 예비 실험 (게이트, 사전 고정)
- MATH train에서 무작위 200문제(고정 seed), 문제당 16샘플.
- Dream 설정 격자: alg ∈ {origin(무작위 순서), entropy, maskgit_plus}, alg_temp ∈ {0, 0.5}, temperature ∈ {0.6, 1.0}, steps = 길이, 샘플링은 float64(알려진 float32 온도 버그 회피).
- AR(Qwen2.5-7B-Instruct, 두 생성기 모두 D로 미세조정한 뒤) 설정: temperature ∈ {0.6, 1.0, 1.2}, 그리고 "앞 풀이와 다른 방법으로 풀라"는 지시 프롬프트(C′용) × temperature 1.0.
- 측정: 정답률, 문제당 서로 다른 풀이 방법 수(LLM 판정), 서로 다른 계산식 집합 수.
- 선택 규칙: 각 생성기에서 정답률이 AR(T=1.0) 정답률 −5점 이상인 설정 중 문제당 서로 다른 방법 수가 가장 많은 설정을 본실험에 쓴다(C는 AR T=1.0 고정, C′는 AR 중 최다 방법 설정).
- 게이트: 정답률을 맞춘 상태에서 Dream의 서로 다른 방법 수가 C′보다 크지 않으면 "생성기 다양성 우위 없음"을 기록하고, Dream 생성을 정답을 주고 풀이를 채우는 방식(answer-conditioned infilling, AR이 기본으로 못 하는 방식)으로 바꿔 같은 예비 실험을 한 번 더 한다. 그것도 실패하면 본실험은 그대로 돌리되 결과를 부정적 결과로 보고하고, 방식 2(모델 자체를 diffusion으로 전환)를 추가 실험으로 등록한다.

## 조건 (같은 학생, 같은 문제, 같은 seed, GRPO 동일)
- A 참고 풀이만 SFT.
- B 참고 + Dream 생성 풀이 k개.
- C 참고 + AR 생성 풀이 k개 (T=1.0, 같은 필터·선택).
- C′ 참고 + AR "다른 방법" 지시 풀이 k개 (다양성을 맞춘 AR 대조).
- D 참고 풀이 반복 (B와 토큰·업데이트 수 일치).
- E 참고 풀이만, 다양성 유지 SFT 손실(GEM, Li et al. ICLR 2025), B와 같은 업데이트 수.
추가 풀이는 모든 생성기(Dream, AR, AR-지시)가 정답 k개 이상을 낸 문제의 교집합에서만 쓰고, 교집합의 난이도 분포를 보고한다.

## 과제·학생
- 1차: Qwen2.5-1.5B(base), MATH train 레벨 1–5, 평가 MATH-500, seed 8.
- 반복: Qwen2.5-1.5B on GSM8K(seed 5), Qwen3-1.7B-Base on MATH(seed 5), OLMo-2-0425-1B on GSM8K(seed 5, Qwen 밖 학생; 내려받기 실패 시 기록 후 생략).
- 1차를 MATH로 바꾼 이유: 같은 학생·GSM8K·GRPO에서 다양화 이득이 0.1점이었다(EquivAug).

## 가설 (한쪽 대응 t, seed 단위, α=0.05)
- 1차 가족(Holm): H1 B > D (RL 뒤 pass@1), H2 B > C′ (RL 뒤 pass@1).
- 2차(기록): B > C, B > E, B > A.
- H3 기제: RL 전 SFT 모델의 문제당 서로 다른 풀이 방법 수(LLM 판정)에서 B > C′, B > A. 계산식 집합 수와 임베딩 거리는 보조.
- H4: RL 뒤 pass@k 곡선 아래 넓이(k=1..64)에서 B ≥ A − 1점.
- 탐색(기록): RL 32업데이트마다 다양성·pass@k 추적(EliteReplay 대응), RL 전 엔트로피·held-out 손실·혼합 보상 비율과 RL 뒤 정확도의 관계.

## 다양성 판정(LLM)
- 판정 모델: Qwen3-14B(생성기와 다른 크기·세대), 풀이 쌍마다 "같은 방법인가" 판정, 문제당 방법 군집 수.
- 보정: 2606.29985가 공개한 다중 풀이 MATH 문제 집합을 내려받을 수 있으면 그 표시와의 일치도를 보고한다(실패 시 기록).

## SFT 체크포인트 규칙
- SFT는 고정 업데이트 수의 마지막 체크포인트를 쓴다(최고 pass@1로 고르지 않음).

## 비용
- v0.1.1 약 493 GPU-시간 + 예비 실험·C′·E·OLMo·LLM 판정 약 +150, 합계 약 650 GPU-시간(추정, H100 32장으로 약 20–25시간).

## Part 2: implementation choices (code: src/sdrl, settings: configs/main.json, registration: configs/prereg.json)

Fixed by the manuscript (eb69f37), implemented exactly:
- pass@k AUC = mean of pass@k over k = 1..64 (unbiased estimator), in percent; 64 evaluation samples per problem after
  RL; pass@1 = mean accuracy over all evaluation samples (64 after RL, 16 before RL).
- H3 approach count = number of approach groups among the correct solutions in the first 16 samples of a problem,
  averaged over problems with at least two correct solutions; H3 supported only if both one-sided tests (B > C',
  B > A) reject; no adjustment inside H3.
- C' = the AR setting chosen by the same selection rule over all four AR settings (T 0.6 / 1.0 / 1.2 and the instructed
  prompt at T 1.0): most approaches among settings with accuracy >= AR(T=1.0) - 5 points. C stays AR at T = 1.0.
- A is trained for the same epochs as B; C, C', D and E for B's number of updates. SFT uses the last checkpoint after
  the fixed number of updates.

Pilot (`pilot.py`, tasks `pilot/*`):
- Problems: 200 drawn with seed 20261203 from the MATH training pool (levels 1-5), 16 samples per setting, generators
  after fine-tuning on the MATH references. The chosen settings are used for both tasks (GSM8K and MATH).
- Dream: steps = generation length (512 for MATH), top-p 0.95, token draws in float64 (Dream's module-level
  `sample_tokens` replaced by `dream_compat.float64_sample_tokens`, chunked over positions; the remasking confidence is
  then stored by Dream in the model dtype). `origin` ignores alg_temp, so its two alg_temp settings are the same sampler
  with independent seeds; they are kept (the design's 12 settings) and act as a replicate.
- AR "different method" prompt (C' candidate): sequential prompting chosen over a fixed instruction. Sample j of a
  problem is drawn after samples 0..j-1; its user message is the standard one plus the last 3 earlier samples of that
  problem (all of them, correct or not, so the gold answer never selects them) and the instruction to use a different
  method (`prompts.py`). Sample 0 gets the standard message. Window 3 keeps prompt + 3 x 512 + 512 tokens in 4,096.
- Accuracy = share of correct samples (answer rule). Approach count as H3, on the verified samples (correct, finished,
  in the task's format; judge.py), problems with >= 2 verified. Distinct equation sets recorded (same problems).
  Recorded next to the gate (no decision): both settings' approach counts on the problems where both have >= 2.
- Rule: floor = acc(AR T=1.0) - 5 points; per generator the setting with the most approaches among settings at or
  above the floor; ties: higher accuracy, then grid order; if none reaches the floor, the most accurate (recorded).
- Gate: passed if approaches(chosen Dream) > approaches(AR'); equal counts fail. Written to runs/sdrl/pilot/decision.json
  by `pilot/decide`; Dream generation reads `pilot/final`, AR' generation reads `pilot/decide`.
- Gate failed: the 12 Dream settings again with answer-conditioned infilling (`pilot/gen/dream-infill-*`): the last
  positions of the generation region are fixed to "\n\nTherefore, the final answer is $\boxed{<gold>}$." (MATH) or
  "\n#### <gold>" (GSM8K) plus the end token before the first denoising step (Dream's generation_tokens_hook_func); only
  the body is masked. The body ends at its first end token (EOS / <|im_end|>); text after it is discarded, not joined
  (runtime.infill_body); pad and mask tokens before it are dropped. A sample is correct (= verified) when its body alone
  reaches the gold answer (`scoring.verified_body`: the answer rule on the body, else its last math span or number; a
  wrong answer line in the body fails). Same rule and gate (floor and AR' unchanged). Main study: gate passed -> Dream
  at its choice; else infilling passed -> Dream with infilling at the infilling choice (both tasks); else Dream at the
  first choice and the outcome recorded as negative (student-as-diffusion registered as a follow-up). The main study
  runs in every case.

Judge (`judge.py`, tasks `*/judge`, `pilot/judge/*`, `judge/calibration`):
- Qwen/Qwen3-14B (pinned 40c06982), chat template with thinking off, no adapter. Every pair of correct solutions of a
  problem (i < j, solution i first) is judged once: next-token logits of "A" (same approach) vs "B" (different);
  texts equal after normalization are "same" without a call. Solutions cut to 1,024 judge tokens. All pairs of a task
  are batched (sorted by length, micro-batches of 8).
- Grouping rule from the pairwise decisions: in sample order, a solution joins the existing group with the largest
  share of "same" judgments against its members if that share is above one half (ties: earlier group), else it starts
  a new group (no chaining through single links).
- Cache: judgments.jsonl in the task directory, keyed by sha256(model, prompt version, problem, pair); a restarted task
  judges only missing pairs.
- Problems judged: a fixed subset of 200 evaluation problems per set (seed 20261203; the first 100 of it are the
  tracking subset); all 200 pilot problems. Judged: every SFT evaluation (H3), GRPO evaluations of the primary study,
  tracking snapshots of the primary study.
- Calibration: the multi-approach MATH set released with arXiv 2606.29985 (github.com/helmsman12/LLM_reasoning_diversity
  data/eval.jsonl, commit 9057288, MIT; 446 problems with a recorded number of distinct approaches among 3-4 listed
  approaches, decided by the authors' human-calibrated GPT-5.2 judge) was downloadable; the trimmed file is committed
  (data/calibration/approaches.json; the cluster has no GitHub access). The judge groups the listed approaches (name,
  core idea, plan) of each problem with the same prompt and rule; reported: exact agreement of the group count with
  the label, agreement within one, and agreement/kappa on "all listed approaches are distinct". The release has
  approach-level labels, not labels on solutions, so this calibrates the judge on approach descriptions.

Conditions and data:
- Sources: diffusion (Dream at the pilot's setting), ar (Qwen2.5-7B-Instruct at T 1.0, standard prompt), ar-div (AR'
  setting; generated separately with its own seeds even when it equals the ar setting). Each 16 samples per problem.
- Intersection: problems where all three sources have >= k = 4 verified, distinct correct solutions. Its difficulty
  distribution (MATH level, subject, plain-AR per-problem accuracy in quartile bins) is reported next to the pool's.
- E: GEM loss on the references (Li et al., ICLR 2025, arXiv 2408.16673, Algorithm 1 and Appendix B; checked against the
  authors' code github.com/liziniu/GEM sft_trainer_v2.gem_loss): per target token, q = softmax(z / beta) and weights
  w_j = sigmoid(0.01 (z_j - z_y)) without gradient, loss = sum_j q_j w_j (log f_j - log f_y); beta 0.7, h log-sigmoid
  (the paper's experiments and the code default); summed over tokens and divided by the target tokens of the update,
  like CE; B's update count, same LoRA, learning rate and token packing.
- OLMo-2-0425-1B (pinned a1847dff) is an optional study: a missing repository, or three rounds of failed download
  tries, writes runs/sdrl/unavailable/olmo-2-0425-1b.json and its tasks leave the queue; report and status say so.

Evaluation and exploratory measures:
- Before RL 16 samples, after RL 64 samples per problem, T 0.6. Diversity measures (approaches, equation sets,
  embedding distance) on the first 16 samples in both phases.
- Token entropy: mean next-token entropy (temperature 1) along the sampled evaluation responses. Held-out loss: mean
  token cross-entropy of the evaluation set's reference solutions (processed.json now keeps them; they are never shown
  to a model). Mixed-reward fraction: share of GRPO groups with both rewards in the first 25 updates.
- Tracking (all four studies, every condition and seed): GRPO saves the adapter every 25 updates (u25 ... u175; the
  adapter after update 200 is adapter.pt) and its resume checkpoint on the same updates; `grpo/.../track` evaluates
  u25 ... u175 and the final adapter (8 points: 25, 50, ..., 200) on the first 100 judge-subset problems of the
  study's evaluation set with 16 samples (T 0.6, evaluation seeds); the final point (u200) is not sampled again but
  taken from the rows of `grpo/.../eval` (same adapter, seeds and sampler: samples j < 16 of those problems; entropy
  pooled from per-response sums), and `track/judge` reuses the judgments of `grpo/.../eval/judge`; `track/judge`
  counts approaches for the primary study only. Two separate series are exported per run (runs/analysis/intermediate.jsonl, analysis.json
  "intermediate"): the training-batch reward of every update (mean 0/1 reward of the update's 16 x 8 rollouts on
  training problems) and the held-out tracking values (pass@1, pass@16) at the 8 points; missing points are listed as
  "not measured", never filled. `analysis.check_intermediate` verifies every arm, study and seed. Spearman
  correlations of the pre-RL quantities with pass@1 after RL. No tests.

Data: MATH training pool levels 1-5 (7,479 problems: 7,496 candidates, one equal to a MATH-500 question after
normalization dropped, 16 near-duplicates dropped, see below), GSM8K 7,473. The processed file was rebuilt from the
same pinned sources to keep the evaluation references (sha256 806fac6e...); training items are unchanged.

Unchanged from v0.1.1 (see the code): generator fine-tuning (LoRA r64, 3 epochs, lr 1e-4, same updates for both),
selection (word 3-gram Jaccard greedy max-min, k 4), student SFT (LoRA r64, lr 1e-4, 2 epochs for A and B, 16,384
target tokens per update), GRPO (200 updates x 16 problems x group 8, KL-free, eps 0.2), answer rule, prompts of the
students and generators, generation lengths 256 (GSM8K) / 512 (MATH).

Planning GPU-hours: `estimates_hours` in configs/main.json (FLOP-based estimates, not measurements); see README.

## Part 3: changes before any run (2026-12-03, code review; no task had started)

Recorded in configs/prereg.json "registration_history". Each change is in the code and covered by a test.

1. Intermediate records (the lab's recording rule: values every <= 25 updates for every compared arm and model,
   training-batch rewards and held-out evaluations kept apart, exports checked). Design v0.2.0 said "every 32 RL
   updates" for the primary study; now: snapshots and held-out tracking every 25 updates (25 ... 200) in all four
   studies (track.studies), `grpo.curve_every` 25, GRPO resume checkpoints on the same updates
   (`runtime.checkpoint_every` 25), per-update training-batch rewards in the GRPO summary ("train_rewards"), the two
   series exported separately (analysis.intermediate / intermediate.jsonl) and checked (analysis.check_intermediate,
   tests/test_fixes_20261203.py and tests/test_e2e_tiny.py). The approach judge on tracking samples stays on the
   primary study (track.judge_studies), as before. Snapshot adapters are kept (not deleted at completion); about
   7 x 138 = 966 LoRA r64 adapters in float32, roughly 260 GB (about 85 GB before).
2. Answer rule (scoring.py): a number followed by letters counted as that number ("2i", "2 i", "2n", "5x" scored as
   2 or 5), and Hendrycks' unit removal cut everything after "\text{ " ("5 \text{ and } 6" scored as 5). A tail now
   counts as a unit only when it is a \text{}/\mbox{}/\mathrm{} word or a plain unit word (a known unit, or a word of
   >= 3 letters), never i, e, pi, a connective (and, or, to, of) or a one/two-letter variable (scoring.unit_tail).
   Reference solutions still score as correct against their own gold answers: MATH train 7,498/7,498, GSM8K train
   7,473/7,473, MATH-500 500/500, GSM8K test 1,319/1,319 (0 mismatches before and after; tests/test_scoring.py).
3. Judge inputs and pilot equation sets of generator samples use "verified" (as judge.py states and selection uses);
   student evaluations use "correct" (they have no format requirement).
4. Analysis: a registered test with a registered seed not measured is "incomplete" (no t, no p, supported None; the
   values so far are shown); all-equal differences are "degenerate" (se = 0: no p; the old code gave p = 0); Holm over
   {H1, H2} only when both have a p-value.
5. Approach count, secondary: the registered measure (mean over each condition's own problems with >= 2 correct)
   stays primary for H3 and the gate. Its problem set grows with accuracy, so a second value is reported next to it:
   "approaches_common", both compared conditions of a seed (or the two settings of the gate) on the problems with
   >= 2 correct in both (judge.common_subset), with the number of such problems. No decision depends on it.
6. Near-duplicates: the exact check missed reworded copies (MATH algebra train 1509 = MATH-500 237). Rule
   (data.NEAR_DUP): character 5-gram Jaccard >= 0.5 or a shared word 13-gram between normalized questions, and equal
   gold answers. Found: MATH train 16 (dropped; pool 7,495 -> 7,479), GSM8K 0. Without the gold condition: MATH 172
   problems share a 13-gram and 251 have Jaccard >= 0.5 (template siblings with other numbers and answers; kept);
   GSM8K 4 and 4. The list is data/processed/near_duplicates.json (counts in the manifest); the data task recomputes
   it and fails on a mismatch. Dropped: algebra 304, 1509; intermediate_algebra 190, 406, 772, 896; number_theory 100,
   156, 297; prealgebra 93, 1124; precalculus 54, 438, 542, 699, 705 (train indices). Several share only the answer
   with a template sibling (e.g. multiple-choice letters); dropping them is the conservative side.
7. Leases: a worker checks that it still owns its lease before every checkpoint, snapshot, adapter and COMPLETE write
   and at every progress report (the heartbeat marks the lease lost when its directory was removed or names another
   worker, and never writes into a lease directory without an owner); a stale worker stops the task with LeaseLost
   (not counted as a failure) and never removes the new owner's lease.
8. Infilling body: stops at its first end token (item in Part 2), instead of dropping end tokens and joining the
   fragments around them.
9. Reproducibility on resume. AR sampling (students, AR generator, GRPO rollouts, evaluations): one generator per
   sequence, so a sample does not depend on its batch. Dream: diffusion_generate draws from the global torch RNG for
   the whole batch, so per-sample seeding would need a rewrite of Dream's sampler; not done. Instead, precisely: the
   global seed of a Dream batch is stable_seed of its first member, and a batch is fixed by the shard order (16
   problems per shard = one block of 16 x 16 = 256 prompts, Dream batches of 64 = 4 problems x 16 samples, taken in
   prompt-length order; fewer rows per batch when a long prompt would not fit in GPU memory, computed from the GPU's
   total memory so the batches are the same on every H100; recorded as settings.chunk_sizes of the shard). Rows are
   written per block, so a shard killed before its block is written repeats the same batches on resume; only a block
   cut while its rows were being written (some lines present) is redrawn in a different composition, and those
   samples differ from an uninterrupted run (recorded in partial.jsonl order). Left-padding width and GPU kernels
   also enter a Dream sample. GRPO snapshots are always rewritten when reached, so after a resume they belong to the
   trajectory that continues to the end; with checkpoints on the snapshot updates a resume restarts at a snapshot.
10. diversity.py docstring: the intersection is over the three sources (Dream, AR, AR'), as implemented.

Planned GPU-hours after these changes: README (tracking 33.2 -> 57.3 GPU-h; 16 fewer MATH pool problems -1.1 GPU-h;
total 1,254.6 -> 1,277.5 GPU-h, with the arithmetic).

## Part 4: Dream pilot grid widened for diversity (2026-12-03, before any run)

The study's premise is that Dream adds solution diversity between SFT and RL, so the pilot should offer Dream its
most diverse usable samplers. Change: temperature {0.6, 1.0} -> {0.6, 1.0, 1.2} (AR already had 1.2) and alg_temp
{0, 0.5} -> {0, 0.5, 1.0} (more random unmasking order for entropy and maskgit_plus); origin, which ignores alg_temp,
is run once per temperature instead of as a replicate. 12 -> 21 Dream settings (infilling pilot likewise). The rule
(most approaches among settings with accuracy >= AR(T=1.0) - 5 points), the gate, top-p 0.95 and the AR settings are
unchanged, so a too-noisy setting is still excluded by the accuracy floor. Cost: pilot 155 -> 270 GPU-h, total
1,277.5 -> 1,392.1 GPU-h (`python -m sdrl queue dry-run`); the dependency chain is unchanged (more shards, same shard
length).

## Part 5: Planned Diffusion follow-up (registered 2026-12-05, while the main study runs; nothing above changes)

The next approach if Dream's diversity does not come out: Planned Diffusion (Israel et al., ICLR 2026, arXiv
2510.18087). Plan, triggers, hypotheses H5a/H5b/H6 and cost: docs/PLAN-planned-diffusion.md (Korean). Registration:
configs/prereg.json "planned_diffusion". Settings: configs/main.json "planned". Code: src/sdrl/planned.py (tags,
annotation prompt and validator, layout, attention mask, Eq. 10 loss, sampler) and the "Planned Diffusion follow-up"
section of src/sdrl/grid.py (triggers T1/T2, tasks under planned/, executors). Tests: tests/test_planned.py,
tests/test_planned_e2e.py.

The registered design (Parts 1-4), its conditions, hypotheses H1-H4, the pilot rule and every task of the main queue
are unchanged: the follow-up's tasks are listed only after a trigger fires, under their own ids (planned/...), blocks
(pd-*) and study name (primary-pd). Code shared with the main study was refactored without changing its behaviour
(the queue of 3,150 tasks and the gate-failed queue are identical task for task, ids, dependencies, parameters and
estimates; tests/test_planned.py): student tasks built by one helper (grid.student_tasks), selection over a given set
of sources (grid.select_from), the SFT plan reads its selection task and matched condition from the task (defaults:
select/<task>/g<seed>, B), the pilot statistics take a path prefix, the judge reads the PD pilot (on "pd-pilot"),
the H1/H2 family is one function (analysis.primary_family) that the report and trigger T2 both call.

## Part 6: sft-diffusion-v0.3 additions (registered 2026-12-08, while the main study runs; nothing above changes)

Three additions, listed last in the queue under `v03/` ids: X1 long RL (A, B, C', D of the primary study to 600
GRPO updates from the same SFT adapters, held-out tracking and snapshots every 25 updates; H7a B > D, H7b B > C'
after 600 updates, Holm over the pair; budget control B after 200 vs A after 600), X2 a second judge of another
model family (microsoft/phi-4) on the registered judge's inputs (calibration, pilot, pre-RL evaluations of the
primary study) with pairwise agreement and H8 (H3 with the second judge), X3 the base student's log-likelihood of
each source's SFT data (descriptive). Design, literature, GPU hours (about 259): docs/DESIGN-v0.3.md. Registration:
configs/prereg.json "v03". Settings: configs/main.json "v03". Code: src/sdrl/v03.py. Shared code was changed
without changing the main study's behaviour: `run_grpo` reads an update count and a tracking flag only from tasks
that set them (only v0.3 tasks do), `run_judge` takes the judge model from the task when set and its input
building moved to `judge_sets`, the calibration inputs to `calibration_inputs`, the intermediate record of one run
to `analysis.run_record`. The main queue of 3,150 tasks is identical task for task (tests/test_v03.py).

## Part 7: sft-diffusion-v0.4 (registered 2026-12-15, while the main study runs; nothing above changes)

Does Dream find more distinct correct approaches than the best AR setting at the same accuracy floor when its
decoding is perturbed in ways only a diffusion model allows (early-phase token temperature, random commit order in
the early steps), against AR with the same early temperature and AR strategy prompting? Frontier pilot on the main
pilot's problems, chosen on one half and tested on the other (H9); an RL stage (study primary-path, H10a/H10b) only
when H9 holds. Design, literature, GPU hours (about 93, plus up to about 634 for the RL stage): docs/DESIGN-v0.4.md.
Registration: configs/prereg.json "v04". Settings: configs/main.json "v04". Code: src/sdrl/v04.py. Shared code was
changed without changing the main study's behaviour: the AR and Dream samplers take early-phase arguments that
default to the old behaviour, `float64_sample_tokens` reads `dream_compat.STEP` (off unless a v0.4 setting turns it
on for the early steps), `generator_messages` takes an optional approach, `measure._sample` passes the new fields
only when a setting has them. The main queue of 3,150 tasks is identical task for task (tests/test_v04.py).
