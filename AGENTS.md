# 사용자가 이렇게 말하면 바로 이렇게 한다

이 표에 있는 요청은 되묻지 말고 아래 명령을 바로 실행한다. 아래쪽 영어 안내와 다르면 이 부분이 우선한다. 명령은 저장소 맨 위 폴더에서 실행한다.

| 사용자의 말 | 할 일 |
|---|---|
| "report txt 줘", "report 뽑아", "결과 줘", "보고서 저장해" | 아래 **report 순서** 1~5 |
| "진행률", "몇 개 했어", "현황", "status" | `git pull --ff-only` → `bash scripts/run.sh status` → 아래 **진행률 쓰는 법** |

**report 순서**

1. `git pull --ff-only`
2. `bash scripts/run.sh report` (몇 분 걸린다. 명령 제한 시간은 10분 이상으로 둔다. 파일은 명령이 알아서 새로 저장한다.)
3. 출력에서 `-short.txt`로 끝나는 경로를 찾는다. 이것이 사용자가 달라는 report txt다. 저장 위치: `$WORK/reports/<날짜>/report-<노드>-<시각>-short.txt`
4. `grep '┃' <그 경로>`로 진행률 줄을 읽는다.
5. 아래 모양 그대로 답한다. 파일 내용은 옮겨 적거나 요약하지 않는다.

```
진행률: 완료/전체 (퍼센트) · 실행 중 N · 실패 N
report: <-short.txt 전체 경로>
```

**진행률 쓰는 법**: `┃`로 시작하는 줄을 읽는다(status는 화면 맨 아래, report는 위 4번). `LEFT 97 of 100   RUNNING 2   DONE 3   FAILED 0`이면 전체는 `of` 뒤의 100, 완료는 `DONE` 뒤의 3이므로 `진행률: 3/100 (3%) · 실행 중 2 · 실패 0`이라고 쓴다. `ALL DONE 100 of 100`이면 `100/100 (100%)`이다. 이 줄이 없으면 숫자를 지어내지 말고 없다고 쓴다.

**`git pull`**: 위 요청을 받을 때마다 먼저 하고, 오래 지켜보는 동안에는 한 시간에 한 번 한다. 실패하면 오류 한 줄을 알리고 지금 있는 코드로 다음 단계를 계속한다. `git reset`, `git stash`, `git checkout`으로 억지로 맞추지 않는다.

**클러스터 노드가 아닌 곳**(`/group-volume`이 없음)에서는 새 report를 만들 수 없다. 그렇게 말하고, 진행률도 클러스터에서만 확인할 수 있다고 알린다.

---

# AGENTS.md: operator guide for sft-diffusion-rl

> **Before editing** · Read this guide and the [project overview](./README.md). Follow any more specific instructions along the path to each target file. Check the working tree for existing edits and identify the relevant tests before making changes.
>
> Changing code: section 10 names the file and the test for each part.

You operate this experiment from this checkout on one H100 node: read the `status` screen, say what runs, what is left
and what failed, restart only what section 5 allows, and report to the human. If this guide and a repo file disagree,
the file is right and you tell the human.

## 1. What this experiment is

**Question.** SFT (supervised fine-tuning: training on written solutions) on one reference solution per problem pushes
a model toward one solution path, and RL (reinforcement learning; here the algorithm GRPO) can only reinforce what the
model already samples. Does adding verified, mutually different solutions from a diffusion language model to the SFT
data raise accuracy after the same GRPO budget, more than repeating the references and more than solutions from an AR
(autoregressive, left-to-right) generator made comparably diverse?

**Models.** Generators write the extra solutions: `Dream-org/Dream-v0-Instruct-7B` (diffusion, "Dream") and
`Qwen/Qwen2.5-7B-Instruct` (AR). The judge `Qwen/Qwen3-14B` decides whether two correct solutions use one approach.

**Conditions** (arms; the letter is in every run id; every condition gets the same GRPO afterwards):

| Letter | SFT data of the student |
|---|---|
| A | reference solutions only |
| B | references + k = 4 selected Dream solutions per intersection problem |
| C | references + 4 AR solutions (temperature 1.0) on the same problems |
| Cp | written C′ in documents: references + 4 solutions of AR′, the most diverse AR setting chosen by the pilot |
| D | references repeated until B's number of updates and tokens |
| E | references only, trained with the GEM loss (a diversity-keeping SFT loss) for B's number of updates |

**Studies** (each trains one small student model; dataset `math` = MATH levels 1-5, evaluated on MATH-500; `gsm8k` =
GSM8K). `primary`: Qwen/Qwen2.5-1.5B on math, training seeds 11 22 33 44 55 66 77 88. Replications, seeds 11 22 33 44
55: `rep-gsm8k` (Qwen/Qwen2.5-1.5B, gsm8k), `rep-qwen3` (Qwen/Qwen3-1.7B-Base, math), `rep-olmo` (allenai/OLMo-2-0425-1B,
gsm8k; optional: if it cannot be downloaded the queue records that in `runs/sdrl/unavailable/` and drops the study).

**One experiment** = one student x dataset x condition x seed: SFT, its evaluation, GRPO (200 updates), its
evaluation, the approach judge and the held-out curve every 25 updates. The main study has 138 experiments. Every
other queue task is shared **preparation**, in this order (names as the screen prints them): `data check` ->
`generator SFT` (both generators fine-tuned on the references) -> `generator pilot` -> `generation` (16 samples per
problem from Dream, AR and AR′, in shards) -> `selection` (builds the intersection = problems where all three
sources gave at least 4 verified, distinct correct solutions, and picks 4 per source there).

**Gate (generator pilot).** 200 MATH problems x 16 samples under 21 Dream and 4 AR settings. Per generator the code
picks the setting with the most approaches among those with accuracy of at least AR(T=1.0) minus 5 points; the gate
passes if the Dream choice has more approaches than AR′ (`runs/sdrl/pilot/decision.json`). If it fails, the queue adds
the Dream pilot once more with answer-conditioned infilling; if that fails too, the main study still runs and the
outcome is recorded as negative. The code decides; you only read the file.

**Follow-ups the queue adds by itself** (same commands; queue order: main study, Planned Diffusion, v0.6,
v0.4, v0.3, v0.5, v0.7, v0.8, v1.0, v1.1):
- v1.1 (`docs/DESIGN-v1.1-equal-compute-other-tests-2026-12-29.md`; ids `v11/...`; last in the queue; screen rows `v1.1 ...`):
  appears after the v1.0 gate has been decided. AR samples for the GPU time of the diffusion mode (H5), condition HA with 16
  experiments of 600 GRPO updates (H6, only when the gate passed), and the final v1.0 students on AMC 2023, AIME 2024 and
  AIME 2025 (`v11/tests/...`, evaluation only). Report part `== sft-diffusion-v1.1`. If it prints `CAPPED`, AR got less than
  equal time: say so with the number.
- v1.0 (`docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md`; ids `v10/...`; always listed, last in the queue;
  screen rows `v1.0 ...`): one generator (`nvidia/Nemotron-Labs-Diffusion-8B`) in AR mode and diffusion mode, its own
  hypotheses H1 to H4 (report part `== sft-diffusion-v1.0`). Tasks appear in steps: `v10/check/v1`, then the pilot,
  then after the gate (`runs/sdrl/v10/decision.json`) generation, selection and 96 + 15 experiments of 600 GRPO
  updates. Two screen lines need a report and no action: `v1.0 blocked: ...` (the generator cannot be used;
  `runs/sdrl/v10/blocked.json` holds the reason; the v1.0 tasks left the queue) and `v1.0 gate not passed ...`
  (registered negative outcome; only conditions AA, AX, AP, R run). A low share of finished answers stops no
  reference or pool task (since 2026-12-25; the shares are in the report's pilot lines). A task that still fails with
  `EarlyStop` had not one well-formed answer in 16 problems, so the generator is broken: report its message and the
  task's `partial.jsonl` path. Shards that the older rule cut are continued from their saved rows by `run.sh`.
  `report` also writes the v1.0 tables, denominators and left-out runs to `runs/analysis/v10/` (part
  `== sft-diffusion-v1.0 records`; no task belongs to it). If that part prints `NOT DISTINCT`, report it at once: the two
  modes gave the same texts and a person decides whether the main experiment goes on.
- Planned Diffusion (PD; `docs/PLAN-planned-diffusion.md`; ids `planned/...`; screen rows `PD ...`; condition `B_PD`).
  Added when trigger T1 holds (the gate failed for Dream and for infilling) or T2 holds (primary study: all GRPO
  evaluations of B, D and Cp are done and H1 or H2 is not supported); recorded in `runs/sdrl/planned/trigger.json`.
- v0.7 (`docs/DESIGN-v0.7-noise-placement-2026-12-17.md`; ids `v07/...`; always listed, last in the queue, waits
  for `pilot/decide` and the v0.4 pilot): 55 preparation-type tasks (screen block `v0.7 noise placement`), no
  experiments row; its result is the `== sft-diffusion-v0.7` part of the report (H18, H19).
- v0.8 (`docs/DESIGN-v0.8-solution-paths-2026-12-17.md`; ids `v08/...`; always listed, last in the queue, waits for
  `select/math/g1`): 16 experiments on stored solutions (conditions `P1`, `P2`; screen row `v0.8 ...`) that test how
  many distinct solutions per problem the student needs before RL (H20, H21). Its report part
  `== sft-diffusion-v0.8` also prints the coverage at N samples from stored judgments (no task, no test).
  Preparation line `v0.8 path-count data` = the one task `v08/select/paths/...` that writes the `P1` and `P2`
  lists; in `--full` the 112 tasks of the 16 experiments are the stage `v0.8 path-count runs`. The control is
  condition `B` of the primary study: those runs are read, never run again, so H20 prints `incomplete` until
  the primary `B` runs of the same seeds are done as well.
- v0.6 (`docs/DESIGN-v0.6-diversity-for-rl-2026-12-16.md`; ids `v06/...`; always listed, waits for `select/math/g1`):
  32 experiments on stored solutions (conditions `B_HI`, `B_LO`, `M_D`, `M_A`; screen row `v0.6 ...`) that test whether
  the diversity of the diffusion solutions helps RL (H16, H17).
- v0.4 (`docs/DESIGN-v0.4.md`; ids `v04/...`; always listed): a pilot of perturbed Dream decoding against AR; an RL
  stage (conditions `B_X`, `S_X`) follows only if its hypothesis H9 holds (`runs/sdrl/v04/decision.json`).
- v0.3 (`docs/DESIGN-v0.3.md`; ids `v03/...`; always listed, last): GRPO to 600 updates for A, B, Cp, D of the
  primary study (32 experiments, screen row `v0.3 ...`), a second judge (`microsoft/phi-4`), a data-fit measure.
- v0.5 (`docs/DESIGN-v0.5-additions-2026-12-16.md`; ids `v05/...`; always listed, after v0.3): a judge task on stored
  solutions, seven pilot settings, the OLMo student on MATH (screen row `v0.5 ...`); a student stage (conditions
  `B_U`, `S_R`, `S_V`) follows only if H2 of the primary study is supported (`runs/sdrl/v05/stage.json`).

**What counts as the result.** Registered in `configs/prereg.json`: one-sided paired t-tests over seeds, alpha 0.05.
Primary (primary study, Holm adjustment over the pair): H1 B > D and H2 B > Cp on pass@1 after GRPO (pass@1 = mean
accuracy over the 64 evaluation samples per problem). H3: approach count before GRPO, B > Cp and B > A. H4: pass@k AUC
(mean of pass@k, k = 1..64) after GRPO, B at least A minus 1 point. Recorded only: B > C, B > E, B > A. Results exist
only in the report and `runs/analysis/analysis.json`; `status` shows progress only.

## 2. Commands (run from the repository root)

    bash scripts/run.sh                                                    # start this node's workers
    bash scripts/run.sh status [--full] [--watch [SECONDS]] [--all-nodes]  # the screen of section 3
    bash scripts/run.sh report                                             # write one text file and its short copy for Overleaf, print both paths
    bash scripts/run.sh retry-failed                                       # not used: a new node with run.sh tries STOPPED tasks again

- `bash scripts/run.sh` stays in the foreground until the queue is done or it is interrupted. In order it: removes
  `runs/STOP`; runs setup if this code version has not been set up; gives STOPPED tasks a fresh failure budget
  **only** when this checkout is newer than the code that failed, or at most twice under the same code (it prints
  how many were tried again and how many stay STOPPED); starts model downloads in the background; tests every GPU of this node with a real calculation
  and a time limit (`src/sdrl/gpu_check.py`) and starts workers on the good ones only: a GPU that fails twice or whose
  memory another program holds gets none (`BROKEN GPU <id>: <reason>`), a pair for 2-GPU tasks is made of good GPUs, and
  with no good GPU it takes no task and exits with code 5 (`NODE BROKEN`). A worker of an earlier start that still runs
  here keeps its GPU and is followed, not doubled; at the end prints status and writes the report. Interrupting
  it (Ctrl-C or TERM to this script) stops this node's workers; their tasks resume later from the last checkpoint.
- `status` only displays. `--full` adds every detail section (`--all-nodes` then also lists gone workers). `--watch`
  redraws forever and never returns: leave it to humans. "setup has not run yet" as its answer: report that.
- `report` writes `$WORK/reports/<UTC date>/report-<host>-<YYYYmmdd-HHMM>.txt` (full status, analysis, every failure record with
  the end of its traceback) and rewrites `runs/analysis/analysis.json` and `intermediate.jsonl`.
- Always go through run.sh: it calls `python -m sdrl ...` with the right config and environment.

## 3. How to read the status screen

Layout of the default screen (drawn by the status code from invented records; hosts and numbers are not real):

    sft-diffusion-rl status · code 98d6049 · 2026-12-15 22:34 KST
    counts: one = one experiment run
    preparation (shared tasks, not experiments): 3 of 12 done, 2 running
      generator pilot  3 of 6 done · 1 restart by themselves · 1 waiting · 1 STOPPED
      generation       0 of 5 done · 2 running · 2 can start · 1 waiting
      selection        0 of 1 done · 1 waiting · waits for generation
    idle (1 node): waiting for work: 5 wait for an earlier step, 1 STOPPED after failures

     needs attention (3 tasks)
       pilot/gen/dream-a/shard03 · n02 · STOPPED · TypeError: sequence item 3
       pilot/gen/dream-b/shard00 · n03 · restarts by itself · RuntimeError: x
       gen/ar/math/g1/shard001 · n01 · hung · no progress > 30 min

     nodes 1 working · 1 idle (n04) · 1 silent >30 min (n01)
       n01   3 tasks running: 2 preparation (generation), 1 qwen2.5-1.5b math (RL)

     experiments        done/total   running    left  failed   finish (KST)
     qwen2.5-1.5b math         0/2         1       2       0   unknown
     total                     0/2         1       2       0   12-15 23:34–12-16 00:34

    ┃ LEFT 2 of 2   RUNNING 1 + 2 preparation tasks   DONE 0   FAILED 0   WAITING 1
    ┃ finish 12-15 23:34–12-16 00:34 KST (in 1–2 h) · 1 node, 1 GPUs working

- **Title, unit line**: `code` is this checkout's git commit; KST is UTC+9. Table and box count experiments, not tasks.
- **Preparation lines** (until all preparation is done): the total, then one line per unfinished stage with its
  queue tasks per state, ending in `error: ...` (that error stopped the stage) or `waits for <stage>`.
- **`idle (N nodes): <reason>`**: why live workers hold no task: `waiting for work: N wait for an earlier step, N
  running elsewhere, N STOPPED after failures`; `parked after failures ...` (section 5.1); `queue complete`. `other code
  version: N running task(s) ...` = those nodes are busy with tasks this checkout does not list. `N finished task(s) made
  with another version of the scorer / other settings` = results in use as they are, listed in the report. `STOP REQUESTED` = the file `runs/STOP` exists.
- **needs attention**: `task id · node · kind · last error`; equal errors merge into `N tasks <kind> · error · nodes`.
  Kinds: `STOPPED`, `restarts by itself`, `restarts from the same point` (started 3 times or more without saving more
  than before), `hung`. A `✗` line means the screen's own counts disagree.
- **nodes**: `working` = holds a running task; `idle` = live workers without a task; `silent` = holds a running task
  with no progress record for 30 min or no lease heartbeat for 5 min. Then one line per working node: its tasks as
  `preparation (<stage>)` or `<student> <dataset> (<step>)`; steps are SFT, SFT eval, RL, RL eval, curve.
- **experiments table**: one row per student and dataset (`PD `, `v0.4 `, `v0.3 `, `v0.5 `, `v0.7 `, `v0.8 `, `v1.0 ` prefixes for follow-ups; finished
  rows fold into `finished (N stages)`). `finish` stays `unknown` until finished tasks give a measured speed.
- **Box** (always the last two lines): `LEFT = total - DONE = RUNNING + FAILED + WAITING`. RUNNING = experiments with
  one of their own tasks on a GPU (WAITING while it only waits for a new worker); `+ N preparation tasks` = shared preparation on GPUs now,
  so `RUNNING 0 + 64 preparation tasks` early in the run is normal. FAILED = experiments with a STOPPED task. Second
  line: until preparation is finished it ends with `· preparation N of M done (P%)`: while that number rises the
  run is working even when DONE does not move. Before that, the finish estimate, or `no node is working · start: ...`, `no task found ...`, or `ALL DONE ...`.

State words of a queue task:

| Word | Meaning | What you do |
|---|---|---|
| done | its `COMPLETE.json` exists | nothing |
| running | a live worker holds its lease | nothing |
| can start | its inputs are done, no worker took it yet | nothing while nodes work; section 6 if none does |
| restart by themselves / restarts by itself | failed once (the limit is 2), or its node went silent; another worker continues it (sections 5.1 and 8.1) | nothing; list it in the report |
| waiting | an earlier step it depends on is not done | nothing; read the line of the stage it waits for |
| STOPPED | failed 2 times; no worker takes it, and everything after it waits, until the failure records are cleared | collect the error and report; restart only as R3 |
| hung | running, no progress record for over 30 min | sections 5.1 and 6 |

`--full` (and the status part of the report) ends with a table of one row per stage and a box that count **queue
tasks**, with FAILED = STOPPED + restarting: keep those numbers apart from the experiment counts above. It adds each
STOPPED task with its last error, running tasks with progress, per-GPU worker lines and `health` (older code on a
node, disk free, stuck tasks).

## 4. Where things are

`$WORK` = `/group-volume/<user>/sft-diffusion-rl`; `runs` in the checkout is a link to `$WORK/runs`. Every path below
is safe to **read** (`cat`, `tail`, `grep`, `ls`); `.pt` files are binary, list them only.

| Path | Content |
|---|---|
| `runs/sdrl/<task id>/` | one queue task: `task.json`, `progress.json`, `COMPLETE.json` (the finished marker) and, by kind, `latest.pt` (training checkpoint), `partial.jsonl` (samples so far), `judgments.jsonl` (judge cache), `snapshots/u25.pt ...`, `adapter.pt`; `chunks.jsonl` (Dream batches) and `<name>.partial.jsonl` (evaluation responses) of a running task, saved about once an hour (`SDRL_SAVE_SECONDS`); another node continues from them |
| `runs/.failures/<key>.json` | per failed task: `task`, `count`, `worker`, `time`, `error` (end of the traceback), `node_fault` / `node_faults` (failures the GPU check puts on the node, not in `count`); key = `sdrl__` + task id with `/` written as `~` |
| `runs/.leases/<key>/owner.json`, `runs/.workers/*.json`, `runs/queue-logs/*.jsonl` | who runs a task now (worker = host:gpu:pid, start, last heartbeat); worker heartbeats with state and idle reason; finished tasks with the hours of the attempt that finished them (`$WORK/.h100-ops/attempts/` has every attempt) |
| `runs/analysis/analysis.json`, `intermediate.jsonl` | the numbers behind the report |
| `$WORK/logs/queue-<host>-gpu<ids>.log` | worker log; lines `start <id>`, `done  <id> in ...h`, `FAIL  <id> (n/2): <error>`, `WAIT  ...`, `LOST  ...`, `STALL ...`, `NODE FAULT ...`, `queue idle: ...`, `stopping this worker: ...` (section 5.1) |
| `$WORK/logs/prefetch-<host>.log` | Model download log |
| `$WORK/reports/YYYY-MM-DD/` | Full reports and short copies by UTC date. Old reports in `logs/` stay in place. |
| `configs/main.json`, `h100.json`, `prereg.json` | settings, pinned model commits, the registration (holds the sha256 of both configs and the data) |

## 5. What you may do, and what you must never do

**On your own:**
1. Run `status`, `status --full`, `status --full --all-nodes` and `report` at any time; read any file.
2. Start `bash scripts/run.sh` on **this node**, in cases R1-R3 only. If this node's run.sh still runs, interrupt it
   and wait until it has exited. Then both checks must pass: no worker of this node is alive (this host is on no
   nodes line and `--full` lists no live worker for it), and `nvidia-smi` shows no process on any GPU of this node
   (the model server that runs you may hold one; it counts). The command does not return for hours: start it the way
   the human told you to run long commands, and ask before the first start if you were not told.
   - R1. Work is left, nothing is STOPPED, and this node has no live worker although it ran workers before
     (`$WORK/logs/queue-<this host>-gpu*.log` exist, none ending in `stopping this worker`). Tasks resume from
     their checkpoints.
   - R2. `status --full` on this node prints `WARNING <task>: no progress record for ... and this node's GPUs are
     idle (hung? ...)`. Without that WARNING a `hung` task may only be slow: wait and report.
   - R3. Tasks are STOPPED and the human has told you the cause is fixed. Run `report` first and keep its path
     (a start can reset failure records). Never run `retry-failed` yourself: it clears every record, and repeated
     clearing is what kept two failing tasks rerunning for six days (12-09 to 12-15). If a task is STOPPED again
     after the start, stop and report.
3. Leave to the queue what section 5.1 lists.

**Never, whatever the screen says:**
- Delete, move, rename or edit anything under `$WORK`: task outputs, checkpoints, `.leases`, `.failures`, `.workers`,
  logs, analysis, model cache. When disk is low, report the free space.
- Create `COMPLETE.json`, a lease or `runs/STOP` by hand. A task is done only when its own worker wrote the marker.
- Edit `configs/`, `data/`, `docs/`, `src/`, `scripts/` or `tests/`, or run `git checkout`, `git commit`. (`git pull --ff-only` is allowed, see the top of this guide.)
  Seeds, thresholds, the pilot rule and gate, the selection rule and the analysis are registered; changing one so
  that a task passes or a result differs is never yours to do. Code fixes come from the human.
- Set `SDRL_WORK`, `SDRL_ALLOW_ANY_WORK`, `SDRL_PYTHON` or `PAIRS`, set `GPUS` to anything but a list the human gave
  you, or install or download by hand.
- Start run.sh while workers of this node are alive or any process holds one of its GPUs, or act on another node.
  The repo has no command for another node: name the node and ask the human.
- State a number you did not read from the status screen, the report file or a file under `runs/` in this session.
  Give its source next to it; a missing value is "not measured"; a test printed as `incomplete` has no outcome yet.

**Stop and report** whenever a failure is not R1, R2 or R3: a STOPPED task before the human confirmed a fix, a worker
log ending in `stopping this worker`, `no task found`, or anything this guide does not cover.

### 5.1 What the queue handles by itself

| What happens | What the queue does | Log line |
|---|---|---|
| a task fails once | the next try goes to another node when one is live, else to another GPU of this node; the second failure makes it STOPPED | `FAIL` |
| a node dies | its tasks are taken over after 15 min; not a failure | - |
| a worker dies by itself (SIGSEGV, SIGKILL of the memory limit) | its task gets one failure (`worker killed by signal N`; none when the worker had been asked to stop) and run.sh starts a new worker on that GPU, at most 3 times | `was killed by signal`, `a new worker takes over` |
| the shared volume is full or does not answer | the worker waits and tries again; not a failure | `WAIT` |
| one finished record stays unreadable while the volume works | after about 5 min the queue goes on without it; the task is not run again and what depends on it waits: report the file | `stays unreadable` |
| a `COMPLETE.json` is damaged | the next worker keeps it as `COMPLETE.invalid.<id>.json` and runs the task again from what it saved | `was damaged` |
| run.sh is started twice at once on a node | one worker per GPU (node-local lock); the second start follows the workers of the first | `another run.sh of this node` |
| a task hangs (2 hours without progress or a file written) | the worker restarts and tests its GPU; with a good GPU the hang counts as one failure; the task continues from what it saved | `STALL` |
| a GPU breaks while a task runs | after every failure or hang the worker drops its models and tests its GPUs. A broken one: the failure is recorded with `node_fault` and does not count against the task (unless GPUs on 3 nodes broke under it), the worker ends with exit code 5 and the task goes on from its last save elsewhere | `NODE FAULT`, `stopping this worker: broken GPU` |
| CUDA of the worker process is spoiled (device-side assert) but its GPU is good | the failure counts and the worker process restarts itself | `the worker restarts` |
| a GPU passes the check but looks bad: 3 different tasks failed in a row on it, or 2 hung, and none finished in between | the error names the GPU, 2 tasks hung, or another program holds its memory: its worker stops. Otherwise it takes other kinds of task, or parks while other workers are live; as the last live worker it rests 5 times (31 min in all) and then stops | `stopping this worker`, `parked` |
| under 30 GB free disk, or a model is being downloaded | it waits; not a failure | `WAIT` |
| another worker took the task over | it drops the task; not a failure | `LOST` |

## 6. When status shows X, do Y

| Status shows | Do |
|---|---|
| `RUNNING 0 + N preparation tasks` with nodes working, or `idle (...): waiting for work` with nothing STOPPED | Normal: experiments wait for preparation. Report the preparation lines. |
| `STOPPED` in a stage line, under needs attention or in an idle reason | Read `runs/.failures/<key>.json` and that node's worker log, run `report`, report to the human. Restart only as R3. |
| `hung` under needs attention, or a node under `silent` | Run `status --full` on that node. WARNING line with idle GPUs: R2. Otherwise wait, look again later, report it. |
| `no node is working · start: ...`, work left, nothing STOPPED | R1 on this node. Other nodes: ask the human. |
| idle reason `parked after failures`, `STOP REQUESTED`, or a `✗` line (`summary does not add up`, `screen counts disagree`) | Report the line as printed, with the failure records if any; change nothing and wait. |
| `health`: `<node> ... runs code X, this checkout is Y`, or `disk free ...` with "tasks refuse to start below 30 GB" | Report the line; updating code and freeing disk are the human's steps. |
| a `PD ` row or a `v0.4 ` row appears in the experiments table | A registered trigger fired. Report it with `runs/sdrl/planned/trigger.json` or `runs/sdrl/v04/decision.json`. |
| a `<name>/queue-error` task is STOPPED (`v08/queue-error`, `v07/queue-error`, ...) | That follow-up could not be listed (code or its `configs/<name>.json`); the main study and the other follow-ups go on. Report the error line; never edit the config and never restart for it. |
| a `v0.8 ` row shows 0 running while primary rows run | Normal: v0.8 is last in the queue and waits for `select/math/g1`. Report it as waiting. |
| `ALL DONE` | Run `report` and give its path. Quote results only from that file. |

## 7. How to report to the human

Short plain text, every number copied from the screen or the file named next to it:
1. The title line's time and code version; the box line exactly as printed; the preparation total line if shown.
2. Nodes: working, idle (with the idle reason), silent, and nodes that ran before but are missing now.
3. Each STOPPED, hung or parked item: task id, node, failure count, the **last line of the error** from
   `runs/.failures/<key>.json`, and the log path `$WORK/logs/queue-<host>-gpu<ids>.log`.
4. What you did (case R1, R2 or R3, node, time, the report path saved before a restart, what the next status
   showed), or that you did nothing; then what you need from the human: a fix, a decision, a start on another node.
5. Results only when asked, copied from the report file, with its path.

## 8. Watching over hours (a monitor that checks again and again)

Live workers do not mean the run advances. On 12-16 a monitor reported another experiment "normal" for 21 hours
while one task was started over 30 times, and reported this queue as stopped (box at DONE 31 of 170, RUNNING 0)
while preparation was advancing (bug board SDRL-001). The same weakness as in that other experiment existed here
(SDRL-002): a Dream generation shard or an evaluation of several hours had no save point. Since commits `6c2c0ed`
and `12f0aa8` (2026-12-17) these tasks save and continue (8.1), and since `196d109` the box carries the preparation
progress. The rules of 8.2 to 8.5 stay in force: they are how the next case of this kind is caught on the first day.

### 8.1 What continues after a node stops

| Task | What is saved, and when | Where (in `runs/sdrl/<task id>/`) | Lost at a stop |
|---|---|---|---|
| training (SFT, RL) | the state after every update: `latest.next.json` first, then `latest.pt`, then `latest.json` | `latest.pt` + `latest.json` | the update that was running; a kill between the files loses nothing |
| generation shard, AR | rows after every block | `partial.jsonl` | the block that was running |
| generation shard, v1.0 (`v10/...gen...`) | rows after every block: 4 problems in AR mode, 1 problem in diffusion mode; a start that continues prints `sampling continues: N of M responses ...` | `partial.jsonl` | the block that was running |
| generation shard, Dream | every finished batch of the running block, about once an hour and at once on SIGTERM/SIGINT; the rows of a finished block go to `partial.jsonl` | `chunks.jsonl`, `partial.jsonl` | nothing on a stop signal; up to one hour on a hard kill |
| evaluation (SFT eval, RL eval, curve) | finished responses, same rhythm | `<name>.partial.jsonl` | the same |
| judging | finished judgments (cache) | `judgments.jsonl` | the call that was running |

`chunks.jsonl` and `<name>.partial.jsonl` are removed by the task once their rows are in the result, so a finished
task has none. A start that continues prints `sampling continues: N of M responses were saved before the restart`
(evaluation) or `sampling continues: N batch(es) were saved before the restart` (Dream) in the worker log
(`$WORK/logs/queue-<host>-gpu<ids>.log`). In `status --full` a running task shows `update N of M` or
`sampled N of M`. A stored batch or response is used only when prompt, seed, sampler settings and adapter are the
same, so a continued task gives the same rows as an uninterrupted one. `SDRL_SAVE_SECONDS` is the save interval
(3600); do not set it.

### 8.2 Before the first check

1. `git merge-base --is-ancestor 12f0aa8 HEAD; echo $?` in the checkout prints `0` when this code has the
   continue-after-stop change. Any other number: run `git pull --ff-only` and check again; if it is still older, report "this checkout is older than 12f0aa8".
2. `status --full` health: `<node> ... runs code X, this checkout is Y` names nodes on another commit. A node on
   code older than `6c2c0ed` starts a long Dream shard or evaluation from its beginning after every stop. Report those
   nodes at once; updating them is the human's step.

### 8.3 At every check

Check every 30 to 60 minutes with `bash scripts/run.sh status`; use `status --full` when a rule below asks for it.
Read logs with `tail -n 50` or `grep`, never whole.

1. Write down the time, the box numbers (DONE, RUNNING, FAILED, WAITING) and `preparation N of M done (P%)` from the
   end of the box, plus the preparation lines at the top. Compare them with the previous check. Until preparation is
   finished the preparation number is the one that moves; DONE stays where it is until the experiments start. That
   is normal, and `RUNNING 0 + N preparation tasks` is not "stopped".
2. Read `needs attention` and the `idle (...)` reason every time and copy every line, also when nothing failed.
3. Nothing rose for 2 hours while tasks are running: do not report "normal" and do not report "stopped". Run
   `status --full`, read the progress of the running tasks and the last 50 lines of one running node's worker log.
   `done  <id>` lines or rising `update` / `sampled` numbers: verdict `slow`, say how far.
4. Count restarts yourself; this screen has no line for them: `grep -h "start <task id> (" $WORK/logs/queue-*.log | wc -l`
   for a task that is running at two checks in a row on different nodes. Started 3 times or more without a `done`
   line: verdict `restarting`. Then look for `sampling continues:` after its last `start`. A higher number than at
   the earlier start: it keeps its work, nodes are only short-lived. No such line although the earlier start ran for
   over an hour, or the same number twice: the task does not keep its work. Report it as a finding with the task id,
   the start count and the log lines.
5. A training that restarts is normal when its `update N` rises between checks. The same update after two more
   starts: finding.
6. A report says what changed since the previous check, not only what the screen shows now.

### 8.4 The verdict of a check: one word, with its evidence

| Verdict | Evidence you must have read in this session |
|---|---|
| `advancing` | DONE (or the preparation number, or the saved rows of every restarted task) is higher than at the previous check |
| `slow` | DONE is the same for 2 hours or more, and the progress text of a running task rose; say from what to what |
| `restarting` | the same task id started again since the previous check; say how often and whether its saved amount rose |
| `stopped` | no node is working, or everything left is STOPPED or waits for a STOPPED task |
| `not checked` | you could not read the screen, the log or the file; say which |

Never write "normal", "fine" or "no problem" without the numbers of two checks next to it. One screen alone proves
nothing: the 12-16 screen looked the same at every check.

### 8.5 What a check report looks like

```
check <n> · <time KST> · code <commit> · previous check <time KST>
box now:      <first box line as printed>
box before:   DONE <n> RUNNING <n> FAILED <n> · preparation <n of m>
verdict:      <one word of 8.4> · <the evidence, with numbers>
attention:    <every line as printed, or "none">
restarts:     <task id · starts since the previous check · saved before -> now, or "none">
nodes:        <working / idle / silent names; nodes on another code version>
done by me:   <command, node, time; or "nothing">
for you:      <what needs a human, one line each; or "nothing">
```

Keep your own table of checks (time and box numbers) in your notes or in the reports themselves, never in a file
below the work directory.

## 9. Results report (you run it and send the numbers)

The human does not log in to read results. Producing the report file and sending its content is your task.

When:
- whenever the human asks for results or numbers;
- at a check where a preparation stage or an experiments row finished since your last results report, at most once
  every 6 hours;
- at `ALL DONE`, once;
- before a restart of case R3 (section 5), as before.

How (CPU only, starts nothing on GPUs, safe to repeat; never two at the same time):
1. `bash scripts/run.sh report`. It rewrites `runs/analysis/analysis.json` and `intermediate.jsonl` and writes
   `$WORK/reports/<UTC date>/report-<host>-<YYYYmmdd-HHMM>.txt`; it prints the path.
2. List its parts: `grep -n "^== " <file>`. Read the parts you send with `sed -n '<from>,<to>p' <file>`; do not
   print the whole file.
3. Send, in this order: the file path and the title line of its status part (time, code); the box lines; the
   `== pilot decision` part (chosen settings and the diversity check) once it exists; from `== analysis` every
   hypothesis line (H1 to H4 and the secondary lines) with mean difference, p-value and verdict; then the same lines
   of each follow-up part that has finished runs (`== Planned Diffusion follow-up`, `== sft-diffusion-v0.3` to
   `== sft-diffusion-v0.8`, `== sft-diffusion-v1.0`). From `== sft-diffusion-v1.0 records` send the lines `modes`,
   `DEVIATION`, `H1 problems`, `eligible problems`, `HI and LO`, `what may be written` and the GPU-hour table as printed;
   its differences are `recorded`. Parts that print `not finished yet`, `disabled` or `incomplete` are listed by name only.
   From `== sft-diffusion-v0.8` send H20 and H21, then the `coverage at N` rows as printed, under the word
   `recorded` (or its `not available: ...` line).
   `== manuscript values` (tagged lines `AUC`, `INTER`, `TRACK`, `GEN`, `EX`, `RLGAIN`, `LONGRL`, `FIT`, `COMPUTE`,
   `ZERO`) holds recorded values for the paper's figures and tables: send the whole file when the human asks for
   them; do not copy these lines into a results report.

**Short copy for Overleaf (user rule, 2026-12-24).** `report` also writes `<report name>-short.txt` next to the full
file: at most 60 KB, so the human can copy all of it and paste it into Overleaf. The last line that `report` prints
names it. When the human asks for the report, give this file. `scripts/short_report.py` makes it: it copies lines of
the full report unchanged (tests and verdicts, status box, failures and the newest study first) and says how many
lines each part left out. Values it leaves out are in the full file. A new report section must keep its test lines in
the short copy; the three paper repositories (opd-multilingual, sft-diffusion-rl, offpolicy-misranking) share this
script, so change all three together.

Rules for the results you send:
- Copy numbers, test lines and verdict words exactly as the file prints them, with the file path next to them. Never
  compute a mean, a difference or a percentage yourself, and never round.
- A value the file prints as missing stays missing: write the word it prints (`incomplete`, `not finished yet`, `-`). Do not fill it from the
  status screen, from an older report or from a log.
- Do not judge the outcome ("the method works", "the hypothesis failed"). The file states each registered test and
  its verdict; you pass them on.
- Lines the file marks `recorded`, `unadjusted`, `exploratory` or `no test` have no verdict. Send them under that
  word, after the hypothesis lines, and never write `supported` or `not supported` next to them.
- Say which runs the numbers cover: copy the done/total counts from the title or status part of the same file. A
  table from a half-finished stage is labelled as such.
- If the command fails or the file lacks the results part, copy the error lines and the command's last 20 lines.
  Do not rerun it more than once, and change nothing to make it pass.

What a results report looks like:

```
results <time KST> · code <commit> · file <path>
covers:   <box line as printed>
pilot:    <chosen diffusion and AR settings; diversity check line>
H1 ...:   <line as printed, with its verdict>
...
follow-ups: <part name: its hypothesis lines, or "not finished yet">
errors:   <analysis error lines, or "none">
```

## Model-output parsing (2026-12-20, after two PlannedStops)

Any step that parses text written by a model (annotation, judge, plan) must: (1) repair harmless format slips in code
and record the repairs per row, never change the source text; (2) stop early with the reasons once the running pass
rate clearly cannot meet its gate (see `grid.early_annotation_stop`); (3) keep real failure shapes seen on the cluster
as test fixtures (`tests/test_planned.py::MESSY_ANSWERS`). Tests with hand-written well-formed answers alone are not
enough: v1 (25.5%) and v2 (28.3%) both passed every CPU test and failed only after the full run.

## 10. Changing the code (not for the operator on a node; section 5 forbids edits there)

| Part | Files in `src/sdrl/` | Tests in `tests/` |
|---|---|---|
| commands, `scripts/run.sh` | `cli.py` | `test_cli.py` |
| queue, broken GPU, hangs, leases | `gpu_check.py` (same file in every cluster project: never edit it here alone), `grid.py` (`_run_queue`, `next_task`, `node_fault`, `Health`, `StallWatch`, `_after_restart`, `_rest`), `lease.py` (`gone`, `worker_ended`, `left_to_others`, `record_failure`), `storage.py`, `stopping.py`, `run.sh` (`good_gpus`, `live_workers`, `lock_gpu`, `worker_died`) | `test_gpu_node.py`, `test_past_holes.py`, `test_gpu_check.py`, `test_broken_gpu.py`, `test_fixes_2026*.py`, `test_queue_status.py` |
| status screen | `status.py`, `status_box.py` | `test_status_box.py`, `test_status_compact.py` |
| save and continue | `resume.py`, `train.py` | `test_resume.py` |
| data, model downloads | `data.py`, `models.py` | `test_cli.py`, `test_local_models.py` |
| analysis, manuscript values, short report | `analysis.py`, `paperdata.py`, `scripts/short_report.py` | `test_analysis.py`, `test_paperdata.py`, `test_short_report.py` |
| follow-ups | `planned.py`, `v03.py` to `v08.py` | the test file of the same name |
| v1.0 and its generator | `v10.py`, `nemotron.py` | `test_v10.py` |
| v1.1, equal GPU time and other test sets | `v11.py` | `test_v11.py` |
| v1.0 records, files and manuscript tables (report only) | `v10_records.py` | `test_v10.py` (`-k "records or reading"`) |

`configs/prereg.json` holds the sha256 of every registered file (`config_sha256`, the `files_sha256` blocks). After an
allowed change to one of them record the change and update its hash there (`test_prereg.py`, `test_v10.py`).
Tests run on the CPU with tiny models; they say nothing about results on H100.

<!-- guide-maintenance:begin -->
## Maintaining this guide

- When the workflow changes, check `scripts/run.sh`, `src/sdrl/__main__.py`. Trace a command from its shell entry to the Python handler. Distinguish code checks from measurements and keep the original run identifiers with exported results.
- Update the affected paths, generated outputs, verification command and pass criteria here. Record any change to the release procedure.
- For a new repository, inspect its own code and configuration first. Include a root `AGENTS.md` with its purpose, editable sources, build, checks and release steps in the first commit. Verify the file on the remote branch after pushing.
<!-- guide-maintenance:end -->

<!-- local-model:begin -->
## 로컬 모델에 맡겨 볼 일

새 PC에서 Muse Glimmer 30B나 Qwen4-35B-A3B 같은 로컬 모델로 작업할 때 이 목록에서 고른다. 두 모델은 글과 이미지를 읽고 글만 쓴다. 이 저장소에서 돌려 본 기록은 아직 없으니(2026-12-29) 한 번에 한 가지만 맡기고, 위 규칙과 검사로 결과를 확인한다.

- `src/sdrl/diversity.py`의 풀이 다양성 계산에 같은 풀이만 있거나 풀이가 하나인 입력 시험 작성
- `src/sdrl/status.py`의 상태 화면에서 받지 못한 모델과 실패한 작업이 섞여 보이는 경우 찾기와 `tests/test_status_compact.py` 보강
- `scripts/short_report.py`의 표 고르기에서 최신 실험 표가 빠지는 보고서를 찾아 `tests/test_short_report.py`에 시험 추가
- `data/processed/near_duplicates.json`의 문항 쌍을 `data/processed/processed.json` 본문에서 찾아 같은 문제·숫자만 다른 문제·다른 문제로 분류
- `data/calibration/approaches.json`의 문제별 풀이 방법 목록을 읽고 이름만 다르고 실제로 같은 방법인 항목 표시
- `docs/DESIGN.md`의 비교 조건 설명과 `src/sdrl/grid.py`의 작업 이름을 대조해 다른 표기 찾기
- `src/sdrl/resume.py`의 이어하기에서 덜 쓰인 저장 파일을 만났을 때의 시험을 `tests/test_resume.py`에 추가

로컬 모델만으로 안 되는 일:

- GPU에서 도는 풀이 생성, SFT와 GRPO 학습
- 등록한 판정 모델과 채점 규칙의 변경 판단
- 실험 결과 해석과 다음 설계 결정
<!-- local-model:end -->
