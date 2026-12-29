#!/usr/bin/env bash
# sft-diffusion-rl on H100 nodes (docs/DESIGN.md, design v0.2.0). Three commands, the same on every node:
#   bash scripts/run.sh                  setup (once, shared by all nodes: python env, data check), then
#                                        workers on every GPU of this node until the queue is done, then the report.
#                                        Run it on each of the 4 nodes; they share the queue through $WORK. Ctrl-C
#                                        stops this node's workers and releases their tasks (another node or a
#                                        restart resumes them from their last checkpoint). At a start, STOPPED
#                                        tasks are tried again when this checkout is newer than the code that failed
#                                        (a fix may be in), or at most twice under the same code; after that they stay
#                                        STOPPED, so nodes that restart often cannot rerun a failing task without end.
#   bash scripts/run.sh retry-failed     a person, after fixing the cause: clear every failure record
#   bash scripts/run.sh status [--full] [--watch [s]] [--all-nodes]   needs attention, nodes line, stage table, summary box
#                                        last; --full adds time left (KST), stages, unfinished tasks by what
#                                        happens next, generators, study x seed x condition grid, nodes (V8 layout)
#   bash scripts/run.sh report           one text file (status, pilot decision, intersection difficulty, judge
#                                        calibration, H1-H4 with Holm, secondary, exploratory tracking, per-seed values,
#                                        generators, reward curves, GPU hours, failures); prints its path, then the path
#                                        of a short copy (60 KB at most) to paste into Overleaf
# Storage: code in this checkout (code only), everything else under $WORK = /group-volume/<user>/sft-diffusion-rl
# (SDRL_WORK overrides; a WORK outside /group-volume needs SDRL_ALLOW_ANY_WORK=1). Models: shared HF cache
# /group-volume/data/hf_home when it exists and is writable, else $WORK/hf; hf-mirror.com with huggingface.co as
# fallback. No other network access is needed (the data file is in the repository).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
[ -f "$REPO/.cluster_env.local.sh" ] && . "$REPO/.cluster_env.local.sh"
ACTION=${1:-all}
GV=${GROUP_VOLUME:-/group-volume}
if [ -z "${SDRL_USER:-}" ]; then   # this user's folder on the group volume: login name, else the folder this uid owns
  SDRL_USER=$(id -un)
  if [ ! -d "$GV/$SDRL_USER" ]; then
    own=$(find "$GV" -mindepth 1 -maxdepth 1 -type d -user "$(id -u)" 2>/dev/null | head -1 || true)
    if [ -n "$own" ]; then SDRL_USER=$(basename "$own"); fi
  fi
fi
# WORK is decided here only. SDRL_WORK is an explicit override: it must name an existing folder (a value left in the
# shell from an older session cannot silently create a new tree), and the line below always says where WORK came from.
if [ -n "${SDRL_WORK:-}" ]; then
  [ -d "$SDRL_WORK" ] || { echo "refusing SDRL_WORK=$SDRL_WORK: no such folder (unset SDRL_WORK to use $GV/$SDRL_USER/sft-diffusion-rl)" >&2; exit 2; }
  WORK=$SDRL_WORK; WORK_FROM=SDRL_WORK
else
  WORK=$GV/$SDRL_USER/sft-diffusion-rl; WORK_FROM=default
fi
echo "WORK=$WORK (from $WORK_FROM)" >&2
case "$WORK" in
  "$GV"/*) ;;
  *) [ "${SDRL_ALLOW_ANY_WORK:-0}" = 1 ] || { echo "refusing SDRL_WORK=$WORK: outputs must live under $GV (SDRL_ALLOW_ANY_WORK=1 overrides)" >&2; exit 2; } ;;
esac
HOST=$(hostname -s)
RT=$WORK/runtime/$(id -un)/$HOST
mkdir -p "$WORK/runs" "$WORK/logs" "$WORK/hf" "$RT/home" "$RT/tmp" "$RT/cache"
export HOME=$RT/home TMPDIR=$RT/tmp XDG_CACHE_HOME=$RT/cache PIP_CACHE_DIR=$RT/cache/pip
SHARED_HF=${SDRL_SHARED_HF:-$GV/data/hf_home}
if [ -d "$SHARED_HF" ] && [ -w "$SHARED_HF" ]; then export HF_HOME=$SHARED_HF; else export HF_HOME=$WORK/hf; fi
export HF_HUB_CACHE=$HF_HOME/hub HF_MODULES_CACHE=$RT/cache/hf_modules HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export SDRL_LOCAL_MODELS=${SDRL_LOCAL_MODELS:-$GV/models}   # cluster copies (/group-volume/models/<name>) are used, not downloaded
export SDRL_FETCH=1   # a task downloads a missing model itself (src/sdrl/models.py)
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
export SDRL_LOG_DIR=$WORK/logs
PINS=$WORK/model-revisions.json
export SDRL_PINS=$PINS
[ -f "$PINS" ] || echo '{"model_revisions": {}}' > "$PINS"   # filled by the first download of each model
# committed pins (configs/h100.json) win; the pins file only fills models without one (written by first downloads)
CONFIG=configs/main.json,$PINS,configs/h100.json
log() { echo "$(date +%H:%M:%S) [$HOST] $*"; }

# runs/ in the checkout must be the link to $WORK/runs (never a real directory: code only here)
if [ -L runs ]; then
  [ "$(readlink -f runs)" = "$(readlink -f "$WORK/runs")" ] || ln -sfn "$WORK/runs" runs
elif [ -e runs ]; then
  echo "$REPO/runs is a real directory; move it into $WORK/runs and rerun" >&2; exit 2
else
  ln -s "$WORK/runs" runs
fi

python_path() {
  if [ -n "${SDRL_PYTHON:-}" ]; then echo "$SDRL_PYTHON"; elif [ -f "$WORK/.python" ]; then cat "$WORK/.python";
  elif [ -f "$GV/$SDRL_USER/opd-grid/.python" ]; then cat "$GV/$SDRL_USER/opd-grid/.python"; fi
}

setup_python() {
  local py venv=$WORK/.venv-cu126
  log "setup: python environment"
  py=$(python_path)
  if [ -z "$py" ] || ! "$py" -c "import torch, transformers, numpy, pytest, huggingface_hub" 2>/dev/null; then
    [ -x "$venv/bin/python" ] || "${BASE_PYTHON:-python3}" -m venv "$venv"
    "$venv/bin/pip" install -q --timeout 60 --retries 5 --upgrade pip
    "$venv/bin/pip" install -q --timeout 60 --retries 5 -c constraints/h100-cu126.txt torch --index-url https://download.pytorch.org/whl/cu126 \
        --extra-index-url https://pypi.org/simple
    "$venv/bin/pip" install -q --timeout 60 --retries 5 -c constraints/h100-cu126.txt transformers numpy huggingface-hub \
        safetensors tokenizers pytest
    py=$venv/bin/python
  fi
  "$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  "$py" -c "import vllm; print('vllm', vllm.__version__, '(only used with generators.ar.engine \"vllm\")')" 2>/dev/null \
    || log "vllm not importable (not needed: the AR generator samples with transformers, generators.ar.engine hf)"
  SETUP_PYTHON=$py
}

check_data() {
  "$1" - <<'PY'
import hashlib, json
m = json.load(open("data/processed/manifest.json"))
h = hashlib.sha256(open("data/processed/processed.json", "rb").read()).hexdigest()
assert h == m["processed_sha256"], (h, m["processed_sha256"])
print("data: processed.json matches the manifest", h[:16])
PY
}

# Pin the directory we inspected. Reusing the lock name on another node must not redirect
# a heartbeat, a stale-lock cleanup or an EXIT trap to the new owner's files.
setup_owner() {
  [ "$1" -ef "$WORK/.setup.lock" ] && [ "$(cat "$1/owner" 2>/dev/null)" = "$2" ]
}

drop_setup_lock() {
  local dir=$1 owner=$2
  setup_owner "$dir" "$owner" || return 0
  rm -f "$dir/python.next" "$dir/stamp.next" "$dir/owner"
  if [ "$dir" -ef "$WORK/.setup.lock" ]; then rmdir "$WORK/.setup.lock" 2>/dev/null || true; fi
}

reap_setup_lock() {
  local fd dir owner pid modified lock=$WORK/.setup.lock
  exec {fd}<"$lock" || return 0
  dir=/proc/$$/fd/$fd
  if [ ! -e "$dir/owner" ]; then
    # A node may have died between mkdir and creating owner. Never recursively delete this path.
    modified=$(stat -Lc %Y "$dir" 2>/dev/null || date +%s)
    if (( $(date +%s) - modified > 300 )) && [ "$dir" -ef "$lock" ]; then
      rmdir "$lock" 2>/dev/null || true
    fi
  elif owner=$(cat "$dir/owner" 2>/dev/null); then
    pid=${owner##* }
    modified=$(stat -c %Y "$dir/owner" 2>/dev/null || date +%s)
    if { [[ ${owner%% *} = "$HOST" && "$pid" =~ ^[1-9][0-9]*$ ]] && ! kill -0 "$pid" 2>/dev/null; } ||
       (( $(date +%s) - modified > 300 )); then
      drop_setup_lock "$dir" "$owner"
    fi
  fi
  exec {fd}<&-
}

release_setup() {
  if [ -n "${SETUP_BEAT:-}" ]; then
    kill "$SETUP_BEAT" 2>/dev/null || true
    wait "$SETUP_BEAT" 2>/dev/null || true
  fi
  drop_setup_lock "$SETUP_DIR" "$SETUP_TOKEN"
  exec {SETUP_FD}<&-
}

setup() {
  local stamp=$WORK/.setup.done lock=$WORK/.setup.lock code
  code=$(git -c safe.directory="$REPO" -C "$REPO" rev-parse --short HEAD 2>/dev/null || true)
  while :; do
    if [ -f "$stamp" ] && [ "$(cut -d' ' -f4 "$stamp")" = "$code" ] && [ -x "$(python_path)" ]; then
      log "setup already done ($(cat "$stamp"))"; return
    fi
    if mkdir "$lock" 2>/dev/null; then break; fi
    [ -d "$lock" ] || { log "cannot create setup lock $lock" >&2; return 1; }
    reap_setup_lock
    if [ ! -d "$lock" ]; then continue; fi
    log "setup is running on $(cut -d' ' -f1 "$lock/owner" 2>/dev/null || echo '?'); waiting"
    sleep 15
  done
  exec {SETUP_FD}<"$lock"
  SETUP_DIR=/proc/$$/fd/$SETUP_FD
  SETUP_TOKEN="$HOST $(cat /proc/sys/kernel/random/uuid) $$"
  ( set -C; echo "$SETUP_TOKEN" > "$SETUP_DIR/owner" )
  SETUP_BEAT=
  trap release_setup EXIT
  (
    while kill -0 "$$" 2>/dev/null && setup_owner "$SETUP_DIR" "$SETUP_TOKEN"; do
      touch -c "$SETUP_DIR/owner" || exit 1
      sleep 30
    done
  ) </dev/null >/dev/null 2>&1 &
  SETUP_BEAT=$!
  setup_python
  log "setup: data check"
  check_data "$SETUP_PYTHON"
  if ! setup_owner "$SETUP_DIR" "$SETUP_TOKEN"; then
    log "setup ownership changed; refusing to publish" >&2
    return 1
  fi
  echo "$SETUP_PYTHON" > "$SETUP_DIR/python.next"
  echo "$(date -Iseconds) $HOST $SETUP_PYTHON ${code:-unknown}" > "$SETUP_DIR/stamp.next"
  mv -f "$SETUP_DIR/python.next" "$WORK/.python"
  mv -f "$SETUP_DIR/stamp.next" "$stamp"
  release_setup
  trap - EXIT
}

GPU_BROKEN=5   # exit code when no GPU of this node computes; a worker that ends because of its GPU uses it too
gpus() {   # does not hang or fail when nvidia-smi does (one lost GPU can cause that)
  if [ -n "${GPUS:-}" ]; then echo "$GPUS" | tr ',' ' '; return; fi
  "$(python_path)" -m sdrl.gpu_check --list || true
}

good_gpus() {   # <ids>: those that really compute and are free, tested before a task is taken; broken ones are named
  local out rc=0
  out=$("$(python_path)" -m sdrl.gpu_check --idle --ids "$*") || rc=$?
  case "$rc:$out" in
    4:) echo ;;                           # none
    [03]:?*) echo "${out//,/ }" ;;
    *) log "the GPU check itself failed (exit $rc); using all GPUs" >&2; echo "$*" ;;   # says nothing about the GPUs
  esac
}

live_workers() {   # "<pid> <gpu ids>" of each worker of this $WORK that an earlier start left running on this node
  local p env ids
  for p in $(grep -la sdrl /proc/[0-9]*/cmdline 2>/dev/null || true); do
    p=${p%/cmdline}
    case " $(tr '\0' ' ' < "$p/cmdline" 2>/dev/null || true)" in *" -m sdrl "*" queue worker "*) ;; *) continue ;; esac
    env=$(tr '\0' '\n' < "$p/environ" 2>/dev/null) || continue
    grep -qxF "SDRL_LOG_DIR=$WORK/logs" <<< "$env" || continue
    ids=$(sed -n 's/^CUDA_VISIBLE_DEVICES=//p' <<< "$env")
    [ -z "$ids" ] || echo "${p#/proc/} $ids"
  done
}

queue_cmd() { "$(python_path)" -m sdrl --config "$CONFIG" queue "$@"; }

# Background download on each node, in the order the queue needs them (Dream first); a model another node is
# downloading is skipped and checked again later, so nodes split the downloads. Log: $WORK/logs/prefetch-<host>.log
PREFETCH=
prefetch() {
  local models
  models=$("$(python_path)" -c "from sdrl.grid import load_config
c = load_config('$CONFIG')
order = [c['generators']['diffusion']['model'], c['generators']['ar']['model'], c['judge']['model']]
order += [s['student'] for s in c['studies']] + [c['eval']['embedding_model']]
v10 = c.get('v10') or {}
if v10.get('enabled'):   # sft-diffusion-v1.0: its generator, the other AR family, the second judge, its students
    order += [v10['generator']['model'], v10['x']['model'], v10['judge2']['model'], v10['study']['student']]
    order += [v10['replication']['student']] if (v10.get('replication') or {}).get('enabled', True) else []
pins = c.get('model_revisions', {})
import json, sys
seen = json.load(open('$PINS')).get('model_revisions', {})
for m, r in seen.items():
    if pins.get(m) and r != pins[m]:
        print(f'note: $PINS has {m} at {r[:12]}, the committed pin is {pins[m][:12]}; the committed pin is used',
              file=sys.stderr)
print(' '.join(m + '=' + (pins.get(m) or '') for m in dict.fromkeys(order)))")
  local plog=$WORK/logs/prefetch-$HOST.log start
  start=$(stat -c %s "$plog" 2>/dev/null || echo 0)
  ( exec setsid nice -n 10 ionice -c3 "$(python_path)" -m sdrl.models $models ) >>"$plog" 2>&1 &
  PREFETCH=$!
  show_log "$plog" "$PREFETCH" "[download] " "$start"
}

# Worker output goes only to its log file (never to the terminal): a hangup (SSH drop, closed window) kills this
# script and the screen reader, and a worker writing to a dead pipe would die at its next log line. The screen shows
# the file from the current end with a prefix; the reader ends with the process it follows (tail --pid).
show_log() {
  local file=$1 pid=$2 prefix=$3 start=$4
  ( trap '' INT; tail -c +$((start + 1)) -F --pid="$pid" "$file" 2>/dev/null | sed -u "s/^/$prefix/" ) &
}

PIDS=()
CHECK=         # the GPU check that runs before the workers start
FOLLOWED=" "   # those of PIDS that an earlier start left running: not children of this shell
finished() {   # wait for a worker; the exit code of a followed one is not known
  case "$FOLLOWED" in *" $1 "*) while kill -0 "$1" 2>/dev/null; do sleep 2; done; return 0 ;; esac
  wait "$1"
}

stop_workers() {
  local pid end
  trap - INT TERM
  log "stopping workers on this node (their tasks are released; a restart resumes them from the last checkpoint)"
  for pid in "${PIDS[@]:-}" $CHECK $PREFETCH; do [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true; done
  # a worker inside a GPU call that hangs never sees TERM and would keep the GPU memory
  end=$((SECONDS + ${SDRL_STOP_SECONDS:-120}))
  for pid in "${PIDS[@]:-}" $CHECK $PREFETCH; do
    [ -n "$pid" ] || continue
    while kill -0 "$pid" 2>/dev/null && [ $SECONDS -lt $end ]; do sleep 1; done
    if kill -KILL "$pid" 2>/dev/null; then log "process $pid did not stop; killed"; fi
  done
  exit 130
}

# PAIRS GPU pairs (2-GPU workers, for tasks with gpus 2; default: 1 pair when the queue has such tasks, else 0) and
# single-GPU workers on the rest. GPUs of workers that still run here are left to them; the others are tested first and
# broken ones get no worker (a pair is made of good GPUs). Raw log lines on screen with a [gpu..] prefix and in $WORK/logs/queue-<host>-gpu<ids>.log.
run_workers() {
  local py all pairs k=0 ids two pid fd good logf free=() busy=,
  py=$(python_path)
  two=$("$py" -c "from sdrl.grid import Context, load_config, build_queue
c = Context(load_config('$CONFIG')); print(sum(t['gpus'] == 2 and not c.done(t) for t in build_queue(c)))") || return $?
  pairs=${PAIRS:-$([ "$two" -gt 0 ] && echo 1 || echo 0)}
  if declare -F good_gpus >/dev/null; then
    read -r -a all <<< "$(gpus)"   # the native launcher screens free devices below
  else
    local probe_fd probe_pid probe_rc=0 selected
    exec {probe_fd}< <(exec "$py" "$REPO/scripts/h100/preflight.py" "$pairs" "${GPUS:-}")
    probe_pid=$!
    trap 'kill -TERM "$probe_pid" 2>/dev/null || true; stop_workers' INT TERM
    wait "$probe_pid" || probe_rc=$?
    trap - INT TERM
    read -r -a selected <&"$probe_fd" || selected=()
    exec {probe_fd}<&-
    if [ "$probe_rc" -eq 6 ]; then return 0; fi
    if [ "$probe_rc" -ne 0 ]; then return "$probe_rc"; fi
    if [ "${#selected[@]}" -lt 2 ]; then log "GPU check returned no worker slots" >&2; return 1; fi
    pairs=${selected[0]}
    all=("${selected[@]:1}")
  fi
  if [ "${#all[@]}" -eq 0 ]; then
    log "no GPUs detected, no workers started" >&2
    return 1
  fi
  PIDS=()
  trap stop_workers INT TERM
  while read -r pid ids; do
    [ -n "$pid" ] || continue
    log "gpu$ids: worker pid=$pid of an earlier start is still running; following it, no second worker on its GPU"
    busy+="$ids,"; PIDS+=("$pid"); FOLLOWED+="$pid "
    if [[ $ids == *,* ]]; then pairs=$((pairs - 1)); fi
    logf=$WORK/logs/queue-$HOST-gpu${ids/,/-}.log
    show_log "$logf" "$pid" "[gpu$ids] " "$(stat -c %s "$logf" 2>/dev/null || echo 0)"
  done <<< "$(live_workers)"
  for ids in "${all[@]}"; do [[ $busy == *,"$ids",* ]] || free+=("$ids"); done
  if [ ${#free[@]} -gt 0 ]; then
    log "testing GPU ${free[*]}"
    exec {fd}< <(good_gpus "${free[@]}")     # beside this shell: a TERM is handled at once, not after the check
    CHECK=$!
    wait "$CHECK" || true
    CHECK=
    if read -r -a good <&"$fd"; then free=("${good[@]}"); else log "the GPU check gave no answer; using all GPUs" >&2; fi
    exec {fd}<&-
  fi
  all=("${free[@]}")
  if [ ${#all[@]} -eq 0 ] && [ ${#PIDS[@]} -eq 0 ]; then
    trap - INT TERM
    log "NODE BROKEN: no GPU of $HOST passed the test; no worker was started and no task was taken" >&2
    return $GPU_BROKEN
  fi
  while [ $k -lt ${#all[@]} ]; do
    if [ "$pairs" -gt 0 ] && [ $((k + 1)) -lt ${#all[@]} ]; then
      ids="${all[$k]},${all[$((k + 1))]}"; k=$((k + 2)); pairs=$((pairs - 1))
    else
      ids="${all[$k]}"; k=$((k + 1))
    fi
    logf=$WORK/logs/queue-$HOST-gpu${ids/,/-}.log
    # own session: Ctrl-C reaches only this script, which sends each worker one TERM (so the lease is released once)
    local start; start=$(stat -c %s "$logf" 2>/dev/null || echo 0)
    ( CUDA_VISIBLE_DEVICES=$ids exec setsid nice -n 5 "$py" -m sdrl --config "$CONFIG" queue worker --wait ) \
      >>"$logf" 2>&1 &
    PIDS+=($!)
    show_log "$logf" "$!" "[gpu$ids] " "$start"
    sleep 3
  done
  log "${#PIDS[@]} workers running; logs: $WORK/logs/queue-$HOST-*"
  local rc=0
  for pid in "${PIDS[@]}"; do
    if finished "$pid"; then continue; else rc=$?; fi
    log "worker pid=$pid exited with status $rc; check $WORK/logs/queue-$HOST-*" >&2
  done
  trap - INT TERM
  return $rc
}

report() {
  local day stamp out
  read -r day stamp < <(date -u '+%F %Y%m%d-%H%M')
  mkdir -p "$WORK/reports/$day"
  out=$WORK/reports/$day/report-$HOST-$stamp.txt
  "$(python_path)" -m sdrl --config "$CONFIG" report --out "$out" >/dev/null || return $?
  echo "$out"
  "$(python_path)" scripts/short_report.py "$out" || echo "(no short copy; the full file above is complete)"
}

case "$ACTION" in
  status)
    [ -n "$(python_path)" ] || { echo "setup has not run yet: bash scripts/run.sh" >&2; exit 1; }
    queue_cmd status "${@:2}" ;;
  report)
    [ -n "$(python_path)" ] || { echo "setup has not run yet: bash scripts/run.sh" >&2; exit 1; }
    report ;;
  retry-failed)
    [ -n "$(python_path)" ] || { echo "setup has not run yet: bash scripts/run.sh" >&2; exit 1; }
    queue_cmd retry-failed ;;
  all)
    [ $# -le 1 ] || { echo "usage: bash scripts/run.sh [status [--watch [s]] | report | retry-failed]" >&2; exit 2; }
    rm -f runs/STOP
    setup
    queue_cmd restart-failed
    prefetch
    log "queue (config $CONFIG)"
    rc=0
    run_workers || rc=$?
    [ -n "$PREFETCH" ] && kill -TERM "$PREFETCH" 2>/dev/null || true
    # Print a report even on failure. Neither a successful report nor a clean
    # worker exit means that every task reached its own completion marker.
    queue_cmd status --require-complete || { status_rc=$?; if [ "$rc" -eq 0 ]; then rc=$status_rc; fi; }
    if paths=$(report); then
      log "report: $paths"
    else
      log "report failed" >&2
      if [ "$rc" -eq 0 ]; then rc=1; fi
    fi
    if [ "$rc" -eq $GPU_BROKEN ]; then
      log "BROKEN GPU on $HOST (see above): unfinished tasks go on from their last save; start run.sh on another node" >&2
    fi
    exit "$rc" ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
