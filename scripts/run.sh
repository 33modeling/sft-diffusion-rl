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
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"   # "sh scripts/run.sh" works too
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
git -C "$REPO" config --get core.hooksPath >/dev/null 2>&1 || git -C "$REPO" config core.hooksPath .githooks 2>/dev/null || true   # .githooks/post-merge shows AGENTS.md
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
if [ "$ACTION" = status ] && [ -d "$WORK/runs" ] && [ ! -w "$WORK" ]; then   # an account that may only read sees the status too
  RT=$(mktemp -d); trap 'rm -rf "$RT"' EXIT
  mkdir -p "$RT/home" "$RT/tmp" "$RT/cache"
else
  mkdir -p "$WORK/runs" "$WORK/logs" "$WORK/hf" "$RT/home" "$RT/tmp" "$RT/cache"
fi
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
if [ -f "$PINS" ]; then :; elif [ -w "$WORK" ]; then echo '{"model_revisions": {}}' > "$PINS"   # filled by the first download of each model
else PINS=configs/h100.json; fi
# committed pins (configs/h100.json) win; the pins file only fills models without one (written by first downloads)
CONFIG=configs/main.json,$PINS,configs/h100.json
log() { echo "$(date +%H:%M:%S) [$HOST] $*"; }

# runs/ in the checkout must be the link to $WORK/runs (never a real directory: code only here)
if [ -L runs ]; then
  [ "$(readlink -f runs)" = "$(readlink -f "$WORK/runs")" ] || ln -sfn "$WORK/runs" runs 2>/dev/null ||
    { echo "$REPO/runs points to another folder than $WORK/runs and cannot be changed" >&2; exit 2; }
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

started() { sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f20; }   # start time of a process, empty when it is gone
NODE_ID=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)/$(readlink /proc/self/ns/pid 2>/dev/null)/$(started 1) || true   # as sdrl.lease.node_id
volume_age() {   # <file or folder>: seconds since its last change by the clock of the file server, not of this node
  local probe=$WORK/.clock-$HOST-$$ now changed
  { : > "$probe"; } 2>/dev/null || true
  now=$(stat -c %Y "$probe" 2>/dev/null || date +%s); rm -f "$probe"
  changed=$(stat -Lc %Y "$1" 2>/dev/null || echo "$now")
  echo $((now - changed))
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
  local fd dir owner pid node start lock=$WORK/.setup.lock
  exec {fd}<"$lock" || return 0
  dir=/proc/$$/fd/$fd
  if [ ! -e "$dir/owner" ]; then
    # A node may have died between mkdir and creating owner. Never recursively delete this path.
    if (( $(volume_age "$dir") > 300 )) && [ "$dir" -ef "$lock" ]; then
      rmdir "$lock" 2>/dev/null || true
    fi
  elif owner=$(cat "$dir/owner" 2>/dev/null); then
    read -r _ _ node start pid <<< "$owner" || true   # an owner of older code has no node and start: only its age decides
    if { [[ -n "$pid" && "$node" = "$NODE_ID" ]] && [ "$(started "$pid")" != "$start" ]; } ||
       (( $(volume_age "$dir/owner") > 300 )); then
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
  SETUP_TOKEN="$HOST $(cat /proc/sys/kernel/random/uuid) $NODE_ID $(started $$) $$"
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
  ( unlock_all; exec setsid nice -n 10 ionice -c3 "$(python_path)" -m sdrl.models $models ) >>"$plog" 2>&1 &
  PREFETCH=$!
  show_log "$plog" "$PREFETCH" "[download] " "$start"
}

# Worker output goes only to its log file (never to the terminal): a hangup (SSH drop, closed window) kills this
# script and the screen reader, and a worker writing to a dead pipe would die at its next log line. The screen shows
# the file from the current end with a prefix; the reader ends with the process it follows (tail --pid).
show_log() {
  local file=$1 pid=$2 prefix=$3 start=$4
  ( unlock_all; trap '' INT; tail -c +$((start + 1)) -F --pid="$pid" "$file" 2>/dev/null | sed -u "s/^/$prefix/" ) &
}

# One worker per GPU: a lock on a node-local file for each GPU, taken before the GPU test. run.sh holds it while it may
# start a worker there; the worker inherits it and holds it for its life, also when it replaces its own process.
LOCK_ROOT=/tmp                 # fixed: two starts must look in the same place; only the tests use another folder
if [ "${SDRL_ALLOW_ANY_WORK:-}" = 1 ] && [ -n "${SDRL_LOCK_ROOT:-}" ]; then LOCK_ROOT=$SDRL_LOCK_ROOT; fi
LOCK_DIR=$LOCK_ROOT/sdrl-$(id -u)-$(printf %s "$WORK" | cksum | cut -d' ' -f1)
LOCK_WAIT=${SDRL_LOCK_WAIT:-2400}   # seconds until another run.sh must have started its worker (it tests the GPU first)
declare -A LOCKS=()   # GPU id -> lock descriptor held by this script
lock_gpu() {   # <gpu>: false when another run.sh or worker of this node has it
  local fd="" rc=0
  if [ -n "${LOCKS[$1]:-}" ]; then return 0; fi
  { exec {fd}<>"$LOCK_DIR/gpu$1.lock"; } 2>/dev/null || rc=2
  if [ "$rc" = 0 ]; then "$(python_path)" -c '
import fcntl, sys
try:
    fcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(3)' "$fd" 2>/dev/null || rc=$?; fi
  if [ "$rc" = 0 ]; then LOCKS[$1]=$fd; return 0; fi
  if [ -n "$fd" ]; then exec {fd}<&-; fi
  if [ "$rc" = 3 ]; then return 1; fi
  log "gpu$1: cannot lock $LOCK_DIR/gpu$1.lock; going on without the lock, do not start run.sh twice at once" >&2
}
unlock_gpu() { local fd=${LOCKS[$1]:-}; if [ -n "$fd" ]; then exec {fd}<&-; unset "LOCKS[$1]"; fi; }
unlock_all() { local g; for g in "${!LOCKS[@]}"; do unlock_gpu "$g"; done; }

PIDS=()
declare -A IDS=() DEATHS=()   # pid -> its GPU ids; GPU ids -> workers replaced in this start
MAX_RESTARTS=3
CHECK=         # the GPU check that runs before the workers start
FOLLOWED=" "   # those of PIDS that an earlier start left running: not children of this shell
finished() {   # wait for a worker; the exit code of a followed one is not known
  case "$FOLLOWED" in *" $1 "*) while kill -0 "$1" 2>/dev/null; do sleep 2; done; return 0 ;; esac
  wait "$1"
}

ANSWER=
beside() {   # <command>: its answer (one line) in ANSWER. It runs beside this shell, so that Ctrl-C and TERM are handled at once
  local fd rc=0
  exec {fd}< <("$@")
  CHECK=$!
  wait "$CHECK" || rc=$?
  CHECK=
  read -r ANSWER <&"$fd" || true
  exec {fd}<&-
  return $rc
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
    if kill -KILL "$pid" 2>/dev/null; then
      log "process $pid did not stop; killed"; sleep 1
      if [ -n "${IDS[$pid]:-}" ]; then timeout 60 "$(python_path)" -m sdrl --config "$CONFIG" queue worker-ended --gpus 1 --pid "$pid" --asked || true; fi
    fi
  done
  exit 130
}

worker_process() {   # <gpu ids>: becomes the worker; it keeps the locks of its own GPUs only
  local g
  for g in "${!LOCKS[@]}"; do case ",$1," in *",$g,"*) ;; *) unlock_gpu "$g" ;; esac; done
  CUDA_VISIBLE_DEVICES=$1 exec setsid nice -n 5 "$(python_path)" -m sdrl --config "$CONFIG" queue worker --wait
}

start_worker() {   # <gpu ids>, whose locks are held
  local ids=$1 logf=$WORK/logs/queue-$HOST-gpu${1/,/-}.log start
  # own session: Ctrl-C reaches only this script, which sends each worker one TERM (so the lease is released once)
  start=$(stat -c %s "$logf" 2>/dev/null || echo 0)
  ( worker_process "$ids" ) >>"$logf" 2>&1 &
  PIDS+=($!); IDS[$!]=$ids
  show_log "$logf" "$!" "[gpu$ids] " "$start"
}

follow_worker() {   # <pid> <gpu ids>: a worker that this script did not start
  local logf=$WORK/logs/queue-$HOST-gpu${2/,/-}.log
  log "gpu$2: worker pid=$1 of an earlier start is still running; following it, no second worker on its GPU"
  PIDS+=("$1"); IDS[$1]=$2; FOLLOWED+="$1 "
  show_log "$logf" "$1" "[gpu$2] " "$(stat -c %s "$logf" 2>/dev/null || echo 0)"
}

follow_other() {   # <gpu>: another run.sh of this node has the lock: wait for its worker and follow it
  local g=$1 pid ids end=$((SECONDS + LOCK_WAIT))
  while [ $SECONDS -lt $end ]; do
    while read -r pid ids; do
      [[ ",$ids," == *",$g,"* ]] || continue
      [ -n "${IDS[$pid]:-}" ] || follow_worker "$pid" "$ids"
      return 0
    done <<< "$(live_workers)"
    if lock_gpu "$g"; then     # no worker came of it (a broken GPU, or that start was stopped)
      unlock_gpu "$g"; log "gpu$g: the other start of run.sh ended without a worker there; going on without this GPU"
      return 0
    fi
    sleep 1
  done
  log "gpu$g: another process of this node holds the lock but no worker runs there; going on without this GPU"
}

worker_died() {   # <pid> <exit code>: a worker that died by itself costs its task one failure and is replaced
  local pid=$1 ids=${IDS[$1]} args=()
  case "$2" in 132|134|135|136|137|139)   # ILL ABRT BUS FPE KILL SEGV
      log "gpu$ids: worker $pid was killed by signal $(($2 - 128))" >&2
      kill -KILL -- "-$pid" 2>/dev/null || true      # processes it started would keep the GPU
      args=(--signal $(($2 - 128))) ;;
    0) case "$FOLLOWED" in *" $pid "*) ;; *) return 1 ;; esac ;;   # no exit code: the lease it left tells
    *) return 1 ;; esac
  beside exec timeout 300 "$(python_path)" -m sdrl --config "$CONFIG" queue worker-ended --pid "$pid" \
    --gpus "$(awk -F, '{print NF}' <<< "$ids")" "${args[@]}" || return 1
  [ "$ANSWER" = again ] || return 1
  if [ "${DEATHS[$ids]:-0}" -ge $MAX_RESTARTS ]; then
    log "gpu$ids: $MAX_RESTARTS workers were replaced already; no new one in this start" >&2; return 1
  fi
  local g good
  for g in ${ids//,/ }; do lock_gpu "$g" || { log "gpu$g is taken by another start; no new worker" >&2; return 1; }; done
  beside good_gpus ${ids//,/ }
  read -r -a good <<< "$ANSWER"
  if [ "${good[*]:-}" != "${ids//,/ }" ]; then log "gpu$ids: failed the GPU test after the death of its worker; no new worker" >&2; return 1; fi
  DEATHS[$ids]=$((${DEATHS[$ids]:-0} + 1))
  log "gpu$ids: a new worker takes over (${DEATHS[$ids]} of at most $MAX_RESTARTS)"
  start_worker "$ids"
}

# PAIRS GPU pairs (2-GPU workers, for tasks with gpus 2; default: 1 pair when the queue has such tasks, else 0) and
# single-GPU workers on the rest. GPUs of workers that still run here are left to them; the others are tested first and
# broken ones get no worker (a pair is made of good GPUs). Raw log lines on screen with a [gpu..] prefix and in $WORK/logs/queue-<host>-gpu<ids>.log.
run_workers() {
  local py all pairs k=0 ids two pid fd good free=() busy=, others=()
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
  mkdir -p "$LOCK_DIR"; chmod 700 "$LOCK_DIR"
  trap stop_workers INT TERM
  while read -r pid ids; do
    [ -n "$pid" ] || continue
    follow_worker "$pid" "$ids"; busy+="$ids,"
    if [[ $ids == *,* ]]; then pairs=$((pairs - 1)); fi
  done <<< "$(live_workers)"
  for ids in "${all[@]}"; do
    [[ $busy == *,"$ids",* ]] || if lock_gpu "$ids"; then free+=("$ids"); else others+=("$ids"); fi
  done
  while read -r pid ids; do     # looked again under the locks: a worker that older code started has none
    [ -n "$pid" ] && [ -z "${IDS[$pid]:-}" ] || continue
    follow_worker "$pid" "$ids"; busy+="$ids,"
    if [[ $ids == *,* ]]; then pairs=$((pairs - 1)); fi
  done <<< "$(live_workers)"
  all=("${free[@]}"); free=()
  for ids in "${all[@]}"; do if [[ $busy == *,"$ids",* ]]; then unlock_gpu "$ids"; else free+=("$ids"); fi; done
  if [ ${#free[@]} -gt 0 ]; then
    log "testing GPU ${free[*]}"
    exec {fd}< <(good_gpus "${free[@]}")     # beside this shell: a TERM is handled at once, not after the check
    CHECK=$!
    wait "$CHECK" || true
    CHECK=
    if read -r -a good <&"$fd"; then
      for ids in "${free[@]}"; do case " ${good[*]:-} " in *" $ids "*) ;; *) unlock_gpu "$ids" ;; esac; done
      free=("${good[@]}")
    else log "the GPU check gave no answer; using all GPUs" >&2; fi
    exec {fd}<&-
  fi
  all=("${free[@]}")
  if [ ${#all[@]} -eq 0 ] && [ ${#PIDS[@]} -eq 0 ] && [ ${#others[@]} -eq 0 ]; then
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
    start_worker "$ids"
    sleep 3
  done
  if [ ${#others[@]} -gt 0 ]; then log "GPU ${others[*]}: another run.sh of this node is starting a worker; waiting to follow it"; fi
  for ids in "${others[@]}"; do follow_other "$ids"; done
  unlock_all     # every worker holds its own locks now
  if [ ${#PIDS[@]} -eq 0 ]; then trap - INT TERM; return 1; fi
  log "${#PIDS[@]} workers running; logs: $WORK/logs/queue-$HOST-*"
  local rc=0 code ended=" "
  while :; do     # all of them in turn: a dead worker is replaced while the others go on (PIDS grows then)
    k=0
    for pid in "${PIDS[@]}"; do
      if [[ $ended == *" $pid "* ]]; then continue; fi
      if kill -0 "$pid" 2>/dev/null; then k=1; continue; fi
      ended+="$pid " code=0
      finished "$pid" || code=$?
      if worker_died "$pid" "$code"; then k=1; unlock_all; continue; fi
      unlock_all
      if [ "$code" -eq 0 ]; then continue; fi
      rc=$code
      log "worker pid=$pid exited with status $rc; check $WORK/logs/queue-$HOST-*" >&2
    done
    if [ "$k" -eq 0 ]; then break; fi
    sleep 1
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
    [ $# -le 1 ] || { echo "usage: bash scripts/run.sh [status [--watch [s]] | report]" >&2; exit 2; }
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
  *) sed -n '2,14p' "$0"; exit 2 ;;
esac
