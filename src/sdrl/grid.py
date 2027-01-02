"""The study (docs/DESIGN.md, design v0.2.0) as a resumable, GPU-aware task queue shared by every worker on every
node (queue, leases, waits and worker loop copied from opdgrid.grid).

Tasks are listed from the config, the committed data file and the pilot decision files; a task runs once its inputs
exist. A task is finished when runs/sdrl/<task id>/COMPLETE.json exists and is skipped afterwards.

Tasks (g = generator: diffusion | ar; src = data source: diffusion | ar | ar-div; t = task: gsm8k | math; key = pilot
setting; S = student tag; c = condition A B C Cp D E (Cp = C'); s = seed)
  data/t                         check processed.json against the manifest, build the pool, drop evaluation overlap
  gen-sft/g/t                    LoRA fine-tune of generator g on the reference solutions of t (same updates for both)
  pilot/gen/key/shard<k>         generator pilot: 16 samples of 200 MATH problems under one setting (pilot.py)
  pilot/judge/key                approach groups of the correct pilot samples of one setting (judge.py)
  pilot/decide                   selection rule and gate (writes runs/sdrl/pilot/decision.json)
  pilot/gen|judge/dream-infill-* only when the gate failed: the same pilot with answer-conditioned infilling
  pilot/final                    the settings the main study uses (decision.json "final"); Dream generation waits on it
  judge/calibration              the judge on the multi-approach MATH set of arXiv 2606.29985 (agreement)
  gen/src/t/g<gs>/shard<k>       N samples per problem of one shard of the pool from one source (diffusion: the pilot's
                                 Dream setting; ar: AR at temperature 1.0; ar-div: the pilot's AR' setting)
  select/t/g<gs>                 verification, intersection over the three sources (each >= k), greedy selection of k
  sft/S/t/c/s<seed>              student SFT for condition c (last checkpoint after the fixed number of updates)
  sft/S/t/c/s<seed>/eval         SFT checkpoint (before RL) on the evaluation set: 16 samples, pass@k, diversity
  sft/S/t/c/s<seed>/eval/judge   approach count on the judge subset (H3)
  grpo/S/t/c/s<seed>             GRPO from that SFT checkpoint (same problems, updates and responses for every c)
  grpo/S/t/c/s<seed>/eval        GRPO checkpoint on the evaluation set: 64 samples, pass@k AUC (H4), pass@1 (H1, H2)
  grpo/S/t/c/s<seed>/eval/judge  approach count after RL (studies in judge.after_rl_studies; recorded)
  grpo/S/t/c/s<seed>/track       the snapshots every 25 updates and the final adapter on the tracking subset (held-out;
                                 every study in track.studies, all four)
  grpo/S/t/c/s<seed>/track/judge approach count of those snapshots (track.judge_studies: primary)
GPUs: every task needs 1 GPU except generator SFT when generator_sft.gpus = 2 (the model is then spread over both).
A study marked "optional" (OLMo) whose student cannot be downloaded is recorded in runs/sdrl/unavailable/ and its tasks
leave the queue (nothing else waits for them).
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
import uuid

from . import gpu_check, gpu_time, models, storage
from .lease import host_of, server_time
from . import h100_ops as ops, h100_recovery as recovery, operations
from .util import model_size, read_json, sha256_file, sha256_json, shuffled, stable_seed, tag, write_json, write_jsonl

PAIR = "sdrl"
GENERATORS = ("diffusion", "ar")
SOURCES = {"diffusion": "diffusion", "ar": "ar", "ar-div": "ar"}   # data source -> generator
CONDITION_SOURCE = {"B": "diffusion", "C": "ar", "Cp": "ar-div", "B_PD": "planned",   # B_PD: Planned Diffusion
                    "B_X": "path-dream", "S_X": "path-ar",   # sft-diffusion-v0.4 frontier choices (v04.py)
                    # sft-diffusion-v0.5 student-level controls (v05.py)
                    "B_U": "plain-dream", "S_R": "rationale-ar", "S_V": "approach-ar",
                    # sft-diffusion-v0.6 (v06.py): diversity contrast and supplement contrast
                    "B_HI": "dream-wide", "B_LO": "dream-narrow", "M_D": "mix-dream", "M_A": "mix-ar",
                    # sft-diffusion-v0.8 (v08.py): one / two distinct diffusion solutions, repeated to k
                    "P1": "dream-one", "P2": "dream-two",
                    # sft-diffusion-v1.0 (v10.py): two AR-mode solutions plus two of another source, or four
                    "AA": "v10-aa", "AD": "v10-ad", "HI": "v10-hi", "LO": "v10-lo", "AX": "v10-ax", "AP": "v10-ap",
                    "DD": "v10-dd", "HA": "v11-ha",      # HA: sft-diffusion-v1.1 (v11.py)
                    # sft-diffusion-v1.2 (v12.py): TailSFT / random left-out on the data of C' and B
                    "T_A": "ar-div", "R_A": "ar-div", "T_D": "diffusion",
                    # sft-diffusion-v1.3 (v13.py): length, coverage and second-draw controls of v1.0
                    "AL": "v13-al", "DW": "v13-dw", "AW": "v13-aw", "AD2": "v13-ad2", "AA2": "v13-aa2"}
CONDITION_LABEL = {"Cp": "C′"}
RETRY = "bash scripts/run.sh"


def label(cond):
    return CONDITION_LABEL.get(cond, cond)


def deep_update(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None, overrides=None):
    default = Path(__file__).resolve().parents[2] / "configs" / "main.json"
    cfg = read_json(default)
    # sft-diffusion-v0.5: its settings are a file of their own (configs/v05.json, section "v05" only), read right
    # after main.json, so configs/main.json stays as registered and every command keeps its --config value
    # (v0.6 likewise: configs/v06.json, section "v06" only)
    for name in ("v05", "v06", "v07", "v08"):   # v0.7, v0.8: configs/v07.json, configs/v08.json, their section only
        added = default.with_name(f"{name}.json")
        if added.exists():
            cfg = deep_update(cfg, {name: read_json(added)[name]})
    # sft-diffusion-v1.0: configs/v10.json, its section and the pinned commits of the models only v1.0 loads
    # (configs/h100.json stays as registered; a pin given there or in a later --config file replaces these)
    added = default.with_name("v10.json")
    if added.exists():
        extra = read_json(added)
        cfg = deep_update(cfg, {k: extra[k] for k in ("v10", "model_revisions") if k in extra})
    added = default.with_name("v11.json")     # sft-diffusion-v1.1: its section only
    if added.exists():
        cfg = deep_update(cfg, {"v11": read_json(added)["v11"]})
    added = default.with_name("v12.json")     # sft-diffusion-v1.2: its section only
    if added.exists():
        cfg = deep_update(cfg, {"v12": read_json(added)["v12"]})
    added = default.with_name("v13.json")     # sft-diffusion-v1.3: its section only
    if added.exists():
        cfg = deep_update(cfg, {"v13": read_json(added)["v13"]})
    added = default.with_name("v14.json")     # sft-diffusion-v1.4: its section, and its task next to gsm8k and math
    if added.exists():
        extra = read_json(added)["v14"]
        cfg = deep_update(cfg, {"v14": extra, "tasks": {extra["task"]: extra["task_settings"]}})
    for part in (str(path).split(",") if path else []):  # "a.json,b.json": merged left to right
        if part and Path(part).resolve() != default.resolve():
            cfg = deep_update(cfg, read_json(part))
    return deep_update(cfg, overrides)


def task(id, block, kind, deps=(), hours=0., gpus=1, **params):
    return {"id": id, "block": block, "kind": kind, "pair": PAIR, "deps": list(deps), "hours": hours, "gpus": gpus,
            "params": params}


# The config sections a result of each kind is made from (the parameters of the task itself always count). A task of a
# later version (v03 .. v14, planned) reads its own section too.
SECTIONS = {"gen_sft": ("generator_sft", "generators"), "pilot_gen": ("generators", "pilot"), "judge": ("judge",),
            "generate": ("generators", "generation"), "select": ("generation", "selection"), "sft": ("student_sft",),
            "grpo": ("grpo",), "eval": ("eval",), "track": ("track", "eval"), "judge2": ("judge",)}
SCORED = ("_gen", "_generate", "_tests", "_check", "_unsolved")
SCORED_KINDS = {"pilot_gen", "generate", "select", "grpo", "eval", "track", "pd_gen", "pd_select"}


def _plain(value):
    """The settings without the notes for readers and without the planning estimates."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if not k.endswith("note") and k not in ("enabled", "estimates_hours")}
    return value


def result_versions(cfg, t):
    """Hashes that go into the completion record of a task: of the settings its result is made from, and of the scorer
    for the kinds that score answers. Older records have none and stay valid."""
    names = list(SECTIONS.get(t["kind"], ()))
    version = t["block"].split("-")[0]
    names += [{"pd": "planned"}.get(version, version)] if version in cfg or version == "pd" else []
    params = {k: v for k, v in t["params"].items() if k not in ("models", "optional")}
    out = {"settings_sha256": sha256_json(json.loads(json.dumps({
        "kind": t["kind"], "params": params, "sections": {k: _plain(cfg.get(k)) for k in names},
        "dtype": (cfg.get("runtime") or {}).get("dtype")})))}
    if t["kind"] in SCORED_KINDS or t["kind"].endswith(SCORED):
        out["scorer_sha256"] = sha256_file(Path(__file__).with_name("scoring.py"))
    return out


def other_versions(ctx, tasks=None):
    """{task id: what differs} for finished tasks recorded under other settings or another scorer than those of this
    checkout. Their results stay in use; status and the report name them."""
    out = {}
    for t in build_queue(ctx) if tasks is None else tasks:
        record = ctx.complete(t["id"])
        if not record or not (record.get("settings_sha256") or record.get("scorer_sha256")):
            continue
        now = result_versions(ctx.cfg, t)
        what = [name for name in ("settings", "scorer")
                if record.get(f"{name}_sha256") and now.get(f"{name}_sha256") not in (None, record[f"{name}_sha256"])]
        if what:
            out[t["id"]] = what
    return out


def stale_annotation(id, record):
    """A Planned Diffusion annotate shard recorded under an older annotation prompt (pd-annotate-v2): not done and not a
    finished dependency until it is made again."""
    if not str(id).startswith("planned/annotate/"):
        return False
    from .planned import PROMPT_VERSION
    return (record or {}).get("prompt_version") != PROMPT_VERSION


class Context:
    def __init__(self, cfg, *, root=None):
        self.cfg = cfg
        self.root = Path(root or ".")
        self.runs = self.root / cfg["paths"]["runs"]
        self._dataset = None
        self._runtime = {}
        self._embedder = None
        self.progress = None
        self.log = print

    def check_lease(self):
        """Raise LeaseLost when another worker took this task over (called before checkpoint and result writes)."""
        lease = getattr(self, "lease", None)
        if lease is not None and not lease.check(wait=True):
            raise LeaseLost(f"lease of {lease.task['id']} taken over by another worker; stopping without writing")

    def report(self, **info):
        lease = getattr(self, "lease", None)
        if lease is not None and lease.lost:     # set by the heartbeat thread: stop at the next progress report
            raise LeaseLost(f"lease of {lease.task['id']} taken over by another worker; stopping without writing")
        self.sign = time.time()
        operations.progress(info.get("stage", "task"), info.get("done"), info.get("total"), saved=info.get("saved", False))
        if self.progress is not None:
            stage, done = info.get("stage"), info.get("done")
            if getattr(self, "_from", None) is None or self._from[0] != stage:
                self._from = stage, done, time.time()     # where this attempt began: a resumed task does not start at 0
            try:
                write_json(self.progress, {**info, "from": self._from[1], "from_time": self._from[2],
                                           "time": time.time()})
            except OSError:
                pass

    @property
    def dataset(self):
        if self._dataset is None:
            from .data import Dataset
            self._dataset = Dataset.load(self.root / self.cfg["paths"]["data"], cfg=self.cfg)
        return self._dataset

    def pool(self, task_name):
        cache = self.__dict__.setdefault("_pools", {})
        if task_name not in cache:
            cache[task_name] = self.dataset.pool(task_name)
        return cache[task_name]

    def dir(self, t):
        return self.runs / t["pair"] / t["id"]

    def done(self, t):
        key = (t["pair"], t["id"])
        cache = self.__dict__.setdefault("_done", set())
        if key in cache:
            return True
        try:
            record = self._read_record(t["id"])
        except OSError as error:        # there, but not readable (rights, too many open files): not made again
            if storage.fault(error) and getattr(self, "tolerant", False):
                return False
            self._wait_for(t["id"], error)
            return True
        if record is not None:
            if t.get("kind") in {"sft", "grpo", "gen_sft", "track", "eval"}:
                valid = self._valid(t["id"], record)
                if not valid:
                    return valid is None                 # None: a file stays unreadable, not made again either
            if t.get("kind") == "pd_annotate" and stale_annotation(t["id"], record):
                return False                         # annotations of an older prompt are made again (pd-annotate-v2)
            if t["id"].startswith("v10/pilot/"):     # cut short by the first early-stop rule of v1.0: continued
                from .v10 import reopened
                if reopened(self, t["id"]):
                    return False
            cache.add(key)
            self.__dict__.setdefault("_complete", {}).setdefault(t["id"], record)     # read once
            return True
        return False

    def _read_record(self, id):
        """The completion record of a task, or None when there is none or it is damaged (cut off by a crash or a full
        disk, or of another task). Raises when it cannot be read: that is neither missing nor damaged."""
        path = self.runs / PAIR / id / "COMPLETE.json"
        try:
            record = recovery.io_retry(lambda: read_json(path))
        except (FileNotFoundError, NotADirectoryError, ValueError):
            return None
        return record if isinstance(record, dict) and record.get("task", id) == id else None

    def _wait_for(self, id, error, tries=20):
        """Raises when the volume does not answer (the queue waits and asks again). Returns for any other error, and after
        `tries` times on a volume that does take new files: then only this file is bad and must not stop every worker."""
        if not storage.fault(error):
            return
        seen = self.__dict__.setdefault("_faults", {})
        seen[id] = seen.get(id, 0) + 1
        if seen[id] <= tries:
            raise error
        try:
            server_time(self.runs)
        except OSError:
            raise error from None
        if seen[id] == tries + 1:
            getattr(self, "log", print)(f"{id}: its record stays unreadable ({error}) while the volume works; the task is "
                                        "left alone and what depends on it waits")

    def _valid(self, id, record):
        """The files of the record are as it says; None when a file stays unreadable (_wait_for). A volume that does not
        answer raises: finished work is not undone."""
        try:
            return recovery.io_retry(lambda: operations.valid_record(self.runs / PAIR / id, record))
        except (OSError, ValueError, KeyError, TypeError) as error:
            if storage.fault(error) and not getattr(self, "tolerant", False):
                return self._wait_for(id, error)
            return False

    def drop_damaged(self, t):
        """Move a damaged completion record out of the way (only the owner of the lease calls this): the task runs
        again from what it saved. Returns the new name, or None when nothing was damaged."""
        path = self.dir(t) / "COMPLETE.json"
        try:
            if not path.exists() or self._read_record(t["id"]) is not None:
                return None
        except OSError as error:
            if storage.fault(error):
                raise
            return None
        kept = path.with_name(f"COMPLETE.invalid.{uuid.uuid4().hex[:8]}.json")
        os.replace(path, kept)
        return kept

    def complete(self, id):
        cache = self.__dict__.setdefault("_complete", {})
        if id in cache:
            return cache[id]
        try:
            record = self._read_record(id)
        except OSError as error:
            if not getattr(self, "tolerant", False):
                self._wait_for(id, error)
            return None
        if record is None or not self._valid(id, record):
            return None
        if stale_annotation(id, record):      # same rule as done(): an older annotate shard is not a finished dep
            return None
        if str(id).startswith("v10/pilot/"):
            from .v10 import reopened
            if reopened(self, id):
                return None
        cache[id] = record
        return cache[id]

    # optional studies (OLMo): a student that cannot be downloaded is recorded and its study leaves the queue
    def _unavailable_path(self, model):
        return self.runs / PAIR / "unavailable" / f"{tag(model)}.json"

    def unavailable(self, model):
        return self._unavailable_path(model).exists()

    def mark_unavailable(self, model, error, *, after=3):
        """Record a failed download of an optional student; returns True once it is recorded as unavailable (a missing
        repository at once, other download failures after `after` rounds of tries)."""
        from .models import ModelMissing
        path = self._unavailable_path(model)
        tries = path.with_suffix(".tries")
        count = (int(tries.read_text() or 0) if tries.exists() else 0) + 1
        tries.parent.mkdir(parents=True, exist_ok=True)
        tries.write_text(str(count))
        if isinstance(error, ModelMissing) or count >= after:
            write_json(path, {"model": model, "error": f"{type(error).__name__}: {error}", "rounds": count,
                              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            return True
        return False

    def revision(self, repo):
        from .models import ensure
        self.report(stage=f"model {repo}")
        self.downloading = True      # models.download restarts a download that stops growing; StallWatch waits
        try:
            return ensure(repo, (self.cfg.get("model_revisions") or {}).get(repo), log=self.log)
        finally:
            self.downloading = False

    def runtime(self, kind, model, *, task_name, chat, lora_cfg, adapter_seed, gpus=1, settings=None):
        """settings: runtime fields that replace those of cfg["runtime"] for this model (generators.<g>.runtime, e.g.
        {"device": "cpu"} to keep a generator off a small GPU)."""
        settings = {**self.cfg["runtime"], **(settings or {})}
        key = (kind, model, task_name, chat, json.dumps(lora_cfg, sort_keys=True), adapter_seed, gpus,
               json.dumps(settings, sort_keys=True))
        if key not in self._runtime:
            from .runtime import load
            self._runtime.clear()
            self._gc()
            rev = self.revision(model)
            self.report(stage="loading")
            self._runtime[key] = load(kind, models.where(model), settings, lora_cfg=lora_cfg, adapter_seed=adapter_seed,
                                      revision=rev, gpus=gpus, chat=chat, task=task_name)
        rt = self._runtime[key]
        rt.on_batch = lambda done, total: self.report(stage="sampling", done=done, total=total)
        return rt

    def embedder(self):
        if self._embedder is None:
            from .diversity import Embedder
            name = self.cfg["eval"]["embedding_model"]
            rev = self.revision(name)
            import torch
            self._embedder = Embedder(models.where(name), revision=rev, local_files_only=self.cfg["runtime"].get("local_files_only", True),
                                      device="cuda" if torch.cuda.is_available() and self.cfg["runtime"]["device"] != "cpu"
                                      else "cpu")
        return self._embedder

    @staticmethod
    def _gc():
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



# ================================================================ plan arithmetic
def gen_length(cfg, task_name):
    return int(cfg["tasks"][task_name]["generation_length"])


def shard_size(cfg, source=None):
    """Problems per generation shard. ar-div (AR' "different method" prompting) decodes in rounds j = 0..n-1, each
    round only over the shard's own problems: 16-problem shards gave 16-row batches (8x the decode loops of plain AR
    at batch 128). Its shards hold generation.shard_problems_sequential problems (default: the AR batch), so every
    round fills one batch; AR samples do not depend on their batch (per-sequence generators), so outputs stay the
    same. Always so for ar-div (also for a "standard" decision: rows still split into AR-batch chunks)."""
    G = cfg["generation"]
    if source == "ar-div":
        return int(G.get("shard_problems_sequential") or max(int(G["shard_problems"]),
                                                             int(cfg["generators"]["ar"].get("batch", 32))))
    return int(G["shard_problems"])


def shards(ctx, task_name, source=None):
    ids, _ = ctx.pool(task_name)
    size = shard_size(ctx.cfg, source)
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def pilot_ids(ctx):
    from . import pilot
    cache = ctx.__dict__.setdefault("_pilot_ids", {})
    if "ids" not in cache:
        cache["ids"] = pilot.problems(ctx.cfg, ctx.pool(ctx.cfg["pilot"]["task"])[0])
    return cache["ids"]


def pilot_shards(ctx):
    ids = pilot_ids(ctx)
    size = int(ctx.cfg["pilot"]["shard_problems"])
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def judge_ids(ctx, set_name):
    """Fixed subset of an evaluation set on which approaches are judged (seeded draw, judge.problems items); the
    tracking subset is its first track.problems items."""
    from .util import draw
    cache = ctx.__dict__.setdefault("_judge_ids", {})
    if set_name not in cache:
        ids = [r["id"] for r in ctx.dataset.eval_set(set_name, ctx.cfg["eval"].get("limit"))]
        n = min(int(ctx.cfg["judge"]["problems"]), len(ids))
        cache[set_name] = shuffled(draw(ids, n, ctx.cfg["judge"]["seed"], "judge", set_name),
                                   ctx.cfg["judge"]["seed"], "judge-order", set_name)
    return cache[set_name]


def track_ids(ctx, set_name):
    return judge_ids(ctx, set_name)[:int(ctx.cfg["track"]["problems"])]


def generator_sft_updates(cfg, examples):
    g = cfg["generator_sft"]
    return math.ceil(g["epochs"] * examples / g["sequences_per_update"])


def size_factor(cfg, model):
    try:
        return model_size(model) / cfg["estimates_hours"]["reference_student_size"]
    except ValueError:
        return 1.


def sft_id(study, cond, seed):
    return f"sft/{tag(study['student'])}/{study['task']}/{cond}/s{seed}"


def grpo_id(study, cond, seed):
    return f"grpo/{tag(study['student'])}/{study['task']}/{cond}/s{seed}"


def all_studies(cfg):
    return cfg["studies"]


def studies(cfg, ctx=None):
    """Studies in the queue: optional studies whose student was recorded unavailable are left out."""
    return [st for st in cfg["studies"] if not (ctx is not None and st.get("optional") and ctx.unavailable(st["student"]))]


def condition_runs(cfg, ctx=None):
    """(study, condition, seed, generation seed) of every student run."""
    gs = cfg["generation"]["generation_seed"]
    return [(st, cond, seed, gs) for st in studies(cfg, ctx) for cond in cfg["conditions"] for seed in st["seeds"]]


def snapshot_steps(cfg):
    """Updates after which GRPO saves a snapshot adapter (the last update's adapter is adapter.pt)."""
    every = int(cfg["track"]["every"])
    return [u for u in range(every, int(cfg["grpo"]["updates"]), every)]


def track_steps(cfg):
    """Updates at which the held-out tracking evaluation is measured: every snapshot and the final adapter."""
    return snapshot_steps(cfg) + [int(cfg["grpo"]["updates"])]


def tracked(cfg, study_name):
    return study_name in cfg["track"]["studies"]


def track_judged(cfg, study_name):
    """Studies whose tracking samples also get the approach judge (track.judge_studies; default: all tracked)."""
    return tracked(cfg, study_name) and study_name in cfg["track"].get("judge_studies", cfg["track"]["studies"])


def pilot_state(ctx):
    """(first decision or None, gate failed?)"""
    first = ctx.complete("pilot/decide")
    gate = ((first or {}).get("decision") or {}).get("gate") or {}
    return first, bool(first is not None and gate.get("passed") is False)


def source_setting(ctx, source, task_name):
    """Sampler settings of a data source (reads the pilot decision; None when it is not made yet)."""
    from . import pilot
    cfg = ctx.cfg
    G = cfg["generators"][SOURCES[source]]
    if source == "ar":
        s = {"key": pilot.reference_key(cfg), "temperature": cfg["pilot"]["reference_temperature"],
             "top_p": cfg["pilot"]["ar"]["top_p"], "prompt": "standard"}
    else:
        done = ctx.complete("pilot/final" if source == "diffusion" else "pilot/decide")
        if done is None:
            return None
        key = done["final"]["diffusion"] if source == "diffusion" else done["decision"]["ar_prime"]["chosen"]
        s = dict(pilot.setting_by_key(cfg, key))
    out = {"kind": G["kind"], "batch": G["batch"], **{k: v for k, v in s.items() if k not in ("generator",)}}
    if G["kind"] == "diffusion":
        out["steps"] = int(round(gen_length(cfg, task_name) * G.get("steps_per_token", 1)))
    return out


def judge_hours(cfg, pairs):
    e = cfg["estimates_hours"]
    return e["judge_load_hours"] + e["judge_per_1000_pairs"] * pairs / 1000


# ================================================================ queue
def build_queue(ctx):
    from . import pilot
    cfg = ctx.cfg
    e = cfg["estimates_hours"]
    G, N = cfg["generators"], cfg["generation"]["samples_per_problem"]
    k = cfg["selection"]["k"]
    order = [st["task"] for st in all_studies(cfg)]
    task_names = sorted(set(order), key=order.index)
    gen_tasks = sorted(set(task_names) | {cfg["pilot"]["task"]}, key=lambda x: (x != cfg["pilot"]["task"], x))
    main_gs = cfg["generation"]["generation_seed"]
    P, J = cfg["pilot"], cfg["judge"]
    out = []
    for tn in gen_tasks:
        out.append(task(f"data/{tn}", "data", "data", hours=e["data_hours"], task=tn, models=[]))
    for tn in gen_tasks:      # the pilot task first: the pilot waits on its fine-tunes
        pool_n = len(ctx.pool(tn)[0])
        for g in GENERATORS:
            updates = generator_sft_updates(cfg, pool_n)
            out.append(task(f"gen-sft/{g}/{tn}", "gen-sft", "gen_sft", deps=[f"data/{tn}"],
                            hours=e["generator_sft_per_1000_sequences"][g][tn] * updates
                            * cfg["generator_sft"]["sequences_per_update"] / 1000,
                            gpus=int(cfg["generator_sft"].get("gpus", 1)), generator=g, task=tn,
                            # both generators: run_gen_sft also reads the other one's tokenizer
                            models=[G[g]["model"]] + [G[x]["model"] for x in GENERATORS if x != g]))
    # ---- pilot
    pt = P["task"]
    first, failed = pilot_state(ctx)
    groups = [(pilot.settings(cfg), "pilot/decide")]
    if failed:
        groups.append((pilot.settings(cfg, infill=True), "pilot/final"))
    final_deps = ["pilot/decide"]
    for setting_list, decider in groups:
        judges = []
        for s in setting_list:
            g = s["generator"]
            parts = pilot_shards(ctx)
            per = e[f"{G[g]['kind']}_per_1000_samples"][pt] * (e["ar_different_factor"] if s.get("prompt") == "different" else 1)
            for kk, ids in enumerate(parts):
                out.append(task(f"pilot/gen/{s['key']}/shard{kk:02d}", "pilot", "pilot_gen", deps=[f"gen-sft/{g}/{pt}"]
                                + (["pilot/decide"] if s.get("infill") else []),
                                hours=per * len(ids) * P["samples"] / 1000, generator=g, task=pt, key=s["key"],
                                shard=kk, problems=len(ids), models=[G[g]["model"]]))
            jid = f"pilot/judge/{s['key']}"
            out.append(task(jid, "pilot", "judge", deps=[f"pilot/gen/{s['key']}/shard{kk:02d}" for kk in range(len(parts))],
                            hours=judge_hours(cfg, len(pilot_ids(ctx)) * e["judge_pairs_per_problem"]["pilot"]),
                            on="pilot", key=s["key"], task=pt, models=[J["model"]]))
            judges.append(jid)
        if decider == "pilot/decide":
            out.append(task("pilot/decide", "pilot", "pilot_decide", deps=judges, hours=e["select_hours"], task=pt,
                            models=[]))
        else:
            final_deps += judges
    out.append(task("pilot/final", "pilot", "pilot_final", deps=final_deps, hours=e["select_hours"], task=pt, models=[]))
    if J.get("calibration"):
        out.append(task("judge/calibration", "judge", "judge", hours=judge_hours(cfg, e["judge_calibration_pairs"]),
                        on="calibration", models=[J["model"]]))
    # ---- generation and selection
    for tn in task_names:
        n_parts = {}
        for src, g in SOURCES.items():
            parts = shards(ctx, tn, src)
            n_parts[src] = len(parts)
            deps = [f"gen-sft/{g}/{tn}"] + {"diffusion": ["pilot/final"], "ar": [], "ar-div": ["pilot/decide"]}[src]
            per = e[f"{G[g]['kind']}_per_1000_samples"][tn]
            if src == "ar-div":
                chosen = source_setting(ctx, src, tn)
                if chosen is None or chosen.get("prompt") == "different":
                    per *= e["ar_different_factor"]
            for kk, ids in enumerate(parts):
                out.append(task(f"gen/{src}/{tn}/g{main_gs}/shard{kk:03d}", "generate", "generate", deps=deps,
                                hours=per * len(ids) * N / 1000, generator=g, source=src, task=tn, gen_seed=main_gs,
                                shard=kk, problems=len(ids), models=[G[g]["model"]]))
        deps = [f"gen/{src}/{tn}/g{main_gs}/shard{kk:03d}" for src in SOURCES for kk in range(n_parts[src])]
        out.append(task(f"select/{tn}/g{main_gs}", "select", "select", deps=deps, hours=e["select_hours"], task=tn,
                        gen_seed=main_gs, models=[cfg["eval"]["embedding_model"]]))
    # ---- students
    for st, cond, seed, gs in condition_runs(cfg, ctx):
        out += student_tasks(ctx, st, cond, seed, gs)
    # ---- Planned Diffusion follow-up (docs/PLAN-planned-diffusion.md): listed only once a trigger fired. An error
    # while listing it never stops the main queue: it becomes one task that fails with the message (status shows it)
    try:
        if planned_trigger(ctx)["fired"]:
            out += planned_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("planned/queue-error", "pd-prep", "pd_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v0.6 (docs/DESIGN-v0.6-diversity-for-rl-2026-12-16.md, src/sdrl/v06.py, configs/v06.json):
    # the diversity contrasts of the central claim, before the other additions. Same error rule as above.
    try:
        from .v06 import v06_tasks
        out += v06_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v06/queue-error", "v06-select", "v06_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v0.4 (docs/DESIGN-v0.4.md, src/sdrl/v04.py): after the main study and the Planned Diffusion
    # follow-up, before v0.3. Same error rule as above.
    try:
        from .v04 import v04_tasks
        out += v04_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v04/queue-error", "v04-pilot", "v04_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v0.3 additions (docs/DESIGN-v0.3.md, src/sdrl/v03.py): last in the queue, so a worker takes
    # them only when nothing of the main study or the Planned Diffusion follow-up is ready. Same error rule as above.
    try:
        from .v03 import v03_tasks
        out += v03_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v03/queue-error", "v03-rl", "v03_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v0.5 (docs/DESIGN-v0.5-additions-2026-12-16.md, src/sdrl/v05.py, configs/v05.json): after
    # everything above, so no earlier task changes its place. Same error rule.
    try:
        from .v05 import v05_tasks
        out += v05_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v05/queue-error", "v05-pilot", "v05_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v0.7 (docs/DESIGN-v0.7-noise-placement-2026-12-17.md, src/sdrl/v07.py, configs/v07.json):
    # last, so no earlier task changes its place. Same error rule.
    try:
        from .v07 import v07_tasks
        out += v07_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v07/queue-error", "v07-pilot", "v07_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v0.8 (docs/DESIGN-v0.8-solution-paths-2026-12-17.md, src/sdrl/v08.py, configs/v08.json): last.
    try:
        from .v08 import v08_tasks
        out += v08_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v08/queue-error", "v08-select", "v08_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v1.0 (docs/DESIGN-v1.0-same-weights-decoding-2026-12-22.md, src/sdrl/v10.py,
    # configs/v10.json): last. Same error rule.
    try:
        from .v10 import v10_tasks
        out += v10_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v10/queue-error", "v10-check", "v10_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v1.1 (docs/DESIGN-v1.1-equal-compute-other-tests-2026-12-29.md, src/sdrl/v11.py): last. Same rule.
    try:
        from .v11 import v11_tasks
        out += v11_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v11/queue-error", "v11-pilot", "v11_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v1.2 (docs/DESIGN-v1.2-tailsft-2026-12-31.md, src/sdrl/v12.py): last. Same rule.
    try:
        from .v12 import v12_tasks
        out += v12_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v12/queue-error", "v12-students", "v12_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v1.3 (docs/DESIGN-v1.3-reviewer-controls-2027-01-02.md, src/sdrl/v13.py): last. Same rule.
    try:
        from .v13 import v13_tasks
        out += v13_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v13/queue-error", "v13-select", "v13_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    # ---- sft-diffusion-v1.4 (docs/DESIGN-v1.4-logic-puzzles-2027-01-02.md, src/sdrl/v14.py): last. Same rule.
    try:
        from .v14 import v14_tasks
        out += v14_tasks(ctx)
    except Exception as error:  # noqa: BLE001
        out.append(task("v14/queue-error", "v14-generate", "v14_error", hours=0., models=[],
                        error=f"{type(error).__name__}: {error}"))
    return out


def student_tasks(ctx, st, cond, seed, gs, *, prefix="", select=None, block=None, judge_after_rl=None, track=None,
                  extra=None):
    """The tasks of one student run (SFT, its evaluation and judge, GRPO, its evaluation, judge and tracking). The
    main study uses the defaults; the Planned Diffusion follow-up passes its id prefix, selection task, block and
    parameters (extra: e.g. the condition the update count is matched to)."""
    cfg = ctx.cfg
    e = cfg["estimates_hours"]
    k = cfg["selection"]["k"]
    J, E, T = cfg["judge"], cfg["eval"], cfg["track"]
    out = []
    tn, student = st["task"], st["student"]
    pool_n = len(ctx.pool(tn)[0])
    examples = pool_n * (1 if cond == "A" else 1 + 0.8 * k)
    tokens = examples * cfg["student_sft"]["epochs"] * e["target_tokens_per_example"][tn]
    sel = [] if cond == "A" else [select or f"select/{tn}/g{gs}"]
    sid, rid = prefix + sft_id(st, cond, seed), prefix + grpo_id(st, cond, seed)
    f = size_factor(cfg, student)
    eval_set = cfg["tasks"][tn]["eval_set"]
    items = len(ctx.dataset.eval_set(eval_set, E.get("limit")))
    per_resp = e["eval_per_1000_responses"][eval_set] / 1000 * f
    common = dict(study=st["name"], student=student, task=tn, condition=cond, seed=seed, gen_seed=gs,
                  optional=bool(st.get("optional")), models=[student], **(extra or {}))
    jprob = len(judge_ids(ctx, eval_set))
    jpairs = e["judge_pairs_per_problem"][tn]
    b = (lambda name: block) if block else (lambda name: name)
    out.append(task(sid, b("sft"), "sft", deps=[f"data/{tn}"] + sel,
                    hours=e["student_sft_per_million_target_tokens"] * tokens / 1e6 * f
                    * (e["gem_factor"] if cond == "E" else 1), **common))
    out.append(task(f"{sid}/eval", b("sft-eval"), "eval", deps=[sid], hours=per_resp * items * E["samples_sft"],
                    adapter=sid, phase="sft", **{**common, "models": [student, E["embedding_model"]]}))
    out.append(task(f"{sid}/eval/judge", b("judge"), "judge", deps=[f"{sid}/eval"], hours=judge_hours(cfg, jprob * jpairs),
                    on="eval", of=f"{sid}/eval", phase="sft", **{**common, "models": [J["model"]]}))
    out.append(task(rid, b("grpo"), "grpo", deps=[sid], hours=e["grpo_per_update"][tn] * cfg["grpo"]["updates"] * f,
                    start=sid, **common))
    out.append(task(f"{rid}/eval", b("grpo-eval"), "eval", deps=[rid], hours=per_resp * items * E["samples_grpo"],
                    adapter=rid, phase="grpo", **{**common, "models": [student, E["embedding_model"]]}))
    after_rl = st["name"] in J["after_rl_studies"] if judge_after_rl is None else judge_after_rl
    if after_rl:
        out.append(task(f"{rid}/eval/judge", b("judge"), "judge", deps=[f"{rid}/eval"],
                        hours=judge_hours(cfg, jprob * jpairs), on="eval", of=f"{rid}/eval", phase="grpo",
                        **{**common, "models": [J["model"]]}))
    if (tracked(cfg, st["name"]) if track is None else track):
        snaps = len(track_steps(cfg))
        tprob = len(track_ids(ctx, eval_set))
        # the final snapshot reuses the rows of {rid}/eval (same adapter, seeds, sampler): one snapshot fewer
        out.append(task(f"{rid}/track", b("track"), "track", deps=[rid, f"{rid}/eval"],
                        hours=per_resp * tprob * T["samples"] * (snaps - 1),
                        phase="track", **{**common, "models": [student, E["embedding_model"]]}))
        if track_judged(cfg, st["name"]):
            reuse = [f"{rid}/eval/judge"] if after_rl else []
            out.append(task(f"{rid}/track/judge", b("track"), "judge", deps=[f"{rid}/track"] + reuse,
                            hours=judge_hours(cfg, snaps * tprob * jpairs), on="track", of=f"{rid}/track",
                            phase="track", **{**common, "models": [J["model"]]}))
    return out


def dry_run(ctx):
    tasks = build_queue(ctx)
    lines, blocks, total, left = [], {}, 0., 0.
    for t in tasks:
        state = "done" if ctx.done(t) else ("ready" if all(ctx.complete(d) for d in t["deps"]) else "waiting")
        lines.append(f"{state:7s} {t['block']:11s} {t['kind']:9s} {t['gpus']}gpu {t['hours']:6.2f}h  {t['id']}")
        gpu_hours = t["hours"] * t["gpus"]
        total += gpu_hours
        left += 0 if state == "done" else gpu_hours
        b = blocks.setdefault(t["block"], [0, 0.])
        b[0] += 1
        b[1] += gpu_hours
    return {"tasks": tasks, "lines": lines, "blocks": blocks, "total_gpu_hours": total, "remaining_gpu_hours": left}


from .models import ModelWait  # noqa: E402


class LowDisk(RuntimeError):
    """Not a task failure: the worker waits for space instead of recording a failure."""


class LeaseLost(RuntimeError):
    """Not a task failure: another worker took the task over (this worker stalled past the stale time); this worker
    stops the task without writing checkpoints or results and moves on."""


def family(t):
    """Tasks that load the same models the same way: one failing (missing model, out of memory) predicts the rest."""
    p = t["params"]
    return (t["kind"], p.get("generator"), p.get("student"), p.get("task"), t["gpus"])


def next_task(ctx, tasks, leases=None, skip=(), gpus=1, avoid=(), closed=(), recent=()):
    """First ready task that fits `gpus`; tasks that need exactly `gpus` come first, and tasks of a family that
    failed on this worker (`avoid`) only when nothing else is ready, among those first the ones that did not fail in
    the current row of failures (`recent`). A task that failed here is left to another live worker, of another node
    when there is one (Leases.left_to_others): a second try on the same hardware would STOP a task over a fault of
    this GPU or node alone. `closed`: families this worker does not take now (resting after failures in a row)."""
    from . import models
    have = {}
    pins = ctx.cfg.get("model_revisions") or {}

    def missing(t):   # a model of this task is not downloaded yet (SDRL_FETCH=1): ready work first
        if not models.enabled():
            return False
        names = [n for n in t["params"].get("models", ()) if models.is_hub_id(n)]
        for n in names:
            if n not in have:   # the pinned commit, not just any download (models.have)
                have[n] = models.have(n, pins.get(n))
        return not all(have[n] for n in names)

    # A stopped prerequisite can block thousands of tasks. Read a missing prerequisite
    # once per scan and avoid polling their lease/failure files until they can run.
    waiting = set()

    def ready(dep):
        if dep in waiting:
            return False
        if ctx.complete(dep) is not None:
            return True
        waiting.add(dep)
        return False

    best = {}
    seconds = ops.remaining_seconds()
    ctx.time_deferred = False
    cold_at = None
    for i, t in enumerate(operations.retry_first(tasks, leases)):
        if cold_at is not None and (i >= cold_at + 32 or t.get("block") != first_block):
            break
        if t["gpus"] > gpus or ctx.done(t) or (t["pair"], t["id"]) in skip:
            continue
        if closed and family(t) in closed:
            continue
        if not all(ready(d) for d in t["deps"]):
            continue
        if leases is not None and (leases.failed(t) or leases.held(t) or leases.left_to_others(t)):
            continue
        schedule = operations.time_rank(ctx, t, seconds)
        if schedule is None:
            ctx.time_deferred = True
            continue
        rank = (schedule[0], family(t) in avoid, (t["pair"], t["id"]) in recent, missing(t),
                t["gpus"] != gpus, schedule[1])
        if not any(rank):
            return t
        if cold_at is None and rank[-1] and not any(rank[:-1]):
            cold_at, first_block = i, t.get("block")
        best.setdefault(rank, t)
    return best[min(best)] if best else None


def live_max_gpus(leases, own, now=None, alive=90.):
    """Largest GPU count among live workers on any node (heartbeat files in runs/.workers), at least our own."""
    now = now or time.time()
    best = own
    for w in leases.workers() if leases is not None else []:
        if w.get("state") != "stopped" and now - float(w.get("time", 0)) <= alive:
            best = max(best, int(w.get("gpus") or 1))
    return best


def stopped_closure(waiting, leases, max_gpus=None):
    """Ids of unfinished tasks that cannot run now: STOPPED after repeated failures, tasks needing more GPUs than any
    live worker has (`max_gpus`), and every task that depends on one (directly or through others). A waiting worker does not wait for these, so the queue ends and run.sh
    reports them instead of hanging."""
    if leases is None:
        return set()
    blocked = {x["id"] for x in waiting if leases.failed(x) or (max_gpus is not None and x["gpus"] > max_gpus)}
    changed = True
    while changed:
        changed = False
        for x in waiting:
            if x["id"] not in blocked and any(d in blocked for d in x["deps"]):
                blocked.add(x["id"])
                changed = True
    return blocked


def idle_reason(ctx, tasks, leases, gpus):
    """Why a worker has nothing to take, in words (shown by `sdrl queue status`)."""
    left = [t for t in tasks if not ctx.done(t)]
    if not left:
        return "queue complete"
    held = [t for t in left if leases.held(t)]
    stopped = [t for t in left if leases.failed(t)]
    ready = [t for t in left if t not in held and t not in stopped and all(ctx.complete(d) for d in t["deps"])]
    bigger = [t for t in ready if t["gpus"] > gpus]
    if bigger and len(bigger) == len(ready):
        return f"only {len(bigger)} 2-GPU task(s) can start; this worker has {gpus} GPU"
    parts = [f"{len(left) - len(held) - len(stopped) - len(ready)} wait for an earlier step"]
    if held:
        parts.append(f"{len(held)} running elsewhere")
    if stopped:
        parts.append(f"{len(stopped)} STOPPED after failures")
    return "waiting for work: " + ", ".join(parts)


def run_queue(ctx, *, max_tasks=None, log=print, stop_file=None, leases=None, wait=False, poll=60., gpus=1):
    """Run ready tasks until none is left (with leases: shared with other workers on the same runs/ directory)."""
    if leases is None:
        return _run_queue(ctx, max_tasks=max_tasks, log=log, stop_file=stop_file, leases=None, wait=wait, poll=poll,
                          gpus=gpus)
    leases.beat_worker("starting", gpus=gpus)
    try:
        return _run_queue(ctx, max_tasks=max_tasks, log=log, stop_file=stop_file, leases=leases, wait=wait, poll=poll,
                          gpus=gpus)
    finally:  # also on Ctrl-C / SIGTERM, so status does not show a stopped worker as live
        for lease in list(leases.taken):     # stopped while it waited for the volume between the claim and the task
            lease.release()
        fault = getattr(ctx, "node_fault", None)
        leases.beat_worker("stopped", gpus=gpus, reason=f"GPU fault: {fault}" if fault else None)


DEVICE_ERRORS = ("CUDA error", "device-side assert", "cudaError", "CUBLAS_STATUS", "CUDNN_STATUS", "NCCL", "ECC",
                 "Xid", "uncorrectable", "GPU is lost")


def device_error(error):
    """The exception text names a GPU / driver fault (not a bug or a missing file shared by many tasks)."""
    text = f"{type(error).__name__}: {error}"
    return any(k in text for k in DEVICE_ERRORS)


OWN_SECONDS = 180.       # this process's own CUDA calls after a failure (dropping its models, a small matmul)


def _in_time(ctx, work, seconds=None):
    """Run work() in a thread of its own: on a GPU that hangs, a CUDA call of this process hangs as well. Returns None
    when it ended normally, else what went wrong."""
    seconds = OWN_SECONDS if seconds is None else seconds
    answer = []

    def run():
        try:
            work()
            answer.append(None)
        except Exception as error:  # noqa: BLE001
            answer.append(f"{type(error).__name__}: {error}")
    thread = threading.Thread(target=run, daemon=True)
    try:
        thread.start()
    except RuntimeError:         # no more threads: says nothing about the GPU
        return None
    thread.join(seconds)
    if answer:
        return answer[0]
    ctx.device_hangs = True      # cli ends the process without the normal exit, which would wait for the GPU
    return f"no answer in {seconds:.0f} s"


def drop_models(ctx, error=None):
    """Free this worker's GPU memory after a failure: its models, and the tensors that the frames of the error hold."""
    def work():
        seen = set()
        e = error
        while e is not None and id(e) not in seen:
            seen.add(id(e))
            traceback.clear_frames(e.__traceback__)
            e = e.__cause__ or e.__context__
        ctx._runtime.clear()
        ctx._gc()
    return _in_time(ctx, work)


def own_cuda(ctx):
    """None when CUDA of this process still computes (or was never started), else the error. A device-side assert or a
    hang spoils the CUDA context of the process for good while the GPU itself is fine: every later task would fail."""
    def work():
        torch = sys.modules.get("torch")
        for k in range(torch.cuda.device_count() if torch is not None and torch.cuda.is_initialized() else 0):
            a = torch.ones(256, 256, device=f"cuda:{k}")
            value = float((a @ a).sum())
            if value != 256. ** 3:
                raise RuntimeError(f"cuda:{k} matmul gave {value}")
    return _in_time(ctx, work)


def own_memory(limit=2 ** 30):
    """This process itself still holds GPU memory, so a GPU that is not empty says nothing about other programs."""
    torch = sys.modules.get("torch")
    try:
        return torch is not None and torch.cuda.is_initialized() and any(
            torch.cuda.memory_reserved(k) > limit for k in range(torch.cuda.device_count()))
    except Exception:  # noqa: BLE001
        return True


def node_fault(ctx, error):
    """Why this failure is the fault of this worker's GPUs, or None: drops the models, then tests the GPUs in processes
    of their own (gpu_check). A check that cannot run says nothing about the GPU."""
    if not hasattr(error, "node_fault"):
        drop_models(ctx, error)
        chain, e = [], error
        while e is not None and len(chain) < 10:
            chain.append(f"{type(e).__name__}: {e}")
            e = e.__cause__ or (None if e.__suppress_context__ else e.__context__)
        try:
            fault = gpu_check.node_fault("\n".join(chain), group="copy")
        except Exception as problem:  # noqa: BLE001
            ctx.log(f"the GPU check itself failed ({type(problem).__name__}: {problem}); the GPU stays in use")
            fault = None
        error.node_fault = fault
    return error.node_fault


def busy_gpu():
    """Several tasks failed in a row on a GPU that computes: does another program hold its memory?"""
    try:
        bad = gpu_check.check(idle=not own_memory())["bad"]
    except Exception:  # noqa: BLE001
        return None
    return "; ".join(f"GPU {i}: {text}" for i, text in bad.items()) or None


class Stalled(RuntimeError):
    """The task gave no sign of life for longer than the limit."""


class Spoiled(RuntimeError):
    """A failure after which CUDA of the worker process no longer worked; the text is its traceback."""


class Health:
    """What a worker knows about its own GPU: the failures since its last finished GPU task. Handed to the new process
    when a stall or a spoiled CUDA context restarts the worker (environment variable, valid for the same process id only)."""
    ENV = "SDRL_WORKER_HEALTH"
    MAX_STREAK, MAX_RESTS = 3, 5

    def __init__(self):
        self.avoid = set()         # families that failed here: other work first
        self.recent = {}           # (pair, id) -> family of the different tasks that failed in a row
        self.stalled = set()       # those of them that hung
        self.device = False        # one of the errors names the GPU or its driver
        self.parked = set()        # the row of failures for which "parked" was logged
        self.open = None           # (task, error class, text) of the failure that restarted this process: to be recorded
        self.rests = 0             # rests with no other worker live, since the last finished task

    def failure(self, t, *, device=False, stall=False):
        self.avoid.add(family(t))
        self.recent[(t["pair"], t["id"])] = family(t)
        self.device = self.device or device
        if stall:
            self.stalled.add((t["pair"], t["id"]))

    def success(self, t, used_gpu=True):
        self.avoid.discard(family(t))
        if used_gpu:               # a task that ran on the CPU says nothing about the GPU
            self.forget()
            self.rests = 0

    def forget(self):
        self.recent.clear()
        self.stalled.clear()
        self.device = False

    @property
    def families(self):
        return set(self.recent.values())

    def row(self):
        """Three different tasks failed in a row; a hang costs hours, so two are enough."""
        return len(self.recent) >= self.MAX_STREAK or len(self.stalled) >= 2

    def save(self):
        os.environ[self.ENV] = json.dumps({
            "pid": os.getpid(), "avoid": [list(f) for f in self.avoid], "stalled": [list(k) for k in self.stalled], "device": self.device,
            "open": self.open, "rests": self.rests, "recent": [[list(k), list(f)] for k, f in self.recent.items()]})

    @classmethod
    def load(cls):
        health = cls()
        try:
            saved = json.loads(os.environ.pop(cls.ENV, "null"))
            if saved and saved["pid"] == os.getpid():
                health.__dict__.update(
                    avoid={tuple(f) for f in saved["avoid"]}, stalled={tuple(k) for k in saved["stalled"]}, device=bool(saved["device"]),
                    open=saved["open"], rests=int(saved["rests"]), recent={tuple(k): tuple(f) for k, f in saved["recent"]})
        except (ValueError, KeyError, TypeError):
            return cls()
        return health


def _restart_worker(health=None):
    """Replace this worker process by a new one with the same command line, GPUs and process id. A task whose main
    thread hangs inside a GPU call cannot be interrupted from Python; the new process image drops it."""
    if health is not None:
        health.save()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    try:
        argv = list(getattr(sys, "orig_argv", None) or [sys.executable, "-m", "sdrl", *sys.argv[1:]])
        os.execv(sys.executable, [sys.executable, *argv[1:]])
    except Exception:  # noqa: BLE001
        os._exit(70)


def stall_limit(cfg):
    """Seconds without a sign of life after which a task counts as hung: 2 hours (queue.stall_minutes), and never
    less than twice the interval at which tasks save (SDRL_SAVE_SECONDS)."""
    from .resume import save_seconds
    minutes = float((cfg.get("queue") or {}).get("stall_minutes", 120))
    return max(minutes * 60, 2 * save_seconds()) if minutes > 0 else 0.


class StallWatch:
    """Watches the task a worker runs. Signs of life: ctx.report (every sampled batch, update and stage) and any file
    written into the task folder (progress.json, judgments.jsonl, saved partial results). The lease heartbeat is a
    thread of its own and keeps beating while the task hangs, so no other worker takes the task. After `limit` seconds
    without a sign the watch writes the stack of the task thread to the worker log and restarts the worker process with
    its Health. The new process still has the lease: with the memory of the hung task free it tests the GPU, records
    the hang (as a fault of the node when the GPU is broken) and gives the lease back (_after_restart); the task
    continues from what it saved, on another worker when one is live. A model download is not watched here
    (models.download restarts one that stops)."""

    def __init__(self, ctx, t, lease, leases, health, *, log=print, limit=7200., tick=None, act=None):
        self.ctx, self.t, self.lease, self.leases, self.health, self.log = ctx, t, lease, leases, health, log
        self.limit, self.tick, self.act = float(limit), float(tick or min(60., limit / 4)), act
        self.began = ctx.sign = time.time()
        self.main = threading.get_ident()
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def quiet(self):
        """Seconds since the last sign of life."""
        if getattr(self.ctx, "downloading", False):
            self.ctx.sign = time.time()
            return 0.
        newest = max(self.began, self.ctx.sign)
        try:
            with os.scandir(self.ctx.dir(self.t)) as entries:
                for entry in entries:
                    try:
                        newest = max(newest, entry.stat().st_mtime)
                    except OSError:
                        continue
        except OSError:
            pass
        return time.time() - newest

    def _loop(self):
        while not self._stop.wait(self.tick):
            quiet = self.quiet()
            self.collective_timeout = operations.communication_stalled(self, sys._current_frames().get(self.main), quiet)
            if (quiet > self.limit or self.collective_timeout) and not self._stop.is_set():
                self.fire(quiet)
                return

    def fire(self, quiet):
        frame = sys._current_frames().get(self.main)
        stack = "".join(traceback.format_stack(frame)) if frame is not None else ""
        message = (f"no sign of life for {quiet / 60:.0f} min (limit {self.limit / 60:.0f} min); the worker restarts "
                   f"and the task continues from what it saved. Stack of the task thread:\n{stack[-3000:]}")
        if getattr(self, "collective_timeout", False):
            message = "distributed collective timeout: " + message
        operations.record_stall(self.ctx, message)
        self.log(f"STALL {self.t['id']}: {message}")
        if not self.lease.check():      # another worker has the task already: nothing to record or to give back
            self.log(f"LOST  {self.t['id']}: taken over by another worker (not counted as a failure)")
        else:
            self.health.open = (self.t, "Stalled", message)
        self.health.failure(self.t, stall=True)
        try:
            self.leases.beat_worker("stopped")
        except Exception:  # noqa: BLE001
            pass
        (self.act or _restart_worker)(self.health)

    def stop(self):
        self._stop.set()


def _after_restart(ctx, leases, health, log):
    """First thing in a worker process that replaced itself after a failure: is it the GPU? Its memory is free now.
    Records the failure and gives the lease back. Returns the fault of the GPU or None."""
    t, kind, message = health.open or (None, "Stalled", "a task hung")
    health.open = None
    lease = storage.patient(lambda: leases.adopt(t), t["id"], log) if t is not None and leases is not None else None
    try:
        error = {"Stalled": Stalled, "Spoiled": Spoiled}[kind](message)
        fault = node_fault(ctx, error)
        if lease is not None and lease.check():
            _record(leases, t, error, fault, log)
            if fault:
                _forget_v10_check(ctx, t)
    finally:
        if lease is not None:
            lease.release()
    return fault


def _record(leases, t, error, fault, log):
    """Record a failure of `t`; False when the record cannot be written (quota, full or read-only volume: the worker
    must not die on it)."""
    head = f"{type(error).__name__}: {error}"
    if isinstance(error, (Stalled, Spoiled)):     # the text goes on with a stack; a traceback ends with its error
        head = head.strip().splitlines()[0 if isinstance(error, Stalled) else -1]
    try:
        count = leases.record_failure(t, error, node_fault=fault)
    except OSError as write_error:
        log(f"FAIL  {t['id']}: {head} (failure record not written: {write_error})")
        return False
    if not fault:
        log(f"FAIL  {t['id']} ({count}/{leases.max_failures}): {head}")
    elif leases.failed(t):
        log(f"NODE FAULT {t['id']} ({count}/{leases.max_failures}): {head}; GPU faults of this task on "
            f"{gpu_check.MAX_NODE_FAULTS} nodes count against it")
    else:
        log(f"NODE FAULT {t['id']}: {head} (not counted against the task; it goes on from its last save on another GPU "
            "or node)")
    return True


def _quiet(log):
    """`log` that never raises on a write error (stdout gone): a log line must not end the worker or leave a lease
    held."""
    def safe(message):
        try:
            log(message)
        except (OSError, ValueError):
            pass
    return safe


def _run_queue(ctx, *, max_tasks, log, stop_file, leases, wait, poll, gpus):
    log = _quiet(log)
    finished, skip = 0, set()
    health = Health.load()
    checked = None      # the tasks of the current row of failures when the GPU was checked last
    ctx.log = log
    if leases is not None:
        leases.log = log

    def patient(call, what="queue scan"):
        return storage.patient(call, what, log)
    if health.open or health.stalled:   # this process was restarted: a task hung or spoiled its CUDA
        ctx.node_fault = _after_restart(ctx, leases, health, log)
    while max_tasks is None or finished < max_tasks:
        if getattr(ctx, "node_fault", None):
            log(f"stopping this worker: broken GPU ({ctx.node_fault}); it takes no other task")
            break
        if stop_file and patient(Path(stop_file).exists):
            log(f"stop file {stop_file} found; stopping")
            break
        if leases is not None:
            try:
                dropped = leases.drop_older_failures()
            except OSError:
                dropped = 0
            if dropped:
                log(f"{dropped} STOPPED task(s) were stopped by older code; their failure records are cleared")
        # different tasks failed in a row here and nothing finished between: the GPU, or a cause they share?
        closed, resting = (), False
        if leases is not None and health.row():
            row = set(health.recent)
            text = f"{len(row)} different tasks failed in a row in {len(health.families)} kind(s) of task"
            if checked != row:
                broken = "device error" if health.device else None
                if len(health.stalled) >= 2:
                    broken = f"{len(health.stalled)} of them gave no sign of life"
                broken = broken or busy_gpu()
                if broken or not wait:
                    log(f"stopping this worker: {text} ({broken or 'broken GPU or environment?'}; details: "
                        "runs/.failures/)")
                    break
                checked = row
                log(f"{text}, no device error and the GPU check passes; other kinds of task first "
                    "(details: runs/.failures/)")
            closed = health.families
            resting = len(closed) >= health.MAX_STREAK      # three kinds failed: no fourth
        tasks = patient(lambda: build_queue(ctx))
        t = None if resting else patient(lambda: next_task(ctx, tasks, leases, skip, gpus=gpus, avoid=health.avoid,
                                                           closed=closed, recent=health.recent))
        if t is None and closed:
            state = patient(lambda: _rest(ctx, tasks, leases, health, gpus=gpus, poll=poll, log=log))
            if state == "stop":
                break
            if state == "wait":
                skip.clear()
                continue
            if state == "go on":
                t = patient(lambda: next_task(ctx, tasks, leases, skip, gpus=gpus, avoid=health.avoid,
                                              recent=health.recent))
        if t is None and getattr(ctx, "time_deferred", False):
            log("queue deferred: insufficient time before the allocation ends; resume on a new node")
            break
        if leases is not None and t is None:
            leases.beat_worker("idle", gpus=gpus, reason=patient(lambda: idle_reason(ctx, tasks, leases, gpus)))
        lease = None
        if t is not None and leases is not None:
            try:
                lease = patient(lambda: leases.acquire(t), f"lease of {t['id']}")
            except OSError as error:
                log(f"lease error on {t['id']}: {error}")
            if lease is None:
                skip.add((t["pair"], t["id"]))
                continue
            if patient(lambda: ctx.done(t)):
                lease.release()
                continue
            damaged = patient(lambda: ctx.drop_damaged(t))
            if damaged:
                log(f"{t['id']}: its completion record was damaged and is kept as {damaged.name}; the task runs again "
                    "from what it saved")
        if t is None:
            waiting = patient(lambda: [x for x in tasks if not ctx.done(x)])
            running = patient(leases.live) if leases is not None else []
            blocked = patient(lambda: stopped_closure(waiting, leases,
                                                      live_max_gpus(leases, gpus) if leases is not None else None))
            runnable = [x for x in waiting if x["id"] not in blocked]
            if wait and (running or skip or any(x["gpus"] <= gpus for x in runnable)):
                log(f"waiting: {len(running)} task(s) running elsewhere, {len(waiting)} unfinished")
                skip.clear()
                time.sleep(poll)
                continue
            failed = [x["id"] for x in waiting if leases is not None and leases.failed(x)]
            log(f"queue idle: {len(waiting)} unfinished task(s)"
                + (f"; {len(failed)} STOPPED after repeated failures ({len(blocked) - len(failed)} wait on them): "
                   f"{', '.join(failed[:10])} — fix the cause, push the fix and start bash scripts/run.sh again (a start gives STOPPED tasks a new try when the code is newer)"
                   if failed else ""))
            break
        began = time.monotonic()
        limit = stall_limit(ctx.cfg) if lease is not None and wait else 0.
        watch = StallWatch(ctx, t, lease, leases, health, log=log, limit=limit) if limit else None
        _reset_peak()
        log(f"start {t['id']} ({t['kind']}, {t['gpus']} GPU, est {t['hours']:.2f}h)")
        if leases is not None:
            leases.beat_worker("running", gpus=gpus, task=t["id"])
        ctx.lease = lease
        try:
            execute(ctx, t)
        except LowDisk as error:
            log(f"WAIT  {error}; retrying in {poll:.0f} s (not counted as a failure)")
            time.sleep(poll)
            continue
        except LeaseLost as error:
            log(f"LOST  {t['id']}: {error} (not counted as a failure)")
            skip.add((t["pair"], t["id"]))
            drop_models(ctx, error)
            continue
        except ModelWait as error:
            # another node is downloading this model, or the download failed for now: run other work meanwhile
            log(f"WAIT  {t['id']}: {error} (not counted as a failure; other tasks first)")
            skip.add((t["pair"], t["id"]))
            health.avoid.add(family(t))
            continue
        except Exception as error:  # noqa: BLE001 - recorded, then the worker moves on
            if leases is None:
                raise
            if storage.fault(error):
                log(f"WAIT  {t['id']}: storage error {storage.fault(error)}; other tasks first, then again (not counted "
                    "as a failure)")
                skip.add((t["pair"], t["id"]))
                drop_models(ctx, error)
                lease.release()       # before the pause: another node may have a volume that answers
                time.sleep(poll)
                continue
            if watch is not None:
                watch.stop()          # the check of a hanging GPU takes minutes and is not a stall
            fault = node_fault(ctx, error)     # with the models of the task dropped
            # a device-side assert is a bug of the task, not a word about the GPU, which passed the check
            device = device_error(error) and "device-side assert" not in str(error)
            spoiled = None if fault else own_cuda(ctx)
            owned = lease.check(wait=True)     # the checks take minutes: another worker may have the task by now
            if spoiled:
                log(f"FAIL  {t['id']}: {type(error).__name__}: {error}; the GPU check passes but CUDA of this process "
                    f"does not work any more ({spoiled}): the worker restarts"
                    + (", checks again and records the failure" if owned else ""))
                health.failure(t, device=device)
                if owned:
                    text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
                    health.open = (t, "Spoiled", text[-4000:])
                    lease = None      # stays with this process id: _after_restart takes it up
                _restart_worker(health)
            if not owned:
                log(f"LOST  {t['id']}: taken over by another worker (not counted as a failure)")
                skip.add((t["pair"], t["id"]))
                ctx.node_fault = fault
                continue
            written = _record(leases, t, error, fault, log)
            if fault:
                ctx.node_fault = fault
                _forget_v10_check(ctx, t)
                continue              # the lease goes back, then the worker ends
            if not written:
                skip.add((t["pair"], t["id"]))
                time.sleep(poll)
                continue
            health.failure(t, device=device)
            continue
        finally:
            if watch is not None:
                watch.stop()
            if lease is not None:
                lease.release()
            ctx.lease = None
        peak = _peak_gpu_gb()
        health.success(t, used_gpu=peak is None or max(peak, default=0.) > 0)
        skip.clear()
        hours = (time.monotonic() - began) / 3600
        spent = gpu_time.CLOCK.last or {}
        log(f"done  {t['id']} in {hours:.3f}h  {gpu_time.text(spent)}".rstrip())
        if leases is not None:
            leases.clear_done(t)
        logs = ctx.runs / "queue-logs"
        name = (leases.worker if leases is not None else "local").replace("/", "_").replace(":", "_")
        row = json.dumps({"task": t["id"], "hours": hours, "gpus": t["gpus"], "est_hours": t["hours"],
                          "block": t["block"], "kind": t["kind"],
                          **{k: spent[k] for k in ("parts", "tokens", "gpu_busy") if k in spent}, "worker": leases.worker if leases is not None else None,
                          "peak_gpu_gb": peak, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n"

        def note():
            logs.mkdir(exist_ok=True)
            with open(logs / f"{name}.jsonl", "a") as handle:   # one file per worker: appends from several NFS
                handle.write(row)                               # clients to one file can overwrite each other
        patient(note, "queue log")
        finished += 1
    return finished


def _rest(ctx, tasks, leases, health, *, gpus, poll, log):
    """A worker with failures in a row has no other kind of task to try. "normal": nothing is left that it could take
    anyway; "wait": it waited `poll` seconds and stays parked; "go on": the failed kinds are open again (a worker of
    another node failed one of the same tasks: a shared cause; or no other worker is live, after a rest that doubles
    each time); "stop": no other worker is live and MAX_RESTS rests changed nothing."""
    waiting = [x for x in tasks if not ctx.done(x)]
    blocked = stopped_closure(waiting, leases, live_max_gpus(leases, gpus))
    if not any(x["gpus"] <= gpus and x["id"] not in blocked for x in waiting):
        return "normal"
    failed = [x for x in waiting if (x["pair"], x["id"]) in health.recent]
    leases.beat_worker("idle", gpus=gpus, reason=f"parked after failures in {len(health.recent)} task(s) (shared "
                                                 "cause or a fault of this GPU)")
    if leases.others():
        both = next((x["id"] for x in failed if any(host_of(w) != host_of(leases.worker)
                                                    for w in leases.failure_workers(x))), None)
        if both:
            log(f"another node also failed {both}: a shared cause; going on")
            health.forget()
            return "go on"
        if health.parked != set(health.recent):
            health.parked = set(health.recent)
            log("parked (no new tasks of these kinds) until a worker of another node fails one of the same tasks (a "
                "shared cause) or no other worker is live")
        time.sleep(poll)
        return "wait"
    if leases.live():        # a lease of a worker without a heartbeat: its result may open other work
        log(f"no other worker is live; a shared cause is possible, trying again in {poll:.0f} s")
        time.sleep(poll)
        return "go on"
    if health.rests >= health.MAX_RESTS:
        log(f"stopping this worker: {len(health.recent)} different tasks failed in a row, no other worker is live and "
            f"{health.rests} rests changed nothing (a shared cause or a fault the GPU check misses; details: "
            "runs/.failures/)")
        return "stop"
    pause = poll * 2 ** health.rests
    health.rests += 1
    log(f"no other worker is live; resting {pause:.0f} s, then one more try ({health.rests}/{health.MAX_RESTS})")
    time.sleep(pause)
    return "go on"


def _reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
    except Exception:  # noqa: BLE001
        pass


def _peak_gpu_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    return None


def status(ctx, leases=None, *, now=None, log_dir=None):
    """The status task model (status.task_model): one record per task, workers, speeds, time left."""
    from .status import task_model
    before, ctx.tolerant = getattr(ctx, "tolerant", False), True     # a screen shows what it can read; the queue waits
    try:
        model = task_model(ctx, leases, now=now, log_dir=log_dir)
    finally:
        ctx.tolerant = before
    model["ctx"] = ctx
    operations.publish(ctx, model)
    return model


def format_status(model, **kwargs):
    from .status import render
    text = render(model, ctx=model.get("ctx"), **kwargs)
    if kwargs.get("full") and model.get("ctx") is not None:
        line = ops.summary(operations.work(model["ctx"]))
        text = text.replace("\n", "\n" + line + "\n", 1)
    return text




# ================================================================ executors
def v04_executors():
    from .v04 import EXECUTORS
    return EXECUTORS


def v03_executors():
    from .v03 import EXECUTORS
    return EXECUTORS


def v08_executors():
    from .v08 import EXECUTORS
    return EXECUTORS


def v06_executors():
    from .v06 import EXECUTORS
    return EXECUTORS


def v05_executors():
    from .v05 import EXECUTORS
    return EXECUTORS


def v10_executors():
    from .v10 import EXECUTORS
    return EXECUTORS


def v11_executors():
    from .v11 import EXECUTORS
    return EXECUTORS


def v12_executors():
    from .v12 import EXECUTORS
    return EXECUTORS


def v13_executors():
    from .v13 import EXECUTORS
    return EXECUTORS


def v14_executors():
    from .v14 import EXECUTORS
    return EXECUTORS


def v07_executors():
    from .v07 import EXECUTORS
    return EXECUTORS


class NotReady(ModelWait):
    """An input appeared after the queue was listed (e.g. the pilot decision); not a failure: retried later."""


def _time_parts():
    """Seconds per part of a task (gpu_time.py), put around the functions so that their files stay as registered."""
    from . import diversity, judge, measure, runtime, train
    made = lambda out: sum(len(o["response_ids"]) for o in out)     # noqa: E731
    gpu_time.wrap(runtime, "load", "load")
    gpu_time.wrap(runtime.ARRuntime, "sample", "generate", tokens=made)
    gpu_time.wrap(runtime.DreamRuntime, "sample", "generate", tokens=made)
    gpu_time.wrap(judge.LLMJudge, "__call__", "judge")
    gpu_time.wrap(diversity.Embedder, "__init__", "load")
    gpu_time.wrap(measure, "heldout_loss", "heldout loss")
    for run in (train.SFTRun, train.GRPORun):
        gpu_time.wrap(run, "step", "train")
    gpu_time.wrap(train.Run, "_checkpoint", "save")
    gpu_time.wrap(train, "save_adapter", "save")


def execute(ctx, t):
    _time_parts()
    gpu_time.CLOCK.begin(t.get("gpus", 1))
    try:
        with operations.task(ctx, t):
            return _execute(ctx, t)
    finally:
        gpu_time.CLOCK.end()


def _execute(ctx, t):
    from .models import ModelMissing
    out = ctx.dir(t)
    out.mkdir(parents=True, exist_ok=True)
    need = ctx.cfg.get("queue", {}).get("min_free_gb", 30)
    free = shutil.disk_usage(out).free / 2 ** 30
    if free < need:
        raise LowDisk(f"only {free:.1f} GB free under {out}; need {need} GB")
    write_json(out / "task.json", t)
    ctx.progress, ctx._from = out / "progress.json", None
    ctx.report(stage="loading")
    run = {"data": run_data, "gen_sft": run_gen_sft, "pilot_gen": run_pilot_gen, "judge": run_judge,
           "pilot_decide": run_pilot_decide, "pilot_final": run_pilot_final, "generate": run_generate,
           "select": run_select, "sft": run_sft, "grpo": run_grpo, "eval": run_eval, "track": run_track,
           "pd_trigger": run_pd_trigger, "pd_annotate": run_pd_annotate, "pd_gen_sft": run_pd_gen_sft,
           "pd_gen": run_pd_gen, "pd_decide": run_pd_decide, "pd_select": run_pd_select,
           "pd_error": run_pd_error, **v03_executors(), **v04_executors(), **v05_executors(),
           **v06_executors(), **v07_executors(), **v08_executors(), **v10_executors(),
           **v11_executors(), **v12_executors(), **v13_executors(), **v14_executors()}[t["kind"]]
    try:
        result = run(ctx, t, out)
    except (ModelMissing, ModelWait) as error:
        p = t["params"]
        if p.get("optional") and (isinstance(error, ModelMissing) or "download tries failed" in str(error)):
            if ctx.mark_unavailable(p["student"], error):
                raise NotReady(f"{p['student']} could not be downloaded; study {p['study']} recorded as unavailable "
                               f"and left out of the queue ({error})") from error
        raise
    ctx.check_lease()     # LeaseLost: taken over during the run, results not written
    if t["kind"] == "v10_check" and result.get("blocked"):   # for good: a broken GPU (no text, wrong values) is no reason
        error = RuntimeError(f"the generator check failed: {result.get('reason')}")
        if node_fault(ctx, error):
            _forget_v10_check(ctx, t)
            raise error
    result = {**result, **result_versions(ctx.cfg, t)}
    checks = operations.seal(t, result, out)
    ctx.check_lease()
    write_json(out / "COMPLETE.json", {**result, **checks, "task": t["id"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return result


def _forget_v10_check(ctx, t):
    """v10.run_check counts its tries and blocks v1.0 after two: tries on a broken GPU do not count."""
    if t["kind"] == "v10_check":
        from .v10 import V
        (ctx.runs / PAIR / V / "blocked.json").unlink(missing_ok=True)
        (ctx.dir(t) / "tries").unlink(missing_ok=True)


def run_data(ctx, t, out):
    cfg = ctx.cfg
    manifest = read_json(ctx.root / cfg["paths"]["manifest"])
    digest = sha256_file(ctx.root / cfg["paths"]["data"])
    if digest != manifest["processed_sha256"]:
        raise ValueError(f"processed.json sha256 {digest} differs from the manifest {manifest['processed_sha256']}")
    from .data import near_duplicates
    committed = ctx.dataset.near_dups
    fresh = near_duplicates(ctx.dataset.processed, (committed or {}).get("rule"))
    if committed is None or fresh["dropped"] != committed["dropped"]:
        raise ValueError("data/processed/near_duplicates.json is missing or differs from a fresh computation; run "
                         "python -m sdrl data near-duplicates and commit the result")
    ids, info = ctx.pool(t["params"]["task"])
    eval_set = cfg["tasks"][t["params"]["task"]]["eval_set"]
    write_json(out / "pool.json", {"ids": ids, **info})
    return {**info, "processed_sha256": digest, "eval_set": eval_set,
            "eval_items": len(ctx.dataset.eval_set(eval_set, cfg["eval"].get("limit"))),
            "overlap_rule": "normalized question text (lowercase, punctuation to spaces) equal to any evaluation question",
            "near_duplicate_rule": fresh["rule"], "near_duplicate_counts": fresh["counts"]}


def generator_runtime(ctx, g, tn):
    G = ctx.cfg["generators"][g]
    S = ctx.cfg["generator_sft"]
    return ctx.runtime(G["kind"], G["model"], task_name=tn, chat=True, lora_cfg=S["lora"],
                       adapter_seed=stable_seed("generator", g, tn, "adapter"), gpus=int(S.get("gpus", 1)),
                       settings=G.get("runtime"))


def run_gen_sft(ctx, t, out):
    from .train import SFTRun
    p, cfg = t["params"], ctx.cfg
    S = cfg["generator_sft"]
    # The other generator's tokenizer first: a wait for (or download of) that model happens before the 7B load
    from transformers import AutoTokenizer
    others = {g: AutoTokenizer.from_pretrained(
        models.where(G["model"]), revision=ctx.revision(G["model"]), local_files_only=cfg["runtime"].get("local_files_only", True),
        trust_remote_code=G["kind"] == "diffusion") for g, G in cfg["generators"].items() if g != p["generator"]}
    rt = generator_runtime(ctx, p["generator"], p["task"])
    length = gen_length(cfg, p["task"])
    ids, _ = ctx.pool(p["task"])
    # The same examples for both generators: a problem is used when its reference (+ end token) fits the generation
    # length under the tokenizers of BOTH generators (Dream decodes exactly that many positions).
    fits = {}
    for g, G in cfg["generators"].items():
        tok = rt.tokenizer if g == p["generator"] else others[g]
        fits[g] = {pid: len(tok.encode(ctx.dataset.problem(pid)["solution"], add_special_tokens=False)) + 1 <= length
                   for pid in ids}
    rows, dropped = [], 0
    for pid in ids:
        if not all(f[pid] for f in fits.values()):
            dropped += 1
            continue
        problem = ctx.dataset.problem(pid)
        rows.append({"pid": pid, "source": "reference", "prompt_ids": rt.prompt_ids(problem),
                     "target_ids": rt.target_ids(problem["solution"])})
    write_jsonl(out / "sft-data.jsonl", rows)
    per = S["sequences_per_update"]
    updates = generator_sft_updates(cfg, len(rows))
    stream = []
    epoch = 0
    while len(stream) < updates * per:
        stream += shuffled(range(len(rows)), 0, "generator-sft", p["task"], epoch)
        epoch += 1
    steps = [stream[k * per:(k + 1) * per] for k in range(updates)]
    plan = {"kind": "sft", "objective": "mdm" if cfg["generators"][p["generator"]]["kind"] == "diffusion" else "ce",
            "model": cfg["generators"][p["generator"]]["model"], "seed": stable_seed("generator-sft", p["task"]),
            "adapter_seed": stable_seed("generator", p["generator"], p["task"], "adapter"), "lr": S["lr"],
            "clip": S["clip"], "micro_batch": S["micro_batch"], "gen_length": length, "lora": S["lora"],
            "checkpoint_every": cfg["runtime"].get("checkpoint_every", 25),
            "data": {"file": str(out / "sft-data.jsonl"), "sha256": sha256_file(out / "sft-data.jsonl")},
            "steps": steps}
    result = SFTRun(rt, plan, out / "run", report=ctx.report, guard=ctx.check_lease).run()
    return {**result, "examples": len(rows), "dropped_longer_than_generation_length": dropped,
            "generator": p["generator"], "model": plan["model"], "lr": S["lr"], "lr_rule": "fixed value, same for both generators"}


def load_generator(ctx, g, tn):
    from .train import load_adapter
    rt = generator_runtime(ctx, g, tn)
    done = ctx.complete(f"gen-sft/{g}/{tn}")
    load_adapter(done["adapter"], rt, sha256=done["adapter_sha256"])
    return rt


def sample_source(ctx, t, out, *, generator, task_name, problems, settings, seed_name, n, gen_seed, wrap=None):
    """Samples of one shard from a fine-tuned generator under `settings` (pilot setting or main source). Both
    generators sample with transformers and the unmerged float32 adapter (generators.ar.engine "hf", the default),
    so the cached runtime is reused across shards. engine "vllm" (opt-in) serves a float32 merged copy per shard:
    slow (a merge, a save and a vLLM start per shard), kept for checks only. Returns (rows, engine, s).
    wrap (sft-diffusion-v0.5 only; None everywhere else): callable(runtime) -> the object generate_shard samples
    from (v05.LeftToRight, v05.RationalePrompt, v05.ApproachPrompt)."""
    from .measure import VLLMEngine, generate_shard
    cfg = ctx.cfg
    G = cfg["generators"][generator]
    rt = load_generator(ctx, generator, task_name)
    length = gen_length(cfg, task_name)
    settings = {"kind": G["kind"], "batch": G["batch"], **settings}
    if G["kind"] == "diffusion":
        settings["steps"] = int(round(length * G.get("steps_per_token", 1)))
    engine, call = "hf", None
    if G["kind"] == "ar" and G.get("engine", "hf") not in ("hf", "vllm"):
        raise ValueError(f"generators.{generator}.engine must be 'hf' or 'vllm', not {G.get('engine')!r}")
    if G["kind"] == "ar" and G.get("engine", "hf") == "vllm":
        import vllm  # noqa: F401
        engine = "vllm"
    if engine == "vllm":
        from .runtime import merged_copy
        merged = merged_copy(rt, out / "merged")
        rt.model.to("cpu")            # the tokenizer stays in use; the GPU goes to vLLM
        ctx._runtime.clear()
        ctx._gc()
        call = VLLMEngine(merged, max_new=length, temperature=settings["temperature"],
                          top_p=settings.get("top_p", 1.0), stop_ids=rt.stop_ids)
    if hasattr(rt, "chunk_sizes"):
        rt.chunk_sizes = []
    rows, seconds = generate_shard(rt if wrap is None else wrap(rt), problems, generator=seed_name, task=task_name,
                                   gen_seed=gen_seed, n=n, max_new=length, settings=settings, out_dir=out,
                                   report=ctx.report, engine=call)
    if getattr(rt, "chunk_sizes", None):   # Dream: rows per diffusion_generate call (batch seeds follow them)
        settings = {**settings, "chunk_sizes": list(rt.chunk_sizes)}
    if engine == "vllm":
        del call                      # release vLLM's GPU memory before the next task loads a model
        ctx._gc()
        shutil.rmtree(out / "merged", ignore_errors=True)
    return rows, engine, seconds, settings


def shard_result(rows, engine, seconds, settings, length, out, **extra):
    from .measure import generation_time, write_rows
    write_rows(out / "samples.jsonl.gz", rows)
    (out / "partial.jsonl").unlink(missing_ok=True)
    return {**extra, "engine": engine, "samples": len(rows), "correct": sum(r["correct"] for r in rows),
            "verified": sum(r["verified"] for r in rows), "unfinished": sum(not r["finished"] for r in rows),
            "generation_seconds": seconds, "generation_timed_samples": generation_time(out)[1], "settings": {k: v for k, v in settings.items() if k != "batch"},
            "length": length, "rows_sha256": sha256_file(out / "samples.jsonl.gz")}


def run_pilot_gen(ctx, t, out):
    from . import pilot
    p, cfg = t["params"], ctx.cfg
    s = dict(pilot.setting_by_key(cfg, p["key"]))
    g = s.pop("generator")
    s.pop("key")
    problems = [ctx.dataset.problem(i) for i in pilot_shards(ctx)[p["shard"]]]
    rows, engine, seconds, settings = sample_source(ctx, t, out, generator=g, task_name=p["task"], problems=problems,
                                                    settings=s, seed_name=f"pilot:{p['key']}",
                                                    n=cfg["pilot"]["samples"], gen_seed=cfg["pilot"]["seed"])
    return shard_result(rows, engine, seconds, settings, gen_length(cfg, p["task"]), out, key=p["key"], generator=g,
                        problems=len(problems))


def run_generate(ctx, t, out):
    p, cfg = t["params"], ctx.cfg
    s = source_setting(ctx, p["source"], p["task"])
    if s is None:
        raise NotReady(f"{t['id']}: the pilot decision for {p['source']} is not written yet")
    s = {k: v for k, v in s.items() if k not in ("kind", "batch", "steps")}
    key = s.pop("key")
    problems = [ctx.dataset.problem(i) for i in shards(ctx, p["task"], p["source"])[p["shard"]]]
    seed_name = p["source"] if p["source"] != "diffusion" else "diffusion"
    rows, engine, seconds, settings = sample_source(ctx, t, out, generator=p["generator"], task_name=p["task"],
                                                    problems=problems, settings=s, seed_name=seed_name,
                                                    n=cfg["generation"]["samples_per_problem"], gen_seed=p["gen_seed"])
    return shard_result(rows, engine, seconds, settings, gen_length(cfg, p["task"]), out, generator=p["generator"],
                        source=p["source"], setting=key, problems=len(problems))


# ---------------------------------------------------------------- judge
def judge_runtime(ctx, model=None):
    J = ctx.cfg["judge"]
    return ctx.runtime("ar", model or J["model"], task_name=None, chat=True, lora_cfg=None, adapter_seed=0)


def make_judge(ctx, model=None):
    """The LLM judge (model: another judge model, sft-diffusion-v0.3 second judge; default judge.model), or a test
    stand-in set on the context (ctx.judge_factory; ctx.judge2_factory for another model when set)."""
    factory = getattr(ctx, "judge2_factory", None) if model else None
    factory = factory or getattr(ctx, "judge_factory", None)
    if factory is not None:
        return factory()
    from .judge import LLMJudge
    J = ctx.cfg["judge"]
    return LLMJudge(judge_runtime(ctx, model), max_solution_tokens=J["max_solution_tokens"], micro_batch=J["micro_batch"])


def judge_inputs(ctx, rows, ids, question, *, samples, key="id", text="text", field="correct"):
    """[{"id", "problem", "texts"}]: the solutions with `field` set in the first `samples` samples of each problem in
    ids. field "verified" for generator samples (pilot: correct, finished and in the task's format, judge.py), "correct"
    for student evaluations."""
    by = {}
    for r in rows:
        if r["j"] < samples and r[field]:
            by.setdefault(r[key], []).append(r)
    return [{"id": i, "problem": question(i), "texts": [r[text] for r in sorted(by.get(i, []), key=lambda r: r["j"])]}
            for i in ids]


def run_judge(ctx, t, out):
    from .judge import Cache, approach_count, cluster_problems
    p, cfg = t["params"], ctx.cfg
    J = cfg["judge"]
    judge = make_judge(ctx, p.get("judge_model"))   # judge_model: only the v0.3 second-judge tasks set it
    cache = Cache(out / "judgments.jsonl")
    reused = 0
    for dep in [d for d in t["deps"] if p["on"] == "track" and d.endswith("/eval/judge")]:
        # the final evaluation's judge: identical pairs (the final snapshot) are not judged twice
        shared = Cache(ctx.runs / PAIR / dep / "judgments.jsonl")
        reused += sum(k not in cache.data for k in shared.data)
        cache.data = {**shared.data, **cache.data}
    model = getattr(judge, "name", p.get("judge_model") or J["model"])
    if p["on"] == "calibration":
        return run_calibration(ctx, judge, cache, model, out)
    sets = judge_sets(ctx, p)
    result, clusters = {}, {}
    for name, (rows, ids, question, key, field) in sets.items():
        inputs = judge_inputs(ctx, rows, ids, question, samples=J["samples"], key=key, field=field)
        c = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
        clusters[name] = c
        result[name] = {**approach_count(c, J["min_correct"]),
                        "pairs": sum(v["pairs"] for v in c.values())}
    write_json(out / "clusters.json", clusters)
    head = result.get("final") or result.get("pilot") or {}
    return {"on": p["on"], "judge": model, "prompt_version": __import__("sdrl.judge", fromlist=["x"]).PROMPT_VERSION,
            "approaches": head.get("approaches"), "problems": head.get("problems"), "sets": result,
            "judged_pairs": len(cache.data) - reused, "reused_pairs": reused, "clusters_sha256": sha256_file(out / "clusters.json"),
            **{k: p[k] for k in ("key", "study", "condition", "seed", "phase") if k in p}}


def judge_sets(ctx, p):
    """{set name: (rows, problem ids, question(id), row id key, verified/correct field)} that a judge task groups
    (on: pilot | pd-pilot | v04-pilot | eval | track)."""
    from .measure import read_rows
    cfg = ctx.cfg
    if p["on"] in ("pilot", "pd-pilot", "v04-pilot", "v05-pilot", "v07-pilot"):   # pd-pilot: Planned Diffusion; v04-pilot: v0.4
        prefix = {"pd-pilot": "planned/pilot", "v04-pilot": "v04/pilot", "v05-pilot": "v05/pilot",
                  "v07-pilot": "v07/pilot"}.get(p["on"], "pilot")
        rows = []
        for kk in range(len(pilot_shards(ctx))):
            rows += read_rows(ctx.runs / PAIR / f"{prefix}/gen/{p['key']}/shard{kk:02d}" / "samples.jsonl.gz")
        sets = {"pilot": (rows, pilot_ids(ctx), lambda i: ctx.dataset.problem(i)["question"], "pid", "verified")}
    else:
        set_name = cfg["tasks"][p["task"]]["eval_set"]
        items = {r["id"]: r for r in ctx.dataset.eval_set(set_name, cfg["eval"].get("limit"))}
        question = lambda i: items[i]["question"]   # noqa: E731
        base = ctx.runs / PAIR / p["of"]
        if p["on"] == "eval":
            sets = {"final": (read_rows(base / "eval.rows.jsonl.gz"), judge_ids(ctx, set_name), question, "id",
                              "correct")}
        else:
            done = ctx.complete(p["of"])
            sets = {f"u{s['step']}": (read_rows(base / s["rows"]), track_ids(ctx, set_name), question, "id", "correct")
                    for s in done["snapshots"]}
    return sets


def run_calibration(ctx, judge, cache, model, out):
    """Agreement of the judge with the approach counts of arXiv 2606.29985 (their GPT-5.2 judge, human-calibrated):
    the judge groups the 3-4 listed approaches (plans) of each problem with the same prompt and grouping rule, and its
    group count is compared with the recorded number of distinct approaches."""
    from .judge import cluster_problems
    path = ctx.root / ctx.cfg["judge"]["calibration_file"]
    if not path.exists():
        return {"on": "calibration", "available": False, "reason": f"{path} not found (download failed when built)"}
    data, items, inputs = calibration_inputs(ctx)
    c = cluster_problems(inputs, judge, model=model, cache=cache, report=ctx.report)
    pairs = [(c[x["id"]]["count"], x["distinct"], len(x["approaches"])) for x in items]
    n = len(pairs)
    exact = sum(a == b for a, b, _ in pairs) / n if n else None
    within = sum(abs(a - b) <= 1 for a, b, _ in pairs) / n if n else None
    # agreement on "all listed approaches are distinct" (binary), with Cohen's kappa
    ya = [a == m for a, _, m in pairs]
    yb = [b == m for _, b, m in pairs]
    po = sum(x == y for x, y in zip(ya, yb)) / n if n else None
    pa, pb = (sum(ya) / n, sum(yb) / n) if n else (None, None)
    pe = pa * pb + (1 - pa) * (1 - pb) if n else None
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else None
    write_json(out / "clusters.json", {"calibration": c})
    return {"on": "calibration", "available": True, "source": data["source"], "problems": n,
            "exact_count_agreement": exact, "within_one": within,
            "mean_judge_count": sum(a for a, _, _ in pairs) / n if n else None,
            "mean_label_count": sum(b for _, b, _ in pairs) / n if n else None,
            "all_distinct_agreement": po, "all_distinct_kappa": kappa, "judged_pairs": len(cache.data)}


def calibration_inputs(ctx):
    """(release data, items, judge inputs) of the calibration set (the listed approaches of each problem)."""
    from .data import approach_text
    data = read_json(ctx.root / ctx.cfg["judge"]["calibration_file"])
    items = data["items"][:ctx.cfg["judge"].get("calibration_limit") or None]
    inputs = [{"id": x["id"], "problem": x["problem"], "texts": [approach_text(a) for a in x["approaches"]]} for x in items]
    return data, items, inputs


# ---------------------------------------------------------------- pilot decision
def pilot_stats(ctx, keys, prefix="pilot"):
    """{key: accuracy, approaches, problems, equation_sets, unfinished, samples} from the pilot shards and judges
    (prefix "planned/pilot": the Planned Diffusion pilot)."""
    from .diversity import distinct_equation_sets
    from .measure import read_rows
    from .util import mean
    stats = {}
    J = ctx.cfg["judge"]
    for key in keys:
        rows = []
        for kk in range(len(pilot_shards(ctx))):
            rows += read_rows(ctx.runs / PAIR / f"{prefix}/gen/{key}/shard{kk:02d}" / "samples.jsonl.gz")
        judged = ctx.complete(f"{prefix}/judge/{key}")
        by = {}
        for r in rows:
            if r["verified"] and r["j"] < J["samples"]:   # the solutions the judge counted (judge_inputs, verified)
                by.setdefault(r["pid"], []).append(r["text"])
        eq = [distinct_equation_sets(v) for v in by.values() if len(v) >= J["min_correct"]]
        stats[key] = {"accuracy": mean([r["correct"] for r in rows]), "verified": mean([r["verified"] for r in rows]),
                      "unfinished": mean([0 if r["finished"] else 1 for r in rows]), "samples": len(rows),
                      "approaches": judged["approaches"], "problems_with_2_correct": judged["problems"],
                      "equation_sets": mean(eq)}
    return stats


def pilot_counts(ctx, keys, prefix="pilot"):
    """{key: {problem id: approach count}} of the pilot judges (problems with >= judge.min_correct verified)."""
    from .judge import problem_counts
    out = {}
    for key in keys:
        path = ctx.runs / PAIR / f"{prefix}/judge/{key}" / "clusters.json"
        if path.exists():
            out[key] = problem_counts(read_json(path).get("pilot", {}), ctx.cfg["judge"]["min_correct"])
    return out


def write_decision(ctx, record):
    path = ctx.runs / PAIR / "pilot" / "decision.json"
    write_json(path, record)
    return path


def run_pilot_decide(ctx, t, out):
    from . import pilot
    keys = [s["key"] for s in pilot.settings(ctx.cfg)]
    stats = pilot_stats(ctx, keys)
    decision = pilot.decide(stats, ctx.cfg, pilot_counts(ctx, keys))
    record = {"stage": "first", "problems": len(pilot_ids(ctx)), "samples": ctx.cfg["pilot"]["samples"],
              "stats": stats, "decision": decision}
    path = write_decision(ctx, record)
    return {**record, "decision_file": str(path)}


def run_pilot_final(ctx, t, out):
    from . import pilot
    first = ctx.complete("pilot/decide")
    infill_stats, infill = None, None
    if not first["decision"]["gate"]["passed"]:
        keys = [s["key"] for s in pilot.settings(ctx.cfg, infill=True)]
        missing = [k for k in keys if ctx.complete(f"pilot/judge/{k}") is None]
        if missing:
            raise NotReady(f"the gate failed: waiting for the infilling pilot ({len(missing)} settings left)")
        infill_stats = pilot_stats(ctx, keys)
        counts = pilot_counts(ctx, keys + [first["decision"]["ar_prime"]["chosen"]])
        infill = pilot.decide_infill({**first["stats"], **infill_stats}, ctx.cfg, first["decision"], counts)
    record = {"stage": "final", "problems": first["problems"], "samples": first["samples"], "stats": first["stats"],
              "decision": first["decision"], "infill_stats": infill_stats, "infill": infill,
              "final": pilot.final(first["decision"], infill)}
    path = write_decision(ctx, record)
    return {**record, "decision_file": str(path)}


# ---------------------------------------------------------------- selection
def difficulty(ctx, ids, ar_rows):
    """Distribution of MATH level and subject (when present) and of the plain AR generator's per-problem accuracy."""
    from collections import Counter
    acc = {}
    for r in ar_rows:
        acc.setdefault(r["pid"], []).append(r["correct"])
    bins = Counter()
    for i in ids:
        v = acc.get(i) or [0]
        a = sum(v) / len(v)
        bins["0-25%" if a < .25 else "25-50%" if a < .5 else "50-75%" if a < .75 else "75-100%"] += 1
    probs = [ctx.dataset.problem(i) for i in ids]
    return {"problems": len(ids), "level": dict(sorted(Counter(str(p.get("level")) for p in probs).items())),
            "subject": dict(sorted(Counter(str(p.get("subject")) for p in probs).items())),
            "ar_accuracy": {k: bins[k] for k in ("0-25%", "25-50%", "50-75%", "75-100%")}}


def source_shards(ctx, task_name, gen_seed):
    """{source: [generation shard task ids]} of the main study's three sources."""
    return {src: [f"gen/{src}/{task_name}/g{gen_seed}/shard{kk:03d}" for kk in range(len(shards(ctx, task_name, src)))]
            for src in SOURCES}


def run_select(ctx, t, out):
    p = t["params"]
    return select_from(ctx, p, out, source_shards(ctx, p["task"], p["gen_seed"]))


def select_from(ctx, p, out, paths):
    """Verification, intersection over the sources of `paths` ({source: [shard task ids]}) and greedy selection."""
    from .diversity import mean_cosine_distance
    from .measure import read_rows, select
    from .util import mean
    cfg = ctx.cfg
    ids, _ = ctx.pool(p["task"])
    problems = [ctx.dataset.problem(i) for i in ids]
    rows, hours, settings = {s: [] for s in paths}, {}, {}
    for src, shard_ids in paths.items():
        for sid in shard_ids:
            rows[src] += read_rows(ctx.runs / PAIR / sid / "samples.jsonl.gz")
            c = ctx.complete(sid) or {}
            hours[src] = hours.get(src, 0.) + (c.get("generation_seconds") or 0.) / 3600
            settings[src] = c.get("setting")
    S = cfg["selection"]
    selected, stats, intersection = select(problems, rows, k=S["k"], n=S["ngram"])
    emb = ctx.embedder()
    for src in rows:
        stats[src]["generation_gpu_hours_measured"] = hours[src]
        stats[src]["setting"] = settings[src]
        stats[src]["selected_embedding_distance"] = mean([mean_cosine_distance(emb.encode(selected[i][src]))
                                                          for i in intersection])
    write_json(out / "selected.json", {"k": S["k"], "intersection": intersection, "selected": selected})
    return {"task": p["task"], "gen_seed": p["gen_seed"], "k": S["k"], "pool": len(problems),
            "intersection": len(intersection), "generators": stats,
            "difficulty": {"pool": difficulty(ctx, ids, rows["ar"]),
                           "intersection": difficulty(ctx, intersection, rows["ar"])},
            "selected_sha256": sha256_file(out / "selected.json")}


# ---------------------------------------------------------------- student SFT data
def condition_examples(cond, pool_problems, selected, k):
    """[(pid, source, text)] of one epoch of a condition. A and E: references of the pool. B, C, Cp: the references
    plus the k selected solutions of the diffusion / ar / ar-div source on every intersection problem. D: the
    references plus k more copies of the reference on every intersection problem (cycled further to match B)."""
    base = [(p["id"], "reference", p["solution"]) for p in pool_problems]
    if cond in ("A", "E"):
        return base
    inter = selected["intersection"]
    sel = selected["selected"]
    if cond in ("D", "R"):   # R: the reference-repeat condition of sft-diffusion-v1.0 (v10.py), the same data rule
        refs = {p["id"]: p["solution"] for p in pool_problems}
        return base + [(pid, "reference-repeat", refs[pid]) for pid in inter for _ in range(k)]
    src = CONDITION_SOURCE[cond]
    extra = []
    for pid in inter + (selected.get("more") or {}).get(src, []):   # more: added problems, sft-diffusion-v1.3 only
        texts = sel[pid][src]
        if len(texts) != k:
            raise ValueError(f"{pid}: {len(texts)} selected {src} solutions, expected {k}")
        extra += [(pid, src, x) for x in texts]
    return base + extra


def pack(token_counts, *, seed, tokens_per_update, epochs=None, updates=None, tag_=""):
    """Steps (lists of example indices) from a stream of per-epoch shuffles. epochs: stop after that many epochs
    (the last update may be short); updates: cycle epochs until exactly that many updates (token-matched
    conditions). An update closes when its target tokens reach tokens_per_update."""
    if (epochs is None) == (updates is None):
        raise ValueError("give epochs or updates")
    steps, current, used, epoch = [], [], 0, 0
    n = len(token_counts)
    if n == 0:
        raise ValueError("no examples")
    while True:
        if epochs is not None and epoch >= epochs:
            break
        for i in shuffled(range(n), seed, "sft-order", tag_, epoch):
            current.append(i)
            used += token_counts[i]
            if used >= tokens_per_update:
                steps.append(current)
                current, used = [], 0
                if updates is not None and len(steps) == updates:
                    return steps
        epoch += 1
    if current:
        steps.append(current)
    return steps


def student_runtime(ctx, student, task_name, seed):
    S = ctx.cfg["student_sft"]
    return ctx.runtime("ar", student, task_name=task_name, chat=False, lora_cfg=S["lora"],
                       adapter_seed=stable_seed(seed, "student-adapter"))



def build_sft_plan(ctx, t, out, rt):
    p, cfg = t["params"], ctx.cfg
    S, k = cfg["student_sft"], int(p.get("k") or cfg["selection"]["k"])   # k: set only by v0.6 tasks
    ids, _ = ctx.pool(p["task"])
    problems = [ctx.dataset.problem(i) for i in ids]
    cond = p["condition"]

    select_id = p.get("select") or f"select/{p['task']}/g{p['gen_seed']}"
    match = p.get("match", "B")   # the condition whose update count C, Cp, D, E use (Planned Diffusion: B_PD)

    def selection():
        return read_json(ctx.runs / PAIR / select_id / "selected.json")

    def tokenized(examples):
        return [{"pid": pid, "source": src, "prompt_ids": rt.prompt_ids(ctx.dataset.problem(pid)),
                 "target_ids": rt.target_ids(text)} for pid, src, text in examples]

    order_tag = f"{p['study']}"
    if cond in ("A", "B", match):     # their own number of epochs
        rows = tokenized(condition_examples(cond, problems, None if cond == "A" else selection(), k))
        steps = pack([len(r["target_ids"]) for r in rows], seed=p["seed"], tokens_per_update=S["tokens_per_update"],
                     epochs=S["epochs"], tag_=order_tag + cond)
        matched = None
    else:   # C, Cp, D, E: the update count of B (same student, task, seed); tokens then match up to one example per update
        sel = selection()
        b_rows = tokenized(condition_examples(match, problems, sel, k))
        # match_study (v0.8 only): the matched condition was trained in another study; its order tag gives that run's
        # update count exactly
        b_steps = pack([len(r["target_ids"]) for r in b_rows], seed=p["seed"], tokens_per_update=S["tokens_per_update"],
                       epochs=S["epochs"], tag_=(p.get("match_study") or order_tag) + match)
        rows = tokenized(condition_examples(cond, problems, sel, k))
        steps = pack([len(r["target_ids"]) for r in rows], seed=p["seed"], tokens_per_update=S["tokens_per_update"],
                     updates=len(b_steps), tag_=order_tag + cond)
        matched = {"to": match, "updates": len(b_steps),
                   "tokens": sum(len(b_rows[i]["target_ids"]) for s in b_steps for i in s)}
    write_jsonl(out / "sft-data.jsonl", rows)
    plan = {"kind": "sft", "objective": "gem" if cond == "E" else "ce", "model": p["student"], "condition": cond,
            "seed": p["seed"], "adapter_seed": stable_seed(p["seed"], "student-adapter"), "lr": S["lr"],
            "clip": S["clip"], "micro_batch": S["micro_batch"], "tokens_per_update": S["tokens_per_update"],
            "lora": S["lora"], "checkpoint_every": cfg["runtime"].get("checkpoint_every", 25),
            "data": {"file": str(out / "sft-data.jsonl"), "sha256": sha256_file(out / "sft-data.jsonl")},
            "matched": matched, "checkpoint_rule": "last checkpoint after the fixed number of updates", "steps": steps}
    if cond == "E":
        plan["gem"] = dict(S["gem"])
    return plan, rows


def run_sft(ctx, t, out):
    from .train import SFTRun
    p = t["params"]
    if p.get("drop"):          # sft-diffusion-v1.2 only
        from .v12 import run_sft as run_drop
        return run_drop(ctx, t, out)
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    plan, rows = build_sft_plan(ctx, t, out, rt)
    result = SFTRun(rt, plan, out / "run", report=ctx.report, guard=ctx.check_lease).run()
    return {**result, "condition": p["condition"], "objective": plan["objective"], "examples_per_epoch": len(rows),
            "matched": plan["matched"], "target_tokens": sum(len(rows[i]["target_ids"]) for s in plan["steps"] for i in s)}


def run_grpo(ctx, t, out):
    from .scoring import score
    from .train import GRPORun
    p, cfg = t["params"], ctx.cfg
    R = cfg["grpo"]
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    start = ctx.complete(p["start"])
    ids, _ = ctx.pool(p["task"])
    order = shuffled(ids, p["seed"], "grpo-order", p["task"])   # the same for every condition of a seed
    per = R["problems_per_update"]
    steps = []
    # updates / track: set only by the sft-diffusion-v0.3 long-RL runs (more updates of the same schedule: the first
    # grpo.updates steps are those of the main run); main-study tasks have neither key, so their plan is unchanged
    for u in range(int(p.get("updates") or R["updates"])):
        chosen = [order[(u * per + j) % len(order)] for j in range(per)]
        steps.append({"problems": chosen, "cycle": (u * per) // len(order)})
    track = bool(p["track"]) if "track" in p else tracked(cfg, p["study"])
    plan = {"kind": "grpo", "model": p["student"], "condition": p["condition"], "seed": p["seed"],
            "start": {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]},
            "lr": R["lr"], "clip": R["clip"], "group": R["group"], "temperature": R["temperature"],
            "top_p": R["top_p"], "max_new": cfg["tasks"][p["task"]]["student_length"], "clip_eps": R["clip_eps"],
            "kl_beta": R["kl_beta"], "minibatches": R["minibatches"], "sample_batch": R["sample_batch"],
            "logprob_batch": R["logprob_batch"], "curve_every": R["curve_every"],
            "snapshot_every": cfg["track"]["every"] if track else 0,
            # resume points on the snapshot steps: a restarted run continues from the last snapshot's state
            "checkpoint_every": cfg["track"]["every"] if track else cfg["runtime"].get("checkpoint_every", 25),
            "steps": steps}
    problems = {pid: ctx.dataset.problem(pid) for pid in ids}
    result = GRPORun(rt, plan, out / "run", problems=problems, score=score, report=ctx.report,
                     guard=ctx.check_lease).run()
    return {**result, "condition": p["condition"]}


def eval_problems(ctx, set_name, ids=None):
    rows = ctx.dataset.eval_set(set_name, ctx.cfg["eval"].get("limit"))
    if ids is None:
        return rows
    by = {r["id"]: r for r in rows}
    return [by[i] for i in ids]


def run_eval(ctx, t, out):
    from .measure import evaluate
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    E = cfg["eval"]
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    done = ctx.complete(p["adapter"])
    load_adapter(done["adapter"], rt, sha256=done["adapter_sha256"])
    set_name = cfg["tasks"][p["task"]]["eval_set"]
    problems = eval_problems(ctx, set_name)
    S = cfg["selection"]
    samples = E["samples_sft"] if p["phase"] == "sft" else E["samples_grpo"]
    summary = evaluate(rt, problems, eval_seed=E["eval_seed"], set_name=set_name, samples=samples,
                       pass1_samples=E["pass1_samples"], temperature=E["temperature"], top_p=E["top_p"],
                       max_new=cfg["tasks"][p["task"]]["student_length"], out_dir=out,
                       batch_seqs=E["sample_batch"], embedder=ctx.embedder(), n=S["ngram"],
                       near_duplicate=S["near_duplicate"], auc_k=E["auc_k"],
                       heldout=problems if E.get("heldout_loss") else None,
                       meta={"task": t["id"], "adapter_task": p["adapter"], "policy_hash": done["final_policy_hash"]})
    if p["phase"] == "grpo":
        summary["mixed_groups_first_update"] = done.get("mixed_groups_first_update")
        curve = done.get("curve") or []
        summary["mixed_groups_first_window"] = (1 - curve[0]["identical_groups"]) if curve else None
    return {**summary, "study": p["study"], "condition": p["condition"], "seed": p["seed"], "phase": p["phase"],
            "rows_sha256": sha256_file(out / "eval.rows.jsonl.gz")}


def run_track(ctx, t, out):
    """Held-out tracking: every snapshot of a GRPO run (every track.every updates) and its final adapter, on the
    tracking subset (first track.problems judge-subset problems, track.samples samples, evaluation sampler and seeds).
    These are fixed held-out evaluations, kept apart from the training-batch rewards of the GRPO summary. The final
    adapter is not sampled again: its snapshot is the subset (tracking problems, j < track.samples) of the rows of
    the final evaluation {run}/eval, which drew exactly these samples (source "eval" in the snapshot)."""
    from .measure import evaluate, read_rows, reuse_rows
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    E, T = cfg["eval"], cfg["track"]
    rt = student_runtime(ctx, p["student"], p["task"], p["seed"])
    done = ctx.complete(t["deps"][0])
    set_name = cfg["tasks"][p["task"]]["eval_set"]
    problems = eval_problems(ctx, set_name, track_ids(ctx, set_name))
    S = cfg["selection"]
    snaps = []
    points = list(done.get("snapshots", [])) + [{"step": done["updates"], "adapter": done["adapter"],
                                                  "sha256": done["adapter_sha256"], "final": True}]
    for k, snap in enumerate(points):
        # progress over all snapshots, not per snapshot (frac would restart at every one)
        rt.on_batch = lambda done, total, k=k: ctx.report(stage="sampling", done=k * total + done,
                                                          total=len(points) * total)
        name = f"u{snap['step']}"
        final_eval = f"{t['deps'][0]}/eval" if snap.get("final") and len(t["deps"]) > 1 else None
        key = operations.sha256_json([snap["sha256"], snap["step"], final_eval, problems, E, T, S, set_name])
        verified = operations.checked_snapshot(out, name, key)
        if final_eval and not verified:
            ev = ctx.complete(final_eval)
            if ev.get("policy_hash") not in (None, done.get("final_policy_hash")):
                raise ValueError(f"{final_eval} evaluated another policy than {t['deps'][0]}")
            source = ctx.runs / PAIR / final_eval / "eval.rows.jsonl.gz"
            if ev.get("rows_sha256") and sha256_file(source) != ev["rows_sha256"]:
                raise ValueError(f"{final_eval} saved response checksum differs")
            reuse_rows(read_rows(source), [x["id"] for x in problems],
                       samples=T["samples"], pass1_samples=E["pass1_samples"], out_dir=out,
                       rows_name=f"{name}.rows.jsonl.gz", summary_name=f"{name}.json", embedder=ctx.embedder(),
                       n=S["ngram"], near_duplicate=S["near_duplicate"],
                       meta={"snapshot": snap["step"], "source": final_eval, "eval_seed": E["eval_seed"],
                             "set": set_name, "temperature": E["temperature"],
                             "max_new_tokens": cfg["tasks"][p["task"]]["student_length"]})
        elif not verified:
            load_adapter(snap["adapter"], rt, sha256=snap["sha256"])
            evaluate(rt, problems, eval_seed=E["eval_seed"], set_name=set_name, samples=T["samples"],
                     pass1_samples=E["pass1_samples"], temperature=E["temperature"], top_p=E["top_p"],
                     max_new=cfg["tasks"][p["task"]]["student_length"], out_dir=out, batch_seqs=E["sample_batch"],
                     embedder=ctx.embedder(), n=S["ngram"], near_duplicate=S["near_duplicate"], auc_k=0,
                     meta={"snapshot": snap["step"]}, rows_name=f"{name}.rows.jsonl.gz", summary_name=f"{name}.json")
        if not verified:
            digest = operations.commit_snapshot(out, name, key, problems, T["samples"])
        else:
            digest = read_json(out / f"{name}.verified.json")["rows"]
        operations.progress("tracking", k + 1, len(points), saved=True)
        s = read_json(out / f"{name}.json")
        snaps.append({"step": snap["step"], "rows": f"{name}.rows.jsonl.gz", "pass@1": s["pass@1"],
                      "pass@k": s["pass@k"], "diversity": s["diversity"], "entropy": s.get("entropy"),
                      "adapter_sha256": snap["sha256"], "rows_sha256": digest, "final": bool(snap.get("final")),
                      "source": "eval" if s.get("source") else "sampled"})
    operations.check_rewards(done, snaps)
    return {"study": p["study"], "condition": p["condition"], "seed": p["seed"], "phase": "track",
            "problems": len(problems), "samples": T["samples"], "set": set_name, "snapshots": snaps}


# ================================================================ Planned Diffusion follow-up
# docs/PLAN-planned-diffusion.md, configs/prereg.json "planned_diffusion", src/sdrl/planned.py. Nothing below is in
# the queue until a trigger fires, so the main study's task ids, dependencies and outputs do not change.
#   planned/trigger                        records which trigger fired (T1, T2) and the values it was decided on
#   planned/annotate/math/shard<k>         Qwen3-14B marks up the MATH references (the Dream generator's SFT data)
#   planned/gen-sft/math                   validation, kept share (< planned.min_kept stops), Dream + LoRA, Eq. 10 loss
#   planned/pilot/gen/<key>/shard<k>       PD stage 0: the pilot's 200 problems x 16 samples per setting
#   planned/pilot/judge/<key>              approach groups (judge on="pd-pilot")
#   planned/pilot/decide                   the pilot rule and the gate against C' (runs/sdrl/planned/decision.json)
#   planned/gen/math/g<gs>/shard<k>        PD samples of the MATH pool at the chosen setting
#   planned/select/math/g<gs>              intersection over Dream, AR, AR' and PD, the same selection
#   planned/{sft,grpo}/.../primary-pd ...  study "primary-pd": B, C', D, B_PD on the new intersection, 8 seeds
def planned_cfg(cfg):
    return cfg.get("planned") or {}


def planned_trigger_t1(ctx):
    """T1: the stage-0 gate failed for Dream and for answer-conditioned infilling (pilot/final: final.negative)."""
    final = ctx.complete("pilot/final")
    f = (final or {}).get("final") or {}
    if final is None or "negative" not in f:
        return {"fired": False, "state": "pilot/final not written yet"}
    return {"fired": bool(f["negative"]), "state": "decided", "outcome": f.get("outcome"),
            "diffusion": f.get("diffusion"), "diffusion_mode": f.get("diffusion_mode")}


def planned_trigger_t2(ctx):
    """T2: every registered seed of the primary study has its GRPO evaluation for B, D and C', and H1 or H2 is not
    supported after Holm (analysis.primary_family on the same evaluation files the report reads)."""
    P = planned_cfg(ctx.cfg)
    st = next((x for x in studies(ctx.cfg, ctx) if x["name"] == P.get("main_study", "primary")), None)
    if st is None:
        return {"fired": False, "state": "no primary study"}
    values, missing = {}, 0
    for cond in ("B", "D", "Cp"):
        for seed in st["seeds"]:
            c = ctx.complete(grpo_id(st, cond, seed) + "/eval")
            if c is None:
                missing += 1
            else:
                values[(st["name"], "grpo", cond, seed)] = c
    if missing:
        return {"fired": False, "state": f"{missing} of {3 * len(st['seeds'])} GRPO evaluations (B, D, C') not finished"}
    from .analysis import primary_family
    fam = primary_family(values, st["name"], st["seeds"])
    keep = ("mean", "t", "p", "p_holm", "supported", "status")
    out = {h: {k: fam[h].get(k) for k in keep} for h in ("H1", "H2")}
    fired = not (fam["H1"].get("supported") is True and fam["H2"].get("supported") is True)
    return {"fired": fired, "state": "decided", **out}


def planned_trigger(ctx):
    """{"fired", "triggers", "T1", "T2"}: fired once planned/trigger is recorded, or when T1 or T2 holds now."""
    P = planned_cfg(ctx.cfg)
    if not P.get("enabled"):
        return {"fired": False, "enabled": False}
    rec = ctx.complete("planned/trigger")
    if rec is not None:
        return {**rec, "fired": True, "recorded": True}
    t1 = planned_trigger_t1(ctx)
    t2 = planned_trigger_t2(ctx) if not t1["fired"] else {"fired": None, "state": "not checked (T1 fired first)"}
    fired = [name for name, v in (("T1", t1), ("T2", t2)) if v["fired"]]
    return {"fired": bool(fired), "triggers": fired, "T1": t1, "T2": t2}


def planned_length(cfg, task_name):
    """Response length of the PD generator (tags and fill slots included): planned.max_new, default the task's
    generation length (512 for MATH), as for Dream."""
    return int(planned_cfg(cfg).get("max_new") or gen_length(cfg, task_name))


def planned_study(cfg):
    P = planned_cfg(cfg)
    main = next(x for x in cfg["studies"] if x["name"] == P.get("main_study", "primary"))
    return {**main, "name": P.get("study", "primary-pd"), "optional": False}


def planned_settings(cfg):
    """PD pilot settings: plan temperature x content temperature."""
    from .pilot import fmt_num
    G = planned_cfg(cfg)["pilot"]
    return [{"key": f"pd-pt{fmt_num(a)}-ct{fmt_num(b)}", "plan_temperature": float(a), "content_temperature": float(b),
             "top_p": G["top_p"]} for a in G["plan_temperature"] for b in G["content_temperature"]]


def planned_setting(cfg, key):
    for s in planned_settings(cfg):
        if s["key"] == key:
            return s
    raise KeyError(key)


def annotate_shards(ctx, task_name):
    ids, _ = ctx.pool(task_name)
    size = int(planned_cfg(ctx.cfg)["annotate"]["shard_problems"])
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def planned_tasks(ctx):
    cfg = ctx.cfg
    P = planned_cfg(cfg)
    e, pe = cfg["estimates_hours"], P["estimates_hours"]
    G, J, Pi = cfg["generators"], cfg["judge"], cfg["pilot"]
    tn = P["task"]
    gs = cfg["generation"]["generation_seed"]
    N = cfg["generation"]["samples_per_problem"]
    dream, judge_model = G["diffusion"]["model"], J["model"]
    out = [task("planned/trigger", "pd-prep", "pd_trigger", hours=e["data_hours"], task=tn, models=[])]
    ann = []
    for kk, ids in enumerate(annotate_shards(ctx, tn)):
        tid = f"planned/annotate/{tn}/shard{kk:02d}"
        out.append(task(tid, "pd-prep", "pd_annotate", deps=["planned/trigger", f"gen-sft/diffusion/{tn}"],
                        hours=e["judge_load_hours"] + pe["annotate_per_1000_solutions"] * len(ids) / 1000,
                        task=tn, shard=kk, problems=len(ids), models=[judge_model, dream]))
        ann.append(tid)
    pool_n = len(ctx.pool(tn)[0])
    updates = generator_sft_updates(cfg, pool_n)
    out.append(task(f"planned/gen-sft/{tn}", "pd-prep", "pd_gen_sft", deps=ann + [f"gen-sft/diffusion/{tn}"],
                    hours=e["generator_sft_per_1000_sequences"]["diffusion"][tn] * pe["gen_sft_factor"] * updates
                    * cfg["generator_sft"]["sequences_per_update"] / 1000,
                    gpus=int(cfg["generator_sft"].get("gpus", 1)), generator="diffusion", task=tn, models=[dream]))
    # stage 0 (the pilot's problems and samples; gate against C' of the first pilot decision)
    pt = Pi["task"]
    per = pe["sampling_per_1000_samples"][pt]
    judges = []
    for s in planned_settings(cfg):
        parts = pilot_shards(ctx)
        for kk, ids in enumerate(parts):
            out.append(task(f"planned/pilot/gen/{s['key']}/shard{kk:02d}", "pd-pilot", "pd_gen",
                            deps=[f"planned/gen-sft/{tn}", "pilot/decide"], hours=per * len(ids) * Pi["samples"] / 1000,
                            generator="diffusion", on="pilot", task=pt, key=s["key"], shard=kk, problems=len(ids),
                            models=[dream]))
        jid = f"planned/pilot/judge/{s['key']}"
        out.append(task(jid, "pd-pilot", "judge", deps=[f"planned/pilot/gen/{s['key']}/shard{kk:02d}"
                                                        for kk in range(len(parts))],
                        hours=judge_hours(cfg, len(pilot_ids(ctx)) * e["judge_pairs_per_problem"]["pilot"]),
                        on="pd-pilot", key=s["key"], task=pt, models=[judge_model]))
        judges.append(jid)
    out.append(task("planned/pilot/decide", "pd-pilot", "pd_decide", deps=judges + ["pilot/decide"],
                    hours=e["select_hours"], task=pt, models=[]))
    # generation over the pool at the chosen setting, then the four-source intersection
    gen_ids = []
    for kk, ids in enumerate(shards(ctx, tn)):
        tid = f"planned/gen/{tn}/g{gs}/shard{kk:03d}"
        out.append(task(tid, "pd-generate", "pd_gen", deps=[f"planned/gen-sft/{tn}", "planned/pilot/decide"],
                        hours=pe["sampling_per_1000_samples"][tn] * len(ids) * N / 1000, generator="diffusion",
                        on="main", source="planned", task=tn, gen_seed=gs, shard=kk, problems=len(ids), models=[dream]))
        gen_ids.append(tid)
    main_shards = [sid for ids in source_shards(ctx, tn, gs).values() for sid in ids]
    sel = f"planned/select/{tn}/g{gs}"
    out.append(task(sel, "pd-generate", "pd_select", deps=gen_ids + main_shards, hours=e["select_hours"], task=tn,
                    gen_seed=gs, models=[cfg["eval"]["embedding_model"]]))
    # students on the new intersection (A is the main study's A: its data and updates do not use the intersection)
    st = planned_study(cfg)
    for seed in st["seeds"]:
        for cond in P["conditions"]:
            out += student_tasks(ctx, st, cond, seed, gs, prefix="planned/", select=sel, block="pd-students",
                                 judge_after_rl=True, track=False, extra={"select": sel, "match": P["match"]})
    return out


class PlannedStop(RuntimeError):
    """The Planned Diffusion data cannot be built as registered (e.g. too few annotations kept); retrying does not
    help, the message says what to look at."""


def run_pd_error(ctx, t, out):
    raise PlannedStop(f"the Planned Diffusion tasks could not be listed: {t['params']['error']} (fix the code or "
                      "configs/main.json planned; the main study is not affected)")


def run_pd_trigger(ctx, t, out):
    rec = planned_trigger(ctx)
    if not rec["fired"]:
        raise NotReady("no Planned Diffusion trigger holds (listed by an older state of the queue)")
    rec = {k: v for k, v in rec.items() if k not in ("fired", "recorded")}
    write_json(ctx.runs / PAIR / "planned" / "trigger.json", rec)
    return rec


def make_annotator(ctx):
    """annotate([(problem text, solution)]) -> [marked-up text]; ctx.annotator_factory replaces it in tests."""
    factory = getattr(ctx, "annotator_factory", None)
    if factory is not None:
        return factory()
    from .planned import annotate_messages, retry_messages
    A = planned_cfg(ctx.cfg)["annotate"]
    rt = judge_runtime(ctx)

    def annotate(items, seeds, feedback=None):
        prompts = [rt.chat_ids(annotate_messages(q, sol) if feedback is None or feedback[k] is None else
                               retry_messages(q, sol, *feedback[k])) for k, (q, sol) in enumerate(items)]
        outs = rt.sample(prompts, seeds, max_new=int(A["max_new"]), temperature=float(A["temperature"]),
                         top_p=1.0, batch_seqs=int(A["batch"]))
        return [rt.tokenizer.decode(o["response_ids"], skip_special_tokens=True) if o["finished"] else None
                for o in outs]
    return annotate


def dream_tokenizer(ctx):
    from transformers import AutoTokenizer
    G = ctx.cfg["generators"]["diffusion"]
    return AutoTokenizer.from_pretrained(models.where(G["model"]), revision=ctx.revision(G["model"]),
                                         local_files_only=ctx.cfg["runtime"].get("local_files_only", True),
                                         trust_remote_code=True)


EARLY_MIN_ROWS = 100     # annotate: rows before the early stop may judge the kept share


def wilson_upper(kept, n, z=1.96):
    """Upper end of the 95% Wilson interval of a share kept/n."""
    if n == 0:
        return 1.0
    p = kept / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z * z / n))


def early_annotation_stop(rows, min_kept):
    """Message for PlannedStop when the annotated rows so far already show that the kept share is below the registered
    minimum (upper 95% Wilson bound < min_kept, at least EARLY_MIN_ROWS rows), else None. A shard stops after its first
    few blocks instead of after hours of annotation that the gen-sft gate would throw away (12-19 and 12-20: 25.5% and
    28.3% were found only after all 6,828 rows)."""
    n = len(rows)
    kept = sum(bool(r["ok"]) for r in rows)
    if n < EARLY_MIN_ROWS or wilson_upper(kept, n) >= min_kept:
        return None
    reasons = {}
    for r in rows:
        if not r["ok"]:
            key = str(r["reason"]).split(":")[0].split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    top = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:4])
    return (f"Planned Diffusion stopped early: {kept} of the first {n} annotations kept ({100 * kept / n:.1f}%, upper 95% "
            f"bound {100 * wilson_upper(kept, n):.1f}%) cannot reach the registered minimum {100 * min_kept:.0f}%; "
            f"rejected: {top}. Look at the 'raw' answers in partial.jsonl, fix planned.tidy_render or the prompt, then "
            f"start run.sh again")


def check_annotation(solution, text, count):
    """(iterations or None, reason or None, repairs) of one annotator answer: planned.tidy_render, then validate."""
    from .planned import tidy_render, validate
    if text is None:
        return None, "unfinished (annotation longer than annotate.max_new)", []
    try:
        markup, repairs = tidy_render(solution, text)
    except ValueError as error:
        return None, f"malformed: {error}", []
    its, reason = validate(solution, markup, count)
    return its, reason, repairs


def recheck_annotations(ctx, ann):
    """Rows rendered before RENDER_VERSION are read again from their stored answer ("raw") with check_annotation;
    returns how many rows were read again and how many of them became kept. Rows kept before stay as they are."""
    from .planned import RENDER_VERSION
    old = [a for a in ann if a.get("render_version") != RENDER_VERSION and not a["ok"] and "raw" in a]
    if not old:
        return 0, 0
    tok = dream_tokenizer(ctx)
    count = lambda text: len(tok.encode(text, add_special_tokens=False))   # noqa: E731
    gained = 0
    for a in old:
        its, reason, repairs = check_annotation(ctx.dataset.problem(a["pid"])["solution"], a["raw"], count)
        if its is not None:
            gained += 1
            a.update(ok=True, iterations=its, reason=None, rejected_before=a["reason"])
        else:
            a["reason"] = reason
        a.update(repairs=repairs, render_version=RENDER_VERSION)
    return len(old), gained


def run_pd_annotate(ctx, t, out):
    """Annotate the references of one pool shard that are in the Dream generator's SFT data (gen-sft/diffusion)."""
    import inspect
    from . import resume
    from .planned import PROMPT_VERSION, RENDER_VERSION
    from .util import read_jsonl
    p, cfg = t["params"], ctx.cfg
    check = lambda solution, text: check_annotation(solution, text, count)[:2]   # noqa: E731
    fit = {r["pid"] for r in read_jsonl(ctx.runs / PAIR / f"gen-sft/diffusion/{p['task']}" / "sft-data.jsonl")}
    ids = [i for i in annotate_shards(ctx, p["task"])[p["shard"]] if i in fit]
    tok = dream_tokenizer(ctx)
    count = lambda text: len(tok.encode(text, add_special_tokens=False))   # noqa: E731
    partial = out / "partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text(errors="replace").splitlines():   # a kill can cut a multi-byte character
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("prompt_version") == PROMPT_VERSION:    # rows of an older prompt are made again
                done[row["pid"]] = row
    annotate = None
    todo = [i for i in ids if i not in done]
    block = max(1, int(planned_cfg(cfg)["annotate"]["batch"]))
    for s in range(0, len(todo), block):
        part = todo[s:s + block]
        annotate = annotate or make_annotator(ctx)
        probs = [ctx.dataset.problem(i) for i in part]
        texts = annotate([(x["question"], x["solution"]) for x in probs],
                         [stable_seed("pd-annotate", i) for i in part])
        checked = [check(x["solution"], text) for x, text in zip(probs, texts)]
        retried = [False] * len(part)
        bad = [k for k, (its, _) in enumerate(checked) if its is None]
        if bad and len(inspect.signature(annotate).parameters) >= 3:    # one more try with the reason
            feedback = [None] * len(part)
            for k in bad:
                feedback[k] = (texts[k], checked[k][1])
            again = annotate([(probs[k]["question"], probs[k]["solution"]) for k in bad],
                             [stable_seed("pd-annotate-retry", part[k]) for k in bad], [feedback[k] for k in bad])
            for k, text in zip(bad, again):
                its, reason = check(probs[k]["solution"], text)
                retried[k] = True
                if its is not None:
                    checked[k], texts[k] = (its, reason), text
        rows = []
        for k, (i, text) in enumerate(zip(part, texts)):
            iterations, reason = checked[k]
            rows.append({"pid": i, "ok": iterations is not None, "reason": reason, "raw": text,
                         "iterations": iterations, "retried": retried[k], "prompt_version": PROMPT_VERSION,
                         "render_version": RENDER_VERSION,
                         "repairs": check_annotation(probs[k]["solution"], text, count)[2]})
        ctx.check_lease()
        resume.append(partial, rows)      # mends a line torn by a kill before appending
        for r in rows:
            done[r["pid"]] = r
        ctx.report(stage="annotating", done=len(done), total=len(ids))
        stop = early_annotation_stop(list(done.values()), float(planned_cfg(cfg)["min_kept"]))
        if stop:
            raise PlannedStop(stop)
    rows = [done[i] for i in ids]
    write_jsonl(out / "annotations.jsonl", rows)
    reasons = {}
    for r in rows:
        if not r["ok"]:
            key = r["reason"].split(":")[0].split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    return {"task": p["task"], "shard": p["shard"], "problems": len(ids), "kept": sum(r["ok"] for r in rows),
            "discarded": reasons, "retried": sum(bool(r.get("retried")) for r in rows),
            "prompt_version": PROMPT_VERSION, "annotator": cfg["judge"]["model"],
            "annotations_sha256": sha256_file(out / "annotations.jsonl")}


def run_pd_gen_sft(ctx, t, out):
    """The PD generator: Dream + a fresh LoRA adapter with the Dream generator's settings and number of updates, on the
    kept annotated references (Eq. 10 loss, attention of planned.py)."""
    from .planned import PROMPT_VERSION, Codec, build_example
    from .train import SFTRun
    from .util import read_jsonl
    p, cfg = t["params"], ctx.cfg
    P, S = planned_cfg(cfg), cfg["generator_sft"]
    tn = p["task"]
    ann = []
    for kk in range(len(annotate_shards(ctx, tn))):
        sid = f"planned/annotate/{tn}/shard{kk:02d}"
        if ctx.complete(sid) is None:
            raise NotReady(f"{sid} is not finished under annotation prompt {PROMPT_VERSION}")
        ann += read_jsonl(ctx.runs / PAIR / sid / "annotations.jsonl")
    old = [a["pid"] for a in ann if a.get("prompt_version") != PROMPT_VERSION]
    if old:
        raise NotReady(f"{len(old)} annotations of {tn} are not of annotation prompt {PROMPT_VERSION} (first {old[0]})")
    kept_before = sum(a["ok"] for a in ann)
    reread, gained = recheck_annotations(ctx, ann)
    if reread:
        write_jsonl(out / "annotations-reread.jsonl", ann)
    kept = [a for a in ann if a["ok"]]
    share = len(kept) / len(ann) if ann else 0.
    if share < float(P["min_kept"]):
        raise PlannedStop(f"Planned Diffusion stopped: only {len(kept)} of {len(ann)} annotations ({100 * share:.1f}%) "
                          f"passed validation (registered minimum {100 * float(P['min_kept']):.0f}%); see the "
                          f"'discarded' counts in runs/sdrl/planned/annotate/{tn}/shard*/COMPLETE.json"
                          + (f" ({reread} stored answers read again with the repairs, {gained} more kept; "
                             f"{kept_before} kept before)" if reread else ""))
    rt = generator_runtime(ctx, "diffusion", tn)
    codec = Codec(rt.encode, rt.fill_id, rt.mask_id)
    length = planned_length(cfg, tn)
    seed = stable_seed("planned-pad", tn)
    rows, long = [], 0
    for a in kept:
        ex = build_example(a["iterations"], codec, seed=seed, pid=a["pid"])
        if len(ex["ids"]) > length:
            long += 1
            continue
        rows.append({"pid": a["pid"], "source": "reference-planned", "prompt_ids": rt.prompt_ids(ctx.dataset.problem(a["pid"])),
                     "target_ids": ex["ids"], "types": ex["types"], "iters": ex["iters"], "chunks": ex["chunks"]})
    if not rows:
        raise PlannedStop("Planned Diffusion stopped: no annotated reference fits the generation length")
    write_jsonl(out / "sft-data.jsonl", rows)
    base = ctx.complete(f"gen-sft/diffusion/{tn}")
    updates = int(base["updates"])
    per = S["sequences_per_update"]
    stream, epoch = [], 0
    while len(stream) < updates * per:
        stream += shuffled(range(len(rows)), 0, "planned-sft", tn, epoch)
        epoch += 1
    plan = {"kind": "sft", "objective": "planned", "model": cfg["generators"]["diffusion"]["model"],
            "seed": stable_seed("planned-sft", tn), "adapter_seed": stable_seed("generator", "diffusion", tn, "adapter"),
            "lr": S["lr"], "clip": S["clip"], "micro_batch": S["micro_batch"], "gen_length": length, "lora": S["lora"],
            "dense": P.get("attention", "dense") == "dense",
            "checkpoint_every": cfg["runtime"].get("checkpoint_every", 25),
            "data": {"file": str(out / "sft-data.jsonl"), "sha256": sha256_file(out / "sft-data.jsonl")},
            "steps": [stream[k * per:(k + 1) * per] for k in range(updates)]}
    result = SFTRun(rt, plan, out / "run", report=ctx.report, guard=ctx.check_lease).run()
    repaired = [a for a in kept if a.get("repairs")]
    return {**result, "examples": len(rows), "annotated": len(ann), "kept": len(kept), "kept_share": share,
            "kept_before_reread": kept_before, "reread": reread, "kept_by_reread": gained,
            "kept_with_repairs": len(repaired),
            "repairs": {r: sum(r in a["repairs"] for a in repaired) for r in sorted({r for a in repaired for r in a["repairs"]})},
            "dropped_longer_than_generation_length": long, "updates_matched_to": f"gen-sft/diffusion/{tn}",
            "attention": P.get("attention", "dense"), "model": plan["model"], "lr": S["lr"]}


def run_pd_gen(ctx, t, out):
    from .measure import generate_shard
    from .planned import PlannedSampler
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    P = planned_cfg(cfg)
    tn = p["task"]
    if p["on"] == "pilot":
        key = p["key"]
        problems = [ctx.dataset.problem(i) for i in pilot_shards(ctx)[p["shard"]]]
        seed_name, n, gen_seed = f"pd-pilot:{key}", cfg["pilot"]["samples"], cfg["pilot"]["seed"]
    else:
        dec = ctx.complete("planned/pilot/decide")
        if dec is None:
            raise NotReady(f"{t['id']}: the Planned Diffusion pilot decision is not written yet")
        key = dec["chosen"]
        problems = [ctx.dataset.problem(i) for i in shards(ctx, tn)[p["shard"]]]
        seed_name, n, gen_seed = "planned", cfg["generation"]["samples_per_problem"], p["gen_seed"]
    s = planned_setting(cfg, key)
    rt = generator_runtime(ctx, "diffusion", tn)
    done = ctx.complete(f"planned/gen-sft/{P['task']}")
    load_adapter(done["adapter"], rt, sha256=done["adapter_sha256"])
    length = planned_length(cfg, tn)
    sampler = PlannedSampler(rt)
    sampler.on_batch = lambda d, total: ctx.report(stage="sampling", done=d, total=total)
    batch = int(P.get("batch", cfg["generators"]["diffusion"]["batch"]))
    dense = P.get("attention", "dense") == "dense"

    def engine(prompts, seeds):
        outs = sampler.sample(prompts, seeds, max_new=length, plan_temperature=s["plan_temperature"],
                              content_temperature=s["content_temperature"], top_p=s["top_p"], dense=dense,
                              plan_tokens=int(P["plan_tokens"]), batch_seqs=batch)
        with open(out / "plans.jsonl", "a") as handle:   # the plans (records; resumed blocks are not rewritten)
            for seed, o in zip(seeds, outs):
                handle.write(json.dumps({"seed": seed, "plan": o["plan"], "reason": o["reason"], "chunks": o["chunks"],
                                         "iterations": o["iterations"]}, ensure_ascii=False) + "\n")
        return outs
    settings = {"kind": "planned", "batch": batch, **{k: v for k, v in s.items() if k != "key"},
                "dense": dense, "plan_tokens": int(P["plan_tokens"])}
    rows, seconds = generate_shard(rt, problems, generator=seed_name, task=tn, gen_seed=gen_seed, n=n, max_new=length,
                                   settings=settings, out_dir=out, report=ctx.report, engine=engine)
    return shard_result(rows, "planned", seconds, settings, length, out, key=key, generator="diffusion",
                        source="planned", setting=key, problems=len(problems))


def run_pd_decide(ctx, t, out):
    """The pilot rule over the PD settings (floor of the first pilot decision) and the gate against its C'."""
    from . import pilot
    first = ctx.complete("pilot/decide")
    keys = [s["key"] for s in planned_settings(ctx.cfg)]
    stats = pilot_stats(ctx, keys, prefix="planned/pilot")
    ar = first["decision"]["ar_prime"]["chosen"]
    both = {**first["stats"], **stats}
    chosen, rec = pilot.choose(both, keys, first["decision"]["floor"])
    counts = {**pilot_counts(ctx, keys, prefix="planned/pilot"), **pilot_counts(ctx, [ar])}
    gate = pilot.gate(both, chosen, ar, counts)
    record = {"stage": "planned", "problems": len(pilot_ids(ctx)), "samples": ctx.cfg["pilot"]["samples"],
              "floor": first["decision"]["floor"], "ar_prime": ar, "ar_prime_stats": first["stats"].get(ar),
              "stats": stats, "choice": rec, "chosen": chosen, "gate": gate, "negative": not gate["passed"],
              "outcome": ("PD gate passed" if gate["passed"] else
                          "PD gate failed: the main PD comparison still runs and is reported as a negative result")}
    path = ctx.runs / PAIR / "planned" / "decision.json"
    write_json(path, record)
    return {**record, "decision_file": str(path)}


def run_pd_select(ctx, t, out):
    p = t["params"]
    paths = {**source_shards(ctx, p["task"], p["gen_seed"]),
             "planned": [d for d in t["deps"] if d.startswith("planned/gen/")]}
    return {**select_from(ctx, p, out, paths), "sources": list(paths)}
