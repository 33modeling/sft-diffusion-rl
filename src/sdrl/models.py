"""Model downloads on demand (copied from opdgrid.models). A task downloads the models it needs the first time one
is missing; scripts/run.sh also prefetches every model in the background, nodes splitting the downloads.

Active only when SDRL_FETCH=1 (scripts/run.sh sets it); tests and local paths load as before.
State lives under $HF_HUB_CACHE/.sdrl/ on the shared volume:
  <name>.ok        {"repo", "revision"}: snapshot complete; every node loads exactly this commit
  <name>.lock/     mkdir lock of the node downloading it (owner = "<host> <pid>", touched every 30 s)
  <name>.progress  {"repo", "gb", "total_gb", "host", "time"} for status
A download runs in a child process. When its bytes on disk do not grow for `stall` seconds (stuck mirror, NFS file
lock that never returns) it is killed and started again, switching between hf-mirror.com and huggingface.co.
Downloads (prefetch included) fetch the commit pinned in configs/h100.json; a model without a committed pin gets
the Hub's current main, and its first completed download writes that commit into $SDRL_PINS
(WORK/model-revisions.json), which run.sh merges into the config BEFORE configs/h100.json (committed pins win), so
every later load on every node uses one commit. A pinned commit other than the one in <name>.ok is fetched under
<name>@<rev12>.* state files. Remote code files (*.py, needed
by Dream with trust_remote_code) are part of the snapshot."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

from . import lease

HOST = socket.gethostname().split(".")[0]


CHILDREN = {}


class ModelWait(RuntimeError):
    """Not a task failure: the model is being downloaded (here or on another node); the worker runs other work."""


def enabled():
    return os.environ.get("SDRL_FETCH") == "1"


def is_hub_id(repo):
    """'org/name' on the Hub; a local path (absolute, relative, or existing) is loaded as it is."""
    return (isinstance(repo, str) and repo.count("/") == 1 and not repo.startswith((".", "/", "~"))
            and not Path(repo).exists())


class ModelMissing(RuntimeError):
    """The Hub says the repo or revision does not exist: a real failure of the task, not a wait."""


def cache():
    return Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")) / "hub").expanduser()


def state_dir():
    d = cache() / ".sdrl"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _name(repo):
    return repo.replace("/", "--")


def ready(repo, key=None):
    """Pinned revision of a complete download, or None. key: state-file name (default <org>--<name>; a pinned commit
    other than the first download's uses <org>--<name>@<rev12>, see ensure)."""
    path = state_dir() / f"{key or _name(repo)}.ok"
    try:
        return json.loads(path.read_text())["revision"]
    except (OSError, ValueError, KeyError):
        return None


def have(repo, pin=None):
    """`repo` can be loaded at the commit its tasks use without a download: a cluster copy, or a complete download
    of `pin` (under <name>.ok, under <name>@<rev12>.ok, or a complete snapshot of that commit in the cache); without
    a pin any complete download. ready(repo) alone is not enough: <name>.ok can hold another commit than the pin
    (ensure then downloads the pin first)."""
    if local(repo) is not None:
        return True
    done = ready(repo)
    if not pin:
        return done is not None
    if done == pin or ready(repo, pin_key(repo, pin)) == pin:
        return True
    return done is not None and _complete(repo, pin)


def pin_key(repo, revision):
    """State-file name of a pinned commit other than the one in <name>.ok."""
    return f"{_name(repo)}@{revision[:12]}"


def _lock_stale(lock, stale):
    """The owner died on this very node, or nobody touched the lock for `stale` seconds by the clock of the file
    server. An owner without a node identity (older code) counts by age alone: host names repeat."""
    try:
        owner = (lock / "owner").read_text().split()
    except OSError:
        owner = []
    if len(owner) == 4 and owner[1].isdigit() and owner[3].isdigit() and lease.gone(
            {"pid": int(owner[1]), "node": owner[2], "start": int(owner[3])}):
        return True
    try:
        now = lease.server_time(lock.parent)
    except OSError:
        now = time.time()
    try:
        age = now - max((lock / "owner").stat().st_mtime, lock.stat().st_mtime)
    except OSError:
        return True
    return age > stale


def _take(lock, stale):
    for _ in range(2):
        try:
            lock.mkdir()
            (lock / "owner").write_text(f"{HOST} {os.getpid()} {lease.node_id()} {lease.pid_start(os.getpid())}\n")
            return True
        except FileExistsError:
            if not _lock_stale(lock, stale):
                return False
            subprocess.run(["rm", "-rf", str(lock)], check=False)
    return False


def _size_gb(repo):
    """Bytes of the repo in the cache, each file once (snapshots link to blobs; finished files can also be real
    files in the snapshot), including partial *.incomplete downloads."""
    seen, total = set(), 0
    for root, _, files in os.walk(cache() / f"models--{_name(repo)}"):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_size
    return total / 2 ** 30


def _complete(repo, revision):
    """Every weight file the snapshot names is there and not empty (a download that ran out of disk is not ok)."""
    snap = cache() / f"models--{_name(repo)}" / "snapshots" / revision
    index = snap / "model.safetensors.index.json"
    try:
        names = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        return (snap / "config.json").exists() and all((snap / n).stat().st_size > 0 for n in names)
    except (OSError, ValueError, KeyError):
        return False


CHILD = r"""
import json, sys
from huggingface_hub import HfApi, snapshot_download
repo, revision = sys.argv[1], sys.argv[2] or None
revision = revision or HfApi().model_info(repo).sha
snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
print(json.dumps({"revision": revision}))
"""


def _total_gb(repo, revision):
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        return sum((s.size or 0) for s in info.siblings) / 2 ** 30
    except Exception:  # noqa: BLE001 - only for the progress line
        return None


def download(repo, revision=None, *, log=print, stall=600, tries=8, stale=300, tick=15., child_code=None, key=None):
    """Download `repo` (at `revision`, else the Hub's main) under the shared lock. Returns the revision, or raises
    ModelWait when another node holds the lock (it is downloading) or every try failed. key: state-file name."""
    key = key or _name(repo)
    done = ready(repo, key)
    if done:
        return done
    d = state_dir()
    lock = d / f"{key}.lock"
    if not _take(lock, stale):
        owner = (lock / "owner").read_text().split()[0] if (lock / "owner").exists() else "?"
        raise ModelWait(f"{repo} is being downloaded on {owner}")
    stop = threading.Event()

    def beat():
        while not stop.wait(30):
            try:
                os.utime(lock / "owner")
            except OSError:
                pass
    threading.Thread(target=beat, daemon=True).start()
    try:
        done = ready(repo, key)
        if done:
            return done
        endpoints = [os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com", "https://huggingface.co"]
        endpoints = list(dict.fromkeys(endpoints))
        total = None
        for attempt in range(tries):
            endpoint = endpoints[attempt % len(endpoints)]
            env = {**os.environ, "HF_ENDPOINT": endpoint, "HF_HUB_DOWNLOAD_TIMEOUT": "60", "HF_HUB_ETAG_TIMEOUT": "60",
                   "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                   "HF_XET_HIGH_PERFORMANCE": "1"}
            if total is None and child_code is None:
                os.environ["HF_ENDPOINT"] = endpoint
                total = _total_gb(repo, revision)
            log(f"download {repo} via {endpoint} (try {attempt + 1}/{tries}"
                + (f", {total:.1f} GB" if total else "") + ")")
            child = CHILDREN[repo] = subprocess.Popen([sys.executable, "-c", child_code or CHILD, repo, revision or ""], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)
            out = []
            reader = threading.Thread(target=lambda: out.extend(child.stdout), daemon=True)
            reader.start()
            last_gb, last_grow, last_log = _size_gb(repo), time.time(), 0.
            while child.poll() is None:
                time.sleep(tick)
                gb = _size_gb(repo)
                now = time.time()
                if gb > last_gb + 0.01:
                    last_gb, last_grow = gb, now
                try:
                    (d / f"{key}.progress").write_text(json.dumps(
                        {"repo": repo, "key": key, "revision": revision, "gb": round(gb, 2), "total_gb": round(total, 2) if total else None,
                         "host": HOST, "time": now}))
                except OSError:
                    pass
                if now - last_log >= 120:
                    log(f"download {repo}: {gb:.1f}" + (f"/{total:.1f}" if total else "") + " GB")
                    last_log = now
                if now - last_grow > stall:
                    log(f"download {repo} stuck for {stall // 60:.0f} min at {gb:.1f} GB; restarting")
                    try:
                        os.killpg(child.pid, 9)
                    except OSError:
                        child.kill()
                    break
            child.wait()
            reader.join(5)
            got = next((json.loads(x)["revision"] for x in reversed(out) if x.startswith("{")), None)
            if child.returncode == 0 and got and (child_code is not None or _complete(repo, got)):
                revision = got
                (d / f"{key}.ok").write_text(json.dumps({"repo": repo, "revision": revision}) + "\n")
                (d / f"{key}.progress").unlink(missing_ok=True)
                log(f"download {repo} complete ({_size_gb(repo):.1f} GB, revision {revision[:12]})")
                record_pin(repo, revision)
                return revision
            if out:
                log(f"download {repo} failed: {''.join(out[-3:]).strip()[-400:]}")
                text = "".join(out)
                if any(k in text for k in ("RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError")):
                    raise ModelMissing(f"{repo}@{revision or 'main'}: {''.join(out[-1:]).strip()[-300:]}")
            time.sleep(min(60, 10 * (attempt + 1)) if tick >= 1 else 0)
        raise ModelWait(f"{repo}: {tries} download tries failed; trying again later")
    finally:
        stop.set()
        child = CHILDREN.pop(repo, None)
        if child is not None and child.poll() is None:   # stopped (Ctrl-C / TERM): the download stops too
            try:
                os.killpg(child.pid, 9)
            except OSError:
                pass
        subprocess.run(["rm", "-rf", str(lock)], check=False)
        try:
            (d / f"{key}.progress").unlink(missing_ok=True)
        except OSError:
            pass


def record_pin(repo, revision):
    """Add repo -> revision to $SDRL_PINS ({"model_revisions": {...}}) unless it is there already (first download)."""
    path = os.environ.get("SDRL_PINS")
    if not path:
        return
    lock = Path(path + ".lock")
    for _ in range(100):
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 60:
                    lock.rmdir()
                    continue
            except OSError:
                pass
            time.sleep(0.1)
    try:
        try:
            pins = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            pins = {"model_revisions": {}}
        pins.setdefault("model_revisions", {}).setdefault(repo, revision)
        tmp = Path(path + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(pins, indent=1) + "\n")
        os.replace(tmp, path)
    finally:
        try:
            lock.rmdir()
        except OSError:
            pass


SHARD = re.compile(r"-\d+-of-\d+\.")
_said = set()


def missing_weights(folder):
    """Weight files of a model folder that are missing or empty ([]: all there). One complete format (safetensors or
    bin) is enough."""
    folder = Path(folder)

    def there(name):
        try:
            return (folder / name).stat().st_size > 0
        except OSError:
            return False
    if there("model.safetensors") or there("pytorch_model.bin"):
        return []
    lacking = None
    for index in sorted(folder.glob("*.index.json")):
        try:
            names = sorted(set(json.loads(index.read_text())["weight_map"].values())) or [index.name]
            gone = [n for n in names if not there(n)] if names != [index.name] else names
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            gone = [index.name]
        if not gone:
            return []
        if lacking is None or len(gone) < len(lacking):
            lacking = gone
    if lacking is not None:
        return lacking
    if any(there(p.name) and not SHARD.search(p.name) for ending in ("*.safetensors", "*.bin") for p in folder.glob(ending)):
        return []       # one weight file under another name
    return ["model.safetensors"]


def _copies(repo):
    """Folders where a cluster copy of `repo` may be, those with a config.json."""
    root = os.environ.get("SDRL_LOCAL_MODELS")
    if not root or not is_hub_id(repo):
        return []
    org, name = repo.split("/", 1)
    out = []
    for d in (Path(root) / name, Path(root) / org / name, Path(root) / f"{org}--{name}"):
        try:
            if (d / "config.json").is_file():
                out.append(d)
        except OSError:
            pass
    return out


def say_incomplete(repo, log=print):
    """Name cluster copies that are passed over because weights are missing (a copy still running or cut off); once."""
    for d in _copies(repo):
        gone = missing_weights(d)
        if gone and str(d) not in _said:
            _said.add(str(d))
            log(f"{repo}: {d} is incomplete ({len(gone)} weight file(s) missing or empty, first {gone[0]}); not used")


def local(repo):
    """Directory of a copy of `repo` already on the cluster, or None: <root>/<name>, <root>/<org>/<name> or
    <root>/<org>--<name> with a config.json and every weight file its index names, root = SDRL_LOCAL_MODELS (run.sh: /group-volume/models).
    Such a copy is used as it is (no download, no revision check)."""
    return next((str(d) for d in _copies(repo) if not missing_weights(d)), None)


def where(repo):
    """What to pass to from_pretrained: the cluster copy when there is one, else the hub id."""
    return local(repo) or repo


def ensure(repo, revision=None, *, log=print):
    """Revision to load `repo` at (None for a cluster copy); downloads it first when missing (SDRL_FETCH=1 only)."""
    if local(repo):
        return None
    say_incomplete(repo, log)
    if not enabled() or not is_hub_id(repo):
        return revision
    done = ready(repo)
    if done:
        if not revision or done == revision:
            return done
        # the first download got another commit than the pin (e.g. the Hub's main): fetch the pinned commit too,
        # with its own state files so the first download's .ok / lock stay as they are
        if _complete(repo, revision):
            return revision
        return download(repo, revision, log=log, key=pin_key(repo, revision))
    return download(repo, revision, log=log)


def downloads():
    """Progress records of downloads in flight (for status)."""
    if not enabled() and not os.environ.get("HF_HUB_CACHE"):
        return []
    d = cache() / ".sdrl"
    out = []
    for p in sorted(d.glob("*.progress")) if d.exists() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        # filtered by the record's own state file: a pinned commit fetched under <name>@<rev12> while <name>.ok
        # (another commit) exists is still in flight
        if not ready(rec.get("repo", ""), rec.get("key")) and time.time() - rec.get("time", 0) < 900:
            out.append(rec)
    return out


if __name__ == "__main__":   # prefetch: python -m sdrl.models <repo>[=<pinned revision>]... (in order; skips what others hold)
    os.environ["SDRL_FETCH"] = "1"
    import signal
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))   # run the cleanup (child, lock) on TERM
    left = [(a.partition("=")[0], a.partition("=")[2] or None) for a in sys.argv[1:]]
    signal.signal(signal.SIGINT, lambda *a: sys.exit(130))
    log = lambda m: print(time.strftime("%H:%M:%S"), f"[{HOST}] prefetch:", m, flush=True)  # noqa: E731
    while left:
        busy = []
        for repo, rev in left:
            if local(repo):
                log(f"{repo}: using {local(repo)} (no download)")
                continue
            try:
                ensure(repo, rev, log=log)     # the pinned commit (configs/h100.json), not the Hub's current main
            except ModelWait as e:
                busy.append((repo, rev))
                log(str(e))
            except ModelMissing as e:   # e.g. an optional student that is gone: its tasks record it; others go on
                log(f"{repo} cannot be downloaded ({e}); not retried by the prefetch")
        if busy:
            time.sleep(60)
        left = busy
    log("every model is downloaded")
