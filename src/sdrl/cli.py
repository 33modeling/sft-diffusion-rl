"""Command line: python -m sdrl <command> (scripts/run.sh calls these; users run only run.sh).

  queue dry-run         every task with its state, GPU count and estimated hours; totals per block
  queue run             run tasks one at a time in this process (stops at the first error)
  queue worker          leased tasks shared with every other worker on every node (--wait: until the queue is done)
  queue status          needs attention, nodes, stage table, summary box last (--full, --watch [s], --all-nodes)
  queue retry-failed    clear every failure record (a person, after fixing the cause)
  queue restart-failed  what run.sh does when it starts: STOPPED tasks get a fresh failure budget after newer code,
                        or at most twice under the same code; otherwise they stay STOPPED (Leases.restart_failures)
  queue worker-ended    what run.sh does when a worker is gone: --pid gives its task back; prints "again" when it died by
                        itself and work is left (Leases.worker_ended)
  analyze               runs/analysis/analysis.json
  report --out FILE     one text file: status, analysis H1-H4 with Holm, diversity tables, per-seed values,
                        generators, reward curves, GPU hours, failures
  prompts               print the prompt templates
  data build            download the pinned sources and write data/processed (development only; the result is committed)
  data near-duplicates  recompute data/processed/near_duplicates.json and its manifest entry from processed.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def visible_gpus():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is not None:
        return len([x for x in value.split(",") if x.strip()])
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 1


def status_text(ctx, leases, all_nodes=False, full=False):
    from .grid import format_status, status
    return format_status(status(ctx, leases, log_dir=os.environ.get("SDRL_LOG_DIR")), all_nodes=all_nodes, full=full)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sdrl")
    parser.add_argument("--config", default=None, help="config JSON(s) merged over configs/main.json, comma-separated")
    parser.add_argument("--root", default=".", help="repository root (paths in the config are relative to it)")
    sub = parser.add_subparsers(dest="command", required=True)
    queue = sub.add_parser("queue")
    queue.add_argument("action", choices=["dry-run", "run", "worker", "status", "retry-failed", "restart-failed", "worker-ended"])
    queue.add_argument("--wait", action="store_true")
    queue.add_argument("--require-complete", action="store_true", help=argparse.SUPPRESS)
    queue.add_argument("--pid", type=int, help=argparse.SUPPRESS)          # worker-ended
    queue.add_argument("--signal", type=int, default=None, help=argparse.SUPPRESS)
    queue.add_argument("--asked", action="store_true", help=argparse.SUPPRESS)
    queue.add_argument("--gpus", type=int, default=None)
    queue.add_argument("--max-failures", type=int, default=2)
    queue.add_argument("--max-tasks", type=int, default=None)
    queue.add_argument("--all", action="store_true")
    queue.add_argument("--watch", nargs="?", const=5., type=float, default=None, metavar="SECONDS")
    queue.add_argument("--all-nodes", action="store_true")
    queue.add_argument("--full", action="store_true", help="status: every detail section (default: the short screen)")
    sub.add_parser("analyze").add_argument("--out", default=None)
    rep = sub.add_parser("report")
    rep.add_argument("--out", required=True)
    sub.add_parser("prompts")
    data = sub.add_parser("data")
    data.add_argument("action", choices=["build", "near-duplicates"])
    data.add_argument("--cache", default="data/cache")
    args = parser.parse_args(argv)

    if args.command == "prompts":
        from .prompts import all_prompts
        print(json.dumps(all_prompts(), indent=1, ensure_ascii=False))
        return
    if args.command == "data":
        from .data import build, build_calibration, write_near_duplicates
        out = os.path.join(args.root, "data", "processed")
        if args.action == "build":
            print(json.dumps(build(out, args.cache)["counts"], indent=1))
            print("calibration problems:", build_calibration(os.path.join(args.root, "data"), args.cache))
        record = write_near_duplicates(out)
        print(json.dumps({"near_duplicates": record["counts"], "dropped": record["dropped"]}, indent=1))
        return
    from .grid import Context, load_config
    from .lease import Leases
    ctx = Context(load_config(args.config), root=args.root)
    # only the queue waits for a volume that does not answer; a report leaves out what it cannot read (its status names it)
    ctx.tolerant = args.command != "queue" or args.action == "worker-ended"
    if args.command == "analyze":
        from .analysis import report_text, write_analysis
        path, result = write_analysis(ctx, args.out)
        print(report_text(result))
        print(path)
        return
    if args.command == "report":
        from .analysis import report_text, write_analysis
        from .status import code_version
        from pathlib import Path
        leases = Leases(ctx.runs, read_only=True)
        try:   # network disk: read the completion records 32 at a time; done() and complete() keep them
            from concurrent.futures import ThreadPoolExecutor
            from .grid import build_queue
            with ThreadPoolExecutor(32) as pool:
                list(pool.map(lambda t: (ctx.done(t), ctx.complete(t["id"])), build_queue(ctx)))
        except Exception:  # noqa: BLE001 - only a head start; the parts below report their own errors
            pass
        parts = [f"== sft-diffusion-rl report {time.strftime('%Y-%m-%dT%H:%M:%S%z')} code "
                 f"{code_version(Path(__file__).resolve().parents[2])}", "", "== status"]
        try:
            parts.append(status_text(ctx, leases, full=True))
        except Exception as error:  # noqa: BLE001 - the report is still written
            parts.append(f"(status failed: {type(error).__name__}: {error})")
        try:
            path, result = write_analysis(ctx)
            parts += [report_text(result), f"(full analysis: {path})"]
        except Exception as error:  # noqa: BLE001
            parts.append(f"(analysis failed: {type(error).__name__}: {error})")
        from . import gpu_time
        parts += ["\n== gpu time", *gpu_time.table(gpu_time.read(ctx.runs / "queue-logs"))]
        parts.append("\n== failures (runs/.failures)")
        failed = leases.failed_list()
        parts += [f"-- {f['task']} ({f['count']}x, {f.get('worker')}, {f.get('time')}"
                  + "".join(f"; GPU fault on {n['worker']}: {n['node_fault']}" for n in f.get("node_faults") or [])
                  + f")\n{f.get('error', '')[-1500:]}"
                  for f in failed] or ["(none)"]
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(parts) + "\n")
        print(out)
        return

    from .grid import dry_run, run_queue
    from .status import code_version
    from pathlib import Path
    gpus = args.gpus or visible_gpus()
    stop = str(ctx.runs / "STOP")
    if args.action == "dry-run":
        result = dry_run(ctx)
        lines = result["lines"]
        shown = lines if args.all else [l for l in lines if not l.startswith("done")][:60]
        print("\n".join(shown))
        if len(lines) > len(shown):
            print(f"... {len(lines) - len(shown)} more lines (use --all)")
        print("\nblock         tasks  GPU-hours")
        for block, (count, hours) in result["blocks"].items():
            print(f"{block:13s} {count:5d} {hours:9.1f}")
        print(f"\n{len(result['tasks'])} tasks, {result['total_gpu_hours']:.1f} GPU-hours, remaining "
              f"{result['remaining_gpu_hours']:.1f} (planning estimates, configs/main.json estimates_hours)")
        return
    if args.action == "run":
        run_queue(ctx, max_tasks=args.max_tasks, stop_file=stop, gpus=gpus, log=lambda m: print(m, flush=True))
        return
    from . import storage
    leases = storage.patient(lambda: Leases(ctx.runs, max_failures=args.max_failures, read_only=args.action == "status"),
                             "start")
    leases.code = code_version(Path(__file__).resolve().parents[2])
    leases.repo = Path(__file__).resolve().parents[2]
    if args.action == "worker":
        import faulthandler
        import signal
        from . import stopping
        from .gpu_check import NODE_FAULT_EXIT
        faulthandler.enable()               # a SIGSEGV or SIGABRT leaves the stack of every thread in the worker log
        stopping.install(leases.stop_asked)

        def interrupt(signum, frame):   # first signal -> KeyboardInterrupt so the lease is released; a second one
            signal.signal(signal.SIGINT, signal.SIG_IGN)    # (Ctrl-C plus run.sh's TERM) must not abort the release
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        name = leases.worker
        def say(m):   # stdout gone (closed terminal): keep working, drop the line
            try:
                print(f"{time.strftime('%H:%M:%S')} [{name} {gpus}gpu] {m}", flush=True)
            except (OSError, ValueError):
                try:
                    sys.stdout = open(os.devnull, "w")
                except OSError:
                    pass
        try:
            run_queue(ctx, max_tasks=args.max_tasks, stop_file=stop, leases=leases, wait=args.wait, gpus=gpus, log=say)
        except KeyboardInterrupt as stopped:
            say(f"stopped ({stopped}); task leases released")
            raise SystemExit(130)
        fault = getattr(ctx, "node_fault", None)
        if fault or getattr(ctx, "device_hangs", False):   # the normal exit would wait for a GPU that gives no answer
            try:
                sys.stdout.flush()
            except (OSError, ValueError):
                pass
            os._exit(NODE_FAULT_EXIT if fault else 1)
    elif args.action == "retry-failed":
        print(f"cleared {leases.clear_failures()} failure record(s)")
    elif args.action == "restart-failed":
        n = leases.restart_failures(Path(__file__).resolve().parents[2])
        print(f"STOPPED tasks at this start: {n['new_code']} tried again (newer code), {n['retried']} tried again "
              f"(same code, at most 2 times), {n['kept']} left STOPPED (same code failed again after 2 restarts: "
              "fix the cause, push the fix and start bash scripts/run.sh again)")
    elif args.action == "worker-ended":
        from .grid import build_queue, live_max_gpus, stopped_closure
        died = storage.patient(lambda: leases.worker_ended(args.pid, args.signal, args.asked), "end of a worker")
        if died or (args.signal and not args.asked):
            left = [t for t in build_queue(ctx) if not ctx.done(t)]
            blocked = stopped_closure(left, leases, live_max_gpus(leases, gpus))
            if any(t["id"] not in blocked for t in left):
                print("again")
    else:
        from . import status as screen
        screen.COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
        if args.watch is None:
            from .grid import format_status, status
            model = status(ctx, leases, log_dir=os.environ.get("SDRL_LOG_DIR"))
            sys.stdout.write(format_status(model, all_nodes=args.all_nodes, full=args.full))
            if args.require_complete:
                counts = screen.summary_counts(model["records"])
                if counts["left"]:
                    print(f'queue incomplete: {counts["left"]} of {counts["total"]} tasks unfinished '
                          f'({counts["running"]} running, {counts["failed"]} failed, {counts["waiting"]} waiting)',
                          file=sys.stderr)
                    raise SystemExit(3)
            return
        try:
            while True:
                text = status_text(ctx, leases, args.all_nodes, args.full)
                sys.stdout.write("\033[H\033[2J\033[3J" + text)   # the box stays the last lines
                sys.stdout.flush()
                time.sleep(max(1., args.watch))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main(sys.argv[1:])
