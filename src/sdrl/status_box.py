"""Common `status` screen of every repo (user 12-05 '몇 개가 남았고 run 몇 개고', '양식 좀 맞춰서', '쓸데없는 거 길게',
'노드 50개씩', '하단에 핵심만'): title -> (--full only: detail sections) -> needs attention -> nodes line -> STAGE TABLE
-> SUMMARY BOX as the last 2 lines. Default screen about 30 lines whatever the number of nodes/tasks.

    ┃ LEFT 312 of 1,664   RUNNING 24   DONE 1,352   FAILED 2   WAITING 286
    ┃ finish 12-06 03:10–05:40 KST (in 18–20 h) · 3 nodes, 24 GPUs working

LEFT = total - done; FAILED = failed/stopped tasks that need a person or a retry; WAITING = LEFT - RUNNING - FAILED
(ready + blocked), so LEFT = RUNNING + FAILED + WAITING exactly. The total row of the stage table equals the box
(check_table prints a red line otherwise). Display only: standard library, reads nothing, writes nothing.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import re

KST = timezone(timedelta(hours=9))
STYLE = {'left': '1;33', 'running': '1;32', 'done': '32', 'failed': '1;31', 'dim': '2', 'bad': '1;31',
         'ok': '1;32', 'bold': '1', 'warn': '33'}


def paint(text, style, color):
    code = STYLE.get(style) if style else None   # an unknown style prints plain text, never a crash
    return f"\033[{code}m{text}\033[0m" if color and code else str(text)


def num(n):
    return f"{int(n):,}"


def counts(total, done, running, failed):
    """The five box numbers from four counts; WAITING is what is left after running and failed."""
    total, done, running, failed = (int(x) for x in (total, done, running, failed))
    left = total - done
    return dict(total=total, done=done, running=running, failed=failed, left=left, waiting=left - running - failed)


def working_on(owner, records):
    """Experiments with work on a GPU now: {experiment key} for owner = {task id: experiment key} and records =
    [{"id", "state", "deps"}]. An experiment counts as RUNNING when one of its own tasks runs, or when a running task
    is upstream of one of its unfinished tasks through unfinished tasks (shared preparation it waits on: teacher
    targets, generation, pilot, judging). Without this a screen whose nodes all run preparation said RUNNING 0
    (12-15). One pass from all running tasks along the reverse dependencies."""
    state = {r["id"]: r["state"] for r in records}
    down = {}
    for r in records:
        if r["state"] == "done":
            continue
        for d in r.get("deps") or ():
            down.setdefault(d, []).append(r["id"])
    stack = [r["id"] for r in records if r["state"] == "running"]
    seen, out = set(stack), set()
    while stack:
        i = stack.pop()
        if i in owner:
            out.add(owner[i])
        for j in down.get(i, ()):
            if j not in seen and state.get(j) != "done":
                seen.add(j)
                stack.append(j)
    return out


def add(rows):
    """Sum of stage rows (dicts with total/done/running/failed) as box counts."""
    return counts(*(sum(r[k] for r in rows) for k in ('total', 'done', 'running', 'failed')))


def kst(t, fmt='%m-%d %H:%M'):
    return datetime.fromtimestamp(t, KST).strftime(fmt)


def title(repo, code, now):
    return f"{repo} status · code {code} · {kst(now, '%Y-%m-%d %H:%M')} KST"


def when(lo, hi, now):
    """'12-06 03:10–05:40' (second date only when the day differs); one time when both ends round the same."""
    a, b = kst(now + lo), kst(now + hi)
    if a == b:
        return a
    return f"{a}–{b[6:] if a[:5] == b[:5] else b}"


def in_text(lo, hi):
    """'in 18–20 h' / 'in 40 m–2 h' / 'in 25 m'."""
    def one(s):
        return f"{max(1, round(s / 60))} m" if s < 3600 else f"{math.ceil(s / 3600 - 1e-9)} h"
    a, b = one(lo), one(hi)
    if a == b:
        return f"in {a}"
    if a.endswith(' h') and b.endswith(' h'):
        return f"in {a[:-2]}–{b}"
    return f"in {a}–{b}"


def box_lines(c, now, lo=None, hi=None, nodes=0, gpus=None, start='', report='', last_done=None, color=False,
              unknown_why='no measured run yet'):
    """The two box lines. lo/hi: seconds until everything is finished (None = unknown); nodes/gpus working now."""
    bar = paint('┃', 'bold', color)
    failed = paint(f"FAILED {num(c['failed'])}", 'failed' if c['failed'] else 'dim', color)
    first = (f"{bar} " + paint(f"LEFT {num(c['left'])} of {num(c['total'])}", 'left', color) + "   "
             + paint(f"RUNNING {num(c['running'])}", 'running', color) + "   "
             + paint(f"DONE {num(c['done'])}", 'done', color) + f"   {failed}   "
             + paint(f"WAITING {num(c['waiting'])}", 'bold', color))
    if c['total'] and not c['left']:
        last = f"{kst(last_done)} KST" if last_done else 'unknown'
        second = paint(f"ALL DONE {num(c['done'])} of {num(c['total'])} · last task finished {last} · results: {report}",
                       'ok', color)
    elif not c['total']:
        second = paint(f"no task found (queue empty or not readable here) · start: {start}", 'bad', color)
    elif not c['running'] and not nodes:
        second = paint(f"no node is working · start: {start}", 'bad', color)
    else:
        fin = (f"finish {when(lo, hi, now)} KST ({in_text(lo, hi)})" if lo is not None and hi is not None
               else f"finish unknown ({unknown_why})")
        work = f"{nodes} node{'s' if nodes != 1 else ''}" + (f", {num(gpus)} GPUs" if gpus else '') + " working"
        second = paint(f"{fin} · {work}", 'bold', color)
    return [first, f"{bar} {second}"]


HEAD = ('experiments', 'done/total', 'running', 'left', 'failed', 'finish (KST)')


def finish_cell(r, now):
    """'12-05 22:10–23:40', 'done', or the row's own word ('unknown', 'not started')."""
    if r.get('finish'):
        return r['finish']
    if r['total'] and r['done'] == r['total']:
        return 'done'
    if r.get('lo') is None or r.get('hi') is None:
        return 'unknown'
    return when(r['lo'], r['hi'], now)


def table_lines(rows, total, now, color=False):
    """One row per stage + a total row. rows: dicts name/total/done/running/failed (+ lo/hi seconds or finish text).
    total: the same keys for the total row (its counts must equal the box)."""
    allr = [dict(r, left=r['total'] - r['done']) for r in rows] + [dict(total, name='total', left=total['total'] - total['done'])]
    w = max([len(HEAD[0])] + [len(r['name']) for r in allr]) + 2
    out = [paint(f" {HEAD[0]:<{w}}{HEAD[1]:>10}{HEAD[2]:>10}{HEAD[3]:>8}{HEAD[4]:>8}   {HEAD[5]}", 'bold', color)]
    for i, r in enumerate(allr):
        line = (f" {r['name']:<{w}}{str(r['done']) + '/' + str(r['total']):>10}{r['running']:>10}{r['left']:>8}"
                f"{r['failed']:>8}   {finish_cell(r, now)}")
        if i == len(allr) - 1:
            line = paint(line, 'bold', color)
        elif r['failed']:
            line = paint(line, 'failed', color)
        elif r['total'] and r['done'] == r['total']:
            line = paint(line, 'dim', color)
        out.append(line)
    return out


def check_table(rows, box):
    """Problems (empty when fine): box arithmetic and the stage rows adding up to the box."""
    out = []
    if box['left'] != box['running'] + box['failed'] + box['waiting']:
        out.append(f"box: LEFT {box['left']} ≠ RUNNING {box['running']} + FAILED {box['failed']} + WAITING {box['waiting']}")
    if box['waiting'] < 0:
        out.append(f"box: WAITING {box['waiting']} is negative")
    summed = add(rows)
    for k in ('total', 'done', 'running', 'failed', 'left'):
        if summed[k] != box[k]:
            out.append(f"stage table total {k} {summed[k]} ≠ box {box[k]}")
    return out


def table_rows(rows):
    """Finished stages folded into one row when there are two or more (display only; sums unchanged)."""
    done = [r for r in rows if r['total'] and r['done'] == r['total']]
    if len(done) < 2:
        return rows
    fold = dict(name=f"finished ({len(done)} stages)", finish='done',
                **{k: sum(r[k] for r in done) for k in ('total', 'done', 'running', 'failed')})
    return [fold] + [r for r in rows if r not in done]


# ---- Default screen (REVISIONS 1-3, user 12-05 '쓸데없는 거 길게', '노드 50개씩', '하단에 핵심만'):
# title -> (--full: every detail section) -> needs attention -> nodes line -> stage table -> summary box LAST.
# Nothing per task or per node on the default screen; it stays about 30 lines whatever the number of nodes/tasks.
ATTENTION_MAX, NAMES_MAX, ERROR_CHARS, SCREEN_LINES = 10, 8, 100, 30


def clip(text, n=ERROR_CHARS):
    text = ' '.join(str(text or '').split())
    return text if len(text) <= n else text[:n - 1] + '…'


def error_core(text):
    """The error itself without attempt counts ('failed 2 of 3 so far (X)', '… · last error: X' -> X)."""
    text = ' '.join(str(text or '').split())
    for pat in (r'last(?: error)?: (.+)$', r'^failure \d+/\d+, (.+)$', r'^failed \d+ of \d+ so far \((.+)\)$'):
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return text or 'no error recorded'


def names(hosts):
    hosts = sorted({h for h in hosts if h}, key=lambda h: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', h)])
    return ' '.join(hosts[:NAMES_MAX]) + (f" +{len(hosts) - NAMES_MAX}" if len(hosts) > NAMES_MAX else '')


def attention_lines(rows, problems=(), limit=ATTENTION_MAX, color=False):
    """rows: (task id, node, kind, error) of failed / stopped / hung tasks; identical errors become one line
    `12 tasks kind · error · n03 n05 …`. problems: red lines for real problems (counts disagree). [] when nothing."""
    groups = {}
    for tid, node, kind, err in rows:
        groups.setdefault((kind, clip(error_core(err))), []).append((tid, node))
    order = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    out = []
    for (kind, err), got in order:
        if len(got) == 1:
            tid, node = got[0]
            out.append(f"   {tid} · {node or '-'} · {kind} · {err}")
        else:
            where = names(n for _, n in got)
            out.append(f"   {len(got)} tasks {kind} · {err}" + (f" · {where}" if where else ''))
    limit = max(1, limit)
    if len(out) > limit:
        rest = sum(len(g) for _, g in order[limit:])
        out = out[:limit] + [f"   +{len(order) - limit} more ({rest} tasks) · status --full"]
    lines = [paint(line, 'failed', color) for line in out] + \
            [paint(f"   ✗ {clip(p, 150)}", 'bad', color) for p in problems]
    if not lines:
        return []
    return [paint(f" needs attention ({len(rows)} task{'s' if len(rows) != 1 else ''}"
                  + (f", {len(problems)} problem{'s' if len(problems) != 1 else ''}" if problems else '') + ")", 'bad', color)] + lines


def nodes_line(working, idle=(), silent=(), color=False):
    """`nodes 50 working · 3 idle (n12, n31, n47) · 1 silent >30 min (n08)` (host names; names only when not working)."""
    w, i, q = set(filter(None, working)), set(filter(None, idle)), set(filter(None, silent))
    i -= w | q
    text = f"nodes {len(w)} working"
    if i:
        text += f" · {len(i)} idle ({names(i).replace(' ', ', ').replace(', +', ' +')})"
    if q:
        text += f" · {len(q)} silent >30 min ({names(q).replace(' ', ', ').replace(', +', ' +')})"
    return ' ' + text if not q else paint(' ' + text, 'bad', color)


NODES_MAX = 20


def node_cells(holding, idle=(), width=None, color=False):
    """One line per node: what it runs now, in words. holding: (node, group, task) per running task.
    `n01  3 tasks running: 2 preparation (generation), 1 qwen2.5-1.5b math (RL)`, `n02  1 task running: X1 (s3 train)`; idle nodes are on
    the nodes line. At most NODES_MAX nodes (the rest: status --full)."""
    held = {}
    for node, group, name in holding:
        held.setdefault(str(node or '?'), []).append((str(group), str(name or '')))
    key = lambda x: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', x)]   # noqa: E731
    nodes = sorted(held, key=key)
    w = max([len(n) for n in nodes] + [4]) + 2
    out = []
    for n in nodes[:NODES_MAX]:
        tasks = held[n]
        groups = {}
        for g, name in tasks:
            groups.setdefault(g, []).append(name)
        parts = []
        for g, ns in sorted(groups.items(), key=lambda x: (-len(x[1]), key(x[0]))):
            kinds = sorted(set(filter(None, ns)))
            parts.append((f"{len(ns)} " if len(groups) > 1 else '') + g + (f" ({', '.join(kinds)})" if 0 < len(kinds) <= 3 else ''))
        line = f"   {n:<{w}}{len(tasks)} task{'s' if len(tasks) != 1 else ''} running: " + ', '.join(parts)
        out.append(line if len(line) <= 160 else line[:159] + '…')
    if len(nodes) > NODES_MAX:
        out.append(f"   +{len(nodes) - NODES_MAX} more nodes (status --full)")
    return out


def screen(repo, code, now, rows, box, lo=None, hi=None, gpus=None, start='', report='', last_done=None,
           color=False, path=None, unknown_why='no measured run yet', details=(), attention=(), problems=(),
           working=(), idle=(), silent=(), holding=(), unit=None, notes=()):
    """The whole screen (unit: what one count is, printed under the title; notes: lines under it), key numbers at the bottom: title, details (--full only), needs attention, nodes line,
    stage table, summary box (the last 2 lines)."""
    problems = list(problems) + [f"summary does not add up: {p}" for p in check_table(rows, box)]
    head = [paint(title(repo, code, now), 'bold', color)] + ([paint(path, 'dim', color)] if path else [])
    if unit:
        head.append(f"counts: one = {unit}")
    head += [paint(n, 'warn', color) for n in notes]   # e.g. shared preparation not finished yet
    shown = table_rows(rows)
    cells = [] if details else node_cells(holding, set(idle) - set(silent), color=color)   # --full lists every node
    fixed = len(head) + 4 + 1 + 2 + len(shown) + 2   # head, 4 blank lines, nodes line, table head/total, rows, box
    att = attention_lines(attention, problems, min(ATTENTION_MAX, SCREEN_LINES - fixed - 2 - len(problems)), color)
    out = head + list(details)
    if att:
        out += [''] + att
    out += ['', nodes_line(working, idle, silent, color)] + cells + ['']
    out += table_lines(shown, dict(box, lo=lo, hi=hi), now, color)
    out += [''] + box_lines(box, now, lo, hi, len(set(filter(None, working))), gpus, start, report, last_done, color,
                            unknown_why)
    return out
