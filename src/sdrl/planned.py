"""Planned Diffusion for the math generator: the follow-up registered on 2026-12-05 (docs/PLAN-planned-diffusion.md,
configs/prereg.json "planned_diffusion"). Source: Israel et al., "Planned Diffusion", ICLR 2026, arXiv 2510.18087
(no official code or data; everything below is implemented here from the paper's description).

One model, two modes per iteration: the model writes a short plan autoregressively (causal attention), then the
planned chunks are denoised in parallel by masked diffusion; repeat until the plan ends with <eos/>; the control tags
are stripped at the end. Here the model is Dream-v0-Instruct-7B with a LoRA adapter (the same model and adapter
settings as the Dream generator of the main study).

Layout of one response (token ids; the tags are plain text strings of the existing vocabulary, see "Tags" below):
  iteration i = PLAN_i CONTENT_i
  PLAN_i     = <promise><topic>LABEL</topic>N</promise> ... (one per chunk) followed by <sync/> or <eos/>
               (<sync/>: another iteration follows; <eos/>: this is the last one)
  CONTENT_i  = <async> body </async> ... (one per promise, in order); body = 10 N slots: the chunk's text tokens then
               the fill token (Dream's EOS) in the unused slots
Adaptation (recorded in the plan document): the paper places <sync/> after the content it closes; here the iteration
terminator is the last thing the plan writes, so the autoregressive part alone decides whether another plan follows.
The semantics are the paper's: text after a <sync/> sees every earlier chunk, planning resumes after the chunks finish.
N is in units of 10 tokens (1..20, so at most 200 tokens per chunk). It is computed by us from the token count of the
chunk text plus a seeded random pad of 0..10 slots (the paper's stochastic [PAD]), rounded up to a multiple of 10;
the annotator never chooses it.

Tags: no new vocabulary rows. Adding tokens would need trainable embedding and output rows, which the LoRA adapter
(Linear layers only, lora.py) neither trains nor saves; the tags are therefore written as ordinary text and encoded
with the existing tokenizer (several tokens each). Every segment (plan text of an iteration, each tag, each chunk
text) is encoded on its own and the ids are concatenated, in training and in sampling alike, so token boundaries never
cross a tag.

Attention (token types: PROMPT, PLAN, TAG = fixed <async>/</async> ids of a chunk, BODY = the denoised slots of a
chunk, NONE = padding / not written yet):
  prompt -> prompt (bidirectional, as Dream);
  plan   -> every earlier position (causal);
  content (TAG, BODY) of iteration i, chunk c -> prompt, everything of earlier iterations, the plan of iteration i,
           and the content of iteration i: all of it ("PD", dense, default) or only chunk c ("PDSA");
  NONE keys are never attended; every query also attends to itself (no empty rows).
Dream keeps the AR shift: the hidden state at position i-1 predicts the token at position i, for plan tokens (causal:
i-1 never sees i) and for masked body tokens alike.

Loss (paper Eq. 10): one forward pass per sequence with the body slots masked at rate t ~ U(eps, 1) (shared by the
sequence; diffusion.draw_masks), plan tokens clean:
  loss = (1 / |Y|) * [ sum_{plan tokens} CE_AR + sum_{masked body slots} CE / t ],   |Y| = response positions.

Sampler (paper Algorithm 1 on Dream): per row, AR mode decodes the plan one token per forward pass (the next
position is predicted from the hidden state at the last written position, causal mask) until the iteration text ends
with <sync/> or <eos/> (an end token is read as <eos/>). The plan is parsed; for each promise the scaffold <async> +
10 N masks + </async> is written; then each forward pass unmasks one slot per unfinished chunk (steps per chunk =
its length), the slot with the highest negative entropy (Dream's "entropy" order) inside the chunk; token draws in
float64 (dream_compat.float64_sample_tokens; the mask token is never drawn). Rows of a batch advance in lockstep
(one forward pass per step for all rows); the global torch seed is set from the batch's first row, as for Dream.
A row is unfinished when its plan does not parse, is longer than `plan_tokens` tokens in one iteration, or the
response would exceed max_new. The text is the chunk bodies without fill tokens, joined by newlines.

Annotation: Qwen3-14B (the approach judge's model, thinking off, greedy) marks up existing correct solutions (MATH
training references) without changing them; validate() keeps only well-formed annotations.
pd-annotate-v2 (2026-12-19): with v1 the annotator had to copy the solution and 55% of the MATH annotations changed the
text (25.5% kept, below the 50% stop). v2 never asks for a copy: the solution is split here into numbered sentences
(split_units, only at whitespace, so joining them gives the original back), the annotator returns groups of sentence
numbers with a label ("1-3: factor quadratic", "SYNC"), and render_annotation() builds the v1 markup from the original
sentences. Rejected annotations get one more try with the reason (retry_messages). validate() and its rules are
unchanged.
pd-render-v2 (2026-12-20): v2 kept 28.3% of 6,828 (malformed 35.6%, topic of 4-9 words 31.3%, short pieces ~4.8%).
The stored answers are re-read with tidy_render(): the annotator's answer is repaired in code (line format, numbers,
labels, short pieces; listed per row), the text is still the original sentences, validate() and the 50% stop are
unchanged; no new annotation is needed.
"""
from __future__ import annotations

import math
import random
import re

import torch

PROMISE_OPEN, PROMISE_CLOSE = "<promise>", "</promise>"
TOPIC_OPEN, TOPIC_CLOSE = "<topic>", "</topic>"
ASYNC_OPEN, ASYNC_CLOSE = "<async>", "</async>"
SYNC, END = "<sync/>", "<eos/>"
UNIT = 10            # N counts slots in units of 10 tokens
MAX_N = 20           # at most 200 tokens per chunk
PAD_MAX = 10         # stochastic fill slots per chunk (paper: 0-10 [PAD])
MIN_WORDS = 5
MAX_TOPIC_WORDS = 3
NONE, PROMPT, PLAN, TAG, BODY = 0, 1, 2, 3, 4
GENERIC_TOPIC = re.compile(r"^(step|part|stage|section|chunk|piece|segment)\s*\d*$|^(solution|answer|work|text)$",
                           re.I)
PROMPT_VERSION = "pd-annotate-v2"

ANNOTATE_TEMPLATE = (
    "Below is a math problem and a correct worked solution. Mark up the solution for a writer that first lists short "
    "topic labels for the parts of a solution and then writes those parts. Copy the solution exactly, character for "
    "character, and only insert tags:\n"
    "1. Split the whole solution into consecutive pieces and wrap each piece as <async topic=\"LABEL\">piece</async>. "
    "Every character of the solution must be inside exactly one piece, in the original order; write nothing outside "
    "the pieces except <sync/> tags.\n"
    "2. LABEL names the method or step of that piece in at most 3 words, specific to this problem (for example "
    "\"factor quadratic\", \"apply Vieta\", \"count complements\"), never a generic label such as \"step 1\" or "
    "\"part 2\".\n"
    "3. Each piece has at least 5 words, except that the last piece may be a short final answer line.\n"
    "4. Put <sync/> between two pieces only where the later pieces cannot be written without the result of the "
    "earlier ones. Use it sparingly.\n"
    "5. Do not change, fix, add or remove any text of the solution.\n\n"
    "Example.\nSolution:\nThe roots satisfy $x^2-5x+6=0$, which factors as $(x-2)(x-3)=0$. So the roots are $2$ and "
    "$3$, and their product is $6$. The answer is $\\boxed{{6}}$.\n"
    "Marked up:\n<async topic=\"factor quadratic\">The roots satisfy $x^2-5x+6=0$, which factors as $(x-2)(x-3)=0$."
    "</async>\n<sync/>\n<async topic=\"multiply roots\">So the roots are $2$ and $3$, and their product is $6$."
    "</async>\n<async topic=\"final answer\">The answer is $\\boxed{{6}}$.</async>\n\n"
    "Problem:\n{problem}\n\nSolution:\n{solution}\n\nWrite only the marked-up solution.")

ANNOTATE_TEMPLATE_V2 = (
    "Below is a math problem and a correct worked solution split into numbered sentences. Group the sentences into "
    "consecutive pieces for a writer that first lists short topic labels for the parts of a solution and then writes "
    "those parts. Do not copy or rewrite the solution; answer only with lines of this form:\n"
    "FIRST-LAST: LABEL   (or N: LABEL for a piece of one sentence)\n"
    "SYNC                (a line of its own between two pieces)\n"
    "Rules:\n"
    "1. The pieces cover sentences 1 to {last} in order, each sentence in exactly one piece.\n"
    "2. LABEL names the method or step of that piece in 1 to 3 words, specific to this problem (for example "
    "factor quadratic, apply Vieta, count complements), never a generic label such as step 1 or part 2. Count the "
    "words: 4 words is too many.\n"
    "3. Each piece has at least 5 words in total, except that the last piece may be a short final answer line; join a "
    "short sentence to its neighbour.\n"
    "4. Write SYNC between two pieces only where the later pieces cannot be written without the result of the "
    "earlier ones. Use it sparingly.\n\n"
    "Example.\nSentences:\n[1] The roots satisfy $x^2-5x+6=0$, which factors as $(x-2)(x-3)=0$.\n"
    "[2] So the roots are $2$ and $3$, and their product is $6$.\n[3] The answer is $\\boxed{{6}}$.\n"
    "Answer:\n1: factor quadratic\nSYNC\n2: multiply roots\n3: final answer\n\n"
    "Problem:\n{problem}\n\nSentences:\n{sentences}\n\nAnswer:")

_MATH = re.compile(r"\\begin\{([A-Za-z]+\*?)\}.*?\\end\{\1\}|\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\$[^$]*\$", re.S)
_GROUP = re.compile(r"^\[?\s*(\d+)\s*\]?\s*(?:[-–—]|to)\s*\[?\s*(\d+)\s*\]?\s*[:|]\s*(.+?)\s*$|"
                    r"^\[?\s*(\d+)\s*\]?\s*[:|]\s*(.+?)\s*$", re.I)
_SYNC_LINE = re.compile(r"^<?\s*sync\s*/?\s*>?$", re.I)


def split_units(solution):
    """Sentences of a solution, split only at whitespace after . ! ? : or at a line break, never inside $..$, $$..$$,
    \\[..\\], \\(..\\) or \\begin{env}..\\end{env}. " ".join(units) equals the solution after norm_space."""
    text = str(solution).strip()
    inside = [False] * len(text)
    for m in _MATH.finditer(text.replace("\\$", "\0\0")):     # an escaped dollar (money) opens no math
        for k in range(m.start(), m.end()):
            inside[k] = True
    units, start = [], 0
    for m in re.finditer(r"\s+", text):
        a = m.start()
        if a == 0 or inside[a]:            # whitespace inside a math span
            continue
        if "\n" in m.group(0) or text[a - 1] in ".!?:" and not inside[a - 1]:
            piece = text[start:a].strip()
            if piece:
                units.append(piece)
            start = m.end()
    tail = text[start:].strip()
    if tail:
        units.append(tail)
    return units


def render_annotation(solution, answer):
    """Annotator answer -> v1 markup built from the original sentences (so the text cannot change), or raise
    ValueError naming the problem. An answer that is already v1 markup (contains <async) is returned as it is."""
    answer = re.sub(r"<think>.*?</think>", "", str(answer), flags=re.S).strip().strip("`").strip()
    if "<async" in answer:
        return answer
    units = split_units(solution)
    out, nxt = [], 1
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        if _SYNC_LINE.match(line):
            out.append(SYNC)
            continue
        m = _GROUP.match(line)
        if not m:
            raise ValueError(f"line not of the form FIRST-LAST: LABEL ({line[:40]!r})")
        a, b, label = (int(m.group(1)), int(m.group(2)), m.group(3)) if m.group(1) else \
            (int(m.group(4)), int(m.group(4)), m.group(5))
        if a != nxt or b < a or b > len(units):
            raise ValueError(f"sentences {a}-{b} do not continue from {nxt} (of {len(units)})")
        label = label.strip().strip('"\'').replace('"', "'")
        out.append(f'<async topic="{label}">' + " ".join(units[a - 1:b]) + "</async>")
        nxt = b + 1
    if nxt != len(units) + 1:
        raise ValueError(f"sentences {nxt}-{len(units)} not covered")
    return "\n".join(out)


RENDER_VERSION = "pd-render-v2"      # tidy_render(): annotator answers repaired in code, text never changed

_LEAD = re.compile(r"^(?:[-*•>#]+\s*)+")
_FUNCTION_WORDS = {"a", "an", "the", "of", "to", "for", "and", "in", "on", "with", "by", "from", "into", "using",
                   "its", "their", "this", "that", "these", "those", "at", "as", "via", "then"}
MAX_GAP = 2            # sentences a repair may add to a neighbouring piece (a skipped number, an uncovered tail)


def tidy_label(label):
    """Label -> label of at most MAX_TOPIC_WORDS words: markdown and quotes removed, function words dropped, then the
    first MAX_TOPIC_WORDS words kept. Returns (label, changed)."""
    raw = label
    label = re.sub(r"[*_`\"]", "", label).strip().strip("'").rstrip(".;,").strip()
    words = label.split()
    if len(words) > MAX_TOPIC_WORDS:
        content = [w for w in words if w.lower() not in _FUNCTION_WORDS] or words
        words = content[:MAX_TOPIC_WORDS]
    label = " ".join(words)
    return label, label != raw.strip()


def tidy_render(solution, answer):
    """Like render_annotation, with deterministic repairs of the annotator's answer; the solution text is always the
    original sentences, so only the grouping and the labels can differ from what the annotator wrote.
    Returns (markup, repairs) or raises ValueError. Repairs (each listed in `repairs`):
      lines: bullets, markdown and quotes around a line are removed; a line that does not start with a number and is
             not SYNC (a header such as "Answer:") is skipped; a SYNC line may carry a period or tags;
      numbers: a piece that overlaps the previous one starts after it (a repeated piece is dropped); a gap or an
             uncovered tail of at most MAX_GAP sentences joins the previous piece; a last number beyond the solution is
             cut to its last sentence;
      labels: tidy_label (at most 3 words);
      short pieces: a piece of fewer than MIN_WORDS words (not the last piece) joins the next piece of its iteration,
             else the previous one, else the next piece after the <sync/> (that <sync/> is dropped)."""
    answer = re.sub(r"<think>.*?</think>", "", str(answer), flags=re.S).strip().strip("`").strip()
    if "<async" in answer:
        return answer, []
    units = split_units(solution)
    items, nxt, repairs = [], 1, []
    for line in answer.splitlines():
        line = _LEAD.sub("", line.strip()).replace("**", "").replace("__", "").strip()
        if not line:
            continue
        if _SYNC_LINE.match(line.rstrip(".").strip("`")):
            items.append(None)
            continue
        m = _GROUP.match(line)
        if not m:
            if not re.match(r"^\[?\s*\d", line):
                repairs.append("skipped line")
                continue
            raise ValueError(f"line not of the form FIRST-LAST: LABEL ({line[:40]!r})")
        a, b, label = (int(m.group(1)), int(m.group(2)), m.group(3)) if m.group(1) else \
            (int(m.group(4)), int(m.group(4)), m.group(5))
        if b < a:
            raise ValueError(f"sentences {a}-{b} run backwards")
        if a > len(units):
            raise ValueError(f"sentence {a} beyond the last ({len(units)})")
        if b > len(units):
            b = len(units); repairs.append("cut beyond last")
        if b < nxt:
            repairs.append("dropped repeated piece"); continue
        if a < nxt:
            a = nxt; repairs.append("overlap")
        if a > nxt:
            prev = next((x for x in reversed(items) if x is not None), None)
            if a - nxt > MAX_GAP or prev is None:
                raise ValueError(f"sentences {a}-{b} do not continue from {nxt} (of {len(units)})")
            prev["b"] = a - 1; repairs.append("gap")
        label, changed = tidy_label(label)
        if changed:
            repairs.append("label")
        items.append({"a": a, "b": b, "label": label})
        nxt = b + 1
    if nxt != len(units) + 1:
        prev = next((x for x in reversed(items) if x is not None), None)
        if prev is None or len(units) + 1 - nxt > MAX_GAP:
            raise ValueError(f"sentences {nxt}-{len(units)} not covered")
        prev["b"] = len(units); repairs.append("tail")
    words = lambda x: sum(len(u.split()) for u in units[x["a"] - 1:x["b"]])   # noqa: E731
    while True:
        pieces = [k for k, x in enumerate(items) if x is not None]
        short = next((k for k in pieces[:-1] if words(items[k]) < MIN_WORDS), None)
        if short is None:
            break
        after = items[short + 1] if short + 1 < len(items) else None
        before = items[short - 1] if short > 0 else None
        x = items[short]
        if after is not None:
            after["a"] = x["a"]
        elif before is not None:
            before["b"] = x["b"]
        else:                                   # alone between <sync/>s: join the next piece, drop the <sync/>
            k = next(k for k in pieces if k > short)
            items[k]["a"] = x["a"]
            del items[short + 1:k]
        del items[short]
        repairs.append("short piece")
    out = [SYNC if x is None else f'<async topic="{x["label"]}">' + " ".join(units[x["a"] - 1:x["b"]]) + "</async>"
           for x in items]
    return "\n".join(out), repairs


def numbered(solution):
    return "\n".join(f"[{k + 1}] {u}" for k, u in enumerate(split_units(solution)))


def retry_messages(problem_text, solution, previous, reason):
    """One more try for a rejected annotation: the first prompt, the rejected answer and the reason."""
    return annotate_messages(problem_text, solution) + [
        {"role": "assistant", "content": str(previous or "").strip()},
        {"role": "user", "content": f"This answer was rejected: {reason}. Answer again in the same form, following "
                                    "rules 1-3 exactly (labels of 1 to 3 words, pieces of at least 5 words)."}]


_PIECE = re.compile(r"<async\s+topic\s*=\s*\"([^\"]*)\"\s*>(.*?)</async>|(<sync\s*/>)", re.S)
_ENTRY = re.compile(re.escape(PROMISE_OPEN) + re.escape(TOPIC_OPEN) + r"(.*?)" + re.escape(TOPIC_CLOSE)
                    + r"\s*(\d+)\s*" + re.escape(PROMISE_CLOSE), re.S)


def annotate_messages(problem_text, solution):
    """pd-annotate-v2 prompt (ANNOTATE_TEMPLATE is the v1 prompt, kept for the record)."""
    return [{"role": "user", "content": ANNOTATE_TEMPLATE_V2.format(problem=problem_text.strip(),
                                                                    last=len(split_units(solution)),
                                                                    sentences=numbered(solution))}]


def norm_space(text):
    return " ".join(str(text).split())


# ---------------------------------------------------------------- annotation: parse and validate
def parse_annotation(text):
    """Marked-up text -> [[{"topic", "text"}]] (iterations split at <sync/>; empty iterations dropped), or raise
    ValueError naming the problem."""
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
    iterations, current, pos = [], [], 0
    for m in _PIECE.finditer(text):
        if text[pos:m.start()].strip():
            raise ValueError("text outside <async> pieces")
        pos = m.end()
        if m.group(3):
            if current:
                iterations.append(current)
            current = []
            continue
        if "<async" in m.group(2) or "<sync" in m.group(2):
            raise ValueError("nested or unbalanced tags")
        current.append({"topic": m.group(1).strip(), "text": m.group(2).strip()})
    if text[pos:].strip():
        raise ValueError("text outside <async> pieces")
    if current:
        iterations.append(current)
    if not iterations:
        raise ValueError("no <async> piece")
    if text.count("<async") != text.count("</async>"):
        raise ValueError("unbalanced <async> tags")
    return iterations


def chunk_n(tokens, pad=0):
    """N (units of 10 slots) for a chunk of `tokens` text tokens plus `pad` fill slots."""
    return max(1, math.ceil((tokens + pad) / UNIT))


def validate(original, annotated, count_tokens):
    """(iterations or None, reason or None). Rules: the pieces joined equal the original text (whitespace-normalized:
    stripping the tags gives the original back), balanced tags, every character covered, >= 5 words per piece except
    the last piece, topic 1..3 words and not generic, chunk length N = ceil(tokens / 10) in 1..20 (computed here from
    the generator tokenizer, never taken from the annotator)."""
    try:
        iterations = parse_annotation(annotated)
    except ValueError as error:
        return None, f"malformed: {error}"
    pieces = [c for it in iterations for c in it]
    if norm_space(" ".join(c["text"] for c in pieces)) != norm_space(original):
        return None, "text changed (stripped tags differ from the original)"
    for k, c in enumerate(pieces):
        words = len(c["text"].split())
        if not c["text"]:
            return None, "empty piece"
        if words < MIN_WORDS and k != len(pieces) - 1:
            return None, f"piece with {words} words (< {MIN_WORDS})"
        tw = c["topic"].split()
        if not 1 <= len(tw) <= MAX_TOPIC_WORDS:
            return None, f"topic with {len(tw)} words"
        if GENERIC_TOPIC.match(c["topic"].strip()) or any(ch in c["topic"] for ch in "<>"):
            return None, f"generic or invalid topic {c['topic']!r}"
        c["tokens"] = int(count_tokens(c["text"]))
        c["n"] = chunk_n(c["tokens"])
        if c["n"] > MAX_N:
            return None, f"piece of {c['tokens']} tokens (> {MAX_N * UNIT})"
    return iterations, None


# ---------------------------------------------------------------- layout
def plan_text(entries, last):
    """entries = [(topic, n)] of one iteration."""
    return "".join(f"{PROMISE_OPEN}{TOPIC_OPEN}{t}{TOPIC_CLOSE}{n}{PROMISE_CLOSE}" for t, n in entries) + \
        (END if last else SYNC)


def parse_plan(text):
    """Plan text of one iteration (ending with <sync/> or <eos/>) -> ([(topic, n)], last) or None when malformed."""
    body = text.strip()
    if body.endswith(END):
        last, body = True, body[:-len(END)]
    elif body.endswith(SYNC):
        last, body = False, body[:-len(SYNC)]
    else:
        return None
    entries, pos = [], 0
    for m in _ENTRY.finditer(body):
        if body[pos:m.start()].strip():
            return None
        pos = m.end()
        n = int(m.group(2))
        if not 1 <= n <= MAX_N:
            return None
        entries.append((m.group(1).strip(), n))
    if body[pos:].strip():
        return None
    return entries, last


class Codec:
    """Token ids of the fixed tags under one tokenizer (encode: text -> ids without special tokens)."""

    def __init__(self, encode, fill_id, mask_id):
        self.encode = encode
        self.fill_id, self.mask_id = int(fill_id), int(mask_id)
        self.open, self.close = list(encode(ASYNC_OPEN)), list(encode(ASYNC_CLOSE))
        self.newline = list(encode("\n"))


def pad_draw(seed, pid, iteration, chunk):
    return random.Random(f"{seed}|pad|{pid}|{iteration}|{chunk}").randint(0, PAD_MAX)


def build_example(iterations, codec, *, seed, pid):
    """Response layout of one annotated solution: {"ids", "types", "iters", "chunks", "plan"} (lists over response
    positions; chunks = -1 outside content). Fill slots per chunk: a seeded draw of 0..10, then rounded up to the
    10-slot unit (N <= 20)."""
    ids, types, iters, chunks, plans = [], [], [], [], []
    for i, it in enumerate(iterations):
        bodies, entries = [], []
        for c, piece in enumerate(it):
            text_ids = list(codec.encode(piece["text"]))
            pad = min(pad_draw(seed, pid, i, c), MAX_N * UNIT - len(text_ids))
            n = chunk_n(len(text_ids), pad)
            if n > MAX_N:
                raise ValueError(f"chunk of {len(text_ids)} tokens")
            bodies.append(text_ids + [codec.fill_id] * (n * UNIT - len(text_ids)))
            entries.append((piece["topic"], n))
        plan = plan_text(entries, i == len(iterations) - 1)
        plans.append(plan)
        p = list(codec.encode(plan))
        ids += p
        types += [PLAN] * len(p)
        iters += [i] * len(p)
        chunks += [-1] * len(p)
        for c, body in enumerate(bodies):
            for part, kind in ((codec.open, TAG), (body, BODY), (codec.close, TAG)):
                ids += part
                types += [kind] * len(part)
                iters += [i] * len(part)
                chunks += [c] * len(part)
    return {"ids": ids, "types": types, "iters": iters, "chunks": chunks, "plan": plans}


def strip_text(iterations_text):
    """The solution text of [[chunk text]] (tags removed)."""
    return "\n".join(t.strip() for it in iterations_text for t in it if t.strip())


# ---------------------------------------------------------------- attention
def attention(types, iters, chunks, *, dense=True):
    """[B, L] token types, iteration and chunk indices -> bool [B, 1, L, L] (True = attend), rules in the module
    docstring. Prompt and NONE positions carry iteration -1 and chunk -1."""
    b, length = types.shape
    q = lambda x: x[:, :, None]   # noqa: E731
    k = lambda x: x[:, None, :]   # noqa: E731
    idx = torch.arange(length, device=types.device)
    causal = (idx[:, None] >= idx[None, :])[None]
    exists = k(types) != NONE
    q_content = (q(types) == TAG) | (q(types) == BODY)
    k_content = (k(types) == TAG) | (k(types) == BODY)
    same_iter = q(iters) == k(iters)
    k_prompt = k(types) == PROMPT
    content_keys = k_prompt | (k(iters) < q(iters)) | ((k(types) == PLAN) & same_iter) | \
        (k_content & same_iter & (True if dense else (q(chunks) == k(chunks))))
    allow = ((q(types) == PROMPT) & k_prompt) | ((q(types) == PLAN) & causal) | (q_content & content_keys)
    allow = (allow & exists) | torch.eye(length, dtype=torch.bool, device=types.device)[None]
    return allow[:, None]


def positions_of(types):
    """Position ids: consecutive over the existing (not NONE) positions, from 0 at the first prompt token."""
    real = types != NONE
    pos = real.long().cumsum(-1) - 1
    return pos.clamp_min(0).masked_fill(~real, 0)


def batch_examples(examples, pad_id, device=None):
    """examples = [{"prompt_ids", "target_ids", "types", "iters", "chunks"}] -> (ids, types, iters, chunks): prompts
    left-padded, responses right-padded (NONE)."""
    width = max(len(x["prompt_ids"]) for x in examples)
    resp = max(len(x["target_ids"]) for x in examples)
    rows = {k: [] for k in ("ids", "types", "iters", "chunks")}
    for x in examples:
        lp, lr = width - len(x["prompt_ids"]), resp - len(x["target_ids"])
        rows["ids"].append([pad_id] * lp + list(x["prompt_ids"]) + list(x["target_ids"]) + [pad_id] * lr)
        rows["types"].append([NONE] * lp + [PROMPT] * len(x["prompt_ids"]) + list(x["types"]) + [NONE] * lr)
        rows["iters"].append([-1] * (lp + len(x["prompt_ids"])) + list(x["iters"]) + [-1] * lr)
        rows["chunks"].append([-1] * (lp + len(x["prompt_ids"])) + list(x["chunks"]) + [-1] * lr)
    return tuple(torch.tensor(rows[k], device=device) for k in ("ids", "types", "iters", "chunks"))


# ---------------------------------------------------------------- loss (Eq. 10)
def planned_loss(hidden_fn, head, ids, types, t, masked, mask_id, *, attention_mask, position_ids, chunk=1024):
    """Per-sequence loss [B] (with gradients) and a record. masked: bool [B, L], only on BODY positions."""
    from torch.utils.checkpoint import checkpoint
    from .diffusion import _ce_chunk
    if (masked & (types != BODY)).any():
        raise ValueError("a position outside the chunk bodies is masked")
    x = ids.masked_fill(masked, mask_id)
    hidden = hidden_fn(x, attention_mask, position_ids)
    target = (types == PLAN) | masked
    rows, cols = target.nonzero(as_tuple=True)
    if (cols < 1).any():
        raise ValueError("a target position has no preceding position")
    h = hidden[rows, cols - 1]
    targets = ids[rows, cols]
    parts = []
    for s in range(0, h.shape[0], chunk):
        if torch.is_grad_enabled():
            parts.append(checkpoint(_ce_chunk, h[s:s + chunk], head.weight, head.bias, targets[s:s + chunk],
                                    use_reentrant=False))
        else:
            parts.append(_ce_chunk(h[s:s + chunk], head.weight, head.bias, targets[s:s + chunk]))
    ce = torch.cat(parts) if parts else h.new_zeros(0)
    is_body = masked[rows, cols]
    weight = torch.where(is_body, 1. / t[rows].to(ce), torch.ones_like(ce))
    length = (types >= PLAN).sum(1).to(ce)
    per_seq = torch.zeros(ids.shape[0], device=ce.device, dtype=ce.dtype).index_add(0, rows, ce * weight) / length
    plan_ce = ce[~is_body]
    body_ce = ce[is_body]
    record = {"plan_tokens": int((~is_body).sum()), "masked": int(is_body.sum()),
              "plan_ce": float(plan_ce.detach().mean()) if plan_ce.numel() else None,
              "body_ce": float(body_ce.detach().mean()) if body_ce.numel() else None}
    return per_seq, record


# ---------------------------------------------------------------- sampler (Algorithm 1)
def draw(h, head, *, temperature, top_p, forbid, neg_entropy=False, chunk=1024):
    """(confidence, token) for hidden rows h [N, H] (float64 draws, chunked over rows; `forbid` never drawn)."""
    from .dream_compat import float64_sample_tokens
    confs, toks = [], []
    for s in range(0, h.shape[0], chunk):
        logits = head(h[s:s + chunk]).float()
        logits[:, forbid] = -float("inf")
        c, t = float64_sample_tokens(logits, temperature=temperature, top_p=top_p, neg_entropy=neg_entropy)
        confs.append(c.float())
        toks.append(t)
    if not toks:
        return h.new_zeros(0), torch.zeros(0, dtype=torch.long, device=h.device)
    return torch.cat(confs), torch.cat(toks)


class Row:
    def __init__(self, width, max_new):
        self.width, self.max_new = width, max_new
        self.cur = 0              # response tokens written
        self.iteration = 0
        self.mode = "plan"
        self.plan_start = 0       # response index where the current plan began
        self.plan_ids = []
        self.chunks = []          # [(body start, body end)] response indices of the current iteration
        self.texts = []           # [[chunk body ids]] per iteration (after denoising)
        self.plans = []
        self.last = False
        self.finished = False
        self.reason = None


class PlannedSampler:
    """sample(prompts, seeds, ...) for a Dream-like runtime (hidden(x, attention, positions), model output
    embeddings, encode, decode, mask_id, fill_id, stop_ids, pad_id). plan_draw(row index, logits row) may replace the
    plan token draw (tests)."""

    def __init__(self, runtime, *, plan_draw=None):
        self.rt = runtime
        self.codec = Codec(runtime.encode, runtime.fill_id, runtime.mask_id)
        self.plan_draw = plan_draw
        self.on_batch = None

    @torch.no_grad()
    def sample(self, prompts, seeds, *, max_new, plan_temperature, content_temperature, top_p=0.95, dense=True,
               plan_tokens=256, batch_seqs=32):
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        s = 0
        while s < len(order):
            size = min(batch_seqs, len(order) - s)
            cap = getattr(self.rt, "rows_cap", None)
            if cap is not None and size > 1:
                size = max(1, min(size, cap(len(prompts[order[s + size - 1]]), max_new, size)))
            index = order[s:s + size]
            torch.manual_seed(int(seeds[index[0]]) % (2 ** 63))
            res = self._batch([prompts[i] for i in index], max_new=max_new, plan_temperature=plan_temperature,
                              content_temperature=content_temperature, top_p=top_p, dense=dense,
                              plan_tokens=plan_tokens)
            for k, i in enumerate(index):
                out[i] = res[k]
            s += size
            if self.on_batch is not None:
                self.on_batch(s, len(order))
        return out

    def _batch(self, prompts, *, max_new, plan_temperature, content_temperature, top_p, dense, plan_tokens):
        rt, codec = self.rt, self.codec
        model = rt.model
        model.eval()
        head = model.get_output_embeddings()
        device = rt.device
        b = len(prompts)
        width = max(map(len, prompts))
        length = width + max_new
        ids = torch.full((b, length), int(rt.pad_id), dtype=torch.long, device=device)
        types = torch.full((b, length), NONE, dtype=torch.long, device=device)
        iters = torch.full((b, length), -1, dtype=torch.long, device=device)
        chunks = torch.full((b, length), -1, dtype=torch.long, device=device)
        for r, p in enumerate(prompts):
            ids[r, width - len(p):width] = torch.tensor(p, device=device)
            types[r, width - len(p):width] = PROMPT
        rows = [Row(width, max_new) for _ in prompts]
        forbid = [codec.mask_id]
        stops = set(rt.stop_ids)
        steps = 0
        limit = 4 * max_new + 16
        while not all(x.finished or x.mode == "done" for x in rows) and steps < limit:
            steps += 1
            hidden = rt.hidden(ids, attention(types, iters, chunks, dense=dense), positions_of(types))
            # rows that enter diffusion during this step's plan are denoised from the next forward on (their scaffold
            # was not in this forward)
            body_rows = [r for r, x in enumerate(rows) if x.mode == "denoise"]
            # AR mode: the next token from the last written position
            plan_rows = [r for r, x in enumerate(rows) if x.mode == "plan"]
            if plan_rows:
                last = torch.tensor([width + rows[r].cur - 1 for r in plan_rows], device=device)
                h = hidden[torch.tensor(plan_rows, device=device), last]
                if self.plan_draw is not None:
                    toks = [int(self.plan_draw(r, rows[r])) for r in plan_rows]
                else:
                    _, t = draw(h, head, temperature=plan_temperature, top_p=top_p, forbid=forbid)
                    toks = t.tolist()
                for r, tok in zip(plan_rows, toks):
                    self._plan_token(r, rows[r], tok, ids, types, iters, chunks, stops, plan_tokens)
            # diffusion mode: one slot per unfinished chunk, highest negative entropy first
            if body_rows:
                picks = []
                for r in body_rows:
                    x = rows[r]
                    for (a, z) in x.chunks:
                        span = ids[r, width + a:width + z]
                        left = (span == codec.mask_id).nonzero(as_tuple=True)[0]
                        if left.numel():
                            picks.append((r, a, (width + a + left).tolist()))
                if picks:
                    flat_r = [r for r, _, pos in picks for _ in pos]
                    flat_p = [q for _, _, pos in picks for q in pos]
                    h = hidden[torch.tensor(flat_r, device=device), torch.tensor(flat_p, device=device) - 1]
                    conf, tok = draw(h, head, temperature=content_temperature, top_p=top_p, forbid=forbid,
                                     neg_entropy=True)
                    k = 0
                    for r, _, pos in picks:
                        c = conf[k:k + len(pos)]
                        j = int(c.argmax())
                        ids[r, pos[j]] = tok[k + j]
                        k += len(pos)
                for r in body_rows:
                    x = rows[r]
                    if all(not bool((ids[r, width + a:width + z] == codec.mask_id).any()) for a, z in x.chunks):
                        x.texts.append([ids[r, width + a:width + z].tolist() for a, z in x.chunks])
                        if x.last:
                            x.mode, x.finished = "done", True
                        else:
                            x.mode, x.iteration, x.plan_start, x.plan_ids, x.chunks = "plan", x.iteration + 1, x.cur, [], []
        out = []
        for r, x in enumerate(rows):
            bodies = [[t for t in body if t != codec.fill_id and t not in stops and t != codec.mask_id]
                      for it in x.texts for body in it]
            joined = []
            for body in bodies:
                if not body:
                    continue
                if joined:
                    joined += codec.newline
                joined += body
            out.append({"response_ids": joined, "finished": bool(x.finished), "plan": x.plans,
                        "tagged_ids": ids[r, width:width + x.cur].tolist(),
                        "types": types[r, width:width + x.cur].tolist(), "reason": x.reason,
                        "chunks": sum(len(it) for it in x.texts), "iterations": len(x.texts)})
        return out

    def _stop(self, x, reason):
        x.mode, x.finished, x.reason = "done", False, reason

    def _plan_token(self, r, x, tok, ids, types, iters, chunks, stops, plan_tokens):
        codec = self.codec
        w = x.width
        if x.cur >= x.max_new:
            return self._stop(x, "length")
        end = tok in stops
        if not end:
            ids[r, w + x.cur] = tok
            types[r, w + x.cur] = PLAN
            iters[r, w + x.cur] = x.iteration
            x.cur += 1
            x.plan_ids.append(tok)
        text = self.rt.decode(x.plan_ids) if not end else self.rt.decode(x.plan_ids).rstrip() + END
        if not (text.rstrip().endswith(SYNC) or text.rstrip().endswith(END)):
            if len(x.plan_ids) >= plan_tokens:
                return self._stop(x, "plan too long")
            return None
        x.plans.append(text)
        parsed = parse_plan(text)
        if parsed is None:
            return self._stop(x, "plan does not parse")
        entries, last = parsed
        if not entries:
            if last:
                x.mode, x.finished = "done", True
                return None
            return self._stop(x, "empty plan")
        need = sum(len(codec.open) + UNIT * n + len(codec.close) for _, n in entries)
        if x.cur + need > x.max_new:
            return self._stop(x, "length")
        x.chunks, x.last = [], last
        for c, (_, n) in enumerate(entries):
            for part, kind in ((codec.open, TAG), ([codec.mask_id] * (UNIT * n), BODY), (codec.close, TAG)):
                a = x.cur
                ids[r, w + a:w + a + len(part)] = torch.tensor(part, device=ids.device)
                types[r, w + a:w + a + len(part)] = kind
                iters[r, w + a:w + a + len(part)] = x.iteration
                chunks[r, w + a:w + a + len(part)] = c
                if kind == BODY:
                    x.chunks.append((a, a + len(part)))
                x.cur += len(part)
        x.mode = "denoise"
        return None
