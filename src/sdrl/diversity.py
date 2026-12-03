"""Selection of mutually different correct solutions, and the diversity measures.

Selection (design §방법 3, fixed before generation; configs/main.json "selection"):
  1. verified samples of a problem (scoring.verified: correct, finished, in the task's format);
  2. exact duplicates removed (whitespace- and case-normalized text), and samples equal to the reference removed;
  3. the problem is eligible when ALL THREE sources (diffusion = Dream, ar = AR at T 1.0, ar-div = AR') have at
     least k such samples (design v0.2.0 intersection; measure.select intersects every source it is given);
  4. greedy max-min selection with the word n-gram Jaccard distance: start from S = {reference}; repeatedly add the
     candidate whose smallest distance to S is largest (ties: lower sample index) until k are chosen.
H3 measures (v0.1.1: not the selection distance):
  embedding  mean pairwise cosine distance 1 - cos(e_a, e_b) of the correct samples of a problem, e = mean-pooled,
             L2-normalized last hidden state of sentence-transformers/all-MiniLM-L6-v2 (the model's own pooling),
             computed with transformers (no sentence-transformers package needed);
  equations  number of distinct equation sets among the correct samples of a problem (paper §4.3): the
             arithmetic expressions with their results ("lhs = rhs" in the text and inside LaTeX math spans), with
             numbers and operator order normalized (commutative operands sorted); rule in the equations section.
  Both are averaged over test problems with at least two correct samples. The n-gram distance (mean pairwise and
  the count left after removing samples within `near_duplicate` of a kept one) is reported as auxiliary only.
"""
from __future__ import annotations

from itertools import combinations
import re

WORD_RE = re.compile(r"\w+|[^\w\s]")


def norm_text(text):
    return " ".join(str(text).lower().split())


def ngrams(text, n=3):
    tokens = WORD_RE.findall(str(text).lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_distance(a, b):
    if not a and not b:
        return 0.
    return 1. - len(a & b) / len(a | b)


def dedupe(texts, reference=None):
    """Indices of the first occurrence of each normalized text, without texts equal to the reference."""
    seen = {norm_text(reference)} if reference is not None else set()
    out = []
    for i, t in enumerate(texts):
        key = norm_text(t)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def greedy_select(candidates, anchors, k, n=3):
    """candidates: [text]; anchors: [text] (the reference). Returns (chosen candidate indices in order of choice,
    the min distance of each choice to the set before it)."""
    sets = [ngrams(t, n) for t in candidates]
    chosen_sets = [ngrams(t, n) for t in anchors]
    left = list(range(len(candidates)))
    mins = [min((jaccard_distance(sets[i], s) for s in chosen_sets), default=1.) for i in left]
    best = {i: m for i, m in zip(left, mins)}
    chosen, gaps = [], []
    while left and len(chosen) < k:
        i = max(left, key=lambda j: (best[j], -j))
        chosen.append(i)
        gaps.append(best[i])
        left.remove(i)
        for j in left:
            best[j] = min(best[j], jaccard_distance(sets[j], sets[i]))
    return chosen, gaps


def mean_pairwise(texts, n=3):
    sets = [ngrams(t, n) for t in texts]
    pairs = [jaccard_distance(a, b) for a, b in combinations(sets, 2)]
    return sum(pairs) / len(pairs) if pairs else None


def distinct_count(texts, threshold, n=3):
    """Leader clustering in the given order: a text is kept when its distance to every kept text is >= threshold."""
    kept = []
    for t in texts:
        s = ngrams(t, n)
        if all(jaccard_distance(s, k) >= threshold for k in kept):
            kept.append(s)
    return len(kept)


# ---------------------------------------------------------------- equations
# An equation of a solution = an arithmetic expression with its result ("lhs = rhs", at least one operator).
# Normalization: thousands commas and spaces removed, "×" "x" "\cdot" "\times" -> "*", "÷" -> "/",
# \frac{a}{b} -> (a)/(b), numbers written as their exact value (3.50 -> 7/2 is kept as 3.5, 4.0 -> 4), operands of
# + and * sorted (a - b is a + (-b), a / b is a * (1/b) for the ordering), sides ordered so a lone number is on the
# right (else lexicographically). Two correct solutions are distinct when their sets of equations differ.
ARITH = r"[\d\s\+\-\*/x×÷\^\(\)\.,]"
EQUATION_RE = re.compile(r"(" + ARITH + r"*\d" + ARITH + r"*)=(\s*" + ARITH + r"*\d" + ARITH + r"*)")
MATH_SPAN_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[A-Za-z]+|[\+\-\*/\^\(\)]")


def _number(text):
    from fractions import Fraction
    value = Fraction(text)
    if value.denominator == 1:
        return str(value.numerator)
    return format(float(value), ".10g")


class _Parser:
    def __init__(self, tokens):
        self.t, self.k = tokens, 0

    def peek(self):
        return self.t[self.k] if self.k < len(self.t) else None

    def take(self):
        self.k += 1
        return self.t[self.k - 1]

    def expr(self):      # sum of signed terms, sorted
        terms = [("+", self.term())]
        while self.peek() in ("+", "-"):
            op = self.take()
            terms.append((op, self.term()))
        if len(terms) == 1:
            return terms[0][1]
        parts = sorted((t if op == "+" else f"-{t}") for op, t in terms)
        return "+".join(parts).replace("+-", "-")

    def term(self):      # product of factors, sorted (division as reciprocal factor)
        factors = [("*", self.power())]
        while self.peek() in ("*", "/") or (self.peek() not in (None, "+", "-", ")", "^") and self.peek() != "="):
            op = self.take() if self.peek() in ("*", "/") else "*"   # implicit product (2(x+1), 3x)
            factors.append((op, self.power()))
        if len(factors) == 1:
            return factors[0][1]
        parts = sorted((f if op == "*" else f"/{f}") for op, f in factors)
        mul = [p for p in parts if not p.startswith("/")]
        div = [p for p in parts if p.startswith("/")]
        return "*".join(mul or ["1"]) + "".join(div)

    def power(self):
        base = self.atom()
        if self.peek() == "^":
            self.take()
            return f"{base}^{self.atom()}"
        return base

    def atom(self):
        tok = self.take() if self.peek() is not None else None
        if tok is None:
            raise ValueError("unexpected end")
        if tok == "(":
            inner = self.expr()
            if self.peek() != ")":
                raise ValueError("unclosed parenthesis")
            self.take()
            return f"({inner})" if any(c in inner for c in "+-*/") else inner
        if tok == "-":
            return f"-{self.atom()}"
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            return _number(tok)
        if re.fullmatch(r"[A-Za-z]+", tok):
            return tok
        raise ValueError(f"unexpected {tok}")


def _prepare(text):
    s = text
    while "\\frac{" in s:
        k = s.index("\\frac{")
        from .scoring import braced
        num = braced(s, k + 5)
        if num is None:
            break
        rest = k + 5 + len(num) + 2
        den = braced(s, rest) if rest < len(s) and s[rest] == "{" else None
        if den is None:
            break
        s = s[:k] + f"(({num})/({den}))" + s[rest + len(den) + 2:]
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("×", "*").replace("÷", "/").replace("{", "(").replace("}", ")").replace("\\", "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"(?<=[\d\)\s])x(?=[\s\d\(])", "*", s)      # "3 x 4" is a product
    return s.strip(" .,")


def _balanced(text):
    depth = 0
    for c in text:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return False
    return depth == 0


def canonical_expression(text):
    tokens = TOKEN_RE.findall(_prepare(text))
    if not tokens:
        return ""
    try:
        parser = _Parser(tokens)
        out = parser.expr()
        if parser.k != len(tokens):
            raise ValueError("trailing tokens")
        while out.startswith("(") and out.endswith(")") and _balanced(out[1:-1]):
            out = out[1:-1]
        return out
    except (ValueError, ZeroDivisionError, IndexError):
        return "".join(tokens)


def _equation(lhs, rhs):
    a, b = canonical_expression(lhs), canonical_expression(rhs)
    if not a or not b or not re.search(r"[\+\-\*/\^]", a + b) or not re.search(r"\d", a + b):
        return None
    lone = lambda e: re.fullmatch(r"-?[\d.]+", e) is not None   # noqa: E731
    if lone(a) and not lone(b):
        a, b = b, a
    elif lone(a) == lone(b) and b < a:
        a, b = b, a
    return f"{a}={b}"


def equations(text):
    """Frozen set of normalized equations of a solution (see above)."""
    out = set()
    for m in EQUATION_RE.finditer(text):
        e = _equation(m.group(1), m.group(2))
        if e:
            out.add(e)
    for m in MATH_SPAN_RE.finditer(text):
        body = next(g for g in m.groups() if g is not None)
        parts = body.split("=")
        for a, b in zip(parts, parts[1:]):
            e = _equation(a, b)
            if e:
                out.add(e)
    return frozenset(out)


def distinct_equation_sets(texts):
    return len({equations(t) for t in texts})


# ---------------------------------------------------------------- embeddings
class Embedder:
    """Mean-pooled, normalized sentence embeddings with a sentence-transformers checkpoint loaded by transformers."""

    def __init__(self, name, *, device="cpu", revision=None, local_files_only=True, max_length=256, batch=64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(name, revision=revision, local_files_only=local_files_only)
        self.model.to(device).eval()
        self.name, self.device, self.max_length, self.batch = name, device, max_length, batch

    def encode(self, texts):
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), self.batch):
                enc = self.tokenizer(list(texts[s:s + self.batch]), padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
                out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
        return torch.cat(out) if out else torch.zeros(0, 1)


def mean_cosine_distance(vectors):
    """Mean of 1 - cos over all pairs of rows (rows already L2-normalized); None for fewer than 2 rows."""
    n = len(vectors)
    if n < 2:
        return None
    sim = vectors @ vectors.T
    total = (sim.sum() - sim.diagonal().sum()) / (n * (n - 1))
    return float(1. - total)


def problem_diversity(correct_texts, *, embeddings=None, n=3, near_duplicate=0.1):
    """Diversity record of the correct samples of one problem (None fields when fewer than 2)."""
    out = {"correct": len(correct_texts), "equation_sets": None, "embedding_distance": None, "ngram_distance": None,
           "ngram_distinct": None}
    if len(correct_texts) < 2:
        return out
    out["equation_sets"] = distinct_equation_sets(correct_texts)
    out["ngram_distance"] = mean_pairwise(correct_texts, n)
    out["ngram_distinct"] = distinct_count(correct_texts, near_duplicate, n)
    if embeddings is not None:
        out["embedding_distance"] = mean_cosine_distance(embeddings)
    return out
