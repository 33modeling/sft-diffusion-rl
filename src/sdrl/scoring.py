"""Answer checking for GSM8K and MATH (math part copied from opdgrid.tasks.mc_scoring, Hendrycks is_equiv with the
opdgrid additions: \\text{} unwrapping, trailing period, numeric equality of number-like strings; no sympy).

The answer rule of this study (one rule for rewards, verification of generated solutions and pass@k):
  answer   the later in the text of (a) the rest of the last line holding "####" and (b) the content of the last
           \\boxed{...}. Training data for GSM8K ends with "#### <number>", for MATH with \\boxed{...}, so a model
           trained on either task can be scored on both evaluation sets.
  correct  GSM8K (and any gold that is a plain number): the first number of the answer equals the gold value
           (tolerance 1e-4; "$", "%" and thousands commas ignored). MATH: is_equiv(answer, gold).
  lenient  (recorded only) the same, falling back to the last math span or number when neither marker exists.
A generated solution is verified when it is correct, ended with EOS inside the length cap, and carries the marker
of its task ("####" line for gsm8k, \\boxed{} for math), so selected solutions keep the format of the references.
"""
from __future__ import annotations

from fractions import Fraction
import re
import unicodedata

TOLERANCE = Fraction(1, 10000)
MARKER = "####"

# ================================================================ math: answer extraction

NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|[-+]?\.\d+")
MATH_SPAN_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
FINAL_PREFIX_RE = re.compile(r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]?\s*", re.I)


def marker_line(text):
    """The rest of the line after the last "####" (NFKC), or None."""
    norm = unicodedata.normalize("NFKC", text)
    position = norm.rfind(MARKER)
    if position < 0:
        return None
    return norm[position + len(MARKER):].split("\n", 1)[0].strip()


def has_marker_line(text):
    return any(line.lstrip().startswith(MARKER) for line in unicodedata.normalize("NFKC", text).splitlines())


def braced(text, start):
    """Content of the {...} group opening at text[start] == "{", or None when it is not closed."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:k]
    return None


def boxed_spans(text):
    """[(start, end, content)] of every \\boxed{...} / \\fbox{...} (and "\\boxed 5")."""
    out = []
    for match in re.finditer(r"\\(?:boxed|fbox)\s*", text):
        k = match.end()
        if k < len(text) and text[k] == "{":
            content = braced(text, k)
            if content is not None:
                out.append((match.start(), k + len(content) + 2, content))
        elif match.group().startswith("\\boxed") and k < len(text):
            word = re.match(r"[^\s$]+", text[k:])
            if word:
                out.append((match.start(), k + word.end(), word.group()))
    return out


def last_boxed(text):
    spans = boxed_spans(text)
    return spans[-1][2] if spans else None


def has_boxed(text):
    return bool(boxed_spans(text))


def last_expression(text):
    """The later of the last math span and the last number in the text."""
    span = None
    for match in MATH_SPAN_RE.finditer(text):
        content = next(g for g in match.groups() if g is not None)
        span = (match.start(), content)
    number = None
    for match in NUMBER_RE.finditer(text):
        number = (match.start(), match.group())
    candidates = [c for c in (span, number) if c is not None]
    return max(candidates)[1] if candidates else None


def clean_answer(answer):
    """Line or box content -> answer string: "$" delimiters, a trailing period, "The final answer is" and a sole
    \\boxed{} around the whole answer are removed."""
    if answer is None:
        return None
    a = answer.strip()
    a = FINAL_PREFIX_RE.sub("", a)
    a = a.strip().rstrip(".").strip()
    if a.startswith("$") and a.endswith("$") and len(a) >= 2:
        a = a.strip("$").strip()
    a = re.sub(r"^\\\(|\\\)$", "", a).strip()
    spans = boxed_spans(a)
    if len(spans) == 1 and spans[0][0] == 0 and spans[0][1] == len(a):
        a = spans[0][2].strip()
    return a.rstrip(".").strip()


# ================================================================ math: equivalence

def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if substr[:1] == "{":
            new_str += substr
            continue
        if len(substr) < 2:
            return string
        a, b = substr[0], substr[1]
        if b != "{":
            new_str += "{" + a + "}{" + b + "}" + substr[2:]
        else:
            new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a, b = int(a), int(b)
    except ValueError:
        return string
    return "\\frac{" + str(a) + "}{" + str(b) + "}" if string == f"{a}/{b}" else string


# Unit tails (fix before any run, 2026-12-03): Hendrycks' _remove_right_units cut everything after "\\text{ ", so
# "5 \\text{ and } 6" became "5"; the number-with-unit rule took any letters after a number, so "2i", "2 i", "2n" and
# "5x" counted as 2 or 5. A tail now counts as a unit only when every word of it is a unit-like word: inside
# \\text{}, \\mbox{}, \\mathrm{} (any letters word), or as plain text (a known unit, or a word of >= 3 letters); a
# word in UNIT_STOP (connectives, the imaginary unit i, Euler's e, pi, operators) never counts, and a plain tail of
# one or two letters that is not a known unit (a variable: "n", "x", "xy") never counts.
UNIT_STOP = {"and", "or", "to", "of", "i", "e", "pi", "sqrt", "cdot", "times", "plus", "minus", "over", "dfrac",
             "frac", "tfrac", "ldots", "dots", "cdots"}
SHORT_UNITS = {"cm", "mm", "km", "kg", "mg", "lb", "lbs", "oz", "ft", "yd", "mi", "mph", "hr", "hrs", "ml", "sq", "m2",
               "am", "pm"}
UNIT_WORDS_RE = re.compile(r"[A-Za-z][A-Za-z .]*")
TEXT_UNIT_RE = re.compile(r"\\(?:text|textbf|mbox|mathrm)\s*\{([^{}]*)\}(?:\^\{?[23]\}?)?")


def unit_words_ok(words, *, plain):
    words = [w for w in words.replace(".", " ").split() if w]
    if not words:
        return False
    for w in words:
        low = w.lower()
        if low in UNIT_STOP:
            return False
        if plain and len(w) < 3 and low not in SHORT_UNITS:
            return False
    return True


def unit_tail(tail):
    """True when `tail` (the text after a number) is a unit: \\text{cm}, \\mbox{ inches}^2, "dollars", "cm"."""
    t = tail.strip().rstrip(".").strip()
    if not t:
        return True
    m = TEXT_UNIT_RE.fullmatch(t)
    if m:
        return bool(UNIT_WORDS_RE.fullmatch(m.group(1).strip())) and unit_words_ok(m.group(1), plain=False)
    t = re.sub(r"\^\{?[23]\}?$", "", t)
    return bool(UNIT_WORDS_RE.fullmatch(t)) and unit_words_ok(t, plain=True)


def _remove_right_units(string):
    """Hendrycks' rule ("<value>\\text{ <unit>}" -> "<value>"), only when the text group is a unit (unit_tail)."""
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2 and unit_tail("\\text{ " + splits[1]):
            return splits[0]
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[:1] not in ("{", ""):
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def _unwrap_text(string):
    out = string
    for command in ("\\text", "\\textbf", "\\mathrm", "\\mbox"):
        while True:
            k = out.find(command + "{")
            if k < 0:
                break
            content = braced(out, k + len(command))
            if content is None:
                break
            out = out[:k] + content + out[k + len(command) + len(content) + 2:]
    return out


def strip_string(string):
    """Hendrycks MATH strip_string, with the \\text{} unwrapping added after the unit removal."""
    string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = _unwrap_text(string)
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    return _fix_a_slash_b(string)


FRAC_RE = re.compile(r"^([-+]?)\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}$")
PLAIN_RE = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?$")


def as_value(string):
    """Fraction for a numeric string (after strip_string), else None."""
    s = string.strip().rstrip(".")
    match = FRAC_RE.match(s)
    if match:
        sign, num, den = match.groups()
        if int(den) == 0:
            return None
        value = Fraction(int(num), int(den))
        return -value if sign == "-" else value
    if s and PLAIN_RE.match(s) and any(ch.isdigit() for ch in s):
        try:
            return Fraction(s.replace(",", ""))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def is_equiv(answer, gold):
    if answer is None or gold is None:
        return False
    a, g = strip_string(answer.strip().rstrip(".")), strip_string(gold.strip().rstrip("."))
    if a == g:
        return True
    va, vg = as_value(a), as_value(g)
    return va is not None and va == vg


def gsm8k_value(text):
    """The first number in an answer string (English record: "$", "%" and thousands commas ignored)."""
    if text is None:
        return None
    s = unicodedata.normalize("NFKC", text).replace("$", "").replace("%", "")
    match = NUMBER_RE.search(s)
    if not match:
        return None
    raw = match.group().replace(",", "")
    try:
        if "/" in raw:
            num, den = raw.split("/")
            return Fraction(int(num), int(den)) if int(den) else None
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None


def parse_gold(gold):
    return Fraction(str(gold).strip().replace(",", ""))


def canonical_number(value):
    """ASCII form used in rewritten gsm8k answer lines: integers without separators, otherwise a plain decimal."""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


# ================================================================ the study's rule

def final_answer(text):
    """(answer string, source) by the rule in the module docstring; (None, "none") when neither marker exists."""
    norm = unicodedata.normalize("NFKC", text)
    m = norm.rfind(MARKER)
    spans = boxed_spans(norm)
    b = spans[-1][0] if spans else -1
    if m < 0 and b < 0:
        return None, "none"
    if m > b:
        line = norm[m + len(MARKER):].split("\n", 1)[0].strip()
        inner = last_boxed(line)
        return (inner if inner is not None else line), "marker"
    return spans[-1][2], "boxed"


def numeric_gold(gold):
    try:
        parse_gold(gold)
        return True
    except (ValueError, ZeroDivisionError):
        return False


UNIT_NUMBER_RE = re.compile(r"^\$?\s*(" + NUMBER_RE.pattern + r")(.*)$", re.S)


def answer_value(answer):
    """Fraction of an answer that is a number ("18", "$1,000", "0.5", "\\frac{1}{2}", "18 dollars", "5\\text{ cm}"),
    else None. "2\\sqrt{3}", "2i", "5x" and "5 \\text{ and } 6" are not numbers (unit_tail)."""
    if answer is None:
        return None
    a = clean_answer(unicodedata.normalize("NFKC", answer)).replace("\\$", "$").replace("\\%", "").replace("%", "")
    value = as_value(strip_string(a)) if a else None
    if value is not None:
        return value
    match = UNIT_NUMBER_RE.match(a.strip())
    if match and unit_tail(match.group(2)):
        return gsm8k_value(match.group(1))
    return None


def answer_equal(answer, gold):
    if answer is None:
        return False
    if numeric_gold(gold):
        value = answer_value(answer)
        if value is not None:
            return abs(value - parse_gold(gold)) <= TOLERANCE
    return is_equiv(clean_answer(answer), str(gold))


def score(text, gold):
    """{"correct", "lenient", "answer", "source"} of one response."""
    answer, source = final_answer(text)
    correct = answer_equal(answer, gold)
    lenient = correct
    if answer is None:
        expression = last_expression(unicodedata.normalize("NFKC", text))
        lenient = answer_equal(expression, gold)
    return {"correct": int(correct), "lenient": int(lenient), "answer": answer, "source": source}


def has_task_marker(text, task):
    if task == "gsm8k":
        return any(line.lstrip().startswith(MARKER) for line in unicodedata.normalize("NFKC", text).splitlines())
    return has_boxed(text)


def verified(text, gold, task, *, finished=True):
    """A generated solution kept for SFT: correct, finished (EOS inside the cap) and in the task's format."""
    return bool(finished) and has_task_marker(text, task) and bool(score(text, gold)["correct"])


def verified_body(body, gold, task):
    """Answer-conditioned infilling (Dream, pilot gate fallback): the suffix that states the gold answer was fixed by
    the sampler, so the sample counts as verified only when its own body reaches the gold answer: the answer rule on
    the body, or (lenient) its last math span or number. The body must be non-empty and carry no answer line that
    contradicts the gold (a wrong "####" / \\boxed{} in the body fails)."""
    body = str(body or "")
    if len(body.strip()) < 10:
        return False
    s = score(body, gold)
    if s["answer"] is not None:
        return bool(s["correct"])
    return bool(s["lenient"])
