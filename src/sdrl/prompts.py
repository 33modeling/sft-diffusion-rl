"""Prompt texts (fixed before any run; printed by `python -m sdrl prompts`).

Student (base models, no chat template):  "Question: <question>\nAnswer:\n"  then the solution, then the
tokenizer's EOS. Generators (instruct models, their chat template, default system prompt): one user message,
"<question>\n\n<instruction>", the instruction depending on the task. Both generators get the same messages.

AR "different method" prompting (design v0.2.0, C' candidate in the generator pilot): sequential. Sample j of a
problem is generated after samples 0..j-1 of the same problem; its user message is the plain generator message plus
the most recent `window` earlier samples (all of them, correct or not: the answer is never used to choose them) and
the instruction to use a different method. Sample 0 has no earlier samples and gets the plain message. Choice made
for v0.2.0 instead of a fixed instruction without context, because "different from the previous solutions" has no
meaning without the previous solutions; the window (3) keeps prompt + 3 x 512 + 512 tokens inside 4,096.

Dream answer-conditioned infilling (pilot gate fallback): the generation region of `length` tokens ends with a fixed
suffix stating the gold answer and the end token; only the positions before it are masked and denoised. The task's
answer line is in the suffix, so a sample is verified on its body (scoring.verified_body).

AR strategy prompting (sft-diffusion-v0.4, docs/DESIGN-v0.4.md, registered 2026-12-15 before any v0.4 run): sample j
of a problem gets the plain generator message plus one approach from a fixed list of eight, STRATEGIES[j mod 8], so
16 samples use each approach twice. The list was written before any run, for MATH-style problems, after the
strategy-conditioned data of arXiv 2605.08472 (Polya heuristics) and 2609.32482 (strategy-tagged SFT). The approach
is a request, not a check: a sample that ignores it is kept and judged like any other.

LLM judge (Qwen3-14B, thinking off): one user message with the problem and two correct solutions; the judgment is the
next-token comparison of "A" (same approach) and "B" (different approaches) after the assistant prefix.
"""
from __future__ import annotations

STUDENT_TEMPLATE = "Question: {question}\nAnswer:\n"
INSTRUCTIONS = {
    "gsm8k": "Solve the problem step by step. End with a final line of the form \"#### <number>\".",
    "math": "Solve the problem step by step. Put the final answer in \\boxed{}.",
}
DIFFERENT_INTRO = "Here are earlier solutions to this problem:"
DIFFERENT_INSTRUCTION = ("Write a new solution that uses a different method from every earlier solution above (a "
                         "different strategy or key idea, not only different wording).")
INFILL_SUFFIX = {
    "gsm8k": "\n#### {answer}",
    "math": "\n\nTherefore, the final answer is $\\boxed{{{answer}}}$.",
}
STRATEGIES = (
    "Set up equations or expressions for the unknown quantities and solve them algebraically.",
    "Work backwards from what is asked, or from the form the answer must take.",
    "Split the problem into cases and handle each case separately.",
    "Try small cases or concrete values, find the pattern, and then justify it.",
    "Draw a geometric picture or place the problem in coordinates.",
    "Use a substitution or change of variables that makes the problem simpler.",
    "Count or compute the complement of what is asked and subtract it.",
    "Use symmetry, an invariant, or a known identity or theorem that applies directly.",
)
STRATEGY_INSTRUCTION = "Use this approach: {strategy}"
JUDGE_TEMPLATE = (
    "Below are a math problem and two correct solutions to it. Decide whether the two solutions use the same "
    "approach: the same underlying strategy or key idea. Ignore differences in wording, notation, level of detail, "
    "order of presentation and arithmetic.\n\n"
    "Problem:\n{problem}\n\nSolution 1:\n{first}\n\nSolution 2:\n{second}\n\n"
    "Answer with one letter: A if the two solutions use the same approach, B if they use different approaches.")
JUDGE_SAME, JUDGE_DIFFERENT = "A", "B"


def student_text(problem):
    return STUDENT_TEMPLATE.format(question=problem["question"])


def generator_messages(problem, task, earlier=None, strategy=None):
    text = f"{problem['question']}\n\n{INSTRUCTIONS[task]}"
    if strategy is not None:
        text += "\n" + STRATEGY_INSTRUCTION.format(strategy=strategy)
    if earlier:
        listed = "\n\n".join(f"### Earlier solution {k + 1}\n{e.strip()}" for k, e in enumerate(earlier))
        text += f"\n\n{DIFFERENT_INTRO}\n\n{listed}\n\n{DIFFERENT_INSTRUCTION}"
    return [{"role": "user", "content": text}]


def infill_suffix(task, answer):
    return INFILL_SUFFIX[task].format(answer=answer)


def judge_messages(problem_text, first, second):
    return [{"role": "user", "content": JUDGE_TEMPLATE.format(problem=problem_text, first=first.strip(),
                                                              second=second.strip())}]


def all_prompts():
    example = {"question": "<question>"}
    return {"student": student_text(example),
            "generator": {t: generator_messages(example, t) for t in INSTRUCTIONS},
            "generator_different_method": {t: generator_messages(example, t, ["<sample 0>", "<sample 1>"])
                                           for t in INSTRUCTIONS},
            "generator_strategy": {t: generator_messages(example, t, strategy=STRATEGIES[0]) for t in INSTRUCTIONS},
            "strategies": list(STRATEGIES),
            "dream_infill_suffix": {t: infill_suffix(t, "<gold>") for t in INFILL_SUFFIX},
            "judge": judge_messages("<problem>", "<solution a>", "<solution b>")}
