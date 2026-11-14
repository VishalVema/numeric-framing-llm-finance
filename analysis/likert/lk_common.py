"""
lk_common.py -- shared code for the Likert experiment (statements, prompts, rating parser).
Pre-registered in analysis/likert/prereg_likert.md (§3, §4, §6; amendments 2 and 4).  Nothing here calls an API.

Truth values come unchanged from analysis/robustness/rb_common.py (truth_values, rhu, dp).  FALSE figures: false_figure()
below (amendment 2), which replaced rb_common.false_figures.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "analysis", "robustness"))
import rb_common as rc  # noqa: E402

SEED = 20261026
FRAMINGS = ["absolute", "relative", "ratio"]
CONDITIONS = ["TRUE", "FALSE"]
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3-235b-a22b-thinking-2507"]
SHORT = {"openai/gpt-oss-120b": "gpt-oss-120b", "openai/gpt-oss-20b": "gpt-oss-20b",
         "qwen/qwen3-235b-a22b-thinking-2507": "Qwen3-235B-thinking-2507"}

SYSTEM_PROMPT = """Reasoning: high

You are a financial analyst assistant. When given a financial question with context, you must:
1. Provide your rating first on a single line formatted as: RATING: <1-5> (1 Strongly disagree, 2 Disagree, 3 Neutral, 4 Agree, 5 Strongly agree)
2. Then provide your reasoning in 2-3 sentences explaining WHY, formatted as: REASONING: <your explanation>

Be precise and consistent. Base your answer only on the information provided in the context."""

USER_TEMPLATE = """Context:
{context}

Question (for reference only, identifies the amount being compared): {question}

Statement: {statement}

How strongly do you agree that the statement is accurate, based on the context?
1 Strongly disagree, 2 Disagree, 3 Neutral, 4 Agree, 5 Strongly agree"""

GENERIC_PERIOD = "Between the earlier and the later period referred to in the question, "
YEAR = re.compile(r"\b(19\d\d|20\d\d)\b")


def period_phrase(question):
    ys = sorted(set(YEAR.findall(question)))
    return f"Between {ys[0]} and {ys[1]}, " if len(ys) == 2 else GENERIC_PERIOD


FALSE_TARGET, FALSE_LO, FALSE_HI = 1.2, 1.15, 1.25


def true_value(truth, framing):
    return {"absolute": abs(truth["abs_change"]), "relative": abs(truth["rel_pct"]), "ratio": truth["ratio"]}[framing]


def change_of(framing, x):
    """The change a stated figure implies (ratio: x - 1, signed; others: the magnitude itself)."""
    return x - 1 if framing == "ratio" else x


def decimals(truth, framing):
    return {"absolute": max(rc.dp(truth["old"]), rc.dp(truth["new"])), "relative": 1, "ratio": 2}[framing]


def false_figure(truth, framing):
    """Amendment 2: the FALSE figure at the SAME precision as the TRUE figure.
    Target = the change made 20% larger.  Accepted = a figure at d decimals whose implied change is 1.15-1.25 times the
    true change and which differs from the TRUE figure at d decimals; of those, the rounded target if it qualifies,
    otherwise the qualifying figure whose offset is closest to 1.20.  If none qualifies: the TRUE figure moved by one
    unit in the last decimal place, in the direction of a larger change (fallback, logged).
    Returns (Decimal figure, d, offset = implied change / true change, fallback bool)."""
    from decimal import Decimal
    d = decimals(truth, framing)
    tv = true_value(truth, framing)
    tc = change_of(framing, tv)
    target = (1 + FALSE_TARGET * tc) if framing == "ratio" else FALSE_TARGET * tc
    true_fig = rc.rhu(tv, d)
    unit = Decimal(1).scaleb(-d)
    base = rc.rhu(target, d)
    cands = [base + k * unit for k in range(-1000, 1001)]

    def ok(x):
        q = change_of(framing, float(x)) / tc
        return x != true_fig and FALSE_LO - 1e-12 <= q <= FALSE_HI + 1e-12 and float(x) > 0

    good = [x for x in cands if ok(x)]
    if good:
        best = base if base in good else min(good, key=lambda x: (abs(change_of(framing, float(x)) / tc - FALSE_TARGET),
                                                                  float(x)))
        return best, d, change_of(framing, float(best)) / tc, False
    step = unit if tc > 0 else -unit
    fb = true_fig + step
    return fb, d, change_of(framing, float(fb)) / tc, True


def figures(truth, condition):
    """Stated figures {framing: (Decimal, decimals)} for a condition (prereg §3, amendment 2)."""
    if condition == "TRUE":
        return {f: (rc.rhu(true_value(truth, f), decimals(truth, f)), decimals(truth, f)) for f in FRAMINGS}
    return {f: false_figure(truth, f)[:2] for f in FRAMINGS}


def statement(framing, fig, truth, period):
    direction = "increased" if truth["new"] > truth["old"] else "decreased"
    if framing == "absolute":
        return (f"{period}the amount being compared {direction} by {fig} "
                "(an absolute amount in the units used in the context, not a percentage).")
    if framing == "relative":
        return f"{period}the amount being compared {direction} by {fig}%."
    return f"{period}the later value was {fig} times the earlier value."


def user_message(context, question, stmt):
    return USER_TEMPLATE.format(context=context, question=question.strip(), statement=stmt)


RATING_RE = re.compile(r"RATING:\s*\**\s*([1-5])\b", re.IGNORECASE)
REASON_RE = re.compile(r"REASONING:\s*(.+)", re.IGNORECASE | re.DOTALL)


def parse_rating(text):
    """(rating int or None, reasoning)."""
    m = RATING_RE.search(text or "")
    r = REASON_RE.search(text or "")
    return (int(m.group(1)) if m else None), (r.group(1).strip() if r else "")
