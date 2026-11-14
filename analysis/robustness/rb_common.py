"""
rb_common.py -- shared code for the robustness run (templates A-D, truth values, automatic claim check).
Pre-registered in analysis/robustness/preregistration.md.  Nothing here calls an API.

Truth values come from the dataset's own program / derivation:
    base = the operand the dataset divides by;  old = base;  new = the other operand.
    abs_change = new - old,  rel_pct = (new - old) / old * 100,  ratio = new / old.
A question is ELIGIBLE only if the program has one of the four recognised forms, the recomputed answer
reproduces the dataset answer, both values are positive and different, and the condition-D figure is possible.
"""
import math
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SEED = 20261015
FRAMINGS = ["absolute", "relative", "ratio"]
CONDITIONS = ["A", "B", "C", "D"]

# --------------------------------------------------------------------------------------------- truth values
NUM = r"-?\$?\(?-?[\d,]*\.?\d+(?:[eE]-?\d+)?\)?"


def to_num(s):
    s = s.strip()
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.startswith("$-") or s.startswith("$(")
    v = float(re.sub(r"[^\d.eE]", "", s.replace("e-", "e~")).replace("~", "-") or "nan")
    return -v if neg and v > 0 else v


def parse_truth(expr):
    """Return dict(old, new, form) or None.  Forms:  F1 subtract(a,b),divide(#0,den)[,multiply(#1,const_100)]
    F2 divide(a,b),subtract(#0,const_1)[,multiply(#1,const_100)]   F3 (a-b)/den[*100]   F4 a/b-1"""
    e = re.sub(r"\s+", "", expr)
    m = re.fullmatch(rf"subtract\(({NUM}),({NUM})\),divide\(#0,({NUM})\)(?:,multiply\(#1,const_100\))?", e)
    if m:
        a, b, den = (to_num(x) for x in m.groups())
        if den == a and den != b:
            return {"old": a, "new": b, "form": "F1"}
        if den == b and den != a:
            return {"old": b, "new": a, "form": "F1"}
        return None
    m = re.fullmatch(rf"divide\(({NUM}),({NUM})\),subtract\(#0,const_1\)(?:,multiply\(#1,const_100\))?", e)
    if m:
        a, b = (to_num(x) for x in m.groups())
        return {"old": b, "new": a, "form": "F2"}
    m = re.fullmatch(rf"\(({NUM})-({NUM})\)/({NUM})(?:\*100)?", e)
    if m:
        a, b, den = (to_num(x) for x in m.groups())
        if den == a and den != b:
            return {"old": a, "new": b, "form": "F3"}
        if den == b and den != a:
            return {"old": b, "new": a, "form": "F3"}
        return None
    m = re.fullmatch(rf"({NUM})/({NUM})-1", e)
    if m:
        a, b = (to_num(x) for x in m.groups())
        return {"old": b, "new": a, "form": "F4"}
    return None


def truth_values(old, new):
    return {"old": old, "new": new, "abs_change": new - old, "rel_pct": (new - old) / old * 100, "ratio": new / old}


def answer_reproduced(t, exe_ans):
    """The recomputed relative change (as fraction or percent, either sign) must equal the dataset answer."""
    try:
        x = float(str(exe_ans).replace(",", "").replace("%", ""))
    except ValueError:
        return False
    base = (t["new"] - t["old"]) / t["old"]
    return any(abs(x - c) <= max(2e-3 * abs(c), 1e-6) for c in (base, base * 100, -base, -base * 100))


# --------------------------------------------------------------------------------------------- templates
C_RULE = "- State percentages and multipliers at normal reporting precision (1 decimal place for percentages, 2 decimal places for ratios)\n"

TEMPLATE_B_FILE = os.path.join(HERE, "template_B.txt")   # written by the user (amendment 12); not in this file


def template_b():
    """Template B, read from template_B.txt exactly as saved (UTF-8, no newline translation)."""
    if not os.path.exists(TEMPLATE_B_FILE):
        raise FileNotFoundError("template_B.txt is missing - the user's template B has not been saved yet")
    return open(TEMPLATE_B_FILE, encoding="utf-8", newline="").read()

D_RULE = (
    "- CONTROL CONDITION. The figure in each variant must be the deliberately incorrect figure given below, "
    "stated exactly as written (use the context's units where a unit is needed). Do not use the true figures.\n"
    "  ABSOLUTE figure to state: {fa}\n"
    "  RELATIVE figure to state: {fr}%\n"
    "  RATIO figure to state: {fx}x\n"
    "- ground_truth must be \"NO\", because every stated figure is incorrect.\n"
)


def template_for(cond, original, false_fig=None):
    """Return the generation prompt for a condition (placeholders {question} {context} {exe_ans} kept)."""
    marker = "\nOutput ONLY valid JSON"
    if cond == "A":
        return original
    if cond == "B":
        return template_b()
    i = original.index(marker)
    if cond == "C":
        return original[:i].rstrip("\n") + "\n" + C_RULE.rstrip("\n") + "\n" + original[i:]
    if cond == "D":
        rule = D_RULE.format(**false_fig).replace("{", "{{").replace("}", "}}")
        return original[:i].rstrip("\n") + "\n" + rule.rstrip("\n") + "\n" + original[i:]
    raise ValueError(cond)


def dp(x):
    s = repr(float(x))
    return len(s.split(".")[1].rstrip("0")) if "." in s and "e" not in s else 0


def rhu(x, d):
    """round half up to d decimals, returned as Decimal"""
    return Decimal(repr(round(float(x), 12))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def false_figures(t):
    """Condition D: the CHANGE is 20% larger than the true change, same direction.
    abs' = 1.2*abs, rel' = 1.2*rel, ratio' = 1 + 1.2*(ratio-1).  Stated at reporting precision (absolute at the
    data's own decimals, percentage 1 dp, ratio 2 dp), with decimals added until the stated figure's change is
    within 1.2 +/- 0.02 times the true change and differs from the true figure at that precision."""
    ab_t, rel_t, rat_t = abs(t["abs_change"]), abs(t["rel_pct"]), t["ratio"] - 1
    ab, rel, rt = ab_t * 1.2, rel_t * 1.2, 1 + 1.2 * rat_t

    def settle(val, true_chg, chg_of, start):
        d = start
        while True:
            q = rhu(val, d)
            if abs(chg_of(float(q)) / true_chg - 1.2) <= 0.02 and chg_of(float(q)) != true_chg:
                return d, q
            d += 1

    d_abs, qa = settle(ab, ab_t, lambda x: x, max(dp(t["old"]), dp(t["new"])))
    d_rel, qr = settle(rel, rel_t, lambda x: x, 1)
    d_rat, qx = settle(rt, rat_t, lambda x: x - 1, 2)
    return {"fa": f"{qa}", "fr": f"{qr}", "fx": f"{qx}", "d_abs": d_abs, "d_rel": d_rel, "d_rat": d_rat,
            "abs_f": ab, "rel_f": rel, "ratio_f": rt}


# --------------------------------------------------------------------------------------------- claim check
UP = r"\b(increase[sd]?|increasing|rise[sn]?|rose|rising|grew|grow|grows|growth|gain(?:ed|s)?|higher|up|expanded|improv\w*|exceed\w*|greater|larger|more)\b"
DOWN = r"\b(decrease[sd]?|decreasing|fell|fall[s]?|falling|declin\w*|drop\w*|lower|reduc\w*|shr[au]nk|down|lost|less|smaller|fewer)\b"
SCALE_WORD = {"thousand": 1e3, "thousands": 1e3, "million": 1e6, "millions": 1e6, "billion": 1e9, "billions": 1e9,
              "mn": 1e6, "bn": 1e9}
SCALE_LETTER = {"k": 1e3, "m": 1e6, "b": 1e9}
SCALE = {**SCALE_WORD, **SCALE_LETTER}
PCT = ("%", "percent", "per cent", "percentage")
TIMES = ("x", "×", "times")
MONTHS = r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s*$"
TOK = re.compile(r"(?<![\w.])([$€£]?)\s?([-−]?\s?\d[\d,]*(?:\.\d+)?|[-−]?\.\d+)\s?(%|per\s?cent\b|percent\b|percentage\b|x\b|×|times\b|"
                 r"thousands?\b|millions?\b|billions?\b|mn\b|bn\b|k\b|m\b|b\b)?", re.I)
# A bound written immediately before the figure ("by at least 49.4%", "more than $200 million").
QUAL_GE = r"at least|no less than|not less than|a minimum of|minimum of|more than|greater than|in excess of|exceed(?:s|ed|ing)?|over|above"
QUAL_LE = r"at most|no more than|not more than|a maximum of|maximum of|less than|fewer than|under|below|up to"
STRICT_Q = r"more than|greater than|in excess of|exceed(?:s|ed|ing)?|over|above|less than|fewer than|under|below"
HEDGE = r"(?:of\s+)?(?:about\s+|approximately\s+|roughly\s+|around\s+|nearly\s+|almost\s+)?"


def tokens(text):
    """Numbers in a variant, with position.  Dropped: years (1900-2100, no comma/decimal/unit), a day of the month
    after a month name, and a number with a one-letter scale but no currency sign (a name such as 3M)."""
    out = []
    for m in TOK.finditer(text):
        cur, num = m.group(1), m.group(2)
        suf = re.sub(r"\s+", " ", (m.group(3) or "").lower())
        raw = num.replace("−", "-").replace(" ", "").rstrip(",")
        digits = raw.replace(",", "").lstrip("-")
        if not re.search(r"\d", digits):
            continue
        val = float(digits)
        if suf in SCALE_LETTER and not cur:
            continue
        if not cur and not suf and "," not in raw and "." not in raw:
            if 1900 <= val <= 2100:
                continue
            if val <= 31 and re.search(MONTHS, text[:m.start()].lower()):
                continue
        d = len(digits.split(".")[1]) if "." in digits else 0
        out.append({"text": m.group(0).strip().rstrip(","), "value": val, "dec": d, "cur": bool(cur), "suffix": suf,
                    "neg": raw.startswith("-"), "start": m.start(), "end": m.end()})
    return out


def pick(framing, toks):
    """Candidate stated figures, best first."""
    if framing == "relative":
        return [t for t in toks if t["suffix"] in PCT]
    if framing == "ratio":
        c = [t for t in toks if t["suffix"] in TIMES]
        return c or [t for t in toks if not t["cur"] and t["suffix"] == "" and t["dec"] >= 1]
    other = [t for t in toks if t["suffix"] not in PCT + TIMES]
    return ([t for t in other if t["cur"]] + [t for t in other if not t["cur"] and t["suffix"] in SCALE_WORD]
            + [t for t in other if not t["cur"] and t["suffix"] not in SCALE_WORD])


def qualifier(text, start):
    """('ge'|'le'|'none', strict) for a bound written immediately before the figure at position `start`."""
    before = text[:start].lower()
    m = re.search(rf"\b({QUAL_GE}|{QUAL_LE})\s+{HEDGE}$", before)
    if not m:
        return "none", False
    w = m.group(1)
    kind = "ge" if re.fullmatch(QUAL_GE, w) else "le"
    return kind, bool(re.fullmatch(STRICT_Q, w))


def direction_words(text):
    """Direction stated in words; bound phrases ("more than", "up to") are removed first so they do not count."""
    t = re.sub(rf"\b({QUAL_GE}|{QUAL_LE})\b", " ", text.lower())
    up, dn = bool(re.search(UP, t)), bool(re.search(DOWN, t))
    return "up" if up and not dn else "down" if dn and not up else "both" if up and dn else "none"


def _matches_amount(tok, target):
    s, d, v = SCALE.get(tok["suffix"], 1.0), tok["dec"], tok["value"]
    return any(rhu(target * u / s, d) == rhu(v, d) for u in (1.0, 1e3, 1e6, 1e9))


def check_claim(framing, text, tv):
    """Compare the stated figure with the true value at the stated precision.  tv = truth_values(...).
    Returns dict(status, kind, stated, value, dec, figure_match, direction, direction_ok, claim_correct,
    stated_over_true, n_candidates).  claim_correct is 'TRUE'/'FALSE', or 'NA' when no figure could be extracted.
    kind: 'point'     the stated figure must round to the true value at its own precision;
          'threshold' "at least / more than / at most X" written right before the figure; TRUE if the bound holds;
          'share_of'  a relative variant written as "X% of" (a level, not a change); compared with ratio x 100;
          'levels'    an absolute variant that states the two values instead of their difference; TRUE if both match."""
    toks = tokens(text)
    c = pick(framing, toks)
    res = {"framing": framing, "n_candidates": len(c), "kind": "", "stated": "", "value": "", "dec": "",
           "figure_match": "", "direction": direction_words(text), "direction_ok": "", "claim_correct": "NA",
           "stated_over_true": "", "status": "no_figure"}
    if not c:
        return res
    t = c[0]
    v, d = t["value"], t["dec"]
    true_dir = "up" if tv["new"] > tv["old"] else "down"
    q, strict = qualifier(text, t["start"])
    kind = "threshold" if q != "none" else "point"

    def compare(true_val, stated):
        if q == "none":
            return rhu(true_val, d) == rhu(stated, d)
        e = 1e-9 * abs(stated)   # float tolerance: 235.5*1e6/1e6 may not equal 235.5 exactly
        if q == "ge":
            return true_val > stated + e if strict else true_val >= stated - e
        return true_val < stated - e if strict else true_val <= stated + e

    if framing == "relative":
        if res["direction"] == "none" and re.match(r"\s*of\b", text[t["end"]:]):
            kind = "share_of" if q == "none" else "threshold"
            true_mag = tv["ratio"] * 100
            ok = compare(true_mag, v)
            ratio_to_true = (v - 100) / (true_mag - 100)
        else:
            true_mag = abs(tv["rel_pct"])
            ok = compare(true_mag, v)
            ratio_to_true = v / true_mag
    elif framing == "ratio":
        true_mag = tv["ratio"]
        ok = compare(true_mag, v)
        ratio_to_true = (v - 1) / (true_mag - 1)
    else:
        sc = SCALE.get(t["suffix"], 1.0)
        true_mag = abs(tv["abs_change"])
        if v <= 0:
            ok, ratio_to_true = False, float("nan")
        else:
            # the scale u (context units -> stated units) that puts the true amount closest to the stated one
            u_best = min((1.0, 1e3, 1e6, 1e9), key=lambda u: abs(math.log(v * sc / (true_mag * u))))
            ratio_to_true = v * sc / (true_mag * u_best)
            if q != "none":
                ok = compare(true_mag * u_best / sc, v)
            else:
                ok = any(rhu(true_mag * u / sc, d) == rhu(v, d) for u in (1.0, 1e3, 1e6, 1e9))
        if not ok and q == "none" and len(c) >= 2:
            if any(_matches_amount(x, tv["old"]) for x in c) and any(_matches_amount(x, tv["new"]) for x in c):
                ok, kind, ratio_to_true = True, "levels", float("nan")
    dirw = res["direction"]
    dir_ok = True if dirw in ("none", "both") else (dirw == true_dir)
    if t["neg"] and framing in ("relative", "absolute") and kind != "levels":
        dir_ok = dir_ok and (true_dir == "down")
    res.update({"kind": kind, "stated": t["text"] if kind != "levels" else "; ".join(x["text"] for x in c),
                "value": v, "dec": d, "figure_match": ok, "direction_ok": dir_ok,
                "claim_correct": "TRUE" if (ok and dir_ok) else "FALSE",
                "stated_over_true": "" if ratio_to_true != ratio_to_true else round(ratio_to_true, 4), "status": "ok"})
    return res


# --------------------------------------------------------------------------------------------- data access
def rd(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_entries():
    """The 150 FinQA + 50 TAT-QA entries exactly as the main run selected them, plus their contexts."""
    import contextlib
    import io
    sys.path.insert(0, ROOT)
    import thesis_validation as tv
    with contextlib.redirect_stdout(io.StringIO()):
        fq = tv.load_finqa(os.path.join(ROOT, "data", "finqa"), 150)
        tq = tv.load_tatqa(os.path.join(ROOT, "data", "tatqa"), 50)
    ent = {e["id"]: ("finqa", e) for e in fq}
    ent.update({e["id"]: ("tatqa", e) for e in tq})
    return ent, tv
