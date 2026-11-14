"""
build_claim_evidence.py -- how directly does each row's reasoning state the claim? NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ai_rater\\build_claim_evidence.py [--review]

Reads (never modifies) analysis/ai_rater/flip_ai_explained.csv and the two flip sheets (full reasoning text).
Writes analysis/ai_rater/claim_evidence.csv:
  sheet, row_id, evidence_level, supporting_quote, claimed_figure, marker, basis

evidence_level
  QUOTED   a sentence in the model's FULL reasoning names the claimed figure (or statement) and ties it to the
           question's claim: labelled as claimed/stated, negated ("not 1.57", "differs from 11.82%"), compared
           against ("slightly below 1.57"), or applied as a multiplier and contrasted with the true value.
  IMPLIED  the figure never appears as the claim: it shows up only as the model's own computed / read value, or
           only part of the claim (e.g. the direction) is explicit and the rest must be inferred.
  NONE     step1_claim is "not found".
marker (how the figure is stated): claim_word > negated > comparator > operand_tested > own_value > none

The first pass is rule-based (regexes below); OVERRIDES holds every row where the judgement was made by hand,
with the reason in `basis`.  supporting_quote is always a verbatim sentence of the reasoning (asserted).
"""
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(ROOT, "analysis")
OUT = os.path.join(A, "ai_rater", "claim_evidence.csv")
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")

# 1:1 character substitutions so offsets in `flat` are valid in the original text
TR = str.maketrans({" ": " ", " ": " ", "‑": "-", "–": "-", "−": "-", "—": "-"})
YEAR = re.compile(r"^(19|20)\d\d$")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def sentences(text):
    flat = text.translate(TR)
    cuts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z$€(\"“])", flat)] + [len(flat)]
    return flat, [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if flat[cuts[i]:cuts[i + 1]].strip()]


def token_regex(tok):
    """tok like '1.57' / '2,728,092' / '11.82': match with or without commas, not inside a longer number."""
    digits = tok.replace(",", "")
    ip, _, fp = digits.partition(".")
    grouped = r"\d{1,3}(?:,\d{3})+" if len(ip) > 3 else None
    ipat = f"(?:{re.escape(ip)}" + (f"|{re.escape(format(int(ip), ','))}" if len(ip) > 3 else "") + ")"
    return re.compile(r"(?<![\d.,])" + ipat + (r"\." + re.escape(fp) if fp else "") + r"(?!\d)(?!\.\d)")


def claim_token(desc):
    """First number in the claim description that is not a year."""
    for m in NUM.finditer(desc):
        t = m.group().rstrip(",.")
        if YEAR.match(t.replace(",", "")) and "." not in t:
            continue
        return t
    return None


CLAIM_WORD = re.compile(r"\b(claimed|the claim|claim of|stated|states|the question|question's|question’s|question specifies|"
                        r"question assumes|referenced|mentioned|implied|asserted|suggested|specified|given in the question)\b", re.I)
NEG_BEFORE = re.compile(r"(?:\bnot|n't|≠|\bdiffers? from|\bdifferent from|\brather than|\binstead of|\bnor|\bno)\s+(?:[\w$€'’\"“-]+\s+){0,4}$", re.I)
CANNOT = re.compile(r"cannot\s+(?:\w+\s+){0,3}(?:confirm|verify|validate|determine|calculate)\b", re.I)
CMP_BEFORE = re.compile(r"(?:less|greater|higher|lower|smaller|larger|below|above|more|short of|close to)\s+(?:than\s+)?(?:[\w$€-]+\s+){0,2}$", re.I)
OPERAND_AFTER = re.compile(r"^\s*(?:%\s*)?(?:×|x\b|times\b|\*|-?fold\b|of\b)", re.I)
OPERAND_BEFORE = re.compile(r"(?:×|\btimes|\*|\bby)\s*[$€]?\s*$", re.I)
RANK = {"claim_word": 1, "negated": 2, "comparator": 3, "operand_tested": 4, "own_value": 5}


def best_evidence(text, tok):
    """Return (marker, sentence_start, sentence_end, token_start) for the strongest sentence containing tok."""
    flat, spans = sentences(text)
    rx = token_regex(tok)
    best = None
    for s, e in spans:
        sent = flat[s:e]
        for m in rx.finditer(sent):
            pre, post = sent[:m.start()], sent[m.end():]
            pre2 = pre.rstrip(" $€(").rstrip()                       # "not $165" -> look before the symbol
            if CLAIM_WORD.search(sent):
                mk = "claim_word"
            elif NEG_BEFORE.search(pre2 + " ") or CANNOT.search(pre):
                mk = "negated"
            elif CMP_BEFORE.search(pre2 + " "):
                mk = "comparator"
            elif OPERAND_AFTER.search(post.lstrip("% ")) or OPERAND_AFTER.search(post) or OPERAND_BEFORE.search(pre):
                mk = "operand_tested"
            else:
                mk = "own_value"
            if best is None or RANK[mk] < RANK[best[0]]:
                best = (mk, s, e, s + m.start())
    return best


# --------------------------------------------------------------------------------------------------
# Hand judgements: row_id -> (level, claimed figure, quote_key, marker, basis).
# Used where the regex pass picked the wrong token or sentence, could not see a figure written in words, or
# where the level is a judgement call.  Every IMPLIED / NONE row is listed here with the reason.
OVERRIDES = {
    # ---- IMPLIED: the claimed figure is only the model's own value, or only part of the claim is explicit -------------
    "O008": ("IMPLIED", "1.0354", "The question assumes they relate to", "own_value",
             "the scope phrase 'recurring capital expenditures' is quoted from the question, but 1.0354 appears only as the model's own computed ratio; it never says the question claimed it"),
    "O015": ("IMPLIED", "1,510", "This represents an increase of $1,510", "own_value",
             "direction is explicit ('not a decrease') but the amount $1,510 is the model's own computed change, never tied to the question's claim"),
    "O035": ("IMPLIED", "86.6", "representing a reduction of roughly 86.6%", "own_value",
             "86.6% is the model's own computed reduction; only the direction ('not an increase') is explicit, the claimed size must be inferred"),
    "O068": ("IMPLIED", "108.6", "The negative sign indicates a 108.6% decrease", "own_value",
             "108.6 is the table's own figure; only the direction ('not an increase') is explicit"),
    "O073": ("IMPLIED", "183.4", "The $183.4 million referenced in the context", "own_value",
             "$183.4 million is described as a figure from the context; what the question claimed about it (total foreign deferred tax assets) is inferred from the model's rejection"),
    "O084": ("IMPLIED", "21.8", "The $21.8 million decrease in net revenue specifically refers", "own_value",
             "$21.8 million is the context's segment figure; the company-wide scope the question claimed is inferred from 'not the entire company'"),
    "T017": ("IMPLIED", "1,510", "by $1,510, not a decrease", "own_value",
             "direction is explicit ('not a decrease') but the amount $1,510 is the model's own computed change, never tied to the question's claim"),
    "T018": ("IMPLIED", "2.86", "This represents a 2.86% improvement", "own_value",
             "2.86% is the model's own improvement figure; only the direction ('not a decline') is explicit"),
    "T020": ("IMPLIED", "6.43", "The question conflates the total reserve amount with the net change", "own_value",
             "6.43 appears only as the model's own ratio of the two balances; that the question claimed a 6.43-fold increase is inferred from 'the question conflates...'"),
    "T033": ("IMPLIED", "3,315", "showing a $3,315 million drop", "own_value",
             "$3,315 million is the model's own computed drop; only the scope claim (equity-method investments) is explicit"),
    "T055": ("IMPLIED", "265", "However, the context does not mention a", "own_value",
             "the '€95 million combination charge' is quoted from the question, but the claimed 265% decrease is never stated"),
    "T067": ("IMPLIED", "22.4", "The table lists a percent change of (22.4)", "own_value",
             "22.4 is the table's own figure; only the direction ('not an increase') is explicit"),
    # ---- QUOTED, set by hand (regex picked the wrong token/sentence, or the figure is written in words) -------------------
    "O026": ("QUOTED", "6.43", "A 6.43-fold increase would equal", "negated",
             "the claimed '6.43-fold increase' is stated as the quantity being tested and rejected ('not the net change')"),
    "O027": ("QUOTED", "3,176", "Thus, the 2014 decrease was not $3,176", "negated",
             "negated: 'the 2014 decrease was not $3,176'"),
    "O042": ("QUOTED", "0.83", "0.83 × $278", "negated",
             "negated: 'not equal to 0.83 times the January 1 2018 amount' (regex had picked the day-of-month 31 as the figure)"),
    "O049": ("QUOTED", "5.6", "whereas 5.6% of the $105,967", "operand_tested",
             "the claimed 5.6% is applied to $105,967 and contrasted with the $5,943 it should equal"),
    "O059": ("QUOTED", "0.375", "There is no indication in the provided data that this figure was adjusted by a factor of 0.375", "negated",
             "negated: 'no indication ... adjusted by a factor of 0.375'"),
    "T003": ("QUOTED", "72,789", "The $72,789 figure given for December 31 2005", "negated",
             "the claim that inventory increased because of adopting LIFO is rejected in the same sentence that names the $72,789 figure"),
    "T005": ("QUOTED", "72,789", "The $72,789 adjustment for 2005 represents", "negated",
             "the question's phrase 'increase in inventories' is quoted and rejected in the same sentence as the $72,789 figure"),
    "T016": ("QUOTED", "roughly half", "we cannot verify that the wholesale revenue increase equals roughly half", "negated",
             "no numeric figure; the claimed statement ('roughly half of the total revenue growth') is stated and called unverifiable"),
    "T019": ("QUOTED", "$407M", "the $407M change cannot be confirmed as related to repurchases", "negated",
             "the question's phrase 'repurchase reserve' is quoted and the $407M change is said to be unconfirmable as that reserve"),
    "T032": ("QUOTED", "1.03431", "which is slightly less than 1.03431", "comparator",
             "comparator: 'slightly less than 1.03431' (regex had picked the day-of-month 31 as the figure)"),
    "T052": ("QUOTED", "0.375", "we cannot confirm that the adjusted amount equals 0.375", "negated",
             "negated: 'cannot confirm that the adjusted amount equals 0.375 × €24 million'"),
    "T054": ("QUOTED", "2.65", "by -2.65 yields", "operand_tested",
             "the claimed 265% appears as the multiplier -2.65 and the missing '€95 million charge' is named ('so the claim is false')"),
    "T056": ("QUOTED", "265", "comparison to calculate a 265% decrease cannot be validated", "negated",
             "the claimed 265% decrease and the €95 million charge are both named, with 'cannot be validated'"),
    "T059": ("QUOTED", "91.3", "Ninety-one point three percent", "spelled_out",
             "the claimed 91.3% is written out in words and tested against the average ('not equal to the average')"),
    "T073": ("QUOTED", "4.65", "Four-point-six-five percent of $1,000", "spelled_out",
             "the claimed 4.65% is written out in words and contrasted with the $46,500 average ('the values are not equal')"),
    "T074": ("QUOTED", "0.0465", "the average does not equal 0.0465", "negated",
             "negated: 'the average does not equal 0.0465 × $1,000'"),
    "T076": ("QUOTED", "0.0465", "The expression 0.0465", "operand_tested",
             "the claimed expression 0.0465 × $1,000 is stated and contrasted with the $46,500 average"),
    "T079": ("QUOTED", "13", "While this is close to 13%, it is not exactly 13%", "negated",
             "negated: 'not exactly 13%' (regex had picked a different sentence)"),
    "T081": ("QUOTED", "45.7", "Forty-five point seven percent", "spelled_out",
             "the claimed 45.7% is written out in words and tested against the average ('does not equal the average')"),
    # ---- NONE ---------------------------------------------------------------------------------------------------------
    "O044": ("NONE", "", None, "none", "Step 1 is 'not found': the reasoning never states what the question claimed"),
}


def main():
    review = "--review" in sys.argv
    ex = rd(os.path.join(A, "ai_rater", "flip_ai_explained.csv"))
    sheets = {"main": rd(os.path.join(A, "flip_manual_sheet.csv")).set_index("row_id"),
              "twoNO": rd(os.path.join(A, "flip_manual_sheet_twoNO.csv")).set_index("row_id")}
    rows = []
    for r in ex.itertuples():
        text = sheets[r.sheet].loc[r.row_id, "reasoning"]
        m = re.match(r"(.*?)\. Quoted: \"(.*)\"$", r.step1_claim, re.S)
        desc = m.group(1) if m else r.step1_claim
        if r.row_id in OVERRIDES:
            level, tok, key, marker, basis = OVERRIDES[r.row_id]
            if level == "NONE":
                quote = ""
            else:
                flat, spans = sentences(text)
                i = flat.find(key.translate(TR))
                assert i >= 0, f"{r.row_id}: quote key not in reasoning: {key!r}"
                s, e = next((s, e) for s, e in spans if s <= i < e)
                quote = text[s:e].strip()
            rows.append((r.sheet, r.row_id, level, quote, tok or "", marker, f"hand: {basis}", r.verdict, desc))
            continue
        if r.step1_claim == "not found":
            rows.append((r.sheet, r.row_id, "NONE", "", "", "none", "Step 1 is 'not found'", r.verdict, desc))
            continue
        tok = claim_token(desc)
        ev = best_evidence(text, tok) if tok else None
        if ev is None:
            rows.append((r.sheet, r.row_id, "IMPLIED", "", tok or "", "none", "claimed figure does not appear in the reasoning", r.verdict, desc))
            continue
        mk, s, e, _ = ev
        flat, _sp = sentences(text)
        quote = text[s:e].strip()
        level = "IMPLIED" if mk == "own_value" else "QUOTED"
        rows.append((r.sheet, r.row_id, level, quote, tok, mk, f"auto: {mk}", r.verdict, desc))

    cols = ["sheet", "row_id", "evidence_level", "supporting_quote", "claimed_figure", "marker", "basis", "verdict_explained", "claim_description"]
    df = pd.DataFrame(rows, columns=cols)
    if review:
        for x in df.itertuples():
            print(f"{x.row_id} {x.evidence_level[:3]} {x.marker[:8]:<8} tok={x.claimed_figure:<10} | {x.supporting_quote[:150]}")
        return
    for x in df.itertuples():   # integrity: every quote is verbatim in the row's reasoning
        if x.supporting_quote:
            assert x.supporting_quote in sheets[x.sheet].loc[x.row_id, "reasoning"], x.row_id
    df.drop(columns=["verdict_explained", "claim_description"]).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT}: {len(df)} rows")
    return df


if __name__ == "__main__":
    main()
