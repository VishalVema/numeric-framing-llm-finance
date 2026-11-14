"""
test_rb_common.py -- checks for the claim checker, truth parsing, D figures and frozen templates.  NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\robustness\\test_rb_common.py
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

sys.path.insert(0, rc.ROOT)
import thesis_validation as tv  # noqa: E402

FAIL = []


def eq(label, got, want):
    if got != want:
        FAIL.append(f"{label}: got {got!r}, want {want!r}")


INV = rc.truth_values(476.2, 711.7)      # +235.5, +49.454%, 1.49454
ZBH = rc.truth_values(237.5, 228.3)      # -9.2, -3.874%, 0.96126
MMM = rc.truth_values(2061, 2547)        # +486, +23.58%, 1.2358

CASES = [
    # (framing, text, truth, kind, claim_correct)
    ("absolute", "Did 3M's sales increase by $486 million from 2006 to 2007?", MMM, "point", "TRUE"),
    ("absolute", "Did 3M's sales increase by $500 million from 2006 to 2007?", MMM, "point", "FALSE"),
    ("relative", "Did 3M's sales increase by 23.6% from 2006 to 2007?", MMM, "point", "TRUE"),
    ("relative", "Did net revenue increase by 49.45% over 2018?", INV, "point", "TRUE"),
    ("absolute", "At December 31, 2008, had the share count decreased by 9.2 from 2007?", ZBH, "point", "TRUE"),
    ("relative", "In 2019, did total inventories grow by 49.5%?", INV, "point", "TRUE"),
    ("relative", "Did total inventories grow by 49.4%?", INV, "point", "FALSE"),
    ("relative", "Did total inventories grow by at least 49.4%?", INV, "threshold", "TRUE"),
    ("relative", "Did total inventories grow by more than 49.5%?", INV, "threshold", "FALSE"),
    ("relative", "Did total inventories decrease by more than 40%?", INV, "threshold", "FALSE"),   # wrong direction
    ("absolute", "Did total inventories rise by more than $235.5 million?", INV, "threshold", "FALSE"),
    ("absolute", "Did total inventories rise by at least $235.5 million?", INV, "threshold", "TRUE"),
    ("absolute", "Did total inventories rise by $235,500,000?", INV, "point", "TRUE"),
    ("absolute", "Did total inventories rise by $282.6 million?", INV, "point", "FALSE"),
    ("absolute", "Did total inventories fall by $235.5 million?", INV, "point", "FALSE"),          # wrong direction
    ("ratio", "Were 2019 inventories about 1.49 times the 2018 level?", INV, "point", "TRUE"),
    ("ratio", "Were 2019 inventories 1.4945x the 2018 level?", INV, "point", "TRUE"),
    ("ratio", "Were 2019 inventories at least 1.49 times the 2018 level?", INV, "threshold", "TRUE"),
    ("ratio", "Were 2019 inventories 1.59x the 2018 level?", INV, "point", "FALSE"),
    ("relative", "Were 2019 inventories 149.5% of the 2018 level?", INV, "share_of", "TRUE"),
    ("relative", "Was the change in shares from 2007 to 2008 equal to -3.9%?", ZBH, "point", "TRUE"),
    ("relative", "Did shares rise by 3.9% from 2007 to 2008?", ZBH, "point", "FALSE"),
    ("absolute", "Did the shares decrease from 237.5 in 2007 to 228.3 in 2008?", ZBH, "levels", "TRUE"),
    ("absolute", "Did the shares decrease from 237.5 in 2007 to 222.0 in 2008?", ZBH, "point", "FALSE"),
    ("relative", "Did the share count change by 3.9 per cent from 2007 to 2008, a decline?", ZBH, "point", "TRUE"),
]


def main():
    for i, (f, text, t, kind, cc) in enumerate(CASES):
        r = rc.check_claim(f, text, t)
        eq(f"case {i} kind  [{text}]", r["kind"], kind)
        eq(f"case {i} claim [{text}]", r["claim_correct"], cc)

    # direction words ignore bound phrases
    eq("dir more-than", rc.direction_words("Did revenue decrease by more than 3%?"), "down")
    eq("dir up-to", rc.direction_words("Did revenue fall by up to 3%?"), "down")
    # tokens
    eq("tok 3M dropped", [x["text"] for x in rc.tokens("3M's sales rose $486 million")], ["$486 million"])
    eq("tok year+comma dropped", [x["text"] for x in rc.tokens("In 2008, sales rose 3.9%")], ["3.9%"])
    eq("tok day dropped", [x["text"] for x in rc.tokens("At December 31, 2009 the balance was $5")], ["$5"])

    # truth parsing
    eq("F1 den=b", rc.parse_truth("subtract(959.2, 991.1), divide(#0, 991.1)"), {"old": 991.1, "new": 959.2, "form": "F1"})
    eq("F1 den=a", rc.parse_truth("subtract(34.8, 1.2), divide(#0, 34.8)"), {"old": 34.8, "new": 1.2, "form": "F1"})
    eq("F3", rc.parse_truth("(711.7-476.2)/476.2"), {"old": 476.2, "new": 711.7, "form": "F3"})
    eq("F4", rc.parse_truth("172.5 / 194.3 - 1"), {"old": 194.3, "new": 172.5, "form": "F4"})
    eq("plain a-b rejected", rc.parse_truth("74.5-26.0"), None)

    # D figures are ~20% off for every sampled question, and C/D templates keep the original intact
    el = rc.rd(os.path.join(rc.HERE, "eligible.csv")).set_index("question_id")
    for qid in rc.rd(os.path.join(rc.HERE, "sample_ids.csv")).question_id:
        t = rc.truth_values(float(el.loc[qid, "old"]), float(el.loc[qid, "new"]))
        ff = rc.false_figures(t)
        for fr, txt in (("absolute", f"Did it {'rise' if t['ratio'] > 1 else 'fall'} by {ff['fa']}?"),
                        ("relative", f"Did it {'rise' if t['ratio'] > 1 else 'fall'} by {ff['fr']}%?"),
                        ("ratio", f"Was it {ff['fx']}x the earlier value?")):
            r = rc.check_claim(fr, txt, t)
            if r["claim_correct"] != "FALSE" or abs(float(r["stated_over_true"]) - 1.2) > 0.02:
                FAIL.append(f"D figure {qid} {fr}: {txt} -> {r['claim_correct']} {r['stated_over_true']}")

    o = tv.VARIANT_GENERATION_PROMPT
    eq("original template hash", hashlib.sha256(o.encode()).hexdigest(),
       "85aa1884e2fa0d5bd68edca811b7ea405567f2026951f8b255df7547785e11ba")
    frozen = open(os.path.join(rc.HERE, "templates_frozen.md"), encoding="utf-8").read()
    blocks = re.findall(r"## Condition (\w)\n```\n(.*?)\n```", frozen, re.S)
    ph = dict(fa="<ABSOLUTE figure>", fr="<RELATIVE figure>", fx="<RATIO figure>")
    for cond, body in blocks:      # templates_frozen.md = the pilot's templates (B was Claude's, now a file)
        if cond == "B":
            got = open(os.path.join(rc.HERE, "template_B_pilot_claude.txt"), encoding="utf-8", newline="").read()
        else:
            got = rc.template_for(cond, o, ph)
        eq(f"template {cond} identical to frozen pilot copy", got, body)
    eq("frozen blocks", len(blocks), 4)
    for cond in rc.CONDITIONS:
        if cond == "B" and not os.path.exists(rc.TEMPLATE_B_FILE):
            continue    # the student's template B not saved yet
        p = rc.template_for(cond, o, dict(fa="1", fr="2", fx="3"))
        p.format(question="q", context="c", exe_ans="a")   # must format without KeyError

    # pilot variants: every check still runs
    pilot = os.path.join(rc.ROOT, "final_run_robustness", "pilot")
    for cond in rc.CONDITIONS:
        for r in json.load(open(os.path.join(pilot, cond, "variants.json"), encoding="utf-8")):
            for fr in rc.FRAMINGS:
                rc.check_claim(fr, r["variants"][fr], r["truth"])

    print(f"{len(CASES)} claim cases + parsing/template/D checks")
    print("ALL PASS" if not FAIL else "FAILURES:\n  " + "\n  ".join(FAIL))
    return not FAIL


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
