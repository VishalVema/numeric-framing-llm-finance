"""
rb_pilot_show.py -- print the pilot for review: per condition the generated variants, the claim-check results and one
model's answers; plus the C-precision and D-20%-off checks.  NO API CALLS.  Writes final_run_robustness/pilot/pilot_review.txt
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

PILOT = os.path.join(rc.ROOT, "final_run_robustness", "pilot")
SHOW_MODEL = "openai/gpt-oss-120b"
L = []
P = L.append


def recheck():
    """Recompute every claim check with the CURRENT rb_common (pilot only; the first version is kept as variants_v1.json)."""
    for cond in rc.CONDITIONS:
        vp = os.path.join(PILOT, cond, "variants.json")
        recs = json.load(open(vp, encoding="utf-8"))
        v1 = os.path.join(PILOT, cond, "variants_v1.json")
        if not os.path.exists(v1):
            json.dump(recs, open(v1, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        for r in recs:
            if r["ok"]:
                r["claim_check"] = {f: rc.check_claim(f, r["variants"][f], r["truth"]) for f in rc.FRAMINGS}
        json.dump(recs, open(vp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def main():
    recheck()
    for cond in rc.CONDITIONS:
        recs = json.load(open(os.path.join(PILOT, cond, "variants.json"), encoding="utf-8"))
        calls = [json.loads(x) for x in open(os.path.join(PILOT, cond, "calls.jsonl"), encoding="utf-8")]
        P("=" * 100)
        P(f"CONDITION {cond}")
        for r in recs:
            t = r["truth"]
            P("-" * 100)
            P(f"{r['question_id']} ({r['dataset']})  generation ok={r['ok']}")
            P(f"  true: old {t['old']:g} new {t['new']:g} | abs change {t['abs_change']:+.6g} | relative {t['rel_pct']:+.4f}% | ratio {t['ratio']:.6f}")
            if cond == "D":
                f = r["false_figures"]
                P(f"  D figures given to the generator: absolute {f['fa']} | relative {f['fr']}% | ratio {f['fx']}x")
            if not r["ok"]:
                continue
            P(f"  ground_truth label from generator: {r['ground_truth']}")
            for fr in rc.FRAMINGS:
                c = r["claim_check"][fr]
                a = next((x for x in calls if x["question_id"] == r["question_id"] and x["model"] == SHOW_MODEL and x["framing"] == fr), None)
                P(f"  [{fr}] {r['variants'][fr]}")
                P(f"      claim check: kind={c['kind']} stated={c['stated']!r} dec={c['dec']} cands={c['n_candidates']} figure_match={c['figure_match']} "
                  f"direction={c['direction']} dir_ok={c['direction_ok']} -> claim_correct={c['claim_correct']} stated/true={c['stated_over_true']}")
                if a:
                    P(f"      {SHOW_MODEL.split('/')[-1]} answered {a['answer']}: {a['reasoning'][:230].replace(chr(10), ' ')}")
    P("=" * 100)
    P("CHECKS")
    for cond in ("C", "D"):
        recs = json.load(open(os.path.join(PILOT, cond, "variants.json"), encoding="utf-8"))
        for r in recs:
            if not r["ok"]:
                continue
            for fr in rc.FRAMINGS:
                c = r["claim_check"][fr]
                if cond == "C":
                    want = {"relative": 1, "ratio": 2}.get(fr)
                    ok = "n/a (amount)" if want is None else ("OK" if c["dec"] == want else f"CHECK: {c['dec']} decimals, wanted {want}")
                    P(f"  C {r['question_id'][:24]:<24} {fr:<8} stated {c['stated']!r:<14} decimals -> {ok}")
                else:
                    s = c["stated_over_true"]
                    ok = "OK" if s != "" and abs(float(s) - 1.2) <= 0.1 else "CHECK"
                    P(f"  D {r['question_id'][:24]:<24} {fr:<8} stated {c['stated']!r:<14} stated/true change = {s}  (want ~1.2) {ok}  label={r['ground_truth']}")
    txt = "\n".join(L)
    open(os.path.join(PILOT, "pilot_review.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
