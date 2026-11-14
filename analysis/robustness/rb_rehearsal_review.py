"""
rb_rehearsal_review.py -- dress-rehearsal Part 2 items 7-10 and Part 3.   NO API CALLS.  NOT DATA.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_rehearsal_review.py

Reads final_run_robustness/rehearsal/ only.  Writes final_run_robustness/rehearsal/rehearsal_review.txt.
"""
import collections
import hashlib
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

R = os.path.join(rc.ROOT, "final_run_robustness", "rehearsal")
SHOW_MODEL = "openai/gpt-oss-120b"
L = []


def P(s=""):
    L.append(s)


def lines(path):
    out = []
    for raw in open(path, encoding="utf-8"):
        if raw.strip():
            out.append(json.loads(raw))
    return out


def main():
    cfg = json.load(open(os.path.join(R, "run_config.json"), encoding="utf-8"))
    models = cfg["answering_models"]
    V = {c: json.load(open(os.path.join(R, c, "variants.json"), encoding="utf-8")) for c in rc.CONDITIONS}
    C = {c: lines(os.path.join(R, c, "calls.jsonl")) for c in rc.CONDITIONS}
    logs = "".join(open(os.path.join(R, f), encoding="utf-8", errors="replace").read()
                   for f in ("run_pass1.log", "run_pass2.log") if os.path.exists(os.path.join(R, f)))
    P("REHEARSAL REVIEW - NOT DATA (3 questions: sample orders 2, 3, 36)")
    P("")

    # ---- 7 -------------------------------------------------------------------------------------------------
    P("=== 7. Generation: valid JSON with the 4 keys, every condition ===")
    ok7 = True
    for c in rc.CONDITIONS:
        good = [r for r in V[c] if r["ok"] and set(r["variants"]) == set(rc.FRAMINGS)
                and all(isinstance(r["variants"][f], str) and r["variants"][f].strip() for f in rc.FRAMINGS)
                and r["ground_truth"] in ("YES", "NO")]
        att = [r.get("attempts", 1) for r in V[c]]
        ok7 &= len(good) == 3 and len(V[c]) == 3
        P(f"  {c}: {len(good)}/3 valid | run-level attempts {att} | labels {[r.get('ground_truth') for r in V[c]]}")
    retries = len(re.findall(r"validation failed on attempt|variant generation error", logs))
    P(f"  first-attempt failures inside generate_variants (retried by the pipeline): {retries}")
    P(f"  ITEM 7: {'PASS' if ok7 else 'FAIL'}")
    P("")

    # ---- 8 -------------------------------------------------------------------------------------------------
    P("=== 8. Answers parse; Qwen-thinking REASONING is the short final explanation ===")
    allc = [d for c in rc.CONDITIONS for d in C[c]]
    last = {}
    for c in rc.CONDITIONS:
        for d in C[c]:
            last[(c, d["question_id"], d["model"], d["framing"])] = d
    ok8 = True
    for m in models:
        xs = [d for k, d in last.items() if k[2] == m]
        ans = collections.Counter(d["answer"] for d in xs)
        rl = [len(d["reasoning"]) for d in xs]
        rw = [len(d["reasoning"].split()) for d in xs]
        raw = [len(d["raw"]) for d in xs]
        pre_answer = [len(d["raw"].split("ANSWER:")[0]) if "ANSWER:" in d["raw"] else -1 for d in xs]
        think = sum(("<think>" in d["raw"].lower()) or ("</think>" in d["raw"].lower()) for d in xs)
        parsed = ans.get("YES", 0) + ans.get("NO", 0)
        ok8 &= parsed == len(xs) and think == 0
        P(f"  {m}")
        P(f"    answers {dict(ans)} | parsed {parsed}/{len(xs)}")
        P(f"    REASONING chars median {st.median(rl):.0f} max {max(rl)} | words median {st.median(rw):.0f} max {max(rw)}")
        P(f"    whole content field chars median {st.median(raw):.0f} max {max(raw)} | text before 'ANSWER:' max {max(pre_answer)} chars"
          f" | <think> tags in content: {think}")
    q = [d for k, d in last.items() if k[2].startswith("qwen")]
    longest = max(q, key=lambda d: len(d["raw"]))
    P("  longest Qwen content field, verbatim:")
    P("    " + longest["raw"].replace("\n", "\n    "))
    P(f"  ITEM 8: {'PASS' if ok8 else 'FAIL'}")
    P("")

    # ---- 9 -------------------------------------------------------------------------------------------------
    P("=== 9. Every variant with its claim check (C precision, D ~20% off) ===")
    ok9 = True
    for c in rc.CONDITIONS:
        for r in V[c]:
            P(f"  [{c}] {r['question_id']}  true: abs {r['truth']['abs_change']:+.6g}, rel {r['truth']['rel_pct']:+.4f}%, "
              f"ratio {r['truth']['ratio']:.6f}" + (f" | D figures given: {r['false_figures']['fa']} / {r['false_figures']['fr']}% / "
                                                     f"{r['false_figures']['fx']}x" if c == "D" else ""))
            for f in rc.FRAMINGS:
                k = r["claim_check"][f]
                note = ""
                if c == "C" and f in ("relative", "ratio") and k["kind"] == "point":
                    want = 1 if f == "relative" else 2
                    note = f"  [precision: {k['dec']} dp, wanted {want} -> {'OK' if k['dec'] == want else 'CHECK'}]"
                if c == "D":
                    sot = k["stated_over_true"]
                    good = sot != "" and abs(float(sot) - 1.2) <= 0.05 and k["claim_correct"] == "FALSE"
                    ok9 &= good
                    note = f"  [stated/true {sot} -> {'OK' if good else 'CHECK'}]"
                if c in "ABC" and k["claim_correct"] != "TRUE":
                    note += "  <- claim FALSE/NA: check by eye"
                P(f"    {f:<8} {r['variants'][f]}")
                P(f"             -> {k['kind'] or '-'} | stated {k['stated']!r} | claim_correct {k['claim_correct']} | "
                  f"stated/true {k['stated_over_true']}{note}")
    P(f"  ITEM 9 (D figures all ~1.2 and FALSE): {'PASS' if ok9 else 'FAIL'} - A/B/C rows marked '<-' need a look by eye")
    P("")

    # ---- 10 ------------------------------------------------------------------------------------------------
    P("=== 10. Kill halfway and resume: no duplicated or missing calls ===")
    snap = json.load(open(os.path.join(R, "kill_snapshot.json"), encoding="utf-8"))
    P(f"  at the kill: answer lines {sum(s['lines'] for s in snap.values())}/108, half-written lines "
      f"{sum(s['half_written'] for s in snap.values())}")
    keys = collections.Counter()
    nonnull = collections.Counter()
    for c in rc.CONDITIONS:
        for d in C[c]:
            k = (c, d["question_id"], d["model"], d["framing"])
            keys[k] += 1
            nonnull[k] += d["answer"] != "NULL"
    expected = {(c, r["question_id"], m, f) for c in rc.CONDITIONS for r in V[c] if r["ok"] for m in models for f in rc.FRAMINGS}
    missing = expected - set(keys)
    dup = [k for k, n in nonnull.items() if n > 1]
    extra = set(keys) - expected
    gen2 = len(re.findall(r"^\[gen", open(os.path.join(R, "run_pass2.log"), encoding="utf-8", errors="replace").read(), re.M))
    unchanged = all(hashlib.sha256(open(os.path.join(R, c, "variants.json"), "rb").read()).hexdigest() == snap[c]["variants_sha"]
                    for c in rc.CONDITIONS)
    ok10 = not missing and not dup and not extra and gen2 == 0 and unchanged and len(expected) == 108
    P(f"  expected calls {len(expected)} | present {len(keys)} | missing {len(missing)} | duplicated answers {len(dup)} | "
      f"unexpected {len(extra)} | NULL lines retried {sum(n - 1 for n in keys.values() if n > 1)}")
    P(f"  generation calls after the resume: {gen2} | variants.json byte-identical to the moment of the kill: {unchanged}")
    P(f"  ITEM 10: {'PASS' if ok10 else 'FAIL'}")
    P("")

    # ---- Part 3 --------------------------------------------------------------------------------------------
    qid = V["A"][0]["question_id"]
    P("=== PART 3: one question, four conditions side by side, plus gpt-oss-120b's answers ===")
    t = V["A"][0]["truth"]
    P(f"  question {qid} | true change {t['old']:g} -> {t['new']:g}: {t['abs_change']:+g}, {t['rel_pct']:+.3f}%, "
      f"ratio {t['ratio']:.4f}")
    for f in rc.FRAMINGS:
        P(f"  --- {f} ---")
        for c in rc.CONDITIONS:
            r = next(x for x in V[c] if x["question_id"] == qid)
            a = last.get((c, qid, SHOW_MODEL, f))
            P(f"   {c}: {r['variants'][f]}")
            P(f"      claim {r['claim_check'][f]['claim_correct']} | 120b: {a['answer'] if a else '-'} - "
              f"{(a['reasoning'] if a else '')[:260]}")
    txt = "\n".join(L)
    open(os.path.join(R, "rehearsal_review.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
