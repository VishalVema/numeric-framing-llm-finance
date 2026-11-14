"""
lk_build_variants.py -- build and verify every Likert statement by code (prereg §2, §3, §4, §7, §8).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\likert\\lk_build_variants.py

Writes (in analysis/likert/):
    eligible_likert.csv     the 145 EQUIVALENT-v2 questions with eligibility and reason
    variants.csv            86 x 2 conditions x 3 framings = 516 rows, only if EVERY check V1-V6 passes;
                            otherwise variants_FAILED.csv and exit code 1
    pilot_ids.csv           the 5 pilot questions: the amendment-1 draw (4 FinQA + 1 TAT-QA, default_rng(20261026)) with
                            each excluded question replaced by a FinQA question drawn with default_rng(20261026) from
                            the sorted eligible FinQA ids not in the amendment-1 draw (amendment 2)
    representativeness.txt  main-run all-agree share and mean RAS (raw), 86 vs 145, per model
Refuses to overwrite variants.csv or pilot_ids.csv once they exist (they are frozen).
"""
import hashlib
import math
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lk_common as lk  # noqa: E402
from lk_common import rc  # noqa: E402

OUT_V = os.path.join(lk.HERE, "variants.csv")
OUT_P = os.path.join(lk.HERE, "pilot_ids.csv")
N_BOOT = 10_000
# amendment 2: excluded by the author (the 2-dp ratio and the relative statement no longer state the same fact)
EXCLUDED = {"ETR/2008/page_376.pdf-2": "excluded by amendment 2: the 2-dp ratio reads 1.00 for a -0.3% change"}
# amendment 4: year check (year_check.csv) FAIL / UNCLEAR rows, plus the three rate-valued questions (author decision)
YEAR_CHECK = os.path.join(lk.HERE, "year_check.csv")
RATE_QUESTIONS = ["MAS/2018/page_73.pdf-1", "STT/2006/page_96.pdf-4", "STT/2006/page_96.pdf-1"]
if os.path.exists(YEAR_CHECK):
    for _r in rc.rd(YEAR_CHECK).itertuples():
        if _r.verdict != "PASS":
            EXCLUDED[_r.question_id] = f"excluded by amendment 4: year check {_r.verdict}"
for _q in RATE_QUESTIONS:
    EXCLUDED[_q] = "excluded by amendment 4: values are rates/percentages (percent vs percentage points ambiguous)"
OUT_P2 = os.path.join(lk.HERE, "pilot2_ids.csv")
PILOT_AMEND1 = ["LMT/2012/page_46.pdf-2", "JKHY/2015/page_20.pdf-2", "ETR/2008/page_376.pdf-2", "MRO/2012/page_39.pdf-3",
                "6de8a59a-e05e-4ff0-9c45-da1e4ebfb463"]


def eligibility():
    v2 = rc.rd(os.path.join(lk.ROOT, "analysis", "equivalence_v2", "question_equivalence_v2.csv"))
    ent, tv = rc.load_entries()
    rows = []
    for r in v2[v2.group == "EQUIVALENT"].itertuples():
        ds, e = ent[r.question_id]
        t = rc.parse_truth(r.program_or_derivation)
        why = ""
        if t is None:
            why = "program form not recognised"
        elif not (t["old"] > 0 and t["new"] > 0 and t["old"] != t["new"]):
            why = "old/new not both positive and different"
        elif not rc.answer_reproduced(t, e["qa"]["exe_ans"]):
            why = "recomputed answer does not match dataset answer"
        elif rc.false_figures(rc.truth_values(t["old"], t["new"]))["ratio_f"] <= 0:
            why = "FALSE figure impossible (a 20% larger change would exceed a 100% fall)"
        elif r.question_id in EXCLUDED:
            why = EXCLUDED[r.question_id]
        rows.append({"question_id": r.question_id, "dataset": ds, "program_or_derivation": r.program_or_derivation,
                     "question": e["qa"]["question"], "eligible": why == "", "reason_excluded": why,
                     "form": t["form"] if t else "", "old": t["old"] if t and not why else "",
                     "new": t["new"] if t and not why else ""})
    return pd.DataFrame(rows), ent, tv


def build(el, ent, tv):
    hedges = [w.strip() for w in open(os.path.join(lk.ROOT, "analysis", "robustness", "hedge_words.txt"),
                                      encoding="utf-8") if w.strip()]
    rows = []
    for r in el[el.eligible].itertuples():
        ds, e = ent[r.question_id]
        truth = rc.truth_values(float(r.old), float(r.new))
        ctx = tv.build_context(e) if ds == "finqa" else tv.build_context_tatqa(e)
        period = lk.period_phrase(e["qa"]["question"])
        true_figs = lk.figures(truth, "TRUE")
        for cond in lk.CONDITIONS:
            figs = lk.figures(truth, cond)
            for f in lk.FRAMINGS:
                fig, d = figs[f]
                s = lk.statement(f, fig, truth, period)
                msg = lk.user_message(ctx, e["qa"]["question"], s)
                checks = verify(cond, f, fig, d, truth, true_figs[f], s, hedges)
                q = lk.change_of(f, float(fig)) / lk.change_of(f, lk.true_value(truth, f))
                fb = lk.false_figure(truth, f)[3] if cond == "FALSE" else False
                rows.append({"question_id": r.question_id, "dataset": ds, "condition": cond, "framing": f,
                             "old": truth["old"], "new": truth["new"], "true_abs_change": truth["abs_change"],
                             "true_rel_pct": truth["rel_pct"], "true_ratio": truth["ratio"],
                             "stated": str(fig), "decimals": d, "offset": round(q, 6), "fallback": fb, "generic_period": period == lk.GENERIC_PERIOD,
                             "statement": s, "user_message": msg,
                             "user_message_sha256": hashlib.sha256(msg.encode("utf-8")).hexdigest(),
                             **checks})
    return pd.DataFrame(rows)


def verify(cond, framing, fig, d, truth, true_fig, stmt, hedges):
    """Checks V1-V5 of prereg §7.  Returns {check: bool, ..., 'all_ok': bool, 'fail': text}."""
    v = float(fig)
    tol = 0.5 * 10 ** (-d) + 1e-9
    up = truth["new"] > truth["old"]
    true_val = {"absolute": abs(truth["abs_change"]), "relative": abs(truth["rel_pct"]), "ratio": truth["ratio"]}[framing]
    out = {}
    if cond == "TRUE":
        out["V1_true_within_rounding"] = abs(v - true_val) <= tol
    else:
        # amendment 2, checked independently of lk.false_figure: same decimals as TRUE; implied change 1.15-1.25 x the
        # true change; differs from the TRUE figure; or, only when NO figure at d decimals qualifies, the TRUE figure
        # moved one unit in the last place towards a larger change
        chg = (lambda x: x - 1) if framing == "ratio" else (lambda x: x)
        unit = 10.0 ** (-d)
        q = chg(v) / chg(true_val)
        in_band = lambda x: 1.15 - 1e-9 <= chg(x) / chg(true_val) <= 1.25 + 1e-9 and abs(x - float(true_fig[0])) > unit / 2
        # is there ANY figure at d decimals in the band?  band of figures = true figure-value for 1.15..1.25 x change
        tc = chg(true_val)
        ends = sorted([(1 + a * tc) if framing == "ratio" else a * tc for a in (1.15, 1.25)])
        lo_k, hi_k = math.ceil(ends[0] / unit - 1e-6), math.floor(ends[1] / unit + 1e-6)
        # a wide band (4+ grid points) always holds a qualifying figure: only the TRUE figure itself can be excluded
        any_ok = hi_k - lo_k >= 3 or any(in_band(k * unit) for k in range(lo_k, hi_k + 1) if k * unit > 0)
        out["V2a_same_decimals_as_true"] = d == true_fig[1]
        out["V2b_differs_from_true_figure"] = fig != true_fig[0] and rc.rhu(true_val, d) != fig
        if any_ok:
            out["V2c_offset_1.15_to_1.25"] = in_band(v)
        else:
            towards = 1 if chg(true_val) > 0 else -1
            out["V2c_fallback_one_unit"] = abs(v - (float(true_fig[0]) + towards * unit)) < unit / 1000
        out["V2d_positive"] = v > 0
    if framing == "ratio":
        out["V3_direction"] = (v > 1) == up
    else:
        out["V3_direction"] = ("increased" in stmt) == up and ("decreased" in stmt) == (not up)
    cc = rc.check_claim(framing, stmt, truth)
    out["V4_reread_figure"] = cc["status"] == "ok" and float(cc["value"]) == v
    out["V4_reread_verdict"] = cc["claim_correct"] == cond
    out["V5_no_hedge"] = not any(re.search(rf"\b{re.escape(h)}\b", stmt, re.I) for h in hedges)
    out["all_ok"] = all(out.values())
    out["fail"] = "; ".join(k for k, x in out.items() if k != "all_ok" and not x)
    return out


def boot_mean(x, seed=lk.SEED):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def representativeness(el):
    pairs = pd.read_csv(os.path.join(lk.ROOT, "final_run", "rescore", "rescore_pairs.csv"), keep_default_na=False)
    for c in ("complete", "consistent"):
        pairs[c] = pairs[c].astype(str) == "True"
    pairs["ras_raw"] = pd.to_numeric(pairs["ras_raw"], errors="coerce")
    sets = [("EQUIVALENT v2 (145)", set(el.question_id)), ("Likert set (86)", set(el[el.eligible].question_id)),
            ("EQUIVALENT v2 not in the Likert set (59)", set(el[~el.eligible].question_id))]
    L = ["=== Representativeness of the 86 Likert questions (main run, final_run/rescore/rescore_pairs.csv) ===",
         f"All-agree = consistent / complete triplets; RAS = raw. 95% bootstrap CI, {N_BOOT:,} draws, "
         f"default_rng({lk.SEED}) per statistic, resampling questions.", ""]
    for m, name in (("120b", "gpt-oss-120b"), ("20b", "gpt-oss-20b"), ("qwen", "Qwen3-235B-A22B")):
        L.append(name)
        for lab, q in sets:
            p = pairs[(pairs.model == m) & pairs.question_id.isin(q)]
            c = p[p.complete]
            a = boot_mean(c.consistent)
            r = p[p.ras_raw.notna()]
            s = boot_mean(r.ras_raw)
            L.append(f"  {lab:<42} all-agree {int(c.consistent.sum())}/{len(c)} = {100 * a[0]:.1f}% "
                     f"[{100 * a[1]:.1f}, {100 * a[2]:.1f}]   mean RAS {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] (n={len(r)})")
        L.append("")
    txt = "\n".join(L)
    open(os.path.join(lk.HERE, "representativeness.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


def main():
    if os.path.exists(OUT_V):
        sys.exit("variants.csv already exists - it is frozen; not overwriting.")
    el, ent, tv = eligibility()
    el.to_csv(os.path.join(lk.HERE, "eligible_likert.csv"), index=False, encoding="utf-8-sig")
    ok = el[el.eligible]
    print("EQUIVALENT v2:", len(el), "| eligible:", len(ok), ok.dataset.value_counts().to_dict())
    print(el[~el.eligible].reason_excluded.value_counts().to_string())
    v = build(el, ent, tv)
    n_ok = int(v.all_ok.sum())
    v6 = len(v) == len(ok) * 6 and not v.duplicated(["question_id", "condition", "framing"]).any()
    print(f"rows {len(v)}; all checks passed: {n_ok}/{len(v)}; V6 count/unique: {v6}")
    if n_ok != len(v) or not v6:
        v.to_csv(os.path.join(lk.HERE, "variants_FAILED.csv"), index=False, encoding="utf-8-sig")
        print(v[~v.all_ok][["question_id", "condition", "framing", "stated", "fail"]].to_string())
        sys.exit("ABORT: at least one verification check failed - variants_FAILED.csv written, variants.csv NOT written")
    v.to_csv(OUT_V, index=False, encoding="utf-8-sig")
    t = v[v.condition == "TRUE"]
    fl = v[v.condition == "FALSE"]
    print("generic period phrase:", t[t.framing == "absolute"].generic_period.sum(), "questions")
    print("TRUE ratio stated as 1.00:", int((t[t.framing == "ratio"].stated == "1.00").sum()))
    print("FALSE extra decimals: relative", int((fl[fl.framing == "relative"].decimals > 1).sum()),
          "| ratio", int((fl[fl.framing == "ratio"].decimals > 2).sum()),
          "| absolute (vs TRUE)", int((fl[fl.framing == "absolute"].decimals.values
                                        > t[t.framing == "absolute"].decimals.values).sum()))
    print("variants.csv sha256:", hashlib.sha256(open(OUT_V, "rb").read()).hexdigest())

    fl = fl.assign(offset=fl.offset.astype(float))
    for f in lk.FRAMINGS:
        o = fl[fl.framing == f]
        print(f"FALSE {f:<8} offset (implied change / true change): min {o.offset.min():.3f} median "
              f"{o.offset.median():.3f} max {o.offset.max():.3f}; fallback (one unit) {int(o.fallback.sum())}")
    print("fallback rows:\n" + fl[fl.fallback][["question_id", "framing", "stated", "offset"]].to_string())

    if not os.path.exists(OUT_P):
        rng = np.random.default_rng(lk.SEED)
        pool = [q for q in sorted(ok[ok.dataset == "finqa"].question_id) if q not in PILOT_AMEND1]
        pick = [q if q not in EXCLUDED else str(rng.choice(pool)) for q in PILOT_AMEND1]
        pd.DataFrame({"order": range(1, 6), "question_id": pick}).to_csv(OUT_P, index=False, encoding="utf-8-sig")
    print("pilot:", list(rc.rd(OUT_P).question_id))
    if not os.path.exists(OUT_P2):   # amendment 4: 5 new questions, none used in the first pilot (incl. its replacement)
        used = set(PILOT_AMEND1) | set(rc.rd(OUT_P).question_id)
        rng = np.random.default_rng(lk.SEED)
        fq = [q for q in sorted(ok[ok.dataset == "finqa"].question_id) if q not in used]
        tq = [q for q in sorted(ok[ok.dataset == "tatqa"].question_id) if q not in used]
        pick = list(rng.choice(fq, 4, replace=False)) + list(rng.choice(tq, 1, replace=False))
        pd.DataFrame({"order": range(1, 6), "question_id": pick}).to_csv(OUT_P2, index=False, encoding="utf-8-sig")
    print("pilot 2:", list(rc.rd(OUT_P2).question_id))
    if not os.path.exists(os.path.join(lk.HERE, "representativeness.txt")):   # amendment 2: keep as recorded
        representativeness(el)


if __name__ == "__main__":
    main()
