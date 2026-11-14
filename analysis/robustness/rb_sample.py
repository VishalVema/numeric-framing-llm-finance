"""
rb_sample.py -- eligibility + seeded sample for the robustness run.  NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_sample.py

Eligible = group EQUIVALENT in analysis/question_equivalence.csv  AND  the dataset program/derivation has a
recognised form giving (old, new)  AND  the recomputed answer reproduces the dataset answer  AND  old, new > 0
and old != new  AND the condition-D false figure is possible (ratio' > 0)  (see rb_common).  Sample = 32 FinQA + 8 TAT-QA drawn without replacement with
numpy default_rng(20261015) from the eligible ids sorted alphabetically; if fewer than 8 TAT-QA are eligible, all
eligible TAT-QA are taken and the remainder is drawn from FinQA (40 in total).
Writes analysis/robustness/eligible.csv and sample_ids.csv (refuses to overwrite sample_ids.csv).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

OUT_E = os.path.join(rc.HERE, "eligible.csv")
OUT_S = os.path.join(rc.HERE, "sample_ids.csv")


def main():
    if os.path.exists(OUT_S):
        sys.exit("sample_ids.csv already exists - the sample is fixed; not overwriting.")
    eq = rc.rd(os.path.join(rc.ROOT, "analysis", "question_equivalence.csv"))
    ent, _ = rc.load_entries()
    rows = []
    for r in eq[eq.group == "EQUIVALENT"].itertuples():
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
            why = "condition D figure impossible (a 20% larger change would exceed a 100% fall)"
        tv = rc.truth_values(t["old"], t["new"]) if not why else {}
        rows.append({"question_id": r.question_id, "dataset": ds, "program_or_derivation": r.program_or_derivation,
                     "exe_ans": e["qa"]["exe_ans"], "eligible": why == "", "reason_excluded": why,
                     "form": t["form"] if t else "", **{k: tv.get(k, "") for k in ("old", "new", "abs_change", "rel_pct", "ratio")}})
    el = pd.DataFrame(rows)
    el.to_csv(OUT_E, index=False, encoding="utf-8-sig")
    ok = el[el.eligible]
    print("EQUIVALENT questions:", len(el), "| eligible:", len(ok), "| by dataset:", ok.dataset.value_counts().to_dict())
    print(el[~el.eligible].reason_excluded.value_counts().to_string())
    rng = np.random.default_rng(rc.SEED)
    tq = sorted(ok[ok.dataset == "tatqa"].question_id)
    fq = sorted(ok[ok.dataset == "finqa"].question_id)
    n_tq = min(8, len(tq))
    pick_tq = list(rng.choice(tq, n_tq, replace=False)) if n_tq else []
    pick_fq = list(rng.choice(fq, 40 - n_tq, replace=False))
    s = pd.DataFrame({"order": range(1, 41), "question_id": pick_fq + pick_tq})
    s["dataset"] = s.question_id.map(dict(zip(el.question_id, el.dataset)))
    s.to_csv(OUT_S, index=False, encoding="utf-8-sig")
    print("sample:", s.dataset.value_counts().to_dict(), "| TAT-QA eligible:", len(tq), "| FinQA eligible:", len(fq))


if __name__ == "__main__":
    main()
