"""
build_v2.py -- final v2 labels (pre-registration §7).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\equivalence_v2\\build_v2.py

label_source:
  author  rows the author reviewed in the tool (author_review.csv, verdict given) -> the author's verdict
  llm     remaining FLAG rows -> Claude Opus 5.5's verdict (llm_flag_decisions.csv)
  script  every other row -> the frozen script's decision (classify_v2_output.csv)
Writes analysis/equivalence_v2/question_equivalence_v2.csv. The first six columns match the old
question_equivalence.csv (question_id, dataset, program_or_derivation, question, group, reason) so the existing
analysis scripts can read it; extra columns: label_source, script_label, rule, author_verdict, llm_verdict.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = "utf-8-sig"
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding=ENC)
GROUPS = {"EQUIVALENT", "NON_EQUIVALENT", "AMBIGUOUS"}


def main():
    s = rd(os.path.join(HERE, "classify_v2_output.csv"))
    rv = rd(os.path.join(HERE, "author_review.csv"))
    llm = rd(os.path.join(HERE, "llm_flag_decisions.csv"))
    author = dict(zip(rv[rv.my_verdict != ""].question_id, rv[rv.my_verdict != ""].my_verdict))
    flags_left = set(s[(s.script_label == "FLAG") & ~s.question_id.isin(author)].question_id)
    if set(llm.question_id) != flags_left or not llm.question_id.is_unique:
        sys.exit(f"llm_flag_decisions.csv must cover exactly the {len(flags_left)} FLAG rows without an author verdict")
    if not set(llm.verdict) <= GROUPS or (llm.reason.str.strip() == "").any():
        sys.exit("llm_flag_decisions.csv: invalid verdict or empty reason")
    lv, lr = dict(zip(llm.question_id, llm.verdict)), dict(zip(llm.question_id, llm.reason))
    rows = []
    for r in s.itertuples():
        if r.question_id in author:
            src, grp, why = "author", author[r.question_id], "author review in the tool"
        elif r.question_id in lv:
            src, grp, why = "llm", lv[r.question_id], "Claude Opus 5.5: " + lr[r.question_id]
        else:
            src, grp, why = "script", r.script_label, f"script rule {r.rule}"
        rows.append({"question_id": r.question_id, "dataset": r.dataset, "program_or_derivation": r.program_or_derivation,
                     "question": r.question, "group": grp, "reason": why, "label_source": src,
                     "script_label": r.script_label, "rule": r.rule, "author_verdict": author.get(r.question_id, ""),
                     "llm_verdict": lv.get(r.question_id, "")})
    out = pd.DataFrame(rows)
    assert len(out) == 200 and set(out.group) <= GROUPS
    out.to_csv(os.path.join(HERE, "question_equivalence_v2.csv"), index=False, encoding=ENC)
    print(pd.crosstab(out.group, out.label_source, margins=True).to_string())


if __name__ == "__main__":
    main()
