"""
build_final_labels.py -- final verdict for each of the 168 NO answers (option C). NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ai_rater\\build_final_labels.py

Rule (agreed 11 Oct 2026):
  rows verified by the user (verification.csv, 34 rows) -> final_verdict = the user's my_verdict
  all other rows (134)                                    -> final_verdict = Claude's verdict (flip_ai_explained.csv)

Reads (never modifies) flip_ai_explained.csv and verification.csv.
Writes analysis/ai_rater/flip_final_labels.csv and analysis/ai_rater/verification_summary.txt.
The summary gives the agreement between the user and Claude on the 30 RANDOM rows only - the figure that says
how far to trust the 134 unverified labels. The old_tool and selfcheck rows were not drawn at random and are
reported separately.
"""
import math
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
SEED, N_BOOT = 20261011, 10_000
rd = lambda f: pd.read_csv(os.path.join(R, f), dtype=str, keep_default_na=False, encoding="utf-8-sig")


def main():
    ex = rd("flip_ai_explained.csv")
    ver = rd("verification.csv")
    if (ver["my_verdict"] == "").any():
        raise SystemExit("verification.csv still has unanswered rows - finish the verification first")
    m = ex.merge(ver[["sheet", "row_id", "source", "ai_verdict_explained", "my_verdict", "agreed", "my_notes"]],
                 on=["sheet", "row_id"], how="left", validate="one_to_one")
    checked = m["my_verdict"].fillna("") != ""
    assert (m.loc[checked, "ai_verdict_explained"] == m.loc[checked, "verdict"]).all(), "verification file out of sync"
    out = pd.DataFrame({
        "sheet": m["sheet"], "row_id": m["row_id"], "question_id": m["question_id"], "model": m["model"],
        "framing": m["framing"], "ai_verdict": m["verdict"], "my_verdict": m["my_verdict"].fillna(""),
        "final_verdict": np.where(checked, m["my_verdict"], m["verdict"]),
        "final_source": np.where(checked, "user", "ai"),
        "verification_source": m["source"].fillna(""), "my_notes": m["my_notes"].fillna(""),
    })
    assert len(out) == 168 and int(checked.sum()) == len(ver)
    out.to_csv(os.path.join(R, "flip_final_labels.csv"), index=False, encoding="utf-8-sig")

    lines = ["=== VERIFICATION SUMMARY (user vs Claude's explained verdicts) ===", ""]
    def wilson(k, n, z=1.96):
        p = k / n; d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - h, c + h

    def wline(label, s):
        k, n = int((s["agreed"] == "TRUE").sum()), len(s)
        lo, hi = wilson(k, n)
        return f"{label:<44}: agreed {k}/{n} = {100 * k / n:.1f}%  Wilson 95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%]"

    rnd = ver[ver["source"] == "random"]
    lines.append(wline("random (all)", rnd))
    if "discussed" in ver.columns:
        lines.append(wline("random, without discussed rows", rnd[rnd["discussed"] == "FALSE"]))
        lines.append(wline("random, discussed rows only", rnd[rnd["discussed"] == "TRUE"]))
    for src in ("selfcheck_disagreement", "old_tool"):
        s = ver[ver["source"] == src]
        lines.append(f"{src:<44}: agreed {int((s['agreed'] == 'TRUE').sum())}/{len(s)}")
    lines += ["", "Use the RANDOM lines as the accuracy evidence for the 134 unverified labels; the other two",
              "groups were chosen non-randomly. 'Discussed' = the row's question was talked through with Claude",
              "in chat before the user's verdict (see mark_discussed.py).", "",
              f"flip_final_labels.csv: 168 rows | final_source user={int(checked.sum())} ai={int((~checked).sum())}"]
    txt = "\n".join(lines)
    open(os.path.join(R, "verification_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
