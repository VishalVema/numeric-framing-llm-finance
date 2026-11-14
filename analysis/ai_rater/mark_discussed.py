"""
mark_discussed.py -- flag verification rows that were discussed with Claude in chat before the user gave a verdict.
NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ai_rater\\mark_discussed.py

Adds/overwrites the column `discussed` (TRUE/FALSE) in verification.csv (backup first, atomic write), then reports
agreement on the 30 RANDOM rows with and without the discussed rows, with Wilson 95% CIs.

Discussed rows (identified 11 Oct 2026 from the chat transcript; question_id via the flip sheets):
  O037        GPN/2017/page_88.pdf-2   valuation allowance -7,199 -> -3,823 (46.9%)
  O059, T052  b21b7d73-...             Vodafone 2018 deferred tax excl. 15 EURm charge (both sampled models)
  O044        AAP/2016/page_65.pdf-2   Advance Auto Parts 2016 "cash flow from operations" (claim "not found")
  T010        ZBH/2008/page_70.pdf-1   information technology integration 3.0 -> 2.6 (0.84615)
  O021        VNO/2010/page_173.pdf-1  Vornado redeemable noncontrolling interests 6.252% (the 120b row shown)
Correction 14 Oct 2026: the Advance Auto Parts row discussed in chat was the 2016 cash-flow question (O044,
selfcheck_disagreement), NOT the 2006 LIFO question. T004 (AAP/2006 LIFO) was wrongly marked on 11 Oct and is
now FALSE. O044 is not a random row, so the random-row counts lose one discussed row (5, not 6).
Not marked: O022 (same Vornado question, gpt-oss-20b, not shown in chat) - reported as a sensitivity line.
"""
import math
import os
import shutil
from datetime import datetime

import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(R)
VER = os.path.join(R, "verification.csv")
DISCUSSED = {"O037", "O059", "T052", "O044", "T010", "O021"}
SENSITIVITY_EXTRA = {"O022"}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def line(label, s):
    k, n = int((s["agreed"] == "TRUE").sum()), len(s)
    lo, hi = wilson(k, n)
    return f"{label:<44} {k}/{n} = {100 * k / n:.1f}%  Wilson 95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%]"


def main():
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ver = rd(VER)
    missing = DISCUSSED - set(ver["row_id"])
    assert not missing, f"rows not in verification.csv: {missing}"

    os.makedirs(os.path.join(A, "backup"), exist_ok=True)
    bak = os.path.join(A, "backup", f"verification_{datetime.now():%Y%m%d_%H%M%S}.csv")
    shutil.copy2(VER, bak)

    ver["discussed"] = ver["row_id"].isin(DISCUSSED).map({True: "TRUE", False: "FALSE"})
    tmp = VER + ".tmp"
    ver.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, VER)

    sh = pd.concat([rd(os.path.join(A, "flip_manual_sheet.csv")).assign(sheet="main"),
                    rd(os.path.join(A, "flip_manual_sheet_twoNO.csv")).assign(sheet="twoNO")])
    m = ver.merge(sh[["sheet", "row_id", "question_id", "model", "framing"]], on=["sheet", "row_id"], how="left")

    rnd = m[m["source"] == "random"]
    out = [f"backup: {os.path.relpath(bak, os.path.dirname(A))}", "",
           "=== AGREEMENT ON RANDOM ROWS ===",
           line("all random rows", rnd),
           line("excluding discussed rows", rnd[rnd["discussed"] == "FALSE"]),
           line("discussed rows only", rnd[rnd["discussed"] == "TRUE"]),
           line("sensitivity: also excluding O022", rnd[(rnd["discussed"] == "FALSE") & ~rnd["row_id"].isin(SENSITIVITY_EXTRA)]),
           "", "=== DISCUSSED ROWS BY SOURCE ==="]
    for src, g in m[m["discussed"] == "TRUE"].groupby("source"):
        out.append(f"{src} ({len(g)}):")
        for r in g.sort_values("row_id").itertuples():
            out.append(f"  {r.row_id}  {r.question_id[:26]:<26} {r.model.split('/')[-1]:<20} {r.framing:<8} "
                       f"AI {r.ai_verdict_explained:<18} you {r.my_verdict:<18} agreed {r.agreed}")
    for src in ("selfcheck_disagreement", "old_tool"):
        out.append(f"{src}: {int(((m['source'] == src) & (m['discussed'] == 'TRUE')).sum())} discussed")
    print("\n".join(out))


if __name__ == "__main__":
    main()
