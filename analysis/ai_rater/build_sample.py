"""
build_sample.py -- verification sample for option C. NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ai_rater\\build_sample.py

Rows of analysis/ai_rater/verification.csv:
  source = "random"                  30 rows, stratified by the explained verdict (seed 20261004),
                                     drawn from the 168 rows minus the rows already labelled in the old tool
  source = "selfcheck_disagreement"  every ai_selfcheck.csv row not already in the random draw
  source = "old_tool"                the rows labelled in the old label tool (not counted in the 30);
                                     their label (my_final_verdict) is kept in old_label
also_selfcheck = TRUE marks a random / old_tool row that is also a self-check disagreement.

Allocation: proportional to stratum size, at least min(3, stratum size) per verdict, largest-remainder
rounding to a total of 30.  Refuses to overwrite a verification.csv that already holds labels.
"""
import os
import random
import shutil
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(ROOT, "analysis")
R = os.path.join(A, "ai_rater")
OUT = os.path.join(R, "verification.csv")
SEED, N, MIN_PER = 20261004, 30, 3
COLS = ["sheet", "row_id", "source", "ai_verdict_explained", "my_verdict", "agreed", "my_notes",
        "old_label", "also_selfcheck"]
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def allocate(sizes, n):
    total = sum(sizes.values())
    quota = {k: n * s / total for k, s in sizes.items()}
    alloc = {k: max(min(MIN_PER, s), int(quota[k])) for k, s in sizes.items()}
    while sum(alloc.values()) < n:        # largest remainder first
        k = max((k for k in sizes if alloc[k] < sizes[k]), key=lambda k: (quota[k] - alloc[k], k))
        alloc[k] += 1
    while sum(alloc.values()) > n:        # take back from the stratum most over its quota, never below the minimum
        k = max((k for k in sizes if alloc[k] > min(MIN_PER, sizes[k])), key=lambda k: (alloc[k] - quota[k], k))
        alloc[k] -= 1
    return alloc


def main():
    if os.path.exists(OUT):
        cur = rd(OUT)
        if (cur["my_verdict"] != "").any():
            sys.exit("verification.csv already has labels -- not overwriting.")
        os.makedirs(os.path.join(A, "backup"), exist_ok=True)
        shutil.copy2(OUT, os.path.join(A, "backup", f"verification_{datetime.now():%Y%m%d_%H%M%S}.csv"))

    ex = rd(os.path.join(R, "flip_ai_explained.csv"))
    sc = rd(os.path.join(R, "ai_selfcheck.csv"))
    s1 = rd(os.path.join(A, "flip_manual_sheet.csv"))
    old = {("main", r.row_id): r.my_final_verdict for r in s1.itertuples() if r.my_final_verdict != ""}
    sc_keys = {(r.sheet, r.row_id) for r in sc.itertuples()}
    verdict = {(r.sheet, r.row_id): r.verdict for r in ex.itertuples()}

    pool = sorted(k for k in verdict if k not in old)
    strata = {}
    for k in pool:
        strata.setdefault(verdict[k], []).append(k)
    alloc = allocate({v: len(ks) for v, ks in strata.items()}, N)
    rng = random.Random(SEED)
    rand = []
    for v in sorted(strata):
        rand += rng.sample(strata[v], alloc[v])

    rows = []
    add = lambda k, src, old_label="": rows.append({
        "sheet": k[0], "row_id": k[1], "source": src, "ai_verdict_explained": verdict[k], "my_verdict": "",
        "agreed": "", "my_notes": "", "old_label": old_label, "also_selfcheck": "TRUE" if k in sc_keys else "FALSE"})
    for k in rand:
        add(k, "random")
    for k in sorted(sc_keys - set(rand) - set(old)):
        add(k, "selfcheck_disagreement")
    for k in sorted(old):
        add(k, "old_tool", old[k])
    df = pd.DataFrame(rows, columns=COLS)
    assert not df.duplicated(["sheet", "row_id"]).any() and len(rand) == N
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT}: {len(df)} rows | by source: {df.source.value_counts().to_dict()} | "
          f"rows also in self-check: {int((df.also_selfcheck == 'TRUE').sum())}")


if __name__ == "__main__":
    main()
