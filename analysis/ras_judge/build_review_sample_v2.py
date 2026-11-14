"""
build_review_sample_v2.py -- the new 10-row author-review sample (preregistration.md §14 part 2).  NO API CALLS.  Runs once.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\build_review_sample_v2.py

Strata by judge 1's v2 label over all 121 GAP/HIGH/MID triplets (judge_calls.jsonl):
  SAME_SIDE  = SAME or SAME_LOGIC_DIFF_NUMBERS        -> 5 rows
  DIFF_SIDE  = PARTLY_DIFFERENT or DIFFERENT          -> 5 rows (all of them if fewer than 5)
numpy default_rng(20261021): SAME_SIDE first, then DIFF_SIDE; within a stratum the ids (sorted) are permuted, then taken
round-robin over GAP, MID, HIGH (a group with nothing left is skipped).  Display order shuffled with
random.Random(20261021).  Writes author_review_sample_v2.csv.  Prints only the chosen rows (no label counts), except
that it states how many DIFF_SIDE triplets exist if there are fewer than 5.
"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "author_review_sample_v2.csv")
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def main():
    if os.path.exists(OUT):
        sys.exit("author_review_sample_v2.csv already exists; not redrawing")
    s = rd(os.path.join(HERE, "sample.csv"))
    s = s[s.group.isin(["GAP", "MID", "HIGH"])].set_index("triplet_id")
    j1 = {}
    for line in open(os.path.join(HERE, "judge_calls.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if d.get("parsed"):
            j1[d["triplet_id"]] = d["parsed"]
    assert set(j1) == set(s.index)
    rng = np.random.default_rng(20261021)
    picked = []
    for name, labels in (("SAME_SIDE", {"SAME", "SAME_LOGIC_DIFF_NUMBERS"}),
                         ("DIFF_SIDE", {"PARTLY_DIFFERENT", "DIFFERENT"})):
        ids = sorted(t for t in s.index if j1[t]["label"] in labels)
        if name == "DIFF_SIDE" and len(ids) < 5:
            print(f"Only {len(ids)} triplets were judged PARTLY_DIFFERENT or DIFFERENT; all are taken.")
        order = [ids[i] for i in rng.permutation(len(ids))]
        queues = {g: [t for t in order if s.at[t, "group"] == g] for g in ("GAP", "MID", "HIGH")}
        chosen = []
        while len(chosen) < min(5, len(ids)):
            for g in ("GAP", "MID", "HIGH"):
                if queues[g] and len(chosen) < min(5, len(ids)):
                    chosen.append(queues[g].pop(0))
        picked += [(t, name) for t in chosen]
    random.Random(20261021).shuffle(picked)
    rows = []
    for i, (t, stratum) in enumerate(picked, 1):
        r = s.loc[t]
        rows.append({"order": i, "triplet_id": t, "stratum": stratum, "group": r.group, "model": r.model, "ras": r.ras,
                     "judge1_label": j1[t]["label"], "judge1_reason": j1[t]["reason"],
                     "text_A": r.text_A, "text_B": r.text_B, "text_C": r.text_C})
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    for x in rows:
        print(f"{x['order']:>2} {x['triplet_id']} {x['group']:<4} {x['stratum']}")


if __name__ == "__main__":
    main()
