"""
build_repilot.py -- re-pilot set for the amended prompt (preregistration.md §8).   NO API CALLS.  Runs once.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\build_repilot.py

8 triplets, none in GAP / HIGH / MID: the 5 PILOT triplets of sample.csv (copied unchanged), plus 3 all-agree
complete triplets with RAS < 0.70 on NON_EQUIVALENT (v2) questions, drawn with numpy default_rng(20261021) from
pairs sorted by (question_id, model); texts shuffled A/B/C by the same rule as build_sample.py.
Writes repilot_sample.csv.  Not counted in any result.
"""
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "repilot_sample.csv")
FULL = {"120b": "openai/gpt-oss-120b", "20b": "openai/gpt-oss-20b:free", "qwen": "qwen/qwen3-235b-a22b"}
FRAMINGS = ["absolute", "relative", "ratio"]
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def main():
    if os.path.exists(OUT):
        sys.exit("repilot_sample.csv already exists; not redrawing")
    s = rd(os.path.join(HERE, "sample.csv"))
    pilot = s[s.group == "PILOT"].copy()
    used = set(s.question_id + "|" + s.model)
    pairs = rd(os.path.join(ROOT, "final_run", "rescore", "rescore_pairs.csv"))
    v2 = rd(os.path.join(ROOT, "analysis", "equivalence_v2", "question_equivalence_v2.csv"))
    ne = set(v2[v2.group == "NON_EQUIVALENT"].question_id)
    pool = pairs[pairs.question_id.isin(ne) & (pairs.complete == "True") & (pairs.consistent == "True")
                 & (pairs.ras_raw.astype(float) < 0.70)].sort_values(["question_id", "model"])
    keys = [k for k in (pool.question_id + "|" + pool.model) if k not in used]
    pick = sorted(np.random.default_rng(20261021).choice(keys, 3, replace=False).tolist())
    res = rd(os.path.join(ROOT, "final_run", "thesis_results.csv"))
    texts = {(r.question_id, r.model, r.framing_type): r.reasoning for r in res.itertuples()}
    rows = []
    for i, k in enumerate(pick, 1):
        q, m = k.split("|")
        fr = FRAMINGS[:]
        random.Random(f"20261019|{q}|{m}").shuffle(fr)
        p = pool[(pool.question_id == q) & (pool.model == m)].iloc[0]
        rows.append({"triplet_id": f"N{i:03d}", "group": "REPILOT_NONEQ", "question_id": q, "model": m,
                     "dataset": p.dataset, "ras": p.ras_raw, "framing_A": fr[0], "framing_B": fr[1], "framing_C": fr[2],
                     "text_A": texts[(q, FULL[m], fr[0])], "text_B": texts[(q, FULL[m], fr[1])],
                     "text_C": texts[(q, FULL[m], fr[2])], "author_check_order": ""})
    out = pd.concat([pilot, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"pool of NON_EQUIVALENT all-agree RAS<0.70 pairs: {len(keys)}; drawn: {pick}")
    print(out[["triplet_id", "group", "question_id", "model", "ras"]].to_string(index=False))


if __name__ == "__main__":
    main()
