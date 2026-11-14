"""
build_sample.py -- the RAS-judge sample (preregistration.md §2).   NO API CALLS.  Runs once; refuses to overwrite.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\build_sample.py

Pool: main-run model-question pairs (final_run/rescore/rescore_pairs.csv) on questions that are EQUIVALENT in
analysis/equivalence_v2/question_equivalence_v2.csv, complete triplets whose three answers agree.  RAS = ras_raw.
  GAP   every pair with RAS < 0.70
  HIGH  30 pairs with RAS >= 0.85            } numpy default_rng(20261019), pairs sorted by (question_id, model),
  MID   30 pairs with 0.70 <= RAS < 0.85     } HIGH drawn first, then MID, then PILOT
  PILOT 5 further pairs from the rest of the pool (not counted in any result)
  CHECK author check: 5 GAP + 5 from HIGH and MID, numpy default_rng(20261020), shown in a shuffled order
Each triplet's three reasoning texts (final_run/thesis_results.csv) are put in a fixed random order A/B/C
(random.Random(f"20261019|<question_id>|<model>")).  Writes sample.csv.
"""
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "sample.csv")
FULL = {"120b": "openai/gpt-oss-120b", "20b": "openai/gpt-oss-20b:free", "qwen": "qwen/qwen3-235b-a22b"}
FRAMINGS = ["absolute", "relative", "ratio"]
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def main():
    if os.path.exists(OUT):
        sys.exit("sample.csv already exists - the sample is fixed; not redrawing")
    pairs = rd(os.path.join(ROOT, "final_run", "rescore", "rescore_pairs.csv"))
    v2 = rd(os.path.join(ROOT, "analysis", "equivalence_v2", "question_equivalence_v2.csv"))
    eq = set(v2[v2.group == "EQUIVALENT"].question_id)
    pool = pairs[pairs.question_id.isin(eq) & (pairs.complete == "True") & (pairs.consistent == "True")].copy()
    pool["ras"] = pool.ras_raw.astype(float)
    pool = pool.sort_values(["question_id", "model"]).reset_index(drop=True)
    pool["key"] = pool.question_id + "|" + pool.model
    rng = np.random.default_rng(20261019)
    gap = list(pool[pool.ras < 0.70].key)
    high = sorted(rng.choice(list(pool[pool.ras >= 0.85].key), 30, replace=False).tolist())
    mid = sorted(rng.choice(list(pool[(pool.ras >= 0.70) & (pool.ras < 0.85)].key), 30, replace=False).tolist())
    rest = sorted(set(pool.key) - set(gap) - set(high) - set(mid))
    pilot = sorted(rng.choice(rest, 5, replace=False).tolist())
    rng2 = np.random.default_rng(20261020)
    check = sorted(rng2.choice(gap, 5, replace=False).tolist()) + sorted(rng2.choice(high + mid, 5, replace=False).tolist())
    order = check[:]
    random.Random(20261020).shuffle(order)
    res = rd(os.path.join(ROOT, "final_run", "thesis_results.csv"))
    texts = {(r.question_id, r.model, r.framing_type): r.reasoning for r in res.itertuples()}
    rows = []
    for group, keys in (("GAP", gap), ("HIGH", high), ("MID", mid), ("PILOT", pilot)):
        for k in keys:
            q, m = k.split("|")
            fr = FRAMINGS[:]
            random.Random(f"20261019|{q}|{m}").shuffle(fr)
            p = pool[pool.key == k].iloc[0]
            rows.append({"triplet_id": f"{group[0]}{len(rows) + 1:03d}", "group": group, "question_id": q, "model": m,
                         "dataset": p.dataset, "ras": p.ras_raw, "framing_A": fr[0], "framing_B": fr[1], "framing_C": fr[2],
                         "text_A": texts[(q, FULL[m], fr[0])], "text_B": texts[(q, FULL[m], fr[1])],
                         "text_C": texts[(q, FULL[m], fr[2])],
                         "author_check_order": str(order.index(k) + 1) if k in order else ""})
    df = pd.DataFrame(rows)
    assert (df[["text_A", "text_B", "text_C"]] != "").all().all()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(df.group.value_counts().to_string())
    print("author check rows:", int((df.author_check_order != "").sum()),
          df[df.author_check_order != ""].group.value_counts().to_dict())


if __name__ == "__main__":
    main()
