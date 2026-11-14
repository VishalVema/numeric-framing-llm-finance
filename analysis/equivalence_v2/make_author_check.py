"""
make_author_check.py -- draws the 10-row author check (pre-registration §7).   NO API CALLS.  Runs once.

    .venv\\Scripts\\python.exe analysis\\equivalence_v2\\make_author_check.py

5 rows from label_source = script and 5 from label_source = llm in question_equivalence_v2.csv, each drawn without
replacement from ids sorted alphabetically with numpy default_rng(20261018) (script first, then llm, same generator),
then shown in one order shuffled with random.Random(20261018).  Writes author_check_set.csv (with the source, not
shown by the tool) and an empty author_check.csv.  Refuses to overwrite.
"""
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import review_tool_v2 as rt

SEED = 20261018


def main():
    if os.path.exists(rt.CHECK) or os.path.exists(rt.CHECK_SET):
        sys.exit("author_check files already exist - the check set is fixed; not redrawing")
    v2 = rt.rd(rt.V2)
    rng = np.random.default_rng(SEED)
    picked = []
    for src in ("script", "llm"):
        ids = sorted(v2[v2.label_source == src].question_id)
        picked += [(q, src) for q in rng.choice(ids, 5, replace=False).tolist()]
    random.Random(SEED).shuffle(picked)
    cs = pd.DataFrame({"order": range(1, 11), "question_id": [q for q, _ in picked], "label_source": [s for _, s in picked]})
    cs.to_csv(rt.CHECK_SET, index=False, encoding=rt.ENC)
    ck = pd.DataFrame({"order": cs.order.astype(str), "question_id": cs.question_id})
    for c in rt.COLS[2:]:
        ck[c] = ""
    rt.write_atomic(ck, rt.CHECK)
    print(cs.label_source.value_counts().to_dict())


if __name__ == "__main__":
    main()
