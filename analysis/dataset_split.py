"""
dataset_split.py -- Table 5.5: EQUIVALENT (v2) questions split by dataset.   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\dataset_split.py

Per model and dataset (FinQA 122, TAT-QA 23 EQUIVALENT-v2 questions), from final_run/rescore/rescore_pairs.csv:
  all-agree share = consistent / complete triplets, with n; 95% CI by bootstrap over that model's complete triplets
                    (as equivalence_analysis.boot_prop, so the figures match equivalence_report_v2.txt)
  mean RAS (raw)  = mean of ras_raw over that model's pairs with a RAS value; 95% CI by bootstrap over those pairs
Bootstrap: 10,000 draws, a fresh numpy default_rng(20261011) for every statistic (same seed as the equivalence reports).
Writes analysis/dataset_split.txt.
"""
import os

import numpy as np
import pandas as pd

A = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(A)
SEED, N_BOOT = 20261011, 10_000
MODELS = [("120b", "gpt-oss-120b"), ("20b", "gpt-oss-20b"), ("qwen", "Qwen3-235B-A22B")]


def boot_mean(x):
    x = np.asarray(x, float)
    idx = np.random.default_rng(SEED).integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    v2 = pd.read_csv(os.path.join(A, "equivalence_v2", "question_equivalence_v2.csv"), dtype=str,
                     keep_default_na=False, encoding="utf-8-sig")
    eq = v2[v2.group == "EQUIVALENT"]
    pairs = pd.read_csv(os.path.join(ROOT, "final_run", "rescore", "rescore_pairs.csv"), keep_default_na=False)
    for c in ("complete", "consistent"):
        pairs[c] = pairs[c].astype(str) == "True"
    pairs["ras_raw"] = pd.to_numeric(pairs["ras_raw"], errors="coerce")
    L = ["=== Table 5.5: EQUIVALENT (v2) questions by dataset ===",
         "Source: final_run/rescore/rescore_pairs.csv + analysis/equivalence_v2/question_equivalence_v2.csv",
         f"Bootstrap: {N_BOOT:,} draws, default_rng({SEED}) per statistic; all-agree CI resamples that model's complete",
         "triplets, RAS CI resamples that model's pairs with a RAS value.", ""]
    for ds, label in (("finqa", "FinQA"), ("tatqa", "TAT-QA")):
        q = set(eq[eq.dataset == ds].question_id)
        p = pairs[pairs.question_id.isin(q)]
        L.append(f"{label} ({len(q)} questions)")
        for m, name in MODELS:
            c = p[(p.model == m) & p.complete]
            a = boot_mean(c.consistent)
            r = p[(p.model == m) & p.ras_raw.notna()]
            s = boot_mean(r.ras_raw)
            L.append(f"  {name:<16} all-agree {int(c.consistent.sum())}/{len(c)} = {100 * a[0]:.1f}% "
                     f"[{100 * a[1]:.1f}, {100 * a[2]:.1f}]   mean RAS {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] (n={len(r)})")
        L.append("")
    txt = "\n".join(L)
    open(os.path.join(A, "dataset_split.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
