"""
hypothesis_tests.py -- do the three framings change the YES/NO answers?   NO API CALLS.  Writes only
analysis/hypothesis_tests.txt.

    .venv\\Scripts\\python.exe analysis\\hypothesis_tests.py

Data: final_run/thesis_results.csv (main run). Per model, complete triplets only (all three answers YES or NO).
PRIMARY = EQUIVALENT questions under classification v2 (analysis/equivalence_v2/question_equivalence_v2.csv);
SECONDARY = all 200 questions.  YES is coded 1, NO 0.

1. Cochran's Q across the three framings (absolute, relative, ratio): H0 = the share of YES is the same in all three.
   Q = (k-1) * (k * sum_j C_j^2 - N^2) / (k * N - sum_i R_i^2), df = k - 1 = 2, p from the chi-square distribution.
   C_j = YES count in framing j, R_i = YES count in triplet i, N = total YES count.
   Effect size: Kendall's W = Q / (n * (k - 1)) (n = complete triplets).
2. Pairwise McNemar tests, EXACT version: two-sided binomial test of b against b + c with p = 0.5, where
   b = YES in the first framing and NO in the second, c = the reverse.  Bonferroni adjustment over the 3 pairs within
   each model (p_adj = min(1, 3p)).  Effect size: proportion of discordant pairs = (b + c) / n.
   The exact test has no degrees of freedom; the McNemar chi-square (b - c)^2 / (b + c), df = 1, is listed for reference.
No adjustment is made across models or across the two question sets.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

A = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(A)
FR = ["absolute", "relative", "ratio"]
PAIRS = [("absolute", "relative", "abs-rel"), ("relative", "ratio", "rel-ratio"), ("absolute", "ratio", "abs-ratio")]
MODELS = [("openai/gpt-oss-120b", "gpt-oss-120b"), ("openai/gpt-oss-20b:free", "gpt-oss-20b"),
          ("qwen/qwen3-235b-a22b", "Qwen3-235B-A22B")]
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def cochran_q(x):
    """x: n x k array of 0/1."""
    n, k = x.shape
    C, R = x.sum(axis=0), x.sum(axis=1)
    N = x.sum()
    den = k * N - (R ** 2).sum()
    if den == 0:                       # every triplet answered the same in all framings
        return 0.0, k - 1, 1.0, 0.0
    q = (k - 1) * (k * (C ** 2).sum() - N ** 2) / den
    return q, k - 1, float(chi2.sf(q, k - 1)), q / (n * (k - 1))


def fmt_p(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def main():
    res = rd(os.path.join(ROOT, "final_run", "thesis_results.csv"))
    v2 = rd(os.path.join(A, "equivalence_v2", "question_equivalence_v2.csv"))
    sets = [("PRIMARY: EQUIVALENT questions (classification v2, 145 questions)",
             set(v2[v2.group == "EQUIVALENT"].question_id)),
            ("SECONDARY: all 200 questions", set(v2.question_id))]
    L = ["=== Hypothesis tests: do the three framings change the YES/NO answers? ===",
         "Source: final_run/thesis_results.csv (main run). Per model, complete triplets only. YES = 1, NO = 0.",
         "Cochran's Q (df = 2) with Kendall's W = Q / (n(k-1)); pairwise exact McNemar (two-sided binomial on the",
         "discordant pairs), Bonferroni over the 3 pairs within each model; effect size = discordant pairs / n.",
         "b = YES in the first framing and NO in the second; c = NO then YES. No adjustment across models or question sets.",
         ""]
    for title, qids in sets:
        L.append(f"--- {title} ---")
        for slug, name in MODELS:
            d = res[(res.model == slug) & res.question_id.isin(qids)]
            w = d.pivot_table(index="question_id", columns="framing_type", values="answer", aggfunc="first")[FR]
            w = w[w.isin(["YES", "NO"]).all(axis=1)]
            x = (w == "YES").to_numpy(int)
            n = len(x)
            q, df, p, kw = cochran_q(x)
            yes = x.mean(axis=0)
            L.append(f"  {name}  (complete triplets n = {n}; share YES abs / rel / ratio = "
                     f"{100 * yes[0]:.1f}% / {100 * yes[1]:.1f}% / {100 * yes[2]:.1f}%)")
            L.append(f"    Cochran's Q = {q:.3f}, df = {df}, p = {fmt_p(p)}, Kendall's W = {kw:.3f}")
            for a, b_, lab in PAIRS:
                ia, ib = FR.index(a), FR.index(b_)
                b = int(((x[:, ia] == 1) & (x[:, ib] == 0)).sum())
                c = int(((x[:, ia] == 0) & (x[:, ib] == 1)).sum())
                m = b + c
                pe = binomtest(b, m, 0.5).pvalue if m else 1.0
                padj = min(1.0, 3 * pe)
                chi = (b - c) ** 2 / m if m else 0.0
                L.append(f"    McNemar {lab:<9} b = {b:>2}, c = {c:>2} (discordant {m:>2}/{n} = {100 * m / n:.1f}%)  "
                         f"exact p = {fmt_p(pe)}, Bonferroni p = {fmt_p(padj)}  [chi-square {chi:.3f}, df = 1, for reference]")
            L.append("")
    txt = "\n".join(L)
    open(os.path.join(A, "hypothesis_tests.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
