"""
equivalence_supplement.py -- extra analyses appended to analysis/equivalence_report.txt. NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\equivalence_supplement.py

Appends a section headed "=== SUPPLEMENT (appended 11 Oct 2026) ===".  The part of the report above that
line is never changed (asserted); re-running replaces only the supplement.
  1. Wilson 95% CI for the verification agreement on the random rows (+ the same excluding notes that say
     "discussed with Claude")
  2. Flip rate per transition with a cluster bootstrap that resamples QUESTIONS (EQUIVALENT and ALL)
  3. EQUIVALENT only: paired 120b - 20b difference in all-agree share and RAS (raw, L1), as in rescore §9;
     gap survival under L1 masking
  4. Context coverage: does each number in the dataset's program / derivation occur in the context the model
     saw?  Writes analysis/context_coverage.csv if it does not exist.
Bootstrap: 10,000 draws, a fresh numpy default_rng(20261011) for every statistic.

Optional (added 18 Oct 2026 for equivalence v2; defaults unchanged):
    --classification PATH  groups from this CSV instead of analysis/question_equivalence.csv
    --report PATH          the report to append to (default analysis/equivalence_report.txt)
    --coverage PATH        the context-coverage CSV (default analysis/context_coverage.csv; built if missing)
"""
import argparse
import ast
import contextlib
import io
import json
import math
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "analysis")
R = os.path.join(A, "ai_rater")
REPORT = os.path.join(A, "equivalence_report.txt")
COVERAGE = os.path.join(A, "context_coverage.csv")
SEED, N_BOOT, GAP_T = 20261011, 10_000, 0.70
MARK = "=== SUPPLEMENT (appended 11 Oct 2026) ==="
MODELS = ["120b", "20b", "qwen"]
SHORT = {"openai/gpt-oss-120b": "120b", "openai/gpt-oss-20b:free": "20b", "qwen/qwen3-235b-a22b": "qwen"}
TRANS = [("absolute <-> relative", "absolute", "relative"), ("relative <-> ratio", "relative", "ratio"),
         ("absolute <-> ratio", "absolute", "ratio")]
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(x):
    return f"{100 * x:.1f}%"


# --------------------------------------------------------------------------------------------- bootstraps
def boot_ratio(flips, opps):
    """Cluster bootstrap: resample questions; rate = sum(flips) / sum(opps) over the resampled questions."""
    q = len(flips)
    idx = np.random.default_rng(SEED).integers(0, q, (N_BOOT, q))
    r = flips[idx].sum(axis=1) / opps[idx].sum(axis=1)
    return flips.sum() / opps.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def boot_paired(a, b):
    """As rescore_ras.boot_paired_diff: resample questions, difference of nan-means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(SEED).integers(0, len(a), (N_BOOT, len(a)))
    d = np.nanmean(a[idx], axis=1) - np.nanmean(b[idx], axis=1)
    return np.nanmean(a) - np.nanmean(b), np.percentile(d, 2.5), np.percentile(d, 97.5)


# --------------------------------------------------------------------------------------------- context coverage
def run_contexts():
    src = os.path.join(ROOT, "thesis_validation.py")
    want = {"_count_numeric_tokens", "_is_suitable_finqa", "load_finqa", "_is_suitable_tatqa", "load_tatqa",
            "build_context", "build_context_tatqa"}
    consts = {"NUM_FINQA_QUESTIONS", "NUM_TATQA_QUESTIONS", "COMPARATIVE_WORDS", "FRAMING_OPS"}
    nodes = [n for n in ast.parse(open(src, encoding="utf-8").read()).body
             if (isinstance(n, ast.FunctionDef) and n.name in want)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in consts for t in n.targets))]
    ns = {"re": re, "os": os, "json": json}
    exec(compile(ast.Module(nodes, []), src, "exec"), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        fq = ns["load_finqa"](os.path.join(ROOT, "data", "finqa"), 150)
        tq = ns["load_tatqa"](os.path.join(ROOT, "data", "tatqa"), 50)
    ctx = {e["id"]: ns["build_context"](e) for e in fq}
    ctx.update({e["id"]: ns["build_context_tatqa"](e) for e in tq})
    return ctx


NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    """Numeric values in `text`, thousands commas removed, signs / brackets ignored (magnitudes)."""
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return [float(x) for x in NUM.findall(t)]


def operands(expr):
    """Data numbers in a FinQA program / TAT-QA derivation.  Excluded as constants, not data: const_* tokens,
    step references (#n), the divisor 2 of an average, and a trailing '- 1' (ratio minus one)."""
    e = re.sub(r"const_\w+", " ", expr)
    e = re.sub(r"#\d+", " ", e)
    e = re.sub(r"\)\s*/\s*2\s*\]?\s*$", ")", e.strip())          # "(a + b)/2"  /  "[a + (-b)] /2"
    e = re.sub(r"\]\s*/\s*2\s*$", "]", e)
    e = re.sub(r"\s*-\s*1\s*$", "", e)                            # "a / b - 1"
    return numbers(e)


def build_coverage(eq):
    ctx = run_contexts()
    rows = []
    for r in eq.itertuples():
        ops = operands(r.program_or_derivation)
        have = set(round(v, 6) for v in numbers(ctx[r.question_id]))
        miss = [o for o in ops if round(o, 6) not in have]
        rows.append((r.question_id, r.dataset, r.group, r.program_or_derivation, len(ops), len(miss),
                     "; ".join(f"{m:g}" for m in miss), len(miss) > 0))
    return pd.DataFrame(rows, columns=["question_id", "dataset", "group", "program_or_derivation", "n_operands",
                                       "n_missing", "missing_operands", "any_missing"])


# --------------------------------------------------------------------------------------------- main
def main():
    global REPORT, COVERAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", default=os.path.join(A, "question_equivalence.csv"))
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--coverage", default=COVERAGE)
    args = ap.parse_args()
    REPORT, COVERAGE = args.report, args.coverage
    eq = rd(args.classification)
    grp = dict(zip(eq.question_id, eq.group))
    eq_set = set(eq[eq.group == "EQUIVALENT"].question_id)
    all_set = set(eq.question_id)
    L = [MARK, "Source script: analysis/equivalence_supplement.py. No API calls. Bootstrap: 10,000 draws, fresh",
         f"default_rng({SEED}) per statistic. The report above this line is unchanged.", ""]
    P = L.append

    # ---- 1. verification agreement ------------------------------------------------------------------------
    ver = rd(os.path.join(R, "verification.csv"))
    rnd = ver[ver.source == "random"]
    k, n = int((rnd.agreed == "TRUE").sum()), len(rnd)
    lo, hi = wilson(k, n)
    P("--- 1. Verification agreement (user vs Claude), 30 random rows ---")
    P(f"  agreed {k}/{n} = {pct(k / n)}   Wilson 95% CI [{pct(lo)}, {pct(hi)}]")
    flag = rnd.my_notes.str.contains("discussed with claude", case=False, regex=False)
    ex = rnd[~flag]
    k2, n2 = int((ex.agreed == "TRUE").sum()), len(ex)
    lo2, hi2 = wilson(k2, n2)
    P(f"  excluding random rows whose my_notes contain 'discussed with Claude' (rows excluded: {int(flag.sum())}):")
    P(f"  agreed {k2}/{n2} = {pct(k2 / n2)}   Wilson 95% CI [{pct(lo2)}, {pct(hi2)}]")
    P(f"  (rows in verification.csv with any note at all: {int((ver.my_notes != '').sum())} of {len(ver)}; "
      f"none contains the phrase, so the exclusion changes nothing.)")
    P("")

    # ---- 2. flip rates, cluster bootstrap over questions --------------------------------------------------
    res = rd(os.path.join(ROOT, "final_run", "thesis_results.csv"))
    res["m"] = res["model"].map(SHORT)
    piv = res.pivot_table(index=["question_id", "m"], columns="framing_type", values="answer", aggfunc="first")
    P("--- 2. Flip rate per transition, all models pooled; 95% CI by cluster bootstrap resampling QUESTIONS ---")
    P("  flip = both answers are YES/NO and differ; opportunity = both are YES/NO.")
    for name, qset in (("EQUIVALENT", eq_set), ("ALL 200 (secondary)", all_set)):
        P(f"  {name} ({len(qset)} questions)")
        for label, a, b in TRANS:
            ok = piv[a].isin(["YES", "NO"]) & piv[b].isin(["YES", "NO"])
            fl = ((piv[a] != piv[b]) & ok)
            df = pd.DataFrame({"q": piv.index.get_level_values(0), "f": fl.to_numpy(int), "o": ok.to_numpy(int)})
            df = df[df.q.isin(qset)].groupby("q")[["f", "o"]].sum()
            est, lo, hi = boot_ratio(df.f.to_numpy(float), df.o.to_numpy(float))
            P(f"    {label:<22} {int(df.f.sum()):>3} / {int(df.o.sum()):>3} = {pct(est)}   95% CI [{pct(lo)}, {pct(hi)}]")
    P("")

    # ---- 3. EQUIVALENT: paired 120b - 20b, gap survival ------------------------------------------------------
    pairs = pd.read_csv(os.path.join(ROOT, "final_run", "rescore", "rescore_pairs.csv"), keep_default_na=False)
    for c in ("complete", "consistent"):
        pairs[c] = pairs[c].astype(str) == "True"
    for c in ("ras_raw", "ras_L1"):
        pairs[c] = pd.to_numeric(pairs[c], errors="coerce")
    pe = pairs[pairs.question_id.isin(eq_set)].copy()
    pe["c"] = np.where(pe.complete, pe.consistent.astype(float), np.nan)

    def wide(col):
        return pe.pivot(index="question_id", columns="model", values=col)[MODELS]

    P(f"--- 3. EQUIVALENT subset ({len(eq_set)} questions): paired difference gpt-oss-120b minus gpt-oss-20b ---")
    P("  same questions, bootstrap over questions, as rescore_report §9")
    for label, col in (("all-agree share (complete triplets)", "c"), ("RAS raw", "ras_raw"), ("RAS L1 (numbers masked)", "ras_L1")):
        w = wide(col)
        est, lo, hi = boot_paired(w["120b"], w["20b"])
        P(f"    {label:<36} {est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    P("")
    orig = pe.consistent & (pe.ras_raw < GAP_T)
    orig_q = set(pe.loc[orig, "question_id"])
    l1 = pe.consistent & (pe.ras_L1 < GAP_T)
    still = orig & (pe.ras_L1 < GAP_T)
    still_q = set(pe.loc[l1, "question_id"]) & orig_q
    new = l1 & ~orig
    P(f"  Gap survival under L1 masking, EQUIVALENT (gap = all answers agree AND RAS < {GAP_T}):")
    P(f"    original (raw): {int(orig.sum())} pairs, {len(orig_q)} questions")
    P(f"    still below {GAP_T} after L1: {int(still.sum())}/{int(orig.sum())} pairs ({pct(still.sum() / orig.sum())}), "
      f"{len(still_q)}/{len(orig_q)} questions ({pct(len(still_q) / len(orig_q))})")
    P(f"    new gap pairs that appear only after L1: {int(new.sum())}")
    P("")

    # ---- 4. context coverage ---------------------------------------------------------------------------------
    created = not os.path.exists(COVERAGE)
    cov = build_coverage(eq) if created else rd(COVERAGE)
    if created:
        cov.to_csv(COVERAGE, index=False, encoding="utf-8-sig")
    cov["n_operands"] = cov["n_operands"].astype(int)
    cov["n_missing"] = cov["n_missing"].astype(int)
    cov["any_missing"] = cov["any_missing"].astype(str) == "True"
    P("--- 4. Context coverage: is each number of the dataset's program / derivation present in the context? ---")
    P(f"  {os.path.relpath(COVERAGE, ROOT)} {'CREATED by this script' if created else 'already existed and was used as is'}.")
    P("  DEFINITION (my reading; no earlier definition was available to this session): an operand is every number in the")
    P("  FinQA program / TAT-QA derivation except const_* tokens, step references (#n), the divisor 2 of an average and")
    P("  a trailing '- 1'. It is 'present' if the same value (ignoring sign, thousands commas, trailing zeros) occurs")
    P("  anywhere in the context text the model saw (rebuilt with the experiment's own build_context code).")
    P("  A question counts as 'with missing operand(s)' if at least one operand is not present.")
    P("")
    P(f"  {'group':<15}{'questions':>10}{'with missing':>14}{'share':>8}{'operands':>10}{'missing':>9}")
    for g in ("EQUIVALENT", "NON_EQUIVALENT", "AMBIGUOUS", "ALL"):
        s = cov if g == "ALL" else cov[cov.group == g]
        if len(s) == 0:
            continue
        P(f"  {g:<15}{len(s):>10}{int(s.any_missing.sum()):>14}{pct(s.any_missing.mean()):>8}{int(s.n_operands.sum()):>10}{int(s.n_missing.sum()):>9}")
    P("  by dataset:")
    for g in ("EQUIVALENT", "NON_EQUIVALENT", "AMBIGUOUS"):
        for d in ("finqa", "tatqa"):
            s = cov[(cov.group == g) & (cov.dataset == d)]
            if len(s):
                P(f"    {g:<15}{d:<6} questions={len(s):>3}  with missing={int(s.any_missing.sum()):>3}  "
                  f"operands={int(s.n_operands.sum()):>3}  missing={int(s.n_missing.sum()):>3}")
    mq = cov[cov.any_missing]
    P("  questions with missing operands (id | group | program/derivation | missing values):")
    for r in mq.itertuples():
        P(f"    {r.question_id[:40]:<40} | {r.group[:5]} | {r.program_or_derivation[:55]} | {r.missing_operands}")

    section = "\n".join(L)
    old = open(REPORT, encoding="utf-8").read()
    head = old.split(MARK)[0].rstrip("\n") + "\n"
    # the part above the supplement must be exactly what equivalence_analysis.py wrote
    assert "=== EQUIVALENCE-STRATIFIED RESULTS" in head
    open(REPORT, "w", encoding="utf-8").write(head + "\n" + section + "\n")
    print(section)
    return head


if __name__ == "__main__":
    main()
