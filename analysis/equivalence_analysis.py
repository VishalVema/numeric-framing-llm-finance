"""
equivalence_analysis.py -- classify the 200 questions by framing equivalence and stratify the results. NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\equivalence_analysis.py

Pre-registered (CLAUDE.md §6 item 1d): PRIMARY analysis = EQUIVALENT group; all 200 = secondary.
Rules: analysis/equivalence_rules.md (written before classification).

Inputs (read only): thesis_validation.py loaders, data/finqa, data/tatqa, final_run/thesis_results.csv,
final_run/rescore/rescore_pairs.csv, analysis/ai_rater/flip_final_labels.csv (if present).
Outputs: analysis/question_equivalence.csv, analysis/equivalence_spotcheck.csv, analysis/equivalence_report.txt

Optional (added 18 Oct 2026 for equivalence v2; defaults unchanged):
    --classification PATH   read the groups from this CSV (question_id, dataset, program_or_derivation, question,
                            group, reason) instead of the table below; question_equivalence.csv and the spot-check
                            are then NOT written
    --report PATH           write the report here instead of analysis/equivalence_report.txt

Classification: every question judged by hand (Claude Opus 5.5, 11 Oct 2026) from the FinQA program /
TAT-QA derivation and the question text; the reason column states the basis.  Index keys F000-F149 and
T000-T049 follow the run's own selection order (load_finqa / load_tatqa).
"""
import argparse
import ast
import contextlib
import io
import json
import os
import random
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "analysis")
SEED, N_BOOT, GAP_T = 20261011, 10_000, 0.70
MODELS = ["120b", "20b", "qwen"]
SHORT = {"openai/gpt-oss-120b": "120b", "openai/gpt-oss-20b:free": "20b", "qwen/qwen3-235b-a22b": "qwen"}
TRANS = [("abs-rel", "absolute", "relative"), ("rel-ratio", "relative", "ratio"), ("abs-ratio", "absolute", "ratio")]

EQ, NE, AM = "EQUIVALENT", "NON_EQUIVALENT", "AMBIGUOUS"
PC = "percentage change of the same line item at two dates"
DF = "difference of the same line item at two dates"
RT = "ratio of the same line item at two dates"
PCC = "pre-computed change divided by its base value: percentage change of the same quantity"
ENT = "same measure for two comparable entities"
SH = "share of a total (part / whole)"
AVG = "average of two values"
SUM = "sum of values (a single total)"
DIFF_ITEMS = "comparison of different line items"
MULTI = "multi-step arithmetic beyond one comparison"
SINGLE = "single adjusted value, not a comparison of two values"

C = {
    "F000": (EQ, PC), "F001": (EQ, PC + "; note: program divides by 1.6 twice (dataset bug), but the compared quantity is one item at two dates"),
    "F002": (EQ, PC), "F003": (NE, MULTI + ": shares x price, a single value"), "F004": (EQ, DF), "F005": (EQ, PC),
    "F006": (EQ, DF), "F007": (EQ, PC), "F008": (EQ, PC), "F009": (EQ, PC + " (index value)"), "F010": (EQ, PC),
    "F011": (EQ, PC), "F012": (EQ, PC), "F013": (EQ, PC), "F014": (EQ, PC), "F015": (NE, DIFF_ITEMS + ": LIFO adjustment / FIFO inventory"),
    "F016": (EQ, PC), "F017": (EQ, PC), "F018": (EQ, PC + " (program divides by the later value)"), "F019": (NE, SH),
    "F020": (EQ, DF), "F021": (EQ, PC), "F022": (EQ, PC), "F023": (EQ, PC), "F024": (EQ, PCC + " (ATOI improvement 13 / 2013 ATOI 167)"),
    "F025": (EQ, PC), "F026": (EQ, PC), "F027": (EQ, DF), "F028": (EQ, DF), "F029": (EQ, DF), "F030": (NE, SH),
    "F031": (EQ, DF), "F032": (EQ, PC), "F033": (EQ, PC), "F034": (EQ, DF), "F035": (EQ, PC), "F036": (EQ, PC),
    "F037": (EQ, PC + " (first step only converts units)"), "F038": (EQ, PC), "F039": (EQ, DF), "F040": (EQ, PC), "F041": (EQ, PC),
    "F042": (EQ, PC), "F043": (NE, MULTI + ": implied total value from an ownership change"),
    "F044": (EQ, DF + " (question says 'growth rate', program gives the difference)"),
    "F045": (NE, MULTI + ": difference between two segments' growth rates"), "F046": (EQ, RT), "F047": (EQ, PC), "F048": (EQ, PC),
    "F049": (EQ, PC), "F050": (NE, SH + ": wholesale revenue change / total revenue change"), "F051": (EQ, DF), "F052": (EQ, PC),
    "F053": (EQ, DF + " (question says 'percent change', program gives the difference)"), "F054": (EQ, PC + " (share price at two dates)"),
    "F055": (AM, "question asks a growth rate but the program divides the earlier value by the change (91 / (298 - 91)); program and question disagree"),
    "F056": (NE, SH + ": fuel recovery / net revenue change"), "F057": (EQ, PC), "F058": (EQ, PC), "F059": (EQ, PC), "F060": (EQ, PC),
    "F061": (NE, SH + " and " + MULTI + ": one item's change / total expense change"), "F062": (EQ, DF + " (rate, percentage points)"),
    "F063": (EQ, PC + " (index value)"), "F064": (EQ, PCC + " (change 28.5 / 2008 value 39.2)"),
    "F065": (NE, MULTI + ": difference between two indices' percentage changes"), "F066": (EQ, PC), "F067": (EQ, PC + " (a ratio measure at two dates)"),
    "F068": (EQ, DF), "F069": (EQ, DF), "F070": (EQ, PC), "F071": (EQ, DF), "F072": (NE, DIFF_ITEMS + ": decrease in tax positions / end balance"),
    "F073": (EQ, PC + " (share price at two points in time)"), "F074": (EQ, PC), "F075": (NE, SH + ": volume/weather / revenue change"),
    "F076": (EQ, DF), "F077": (EQ, PC), "F078": (EQ, PC), "F079": (EQ, PC + " (program divides by the later value)"), "F080": (EQ, PC),
    "F081": (EQ, PC), "F082": (EQ, PC), "F083": (EQ, PC), "F084": (EQ, DF), "F085": (EQ, PC), "F086": (EQ, DF), "F087": (EQ, DF),
    "F088": (AM, "question asks the change in rent per square foot, but the program is a product (4.19 x 3.96), not two values of the quantity"),
    "F089": (EQ, PC), "F090": (EQ, DF), "F091": (EQ, DF), "F092": (EQ, PCC + " (change 16.5 / 2007 value 22.1)"), "F093": (EQ, PC),
    "F094": (EQ, PC), "F095": (EQ, PC), "F096": (EQ, PC), "F097": (EQ, PC), "F098": (NE, MULTI + ": products of sales and shares"),
    "F099": (EQ, PC), "F100": (EQ, PC),
    "F101": (AM, "44 / 6,226 is called a percentage increase in fuel expense, but it cannot be confirmed that 44 is a change in the same quantity as 6,226"),
    "F102": (EQ, DF), "F103": (EQ, DF + " (inventories at two dates; question frames it as the cash-flow effect)"), "F104": (EQ, PC),
    "F105": (EQ, PC), "F106": (EQ, PC), "F107": (EQ, PC), "F108": (EQ, DF + " (ratio measure, percentage points)"),
    "F109": (EQ, PC + " (as ratio minus 1)"), "F110": (NE, DIFF_ITEMS + ": FX impact / multi-asset value"), "F111": (EQ, RT.replace("line item at two dates", "measure") + "; " + ENT + " (operating-profit increase of two segments)"),
    "F112": (EQ, PC), "F113": (NE, DIFF_ITEMS + ": service and interest cost effect / obligation effect"), "F114": (EQ, PC),
    "F115": (NE, MULTI + ": projected value"), "F116": (EQ, DF + " (rate, percentage points)"), "F117": (EQ, PC),
    "F118": (EQ, DF + " (sign-handling steps only)"), "F119": (EQ, PC + " (index value)"), "F120": (EQ, DF), "F121": (EQ, PC),
    "F122": (EQ, PC), "F123": (EQ, DF), "F124": (EQ, PC + " (as ratio minus 1)"), "F125": (EQ, PC + " (program divides by the later value)"),
    "F126": (EQ, DF), "F127": (EQ, DF), "F128": (EQ, PC), "F129": (EQ, PC), "F130": (EQ, PC),
    "F131": (EQ, DF + " (question says 'percentage change', program gives the difference)"), "F132": (EQ, PC), "F133": (EQ, PC),
    "F134": (EQ, DF + " (same measure for two quarters)"), "F135": (EQ, PC), "F136": (EQ, PC), "F137": (EQ, RT), "F138": (EQ, PC),
    "F139": (EQ, PC), "F140": (EQ, DF), "F141": (EQ, PC), "F142": (NE, SH), "F143": (EQ, PC),
    "F144": (NE, MULTI + ": projected value from a rate of change"), "F145": (EQ, PC + " (program uses 2010 vs 2009 although the question says 2008 to 2009)"),
    "F146": (EQ, DF), "F147": (EQ, RT), "F148": (EQ, PC + " (index value)"), "F149": (EQ, DF),
    "T000": (EQ, DF), "T001": (EQ, PC), "T002": (NE, SUM + " of two years' rates"), "T003": (EQ, DF + " (rate; question says 'percentage change')"),
    "T004": (EQ, DF), "T005": (NE, SINGLE + " (2018 figure minus a one-off charge)"), "T006": (NE, SINGLE + " (2017 figure minus a one-off charge)"),
    "T007": (NE, DIFF_ITEMS + ": available lines of credit minus a committed amount"), "T008": (EQ, DF.replace("line item at two dates", "measure") + "; " + ENT + " (EBITDA of two segments)"),
    "T009": (NE, DIFF_ITEMS + ": total assets minus goodwill"), "T010": (EQ, DF.replace("line item at two dates", "measure") + "; " + ENT + " (D&A of two segments)"),
    "T011": (EQ, DF), "T012": (NE, AVG), "T013": (EQ, DF), "T014": (EQ, PC), "T015": (NE, AVG), "T016": (NE, AVG), "T017": (NE, AVG),
    "T018": (EQ, DF), "T019": (NE, AVG), "T020": (EQ, PC), "T021": (EQ, PC), "T022": (NE, AVG), "T023": (EQ, DF), "T024": (EQ, DF),
    "T025": (EQ, DF), "T026": (EQ, PC), "T027": (NE, AVG), "T028": (NE, AVG), "T029": (NE, AVG), "T030": (NE, SH),
    "T031": (NE, SH + " (of a sum)"), "T032": (NE, SUM), "T033": (NE, DIFF_ITEMS + ": foreign-item deferred tax assets / valuation allowance"),
    "T034": (EQ, DF), "T035": (EQ, DF), "T036": (EQ, DF), "T037": (NE, SUM), "T038": (NE, SUM), "T039": (NE, AVG), "T040": (NE, AVG),
    "T041": (NE, AVG), "T042": (NE, AVG), "T043": (EQ, DF.replace("line item at two dates", "measure") + "; " + ENT + " (revenue of two countries)"),
    "T044": (EQ, DF), "T045": (EQ, PC), "T046": (NE, SH), "T047": (NE, SH), "T048": (NE, SH), "T049": (EQ, PC + " (as ratio minus 1)"),
}


def run_loaders():
    src = os.path.join(ROOT, "thesis_validation.py")
    want = {"_count_numeric_tokens", "_is_suitable_finqa", "load_finqa", "_is_suitable_tatqa", "load_tatqa"}
    consts = {"NUM_FINQA_QUESTIONS", "NUM_TATQA_QUESTIONS", "COMPARATIVE_WORDS", "FRAMING_OPS"}
    nodes = [n for n in ast.parse(open(src, encoding="utf-8").read()).body
             if (isinstance(n, ast.FunctionDef) and n.name in want)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in consts for t in n.targets))]
    ns = {"re": re, "os": os, "json": json}
    exec(compile(ast.Module(nodes, []), src, "exec"), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        return ns["load_finqa"](os.path.join(ROOT, "data", "finqa"), 150), ns["load_tatqa"](os.path.join(ROOT, "data", "tatqa"), 50)


def classify():
    fq, tq = run_loaders()
    raw = json.load(open(os.path.join(ROOT, "data", "tatqa", "tatqa_dataset_train.json"), encoding="utf-8"))
    der = {q["uid"]: q.get("derivation", "") for rec in raw for q in rec["questions"]}
    rows = []
    for i, e in enumerate(fq):
        g, why = C[f"F{i:03d}"]
        rows.append((e["id"], "finqa", e["qa"]["program"], e["qa"]["question"].replace("\\n", " ").strip(), g, why))
    for i, e in enumerate(tq):
        g, why = C[f"T{i:03d}"]
        rows.append((e["id"], "tatqa", der[e["id"]].strip(), e["qa"]["question"].strip(), g, why))
    assert len(rows) == 200 == len(C)
    return pd.DataFrame(rows, columns=["question_id", "dataset", "program_or_derivation", "question", "group", "reason"])


# ----------------------------------------------------------------------------------------------- stats
def boot_prop(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    idx = np.random.default_rng(SEED).integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_cluster_mean(df, col):
    """Mean of col over model-question pairs; 95% CI by resampling QUESTIONS (pairs of one question move together)."""
    d = df[df[col].notna()]
    if d.empty:
        return None
    qs = d["question_id"].unique()
    sums = d.groupby("question_id")[col].sum().reindex(qs).to_numpy()
    cnts = d.groupby("question_id")[col].count().reindex(qs).to_numpy()
    idx = np.random.default_rng(SEED).integers(0, len(qs), (N_BOOT, len(qs)))
    m = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return d[col].mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, pct=False):
    if t is None:
        return "n/a"
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.3f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification")
    ap.add_argument("--report", default=os.path.join(A, "equivalence_report.txt"))
    args = ap.parse_args()
    if args.classification:
        eq = pd.read_csv(args.classification, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        eq = eq[["question_id", "dataset", "program_or_derivation", "question", "group", "reason"]]
        assert len(eq) == 200 and eq.question_id.is_unique
    else:
        eq = classify()
        eq.to_csv(os.path.join(A, "question_equivalence.csv"), index=False, encoding="utf-8-sig")
        pick = sorted(random.Random(SEED).sample(range(len(eq)), 20))
        eq.iloc[pick].to_csv(os.path.join(A, "equivalence_spotcheck.csv"), index=False, encoding="utf-8-sig")
    grp = dict(zip(eq.question_id, eq.group))

    res = pd.read_csv(os.path.join(ROOT, "final_run", "thesis_results.csv"), dtype=str, keep_default_na=False)
    res["m"] = res["model"].map(SHORT)
    pairs = pd.read_csv(os.path.join(ROOT, "final_run", "rescore", "rescore_pairs.csv"), keep_default_na=False)
    for c in ("complete", "consistent"):
        pairs[c] = pairs[c].astype(str) == "True"
    for c in ("ras_raw", "ras_L1"):
        pairs[c] = pd.to_numeric(pairs[c], errors="coerce")
    pairs["group"] = pairs["question_id"].map(grp)
    assert pairs["group"].notna().all() and set(res.question_id) == set(grp)

    final_path = os.path.join(A, "ai_rater", "flip_final_labels.csv")
    final = (pd.read_csv(final_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
             if os.path.exists(final_path) else None)

    L = []
    P = L.append
    P("=== EQUIVALENCE-STRATIFIED RESULTS (post-hoc, no API calls) ===")
    P(f"seed {SEED} | bootstrap draws {N_BOOT} | gap threshold RAS < {GAP_T}")
    P("Pre-registered (CLAUDE.md §6, 1d): PRIMARY = EQUIVALENT; ALL 200 = secondary. Rules: analysis/equivalence_rules.md"
      if not args.classification else
      f"Classification: {os.path.relpath(args.classification, ROOT)} (PRIMARY = EQUIVALENT; ALL 200 = secondary)")
    P("All-agree CI: resampling complete triplets of that model. RAS CI: resampling questions (all model pairs of a")
    P("question move together). Flip opportunity: both answers of the transition are YES/NO.")
    P("")
    P("Group sizes (questions):  " + "  ".join(f"{g}={int((eq.group == g).sum())}" for g in (EQ, NE, AM))
      + f"  | finqa: " + " ".join(f"{g[:3]}={int(((eq.group == g) & (eq.dataset == 'finqa')).sum())}" for g in (EQ, NE, AM))
      + f" | tatqa: " + " ".join(f"{g[:3]}={int(((eq.group == g) & (eq.dataset == 'tatqa')).sum())}" for g in (EQ, NE, AM)))
    P("")

    for g in (EQ, NE, AM, "ALL"):
        for scope in ("all", "finqa", "tatqa"):
            qset = set(eq.question_id) if g == "ALL" else set(eq[eq.group == g].question_id)
            if scope != "all":
                qset &= set(eq[eq.dataset == scope].question_id)
            title = f"--- {g}{' (primary)' if g == EQ else ' (secondary: all 200 questions)' if g == 'ALL' else ''} | dataset: {scope} ---"
            P(title)
            P(f"  questions: {len(qset)}")
            if not qset:
                P("")
                continue
            pp = pairs[pairs.question_id.isin(qset)]
            P("  all-agree share on complete triplets, by model:")
            for m in MODELS:
                s = pp[(pp.model == m) & pp.complete]
                P(f"    {m:>4}: {int(s.consistent.sum())}/{len(s)} = {fmt(boot_prop(s.consistent), pct=True)}")
            rr = res[res.question_id.isin(qset)]
            piv = rr.pivot_table(index=["question_id", "m"], columns="framing_type", values="answer", aggfunc="first")
            P("  flips per transition (all models pooled): flips / opportunities")
            for name, a, b in TRANS:
                ok = piv[a].isin(["YES", "NO"]) & piv[b].isin(["YES", "NO"])
                P(f"    {name:<9}: {int((piv[a][ok] != piv[b][ok]).sum())} / {int(ok.sum())}")
            P(f"  gap (all three answers agree AND RAS < {GAP_T}): model-question pairs / questions (out of {len(pp)} pairs, {len(qset)} questions)")
            for v in ("raw", "L1"):
                gm = pp.consistent & (pp[f"ras_{v}"] < GAP_T)
                P(f"    {v:>3}: pairs={int(gm.sum())}  questions={pp.loc[gm, 'question_id'].nunique()}")
            P(f"  mean RAS (all models pooled): raw={fmt(boot_cluster_mean(pp, 'ras_raw'))}  L1={fmt(boot_cluster_mean(pp, 'ras_L1'))}")
            if final is None:
                P("  final_verdict distribution: NOT COMPUTED - analysis/ai_rater/flip_final_labels.csv does not exist")
            else:
                fv = final[final.question_id.isin(qset)]
                vc = fv["final_verdict"].value_counts()
                order = ["ROUNDING_REJECTION", "GENERATOR_ERROR", "MODEL_ERROR", "UNCLEAR"]
                P(f"  final_verdict distribution (NO answers in disagreeing triplets, n={len(fv)}): "
                  + "  ".join(f"{v}={int(vc.get(v, 0))}" for v in order))
            P("")

    report = "\n".join(L)
    open(args.report, "w", encoding="utf-8").write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
