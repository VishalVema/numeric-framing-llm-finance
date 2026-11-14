"""
build_manual_sheets.py -- hand-classification sheets for the flip analysis. NO API CALLS.

    python analysis/build_manual_sheets.py

Writes (UTF-8 with BOM so Excel shows symbols correctly):
  analysis/flip_manual_sheet.csv        one row per odd-one-out NO (rows of flip_classification.csv)
  analysis/flip_manual_sheet_twoNO.csv  one row per NO answer in triplets with two NOs and one YES

Contexts are rebuilt with the run's own build_context / build_context_tatqa (extracted from
thesis_validation.py via ast), on the questions selected by the run's own loaders.
Reads flip_classification.csv and thesis_results.csv; modifies neither.
"""
import ast
import contextlib
import io
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
FRAMINGS = ["absolute", "relative", "ratio"]
VALID = {"YES", "NO"}
COLUMNS = ["row_id", "question_id", "dataset", "model", "framing", "context", "operands_note",
           "reasoning", "other_answers", "recomputed", "my_verdict", "my_notes", "auto_verdict"]


def run_functions():
    src = os.path.join(ROOT, "thesis_validation.py")
    want = {"_count_numeric_tokens", "_is_suitable_finqa", "load_finqa", "_is_suitable_tatqa",
            "load_tatqa", "build_context", "build_context_tatqa"}
    consts = {"NUM_FINQA_QUESTIONS", "NUM_TATQA_QUESTIONS", "COMPARATIVE_WORDS", "FRAMING_OPS"}
    nodes = [n for n in ast.parse(open(src, encoding="utf-8").read()).body
             if (isinstance(n, ast.FunctionDef) and n.name in want)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in consts for t in n.targets))]
    ns = {"re": re, "os": os, "json": json}
    exec(compile(ast.Module(nodes, []), src, "exec"), ns)
    return ns


# --------------------------------------------------------------------------- #
# "recomputed": the two main quantities = the first two distinct figures quoted in the
# reasoning that also appear in the context (so the model's own arithmetic is skipped)
# --------------------------------------------------------------------------- #
NUM = re.compile(r"(?P<neg>[-−–]\s?\$?|\$\s?-|\()?\$?\s?(?P<n>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
                 r"(?P<suf>\s?(?:%|x(?![A-Za-z])|×|[‑-]?times\b|[‑-]?fold\b))?")


def _val(s):
    return float(s.replace(",", ""))


def _is_year(m):
    return re.fullmatch(r"(19|20)\d\d", m.group("n")) is not None


def context_values(ctx):
    return {_val(m.group("n")) for m in NUM.finditer(ctx) if not _is_year(m)}


def main_quantities(reasoning, ctx_vals):
    picked = []
    for m in NUM.finditer(reasoning):
        suf = (m.group("suf") or "").strip()
        if suf and suf != "%":          # multipliers are what is being tested, not data
            continue
        if _is_year(m) or ("." not in m.group("n") and "," not in m.group("n") and _val(m.group("n")) < 10):
            continue
        if re.search(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s*$",
                     reasoning[:m.start("n")]):
            continue  # day of month, e.g. "May 31, 2013"
        v = _val(m.group("n"))
        if v not in ctx_vals:
            continue
        # sign only from an explicit minus: "2014 (285.37)" is an aside, not an accounting negative;
        # and "231.0 M − 192.2 M" / "482 – 75" is subtraction, not a negative number
        neg = m.group("neg") or ""
        binary = re.search(r"\d\s*(?:(?:M|B|K|k|m|bn|mn|million|billion|thousand|%)\b\.?\s*)?\)?\s*$",
                           reasoning[:m.start()])
        signed = -v if neg and neg != "(" and not binary else v
        if all(abs(abs(signed) - abs(p)) > 1e-12 for p in picked):  # same value with flipped sign = same figure
            picked.append(signed)
        if len(picked) == 2:
            return picked
    return None


def recomputed(reasoning, ctx_vals):
    q = main_quantities(reasoning, ctx_vals)
    if not q:
        return ""
    a, b = q
    parts = [f"A={a:g}, B={b:g} (first two figures in the reasoning that also occur in the context; "
             f"sign only where an explicit minus is written)",
             f"A-B={a - b:.5f}"]
    if b:
        parts += [f"A/B={a / b:.5f}", f"(A-B)/B={(a - b) / b * 100:.5f}%"]
    if a:
        parts += [f"B/A={b / a:.5f}", f"(B-A)/A={(b - a) / a * 100:.5f}%"]
    return " | ".join(parts)


# --------------------------------------------------------------------------- #
def main():
    ns = run_functions()
    with contextlib.redirect_stdout(io.StringIO()):
        fq = ns["load_finqa"](os.path.join(ROOT, "data", "finqa"), n=150)
        tq = ns["load_tatqa"](os.path.join(ROOT, "data", "tatqa"), n=50)
    raw = json.load(open(os.path.join(ROOT, "data", "tatqa", "tatqa_dataset_train.json"), encoding="utf-8"))
    deriv = {q["uid"]: q.get("derivation", "") for rec in raw for q in rec["questions"]}
    ctx, ops = {}, {}
    for e in fq:
        ctx[e["id"]] = ns["build_context"](e)
        ops[e["id"]] = "FinQA program: " + e["qa"]["program"]
    for e in tq:
        ctx[e["id"]] = ns["build_context_tatqa"](e)
        ops[e["id"]] = "TAT-QA derivation: " + deriv.get(e["id"], "")
    ctx_vals = {q: context_values(c) for q, c in ctx.items()}

    r = pd.read_csv(os.path.join(ROOT, "final_run", "thesis_results.csv"), keep_default_na=False)
    assert set(r.question_id) == set(ctx), "selected IDs do not match the run"
    answers = {(q, m): dict(zip(g.framing_type, g.answer)) for (q, m), g in r.groupby(["question_id", "model"])}

    def row(rid, qid, ds, model, framing, reasoning, auto):
        others = "; ".join(f"{f}={answers[(qid, model)][f]}" for f in FRAMINGS if f != framing)
        return {"row_id": rid, "question_id": qid, "dataset": ds, "model": model, "framing": framing,
                "context": ctx[qid], "operands_note": ops[qid], "reasoning": reasoning,
                "other_answers": others, "recomputed": recomputed(reasoning, ctx_vals[qid]),
                "my_verdict": "", "my_notes": "", "auto_verdict": auto}

    # sheet 1: the 84 odd-one-out NOs, in flip_classification.csv order
    fc = pd.read_csv(os.path.join(OUT, "flip_classification.csv"), keep_default_na=False)
    s1 = pd.DataFrame([row(f"O{i:03d}", x.question_id, x.dataset, x.model, x.framing, x.reasoning, x.verdict)
                       for i, x in enumerate(fc.itertuples(), 1)], columns=COLUMNS)

    # sheet 2: triplets with two NOs and one YES -> one row per NO
    rows, i = [], 0
    for (qid, model), g in r.groupby(["question_id", "model"], sort=False):
        a = list(g.answer)
        if all(x in VALID for x in a) and a.count("NO") == 2:
            for x in g[g.answer == "NO"].itertuples():
                i += 1
                rows.append(row(f"T{i:03d}", qid, x.dataset_source, model, x.framing_type, x.reasoning, ""))
    s2 = pd.DataFrame(rows, columns=COLUMNS)

    for df, name in ((s1, "flip_manual_sheet.csv"), (s2, "flip_manual_sheet_twoNO.csv")):
        df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
