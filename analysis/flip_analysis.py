"""
flip_analysis.py -- are the odd-one-out NO answers model errors or generator errors? NO API CALLS.

    python analysis/flip_analysis.py

Reads final_run/thesis_results.csv (read-only) and the raw datasets; writes to analysis/:
  recovered_labels.csv     question_id, dataset, label (recovered from answer + ground_truth_match)
  correct_figures.csv      per question: operands, rule, correct absolute / relative / ratio
  odd_one_out.csv          every odd answer out in a complete, disagreeing triplet
  flip_classification.csv each odd-one-out NO with a verdict
  flip_report.txt          counts for the write-up

Questions are selected with the run's own loaders (load_finqa / load_tatqa, extracted from
thesis_validation.py via ast), so the IDs are exactly those of the run.
"""
import ast
import collections
import contextlib
import io
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis")
RESULTS = os.path.join(ROOT, "final_run", "thesis_results.csv")
SEED = 20260930
FRAMINGS = ["absolute", "relative", "ratio"]
VALID = {"YES", "NO"}


# --------------------------------------------------------------------------- #
# Run loaders
# --------------------------------------------------------------------------- #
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
        fq = ns["load_finqa"](os.path.join(ROOT, "data", "finqa"), n=150)
        tq = ns["load_tatqa"](os.path.join(ROOT, "data", "tatqa"), n=50)
    return fq, tq


# --------------------------------------------------------------------------- #
# Task 3: operands -> correct figure per framing
# --------------------------------------------------------------------------- #
def _num(s):
    s = s.strip().replace(",", "").replace("$", "")
    if re.fullmatch(r"\(?-?\d+(?:\.\d+)?\)?", s):
        return float(s.strip("()"))
    return None


def figures(new, old):
    return {"absolute": new - old,
            "relative": (new - old) / old * 100 if old else None,
            "ratio": new / old if old else None}


def resolve(kind, a=None, b=None, base=None):
    """
    kind:
      'change'  -- base known: old=base, new=the other operand -> all three framings, signed
      'diff'    -- subtraction only, base unknown -> only |absolute|; relative/ratio UNRESOLVABLE
    """
    if kind == "change":
        new = a if base == b else b
        f = figures(new, base)
        return {"old": base, "new": new, **f, "signed": True}
    if kind == "diff":
        return {"old": None, "new": None, "absolute": abs(a - b), "relative": None, "ratio": None,
                "signed": False}


def parse_finqa(program):
    steps = re.findall(r"(\w+)\(([^)]*)\)", program)
    steps = [(op, [x.strip() for x in args.split(",")]) for op, args in steps]
    # a trailing "x100" only converts to a percentage -- it adds no operand
    if len(steps) > 1 and steps[-1][0] == "multiply" and steps[-1][1][1] == "const_100" \
            and steps[-1][1][0].startswith("#"):
        steps = steps[:-1]
    ops = [s[0] for s in steps]
    if ops == ["subtract", "divide"]:
        a, b = map(_num, steps[0][1])
        x, c = steps[1][1][0], _num(steps[1][1][1])
        if None not in (a, b, c) and x == "#0" and c in (a, b):
            return resolve("change", a, b, base=c), "finqa:subtract+divide(#0,base)"
    if ops == ["divide", "subtract"] and steps[1][1] == ["#0", "const_1"]:
        a, b = map(_num, steps[0][1])
        if None not in (a, b):
            return resolve("change", a, b, base=b), "finqa:divide-1"
    if ops == ["divide"]:  # numerator may be the change, the new value, or a part of a total
        return None, "finqa:UNRESOLVABLE(divide_only)"
    if ops == ["subtract"]:
        a, b = map(_num, steps[0][1])
        if None not in (a, b):
            return resolve("diff", a, b), "finqa:subtract_only"
    return None, "finqa:UNRESOLVABLE"


_N = r"\(?-?\d+(?:\.\d+)?\)?"


def parse_tatqa(deriv):
    d = deriv.replace("$", "").replace(",", "").replace(" ", "").replace("[", "(").replace("]", ")")
    m = re.fullmatch(rf"\(?({_N})-({_N})\)?/({_N})", d)
    if m:
        a, b, c = (_num(g) for g in m.groups())
        if c in (a, b):
            return resolve("change", a, b, base=c), "tatqa:(a-b)/base"
        return None, "tatqa:UNRESOLVABLE"
    m = re.fullmatch(rf"({_N})/({_N})-1", d)
    if m:
        a, b = (_num(g) for g in m.groups())
        return resolve("change", a, b, base=b), "tatqa:a/b-1"
    if re.fullmatch(rf"({_N})/({_N})", d):  # share or pre-computed change -- ambiguous
        return None, "tatqa:UNRESOLVABLE(divide_only)"
    m = re.fullmatch(rf"\(?({_N})-({_N})\)?", d)
    if m:
        a, b = (_num(g) for g in m.groups())
        return resolve("diff", a, b), "tatqa:subtract_only"
    return None, "tatqa:UNRESOLVABLE"


# --------------------------------------------------------------------------- #
# Task 4: stated figure extraction + verdict
# --------------------------------------------------------------------------- #
NUMTOK = (r"(?P<cur>[$€£])?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
          r"\s?(?P<suf>%|percent\b|x(?![A-Za-z])|×|[‑-]?times\b|[‑-]?fold\b|million\b|billion\b|thousand\b)?")
NUM_RE = re.compile(NUMTOK, re.I)
FILLER = (r"(?:(?:equal|equals|match|matches|exactly|approximately|approx\.?|about|roughly|around|precisely|"
          r"quite|the|a|an|stated|claimed|given|to|of|by|increase|decrease|higher|lower|larger|smaller|"
          r"growth|decline|rise|drop|reduction)\s+){0,4}")
NEG_RE = re.compile(r"(?:\bnot|\brather than|\binstead of|\bdiffers? from|\bother than|\bdifferent from"
                    r"|\b(?:less|more|higher|lower|greater|smaller)\s+than|\bbelow|\babove|\bshort of)\s+"
                    + FILLER + NUMTOK, re.I)
CUE_RE = re.compile(r"\b(?:claim|claims|claimed|stated|states|state|question|given|assert|asserts|asserted|"
                    r"suggested|suggests|proposed|mentioned|specified|quoted|premise|statement)\b", re.I)
DIR_RE = re.compile(r"(?:\bnot|\brather than|\binstead of)\s+(?:an?\s+)?(?:\w+\s+)?"
                    # "not a decrease OF 40%" rejects the figure, not the direction
                    r"(increase|rise|growth|gain|decrease|decline|drop|reduction|fall)\b(?!\s+(?:of|by|to)\b)", re.I)
UP = {"increase", "rise", "growth", "gain"}
SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def _kind(m):
    suf = (m.group("suf") or "").lower().replace("‑", "").replace("-", "")
    if suf in ("%", "percent"):
        return "pct"
    if suf in ("x", "×", "times", "fold"):
        return "mult"
    return "plain"


def _fits(m, framing):
    k, raw = _kind(m), m.group("num")
    if framing == "relative":
        return k == "pct"
    if framing == "ratio":
        return k == "mult" or (k == "plain" and not m.group("cur") and "." in raw and float(raw.replace(",", "")) < 100)
    if k != "plain":
        return False
    v = raw.replace(",", "")
    return not (re.fullmatch(r"(19|20)\d\d", v) and not m.group("cur"))  # a bare year is not a figure


def extract_stated(text, framing):
    for m in NEG_RE.finditer(text):
        n = NUM_RE.match(text, m.start("cur") if m.group("cur") else m.start("num"))
        if n and _fits(n, framing):
            return n, "stated via negation ('not X')"
    # number sharing a sentence with a cue word, nearest to it
    best = None
    for sent in re.finditer(r"(?:[^.!?]|[.!?](?!\s|$))+[.!?]?", text):  # no split inside "1.4"
        s, off = sent.group(), sent.start()
        cues = [c.start() for c in CUE_RE.finditer(s)]
        if not cues:
            continue
        for n in NUM_RE.finditer(s):
            if _fits(n, framing):
                dist = min(abs(n.start() - c) for c in cues)
                if best is None or dist < best[0]:
                    best = (dist, NUM_RE.match(text, off + n.start()))
    if best:
        return best[1], "stated via cue word in same sentence"
    if framing == "ratio":  # "0.9678 × 991.1": the multiplier the model is testing
        m = re.search(r"(?<![\d.,$])(\d+\.\d+)\s*(?:×|x|times)\s*(?:the\s+)?[$€£]?\s?\d", text)
        if m:
            return NUM_RE.match(text, m.start(1)), "stated as multiplier operand ('X × amount')"
    return None, None


def _decimals(raw):
    return len(raw.split(".")[1]) if "." in raw else 0


def compare(m, framing, correct):
    raw = m.group("num")
    v = float(raw.replace(",", ""))
    tol = 0.5 * 10 ** -_decimals(raw)
    target = abs(correct)
    if framing == "absolute":
        # figures may be quoted in a different unit (e.g. $31.9 million vs 31,900 thousand)
        return any(abs(v * 10 ** (3 * k) - target) <= tol * 10 ** (3 * k) for k in range(-3, 4)), v, tol
    return abs(v - target) <= tol, v, tol


def base_note(text, framing, fig):
    """Flag rows where the model's own figure is the change measured against the OTHER operand."""
    if fig is None or not fig["signed"] or framing not in ("relative", "ratio"):
        return ""
    new, old = fig["new"], fig["old"]
    alt = abs(new - old) / abs(new) * 100 if framing == "relative" else abs(old / new)
    for n in NUM_RE.finditer(text):
        if _fits(n, framing):
            v = float(n.group("num").replace(",", ""))
            tol = 0.5 * 10 ** -_decimals(n.group("num"))
            # must fit the other base AND not the annotation's -- otherwise it proves nothing
            if abs(v - alt) <= tol and abs(v - abs(fig[framing])) > tol:
                return (f"model's own figure {v:g} = change measured against the other operand "
                        f"({alt:.4g}); annotation base may be wrong")
    return ""


def classify(text, framing, fig, rule):
    if fig is not None and fig["signed"]:
        d = DIR_RE.search(text)
        if d:
            model_says_truth_is_up = d.group(1).lower() not in UP  # "not an increase" => truth is down
            truth_up = fig["new"] > fig["old"]
            if model_says_truth_is_up == truth_up:
                return None, "GENERATOR_ERROR", f"direction: model rejects '{d.group(1)}', data agree ({rule})"
            return None, "MODEL_ERROR", f"direction: model rejects '{d.group(1)}', data disagree ({rule})"
    if fig is None or fig.get(framing) is None:
        return None, "UNCLEAR", f"UNRESOLVABLE for {framing} ({rule})"
    m, how = extract_stated(text, framing)
    if m is None:
        return None, "UNCLEAR", f"no stated figure found ({rule})"
    ok, v, tol = compare(m, framing, fig[framing])
    verdict = "MODEL_ERROR" if ok else "GENERATOR_ERROR"
    return v, verdict, f"{how}; |stated| vs |correct| tol ±{tol:g}{' any unit scale' if framing == 'absolute' else ''} ({rule})"


# --------------------------------------------------------------------------- #
def main():
    r = pd.read_csv(RESULTS, keep_default_na=False)
    rep = []
    P = rep.append

    # ---- Task 1
    lab = {}
    conflicts = 0
    for qid, g in r.groupby("question_id", sort=False):
        v = g[g.answer.isin(VALID)]
        labels = {a if m == "YES" else ({"YES": "NO", "NO": "YES"}[a]) for a, m in zip(v.answer, v.ground_truth_match)}
        if len(labels) != 1:
            conflicts += 1
        lab[qid] = (g.dataset_source.iloc[0], "/".join(sorted(labels)))
    labels_df = pd.DataFrame([(q, d, l) for q, (d, l) in lab.items()], columns=["question_id", "dataset", "label"])
    labels_df.to_csv(os.path.join(OUT, "recovered_labels.csv"), index=False)
    P("TASK 1 -- RECOVERED LABELS")
    P(f"  questions: {len(labels_df)}   questions with conflicting / missing labels: {conflicts}")
    P(f"  label counts: {labels_df.label.value_counts().to_dict()}")
    P(f"  by dataset: {labels_df.groupby(['dataset', 'label']).size().to_dict()}")
    P("")

    # ---- Task 2
    odd = []
    for (qid, model), g in r.groupby(["question_id", "model"], sort=False):
        a = list(g.answer)
        if all(x in VALID for x in a) and len(set(a)) == 2:
            c = collections.Counter(a)
            o = min(c, key=c.get)
            odd.append(g[g.answer == o].iloc[0])
    odd = pd.DataFrame(odd)
    odd[["question_id", "dataset_source", "model", "framing_type", "answer", "reasoning"]].to_csv(
        os.path.join(OUT, "odd_one_out.csv"), index=False)
    n_trip = r.groupby(["question_id", "model"]).answer.apply(lambda s: all(x in VALID for x in s)).sum()
    P("TASK 2 -- ODD-ONE-OUT ANSWERS (complete triplets whose answers disagree)")
    P(f"  complete triplets: {n_trip}/600   disagreeing: {len(odd)}")
    P(f"  odd answer = NO: {int((odd.answer == 'NO').sum())}   odd answer = YES: {int((odd.answer == 'YES').sum())}")
    t = odd.assign(model=odd.model.str.split("/").str[-1]).pivot_table(
        index=["model", "framing_type"], columns="answer", values="question_id", aggfunc="count", fill_value=0)
    P("  by model x framing x odd answer:")
    for line in t.to_string().splitlines():
        P("    " + line)
    P("")

    # ---- Task 3
    fq, tq = run_loaders()
    run_ids = set(r.question_id)
    assert {e["id"] for e in fq} | {e["id"] for e in tq} == run_ids, "selected IDs do not match the run"
    raw = json.load(open(os.path.join(ROOT, "data", "tatqa", "tatqa_dataset_train.json"), encoding="utf-8"))
    deriv = {q["uid"]: q.get("derivation", "") for rec in raw for q in rec["questions"]}
    figs, rows = {}, []
    for e in fq:
        f, rule = parse_finqa(e["qa"]["program"])
        figs[e["id"]] = (f, rule)
        rows.append((e["id"], "finqa", e["qa"]["program"], rule, f))
    for e in tq:
        f, rule = parse_tatqa(deriv[e["id"]])
        figs[e["id"]] = (f, rule)
        rows.append((e["id"], "tatqa", deriv[e["id"]], rule, f))
    cf = pd.DataFrame([{
        "question_id": q, "dataset": d, "annotation": a, "rule": ru,
        "old": f and f["old"], "new": f and f["new"],
        **{k: (f[k] if f else None) for k in FRAMINGS},
    } for q, d, a, ru, f in rows])
    cf.to_csv(os.path.join(OUT, "correct_figures.csv"), index=False)
    P("TASK 3 -- CORRECT FIGURES FROM ANNOTATIONS")
    P(f"  rules: {cf.rule.value_counts().to_dict()}")
    P(f"  resolvable per framing (of 200): " + "  ".join(f"{k}={int(cf[k].notna().sum())}" for k in FRAMINGS))
    P("")

    # ---- Task 4
    out = []
    for o in odd[odd.answer == "NO"].itertuples():
        f, rule = figs[o.question_id]
        stated, verdict, how = classify(o.reasoning, o.framing_type, f, rule)
        note = base_note(o.reasoning, o.framing_type, f)
        out.append({"question_id": o.question_id, "dataset": o.dataset_source, "model": o.model,
                    "framing": o.framing_type, "reasoning": o.reasoning, "stated_figure": stated,
                    "correct_figure": None if f is None else f.get(o.framing_type),
                    "verdict": verdict, "rule_used": how, "note": note})
    fc = pd.DataFrame(out)
    fc.to_csv(os.path.join(OUT, "flip_classification.csv"), index=False)

    # ---- Task 5
    P("TASK 4/5 -- VERDICTS FOR ODD-ONE-OUT NO ANSWERS")
    P(f"  total: {len(fc)}   {fc.verdict.value_counts().to_dict()}")
    for by in ("framing", "model"):
        t = fc.assign(model=fc.model.str.split("/").str[-1]).pivot_table(
            index=by, columns="verdict", values="question_id", aggfunc="count", fill_value=0)
        P(f"  by {by}:")
        for line in t.to_string().splitlines():
            P("    " + line)
    P(f"  by rule family: " + str(fc.rule_used.str.extract(
        r"^(direction|stated via negation|stated via cue|stated as multiplier|UNRESOLVABLE|no stated figure)"
    )[0].value_counts().to_dict()))
    P(f"  rows flagged 'annotation base may be wrong' (note column): {int((fc.note != '').sum())}"
      f" -- verdicts: {fc[fc.note != ''].verdict.value_counts().to_dict()}")
    P("")
    report = "\n".join(rep)
    open(os.path.join(OUT, "flip_report.txt"), "w", encoding="utf-8").write(report + "\n")
    print(report)

    sample = fc.sample(20, random_state=SEED)
    sample.to_csv(os.path.join(OUT, "flip_handcheck_sample.csv"), index=False)


if __name__ == "__main__":
    main()
