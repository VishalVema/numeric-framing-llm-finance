"""
classify_v2.py -- rule-based equivalence classification v2 (rules_v2.md).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\equivalence_v2\\classify_v2.py

Reads the 200 run questions straight from the datasets with the main run's own loaders (thesis_validation.load_finqa /
load_tatqa); the TAT-QA derivation comes from the same raw file the loader reads.  Does NOT read
analysis/question_equivalence.csv.  Writes analysis/equivalence_v2/classify_v2_output.csv and prints the counts.
"""
import ast
import contextlib
import io
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "classify_v2_output.csv")
SCALES = {100.0, 1000.0, 1000000.0}

# ------------------------------------------------------------------------------------------------ expression tree
# ("num", v)  data value | ("const", v)  constant | ("op", sym, left, right) | ("fn", name)


def finqa_tree(program):
    steps = re.findall(r"(\w+)\(([^()]*)\)", program)
    if not steps:
        raise ValueError("no steps")
    built = []
    for op, args in steps:
        parts = [a.strip() for a in args.split(",")]

        def arg(a):
            if a.startswith("#"):
                return built[int(a[1:])]
            if a.startswith("const_"):
                k = a[6:]
                return ("const", -1.0 if k == "m1" else float(k))
            return ("num", float(a.replace("%", "").replace("$", "")))

        sym = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}.get(op)
        if sym:
            built.append(("op", sym, arg(parts[0]), arg(parts[1])))
        else:
            built.append(("fn", op))
    return built[-1]


def tatqa_tree(derivation):
    s = derivation.strip()
    if not s:
        raise ValueError("empty")
    s = s.replace("$", "").replace("€", "").replace("£", "").replace("%", "").replace("×", "*")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"\((\d+(?:\.\d+)?)\)", r"(-\1)", s)          # (x) around a lone number = negative

    def conv(n):
        if isinstance(n, ast.Expression):
            return conv(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return ("num", float(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            x = conv(n.operand)
            if x[0] == "num":
                return ("num", -x[1])
            return ("op", "*", ("const", -1.0), x)
        if isinstance(n, ast.BinOp):
            sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(n.op))
            if sym:
                return ("op", sym, conv(n.left), conv(n.right))
        raise ValueError(f"unsupported: {ast.dump(n)[:60]}")

    return conv(ast.parse(s, mode="eval"))


# ------------------------------------------------------------------------------------------------ shapes
def is_val(n):
    return n[0] == "num"


def strip_scaling(n, dataset):
    """FinQA: a final multiply/divide by the CONSTANT 100, 1000 or 1000000 (const_*).  TAT-QA: a final '* 100'.
    A data value that happens to be 100 is never removed."""
    while n[0] == "op":
        if dataset == "finqa" and n[1] in "*/" and n[3][0] == "const" and abs(n[3][1]) in SCALES:
            n = n[2]
        elif dataset == "tatqa" and n[1] == "*" and n[3][0] in ("const", "num") and n[3][1] == 100.0:
            n = n[2]
        else:
            break
    return n


def nodes(n):
    yield n
    if n[0] == "op":
        yield from nodes(n[2])
        yield from nodes(n[3])


def has_sum_or_average(n):
    for x in nodes(n):
        if x[0] == "fn" and x[1] in ("table_sum", "table_average"):
            return True
        if x[0] == "op" and x[1] == "+":
            return True
        if x[0] == "op" and x[1] == "/" and x[3][0] in ("const", "num") and x[3][1] == 2.0:
            return True
    return False


def shape(n):
    if n[0] == "op" and n[1] == "-" and is_val(n[2]) and is_val(n[3]):
        return "S1"
    if (n[0] == "op" and n[1] == "/" and n[2][0] == "op" and n[2][1] == "-" and is_val(n[2][2]) and is_val(n[2][3])
            and is_val(n[3]) and n[3][1] in (n[2][2][1], n[2][3][1])):
        return "S2"
    if n[0] == "op" and n[1] == "/" and is_val(n[2]) and is_val(n[3]):
        return "S3"
    if (n[0] == "op" and n[1] == "-" and n[2][0] == "op" and n[2][1] == "/" and is_val(n[2][2]) and is_val(n[2][3])
            and n[3][0] in ("const", "num") and n[3][1] == 1.0):
        return "S4"
    return ""


def comparison_steps(n):
    return sum(1 for x in nodes(n) if x[0] == "op" and x[1] in "-/" and x[2][0] != "const" and x[3][0] != "const")


# ------------------------------------------------------------------------------------------------ wording
SHARE = re.compile(r"percent(age)? of|\bportion\b|\bproportion\b|\bshare of\b|as a percent of total")
CHANGE = re.compile(r"\bchang\w*|\bincreas\w*|\bdecreas\w*|\bgrow\w*|\bgrew\b|\bdeclin\w*|\bdifferen\w*"
                    r"|\bfrom\b.+\bto\b|\bcompared (to|with)\b|\bratio of\b.+\bto\b")
YEAR = re.compile(r"\b(19\d\d|20\d\d)\b")
YEAR_RANGE = re.compile(r"\b(19|20)\d\d\s*[-–/]\s*((19|20)\d\d|\d\d)\b")
ENTITIES = re.compile(r"\bbetween\b.+\band\b|\bcompared (to|with)\b|\bversus\b|\bvs\.?\b|\bfrom\b.+\bto\b")


def classify(calc, dataset, question):
    q = question.lower()
    try:
        tree = finqa_tree(calc) if dataset == "finqa" else tatqa_tree(calc)
    except (ValueError, SyntaxError, IndexError) as exc:
        return "FLAG", "F0", "", f"parse failed: {exc}"
    t = strip_scaling(tree, dataset)
    if t[0] in ("num", "const"):
        return "NON_EQUIVALENT", "N1", "", "single value"
    if has_sum_or_average(t):
        return "NON_EQUIVALENT", "N2", "", "sum or average"
    sh = shape(t)
    share = bool(SHARE.search(q))
    change = bool(CHANGE.search(q))
    two_periods = len(set(YEAR.findall(q))) >= 2 or bool(YEAR_RANGE.search(q))
    entities = bool(ENTITIES.search(q))
    info = f"share={share} change={change} two_periods={two_periods} entities={entities}"
    if share and sh:
        return "FLAG", "F2", sh, "share wording with a comparison calculation; " + info
    if share:
        return "NON_EQUIVALENT", "N4", sh, "share wording; " + info
    if sh:
        if change and two_periods:
            return "EQUIVALENT", "E" + sh[1], sh, info
        if change and entities:
            return "FLAG", "F3", sh, "comparison of two entities, not two periods; " + info
        return "FLAG", "F4", sh, "comparison calculation without change wording / two periods; " + info
    if comparison_steps(t) >= 2:
        return "NON_EQUIVALENT", "N3", "", f"{comparison_steps(t)} comparison steps; " + info
    return "FLAG", "F1", "", "calculation form not covered; " + info


# ------------------------------------------------------------------------------------------------ data
def load_questions():
    sys.path.insert(0, ROOT)
    import thesis_validation as tv
    with contextlib.redirect_stdout(io.StringIO()):
        fq = tv.load_finqa(os.path.join(ROOT, "data", "finqa"), 150)
        tq = tv.load_tatqa(os.path.join(ROOT, "data", "tatqa"), 50)
    deriv = {}
    for rec in json.load(open(os.path.join(ROOT, "data", "tatqa", "tatqa_dataset_train.json"), encoding="utf-8")):
        for qq in rec["questions"]:
            deriv[qq["uid"]] = qq.get("derivation", "") or ""
    rows = []
    for e in fq:
        rows.append({"question_id": e["id"], "dataset": "finqa", "program_or_derivation": e["qa"].get("program", ""),
                     "question": e["qa"]["question"], "answer": str(e["qa"].get("exe_ans", ""))})
    for e in tq:
        a = e["qa"]["answer"]
        rows.append({"question_id": e["id"], "dataset": "tatqa", "program_or_derivation": deriv.get(e["id"], ""),
                     "question": e["qa"]["question"],
                     "answer": (", ".join(map(str, a)) if isinstance(a, list) else str(a))
                               + (f" ({e['qa']['scale']})" if e["qa"].get("scale") else "")})
    return pd.DataFrame(rows)


def main():
    df = load_questions()
    assert len(df) == 200 and df.question_id.is_unique
    res = df.apply(lambda r: classify(r.program_or_derivation, r.dataset, r.question), axis=1, result_type="expand")
    df[["script_label", "rule", "shape", "detail"]] = res
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(df.script_label.value_counts().to_string())


if __name__ == "__main__":
    main()
