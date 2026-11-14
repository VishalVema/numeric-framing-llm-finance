"""Full-corpus check of rescore_ras.py's L1 masking (NUM_RE) over every reasoning text.

Pass criteria: no digit survives L1, and nothing but numeric material is removed --
no brackets that are not accounting negatives, no multiplication operators, no range
hyphens, no stray currency symbols left behind.
"""
import ast, collections, csv, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "analysis", "rescore_ras.py")
ns = {"re": re}
for n in ast.parse(open(SRC, encoding="utf-8").read()).body:
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in (
            "_CUR", "_SIGN", "_DIGITS", "_NOT_OPERATOR", "_SUFFIX", "NUM_RE"):
        exec(compile(ast.Module([n], []), SRC, "exec"), ns)
NUM_RE = ns["NUM_RE"]

texts = [r["reasoning"] for r in csv.DictReader(open(os.path.join(ROOT, "final_run", "thesis_results.csv"), encoding="utf-8"))
         if r["reasoning"] not in ("", "NULL", "PARSE_ERROR")]

errors = collections.defaultdict(list)
consumed = collections.Counter()
for t in texts:
    l1 = NUM_RE.sub(" NUM ", t)
    if re.search(r"\d", l1):
        errors["digit survives"].append(t)
    # "$23,271$ million" is a model typo (stray $ after the number) -- not a masking error
    if re.search(r"[€£¥$]\s*NUM|NUM\s*[€£¥$](?!\s*million)", l1):
        errors["currency symbol left beside NUM"].append(t)
    for m in NUM_RE.finditer(t):
        s = m.group()
        consumed[re.sub(r"\s+", " ", re.sub(r"[\d,.]", "", s)).strip()] += 1
        if ("(" in s or ")" in s) and not re.fullmatch(r"[$€£¥]\([\d,.]+\).*", s, re.S):
            errors["bracket consumed"].append(s)
        if re.search(r"(×|\bx|times)\s*$", s, re.I) and re.match(r"\s*[-−–]?[$€£¥]?\(?\d", t[m.end():]):
            errors["operator consumed"].append(t[m.start():m.end() + 10])
        if m.start() > 0 and s[0] in "-−–" and re.match(r"[\w.]", t[m.start() - 1]):
            errors["range hyphen consumed"].append(t[m.start() - 6:m.end()])

print(f"texts checked: {len(texts)}")
print("consumed non-digit material:", ", ".join(f"{k!r}:{v}" for k, v in consumed.most_common() if k))
for k, v in errors.items():
    print(f"ERROR {k}: {len(v)}  e.g. {v[:3]!r}")
print("CLEAN" if not errors else "NOT CLEAN")
sys.exit(1 if errors else 0)
