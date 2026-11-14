"""
rb_check_template_b.py -- mechanical checks of the user's template B (rules 1, 2, 9-11 and wording overlap in
template_B_rules.md).  NO API CALLS.  Does not change the template.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_check_template_b.py [path]     (default template_B.txt)
"""
import os
import re
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

sys.path.insert(0, rc.ROOT)
import thesis_validation as tv  # noqa: E402


def words(t):
    return re.findall(r"[a-z0-9]+(?:['.][a-z0-9]+)*", t.lower())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else rc.TEMPLATE_B_FILE
    b = open(path, encoding="utf-8", newline="").read()
    out = []
    slots = [f for _, f, _, _ in string.Formatter().parse(b) if f is not None]
    want = {"question", "context", "exe_ans"}
    out.append(f"slots found: {sorted(set(slots))}  (each exactly: {dict((s, slots.count(s)) for s in sorted(set(slots)))})")
    if set(slots) - want:
        out.append(f"GAP rule 1: unexpected slot(s) {sorted(set(slots) - want)} - a single {{ }} needs doubling, or remove it")
    if want - set(slots):
        out.append(f"GAP rule 1: missing slot(s) {sorted(want - set(slots))}")
    try:
        filled = b.format(question="Q", context="C", exe_ans="A")
        out.append("str.format with test values: OK")
    except (KeyError, IndexError, ValueError) as exc:
        filled = ""
        out.append(f"GAP rule 2: str.format fails ({exc!r}) - check for single curly brackets")
    for k in ("absolute", "relative", "ratio", "ground_truth"):
        if not re.search(rf'"{k}"', filled or b):
            out.append(f'GAP rule 10: key "{k}" does not appear in double quotes')
    if "1.15" in b:
        out.append("NOTE rule 13: uses 1.15, the example number from template A")
    # shared wording with the original template: runs of 4+ identical words
    a = words(tv.VARIANT_GENERATION_PROMPT)
    bw = words(b)
    grams = {tuple(a[i:i + 4]) for i in range(len(a) - 3)}
    hits, i = [], 0
    while i < len(bw) - 3:
        if tuple(bw[i:i + 4]) in grams:
            j = i + 4
            while j < len(bw) and any(tuple(bw[k:k + 4]) in grams for k in range(j - 3, j - 2)):
                j += 1
            hits.append(" ".join(bw[i:j]))
            i = j
        else:
            i += 1
    out.append("shared runs of 4+ words with the original template: " + ("none" if not hits else "; ".join(f'"{h}"' for h in hits)))
    print("\n".join(out))


if __name__ == "__main__":
    main()
