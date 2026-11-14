"""FinQA context diagnostic: does every gold_inds value survive build_context()'s 500-word cap?"""
import ast, csv, json, os, re, sys, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "thesis_validation.py")

# Pull the exact functions/constants used in the run, without importing heavy deps.
tree = ast.parse(open(SRC, encoding="utf-8").read())
want_funcs = {"_count_numeric_tokens", "_is_suitable_finqa", "load_finqa", "build_context"}
want_consts = {"NUM_FINQA_QUESTIONS", "COMPARATIVE_WORDS", "FRAMING_OPS"}
nodes = [n for n in tree.body
         if (isinstance(n, ast.FunctionDef) and n.name in want_funcs)
         or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in want_consts for t in n.targets))]
ns = {"re": re, "os": os, "json": json}
exec(compile(ast.Module(body=nodes, type_ignores=[]), SRC, "exec"), ns)

import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    entries = ns["load_finqa"](os.path.join(ROOT, "data", "finqa"), n=150)
build_context = ns["build_context"]

# Confirm these are the same 150 questions as the run.
results = list(csv.DictReader(open(os.path.join(ROOT, "final_run", "thesis_results.csv"), encoding="utf-8")))
run_ids = {r["question_id"] for r in results if r["dataset_source"] == "finqa"}
sel_ids = [e["id"] for e in entries]
print(f"Selected {len(sel_ids)} | in run: {len(run_ids)} | overlap: {len(run_ids & set(sel_ids))}")

analysis = {r["question_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "final_run", "thesis_analysis.csv"), encoding="utf-8"))}

norm = lambda s: re.sub(r"\s+", " ", s or "").strip()

rows = []
for e in entries:
    ctx = build_context(e)
    # Untruncated length, same assembly as build_context
    pre, post = e.get("pre_text", []) or [], e.get("post_text", []) or []
    parts = list(pre[:3])
    if len(" ".join(parts).split()) < 60:
        parts += post[:2]
    base_words = len(norm(" ".join(parts)).split())
    gold = e["qa"].get("gold_inds", {}) or {}
    full_words = base_words + sum(len(norm(f"[{'TABLE' if k.startswith('table') else 'FACT'}] {v}").split()) for k, v in gold.items())

    n_full = n_partial = n_missing = 0
    detail = []
    for k, v in gold.items():
        v = norm(v)
        if v and v in ctx:
            n_full += 1; status = "full"
        else:
            # partial: first few words of the fact made it in before the cut
            head = " ".join(v.split()[:5])
            if head and head in ctx:
                n_partial += 1; status = "partial"
            else:
                n_missing += 1; status = "missing"
        detail.append(f"{k}:{status}")
    a = analysis.get(e["id"], {})
    rows.append({
        "id": e["id"], "untruncated_words": full_words, "truncated": full_words > 500,
        "n_gold": len(gold), "full": n_full, "partial": n_partial, "missing": n_missing,
        "all_gold_intact": n_partial == 0 and n_missing == 0 and len(gold) > 0,
        "gold_detail": ";".join(detail),
        "in_run": e["id"] in run_ids,
        **{c: a.get(c, "") for c in a if c.startswith(("acs", "ras", "mean")) or c.endswith(("_acs", "_ras"))},
    })

out = os.path.join(ROOT, "final_run", "diagnostics", "finqa_context_diagnostic.csv")
with open(out, "w", newline="", encoding="utf-8") as fh:
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

N = len(rows)
tot_gold = sum(r["n_gold"] for r in rows)
print(f"\nQuestions: {N}   gold facts total: {tot_gold}")
print(f"Contexts hitting 500-word cap: {sum(r['truncated'] for r in rows)}")
print(f"Gold facts  full: {sum(r['full'] for r in rows)}  partial: {sum(r['partial'] for r in rows)}  missing: {sum(r['missing'] for r in rows)}")
bad = [r for r in rows if not r["all_gold_intact"]]
print(f"Questions with >=1 gold fact cut or lost: {len(bad)} ({100*len(bad)/N:.1f}%)")
print(f"  of which in the run: {sum(r['in_run'] for r in bad)}")
print(f"Questions with ZERO gold facts intact: {sum(1 for r in rows if r['full']==0)}")
print("Untruncated length (words): min %d / median %d / max %d" % (
    min(r['untruncated_words'] for r in rows),
    sorted(r['untruncated_words'] for r in rows)[N//2],
    max(r['untruncated_words'] for r in rows)))
print("Analysis columns joined:", [k for k in rows[0] if k not in ("id","untruncated_words","truncated","n_gold","full","partial","missing","all_gold_intact","gold_detail","in_run")])
for r in bad:
    print(" ", r["id"], r["untruncated_words"], r["gold_detail"])
print("\nWrote", out)
