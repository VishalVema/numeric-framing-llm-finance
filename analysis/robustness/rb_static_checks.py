"""
rb_static_checks.py -- dress-rehearsal Part 1: static checks before the full run.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_static_checks.py            (no API calls)
    .venv\\Scripts\\python.exe analysis\\robustness\\rb_static_checks.py --live     (+ check 3: one tiny call per model)

Writes final_run_robustness/rehearsal/static_checks.txt.
"""
import argparse
import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

sys.path.insert(0, rc.ROOT)
import thesis_validation as tv  # noqa: E402

OUT = os.path.join(rc.ROOT, "final_run_robustness", "rehearsal")
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3-235b-a22b-thinking-2507"]
SCRATCH = os.environ.get("RB_SCRATCH", os.path.join(OUT, "_static_check_tmp"))
L = []
RESULTS = {}


def P(s=""):
    L.append(s)
    print(s, flush=True)


def verdict(n, ok, why=""):
    RESULTS[n] = ok
    P(f"CHECK {n}: {'PASS' if ok else 'FAIL'}" + (f" - {why}" if why else ""))
    P("")


def h(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def pieces(src):
    """Source text of the answering-side definitions in a thesis_validation.py source string."""
    tree = ast.parse(src)
    want_f = {"query_llm", "_parse_answer", "compute_ras", "build_context", "build_context_tatqa", "load_finqa",
              "load_tatqa", "_is_suitable_finqa", "_is_suitable_tatqa", "_count_numeric_tokens"}
    want_a = {"SYSTEM_PROMPT", "OPENROUTER_BASE_URL", "RAS_MODEL_NAME", "PRIMARY_MODEL"}
    out = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in want_f:
            out[n.name] = ast.get_source_segment(src, n)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if getattr(t, "id", None) in want_a:
                    out[t.id] = ast.get_source_segment(src, n)
    return out


def check1():
    P("=== 1. Answering prompt and settings identical to the main run ===")
    cur = open(os.path.join(rc.ROOT, "thesis_validation.py"), encoding="utf-8").read()
    z = zipfile.ZipFile(os.path.join(rc.ROOT, "archive", "backups", "thesis 3 code.zip"))
    info = z.getinfo("thesis_validation.py")
    main_run = z.read(info).decode("utf-8")
    pre = open(os.path.join(rc.ROOT, "archive", "backups", "pre_patch_2026-09-30", "thesis_validation.py"), encoding="utf-8").read()
    P(f"  main-run reference: archive/backups/thesis 3 code.zip :: thesis_validation.py, saved {info.date_time[:5]}"
      " (main run started 2026-08-06 01:05, per final_run/thesis_summary.txt)")
    P(f"  whole file: main-run copy == 30-Sep pre-patch copy: {main_run == pre}")
    a, b, c = pieces(main_run), pieces(pre), pieces(cur)
    ok = True
    for k in sorted(a):
        same = a[k] == c.get(k) == b.get(k)
        ok &= same
        P(f"  {k:<22} main run {h(a[k])[:16]}  current {h(c.get(k, ''))[:16]}  {'identical' if same else 'DIFFERENT'}")
    q = c["query_llm"]
    settings = {"temperature": re.search(r"temperature=(\S+?),", q).group(1), "max_tokens": re.search(r"max_tokens=(\d+)", q).group(1),
                "reasoning effort": re.search(r'"effort":\s*"(\w+)"', q).group(1),
                "user message": re.search(r'user_msg = (f".*?")\n', q).group(1)}
    P(f"  settings in query_llm: {settings}")
    P(f"  SYSTEM_PROMPT sha256: {h(tv.SYSTEM_PROMPT)}")
    # the runner must call the pipeline function itself, with no extra arguments
    run_src = open(os.path.join(rc.HERE, "rb_run.py"), encoding="utf-8").read()
    calls = re.findall(r"tv\.query_llm\((.*?)\)", run_src)
    direct = calls == ['model, q["context"], text, client']
    other_api = "chat.completions.create" in run_src
    P(f"  rb_run.py answering calls: {calls}  (direct use of tv.query_llm, no own API call: {direct and not other_api})")
    import rb_run
    same_obj = rb_run.tv.query_llm is tv.query_llm
    P(f"  rb_run.tv.query_llm is thesis_validation.query_llm: {same_obj}")
    verdict(1, ok and direct and not other_api and same_obj and settings["temperature"] == "0"
            and settings["max_tokens"] == "3500" and settings["reasoning effort"] == "high")


def check2():
    P("=== 2. Templates match recorded hashes; template B exists and is hashed ===")
    pre = open(os.path.join(rc.HERE, "preregistration.md"), encoding="utf-8").read()
    o = tv.VARIANT_GENERATION_PROMPT
    ph = dict(fa="<ABSOLUTE figure>", fr="<RELATIVE figure>", fx="<RATIO figure>")
    ok = True
    for cond in "ACD":
        x = h(rc.template_for(cond, o, ph))
        rec = x in pre
        ok &= rec
        P(f"  template {cond}: {x}  recorded in preregistration.md: {rec}")
    bx = h(open(rc.TEMPLATE_B_FILE, "rb").read())
    rec = bx in pre
    ok &= rec and rc.template_for("B", o) == open(rc.TEMPLATE_B_FILE, encoding="utf-8", newline="").read()
    P(f"  template B: {bx}  recorded: {rec}  (file used verbatim by the runner)")
    cx = h(open(os.path.join(rc.HERE, "rb_common.py"), "rb").read())
    ok &= cx in pre
    P(f"  rb_common.py (claim checker): {cx}  recorded: {cx in pre}")
    verdict(2, ok)


def check3(live):
    P("=== 3. Model slugs resolve on OpenRouter ===")
    import httpx
    listed = {m["id"] for m in httpx.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]}
    ok = True
    for m in MODELS + [tv.PRIMARY_MODEL]:
        ok &= m in listed
        P(f"  {m:<40} listed: {m in listed}")
    if live:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(os.path.join(rc.ROOT, ".env"))
        client = OpenAI(base_url=tv.OPENROUTER_BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"])
        for m in MODELS:
            try:
                r = client.chat.completions.create(model=m, temperature=0, max_tokens=400,
                                                   messages=[{"role": "user", "content": "Reply with the single word OK."}],
                                                   extra_body={"reasoning": {"effort": "low"}})
                txt = (r.choices[0].message.content or "").strip()
                P(f"  live call {m:<40} HTTP ok, served by: {r.model}, reply: {txt[:20]!r}")
                ok &= bool(r.model)
            except Exception as exc:  # noqa: BLE001
                ok = False
                P(f"  live call {m:<40} FAILED: {str(exc)[:200]}")
    else:
        P("  (live calls skipped; run with --live)")
    verdict(3, ok)


def check4():
    P("=== 4. Sample: 40 IDs match the saved list and are all EQUIVALENT ===")
    pre = open(os.path.join(rc.HERE, "preregistration.md"), encoding="utf-8").read()
    sp = os.path.join(rc.HERE, "sample_ids.csv")
    sh = h(open(sp, "rb").read())
    s = rc.rd(sp)
    eq = rc.rd(os.path.join(rc.ROOT, "analysis", "question_equivalence.csv")).set_index("question_id")
    groups = eq.loc[s.question_id, "group"].value_counts().to_dict()
    ok = sh in pre and len(s) == 40 and s.question_id.is_unique and groups == {"EQUIVALENT": 40}
    P(f"  sample_ids.csv sha256 {sh} recorded: {sh in pre} | rows {len(s)} unique {s.question_id.is_unique}")
    P(f"  groups: {groups} | datasets: {s.dataset.value_counts().to_dict()}")
    verdict(4, ok)


def check5():
    P("=== 5. Generation once per condition and frozen; answering reads only variants.json (offline test) ===")
    import rb_run
    shutil.rmtree(SCRATCH, ignore_errors=True)
    tvm = rb_run.tv
    n = {"gen": 0}
    orig_gen, orig_q = tvm.generate_variants, tvm.query_llm

    def fake_gen(entry, client, dataset="finqa"):
        n["gen"] += 1
        return {"absolute": f"Did it change by ${n['gen']} million?", "relative": "Did it change by 2%?",
                "ratio": "Was it 1.02x?", "ground_truth": "YES"}

    seen = []

    def fake_q(model, context, question, client):
        seen.append(question)
        return {"answer": "YES", "reasoning": "r", "raw": "ANSWER: YES"}

    tvm.generate_variants, tvm.query_llm, tvm.CALL_SLEEP_SECONDS = fake_gen, fake_q, 0
    os.environ["OPENROUTER_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "dummy")
    argv = ["rb_run.py", "--stage", "pilot", "--out", SCRATCH, "--models", ",".join(MODELS)]
    try:
        def run():
            rb_run.STOP.clear()
            sys.argv = argv
            with io.StringIO() as buf:
                old = sys.stdout
                sys.stdout = buf
                try:
                    rb_run.main()
                finally:
                    sys.stdout = old
        run()
        first = n["gen"]
        texts = {}
        for cond in rc.CONDITIONS:
            for r in json.load(open(os.path.join(SCRATCH, cond, "variants.json"), encoding="utf-8")):
                for f in rc.FRAMINGS:
                    texts[r["variants"][f]] = True
        answered_from_file = all(q in texts for q in seen)
        n_ans_first = len(seen)
        run()
        second = n["gen"] - first
        P(f"  first pass: {first} generation calls (4 conditions x 2 questions), {n_ans_first} answers, every answered"
          f" text taken from variants.json: {answered_from_file}")
        P(f"  second pass (resume): {second} generation calls, {len(seen) - n_ans_first} answering calls")
        vp = os.path.join(SCRATCH, "A", "variants.json")
        recs = json.load(open(vp, encoding="utf-8"))
        recs[0]["variants"]["ratio"] = "TAMPERED"
        json.dump(recs, open(vp, "w", encoding="utf-8"))
        try:
            run()
            tamper = "NOT detected"
        except SystemExit as exc:
            tamper = f"detected -> run stopped: {str(exc)[:110]}"
        P(f"  edited a saved question text, then resumed: {tamper}")
        verdict(5, first == 8 and second == 0 and answered_from_file and tamper.startswith("detected")
                and len(seen) - n_ans_first == 0)
    finally:
        tvm.generate_variants, tvm.query_llm = orig_gen, orig_q
        shutil.rmtree(SCRATCH, ignore_errors=True)


def check6():
    P("=== 6. test_rb_common.py ===")
    r = subprocess.run([sys.executable, os.path.join(rc.HERE, "test_rb_common.py")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    P("  " + r.stdout.strip().replace("\n", "\n  "))
    verdict(6, r.returncode == 0 and "ALL PASS" in r.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    check1(); check2(); check3(args.live); check4(); check5(); check6()
    P("SUMMARY: " + "  ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in sorted(RESULTS.items())))
    open(os.path.join(OUT, "static_checks.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
