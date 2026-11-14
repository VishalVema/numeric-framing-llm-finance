"""
rb_run.py -- robustness run: generate variants (conditions A-D) and ask the three models.   USES THE API.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_run.py --stage pilot
    .venv\\Scripts\\python.exe analysis\\robustness\\rb_run.py --stage rehearsal --budget 0.5 --models ...
    .venv\\Scripts\\python.exe analysis\\robustness\\rb_run.py --stage full --approved --budget 3.16 --models ...

Pre-registered in analysis/robustness/preregistration.md.  Reuses thesis_validation.generate_variants and
thesis_validation.query_llm unchanged; only the generation prompt text is swapped (module global
VARIANT_GENERATION_PROMPT, restored afterwards).  Never touches final_run/.

Outputs (per condition, in <out>/<COND>/):
    variants.json   every generated question text, label, stated figure and claim check (never deleted)
    calls.jsonl     one line per answering call, appended as it completes (this is also the checkpoint)
    results.csv     rebuilt at the end from calls.jsonl + variants.json
GENERATE ONCE, THEN FREEZE: every successful generation is hashed into <out>/<COND>/variants.lock.json.  A locked
question is never generated again, and the run stops if its saved texts no longer match the lock.  Answering reads
the question texts only from variants.json.  (A generation that FAILED has no texts and is retried on resume.)
Stages: pilot (orders 1, 35), rehearsal (orders 2, 3, 36 -> final_run_robustness/rehearsal, NOT DATA), full (all 40).
Re-running resumes: variants already in variants.json and calls with a YES/NO/PARSE_ERROR answer are skipped;
NULL (API error) calls are retried, and results.csv keeps the last line for each call.
A model that returns NULL 5 times in a row is stopped (e.g. a withdrawn slug) and reported; the run carries on.
--models replaces the three answering models (same order as thesis_validation.EXPERIMENT_MODELS); the choice is
written to <out>/run_config.json and a resumed run must use the same models.
The full stage refuses to start unless the SHA-256 of rb_common.py and of template_B.txt are recorded in
preregistration.md and the original generation template still has its recorded hash.
COST GUARD: --budget USD.  The account's total usage (OpenRouter GET /api/v1/key, no model call) is read at the
start and every 60 s; once spend since the start exceeds the budget, no further generation or answering call is
made, the run stops cleanly, and the reason is written to <out>/cost_guard.json.  Re-running resumes.
The full stage requires --budget.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import httpx
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

sys.path.insert(0, rc.ROOT)
import thesis_validation as tv  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from openai import OpenAI  # noqa: E402

PILOT_ORDERS = [1, 35]
REHEARSAL_ORDERS = [2, 3, 36]   # 2 FinQA + 1 TAT-QA, none used in the pilot
ORIGINAL_TEMPLATE_SHA = "85aa1884e2fa0d5bd68edca811b7ea405567f2026951f8b255df7547785e11ba"
MAX_NULL_STREAK = 5
LOCK = threading.Lock()
STOP = threading.Event()
GUARD_POLL_SECONDS = 60


def account_usage(key):
    """Total USD used on this OpenRouter key (no model call)."""
    r = httpx.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return float(r.json()["data"]["usage"])


def cost_guard(key, budget, out):
    """Background thread: stop the run once spend since start exceeds `budget` USD."""
    start = account_usage(key)
    log = os.path.join(out, "cost_guard.json")
    state = {"budget_usd": budget, "usage_at_start": start, "started": datetime.now().isoformat(timespec="seconds")}
    atomic_json(log, state)
    while not STOP.is_set():
        try:
            spent = account_usage(key) - start
        except Exception as exc:  # noqa: BLE001 - a failed poll is logged, not fatal
            print(f"[cost guard] poll failed: {exc}", flush=True)
            STOP.wait(GUARD_POLL_SECONDS)
            continue
        state.update({"spent_usd": round(spent, 6), "checked": datetime.now().isoformat(timespec="seconds")})
        if spent > budget:
            state["tripped"] = True
            atomic_json(log, state)
            print(f"!! COST GUARD: spent ${spent:.4f} > budget ${budget:.4f} - stopping all calls", flush=True)
            STOP.set()
            return
        atomic_json(log, state)
        STOP.wait(GUARD_POLL_SECONDS)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def variant_digest(rec):
    """Hash of what answering will use from a generation: the three question texts and the label."""
    body = {"variants": rec["variants"], "ground_truth": rec["ground_truth"]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    """Lines of a .jsonl file; a half-written last line (process killed mid-write) is skipped and reported."""
    rows, bad = [], 0
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"[warn] {path}: skipped {bad} unreadable line(s)", flush=True)
    return rows


def generate(cond, qid, ds, entry, truth, client):
    """One generation call through the pipeline's own generate_variants, with the condition's prompt."""
    original = ORIGINAL
    ff = rc.false_figures(truth) if cond == "D" else None
    tv.VARIANT_GENERATION_PROMPT = rc.template_for(cond, original, ff)
    try:
        v = tv.generate_variants(entry, client, dataset=ds)
    finally:
        tv.VARIANT_GENERATION_PROMPT = ORIGINAL
    rec = {"condition": cond, "question_id": qid, "dataset": ds, "generated_at": datetime.now().isoformat(timespec="seconds"),
           "generator": tv.PRIMARY_MODEL, "truth": truth, "false_figures": ff, "ok": v is not None}
    if v is None:
        return rec
    rec["variants"] = {f: v[f] for f in rc.FRAMINGS}
    rec["ground_truth"] = v["ground_truth"]
    rec["claim_check"] = {f: rc.check_claim(f, v[f], truth) for f in rc.FRAMINGS}
    return rec


def main():
    global ORIGINAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "rehearsal", "full"], required=True)
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="one thread per model")
    ap.add_argument("--models", help="comma-separated answering models replacing EXPERIMENT_MODELS, same order")
    ap.add_argument("--out", help="output folder (default final_run_robustness[/pilot]); used for offline tests")
    ap.add_argument("--budget", type=float, help="cost guard: stop once spend since start exceeds this many USD")
    args = ap.parse_args()
    models = args.models.split(",") if args.models else list(tv.EXPERIMENT_MODELS)
    assert len(models) == 3, "give exactly three models"
    if hashlib.sha256(tv.VARIANT_GENERATION_PROMPT.encode()).hexdigest() != ORIGINAL_TEMPLATE_SHA:
        sys.exit("thesis_validation.VARIANT_GENERATION_PROMPT has changed since pre-registration")
    try:
        rc.template_for("B", tv.VARIANT_GENERATION_PROMPT).format(question="q", context="c", exe_ans="a")
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    except (KeyError, IndexError, ValueError) as exc:
        sys.exit(f"template_B.txt does not format with question/context/exe_ans: {exc!r}")

    if args.stage in ("rehearsal", "full"):
        pre = open(os.path.join(rc.HERE, "preregistration.md"), encoding="utf-8").read()
        if args.stage == "full" and not args.approved:
            sys.exit("full stage needs --approved (the user's go-ahead after the pilot)")
        if args.budget is None:
            sys.exit(f"{args.stage} stage needs --budget (cost guard)")
        if sha256(os.path.join(rc.HERE, "rb_common.py")) not in pre:
            sys.exit("rb_common.py hash is not recorded in preregistration.md - record it before the full run")
        if not os.path.exists(rc.TEMPLATE_B_FILE) or sha256(rc.TEMPLATE_B_FILE) not in pre:
            sys.exit("template_B.txt is missing or its hash is not recorded in preregistration.md")

    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set")
    client = OpenAI(base_url=tv.OPENROUTER_BASE_URL, api_key=key)
    ORIGINAL = tv.VARIANT_GENERATION_PROMPT

    sub = {"pilot": ["pilot"], "rehearsal": ["rehearsal"], "full": []}[args.stage]
    out = args.out or os.path.join(rc.ROOT, "final_run_robustness", *sub)
    os.makedirs(out, exist_ok=True)
    if args.stage in ("pilot", "rehearsal"):
        with open(os.path.join(out, "NOT_DATA.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"{args.stage.upper()} OUTPUT - NOT DATA. Excluded from every analysis; "
                     "rb_analyze.py refuses to report it as results.\n")
    cfg_path = os.path.join(out, "run_config.json")
    cfg = {"stage": args.stage, "answering_models": models, "generator": tv.PRIMARY_MODEL,
           "rb_common_sha256": sha256(os.path.join(rc.HERE, "rb_common.py"))}
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path, encoding="utf-8"))
        if old["answering_models"] != models:
            sys.exit(f"this output folder was started with {old['answering_models']}; refusing to mix models")
    else:
        atomic_json(cfg_path, {**cfg, "started": datetime.now().isoformat(timespec="seconds")})

    sample = rc.rd(os.path.join(rc.HERE, "sample_ids.csv"))
    sample["order"] = sample["order"].astype(int)
    if args.stage == "pilot":
        sample = sample[sample.order.isin(PILOT_ORDERS)]
    elif args.stage == "rehearsal":
        sample = sample[sample.order.isin(REHEARSAL_ORDERS)]
    elig = rc.rd(os.path.join(rc.HERE, "eligible.csv")).set_index("question_id")
    ent, _ = rc.load_entries()
    qs = []
    for r in sample.itertuples():
        ds, e = ent[r.question_id]
        old, new = float(elig.loc[r.question_id, "old"]), float(elig.loc[r.question_id, "new"])
        ctx = tv.build_context(e) if ds == "finqa" else tv.build_context_tatqa(e)
        qs.append({"id": r.question_id, "dataset": ds, "entry": e, "truth": rc.truth_values(old, new), "context": ctx})

    guard = None
    if args.budget is not None:
        guard = threading.Thread(target=cost_guard, args=(key, args.budget, out), daemon=True)
        guard.start()

    # ---------------- generation (sequential, resumable) ----------------
    for cond in rc.CONDITIONS:
        cdir = os.path.join(out, cond)
        os.makedirs(cdir, exist_ok=True)
        vpath = os.path.join(cdir, "variants.json")
        lpath = os.path.join(cdir, "variants.lock.json")
        recs = json.load(open(vpath, encoding="utf-8")) if os.path.exists(vpath) else []
        lock = json.load(open(lpath, encoding="utf-8")) if os.path.exists(lpath) else {}
        for r in recs:          # frozen texts must be unchanged
            if r["ok"] and r["question_id"] in lock and variant_digest(r) != lock[r["question_id"]]:
                sys.exit(f"{vpath}: saved texts for {r['question_id']} no longer match variants.lock.json - stopping")
        have = {r["question_id"] for r in recs if r["ok"]}
        missing_from_file = set(lock) - have
        if missing_from_file:
            sys.exit(f"{vpath}: locked question(s) missing from the file: {sorted(missing_from_file)} - stopping")
        for q in qs:
            if q["id"] in have:
                continue
            if STOP.is_set():
                break
            attempts = 1 + sum(r.get("attempts", 1) for r in recs if r["question_id"] == q["id"])
            recs = [r for r in recs if r["question_id"] != q["id"]]
            print(f"[gen {cond}] {q['id']}", flush=True)
            rec = generate(cond, q["id"], q["dataset"], q["entry"], q["truth"], client)
            rec["attempts"] = attempts
            recs.append(rec)
            atomic_json(vpath, recs)
            if rec["ok"]:
                lock[q["id"]] = variant_digest(rec)
                atomic_json(lpath, lock)
            time.sleep(tv.CALL_SLEEP_SECONDS)

    # ---------------- answering (one thread per model, resumable) ----------------
    tasks = {m: [] for m in models}
    done = set()
    for cond in rc.CONDITIONS:
        cpath = os.path.join(out, cond, "calls.jsonl")
        if os.path.exists(cpath):
            for d in read_jsonl(cpath):
                key = (cond, d["question_id"], d["model"], d["framing"])
                if d["answer"] == "NULL":
                    done.discard(key)      # API error: retry
                else:
                    done.add(key)
        vp = os.path.join(out, cond, "variants.json")
        if not os.path.exists(vp):
            continue
        recs = {r["question_id"]: r for r in json.load(open(vp, encoding="utf-8")) if r["ok"]}
        for q in qs:
            if q["id"] not in recs:
                continue
            for f in rc.FRAMINGS:
                for m in models:
                    if (cond, q["id"], m, f) not in done:
                        tasks[m].append((cond, q, f, recs[q["id"]]["variants"][f]))
    print({m.split("/")[-1]: len(t) for m, t in tasks.items()}, "answering calls to run", flush=True)

    stopped = {}

    def work(model):
        streak = 0
        for cond, q, f, text in tasks[model]:
            if STOP.is_set():
                return
            res = tv.query_llm(model, q["context"], text, client)
            streak = streak + 1 if res["answer"] == "NULL" else 0
            line = {"condition": cond, "question_id": q["id"], "dataset": q["dataset"], "model": model, "framing": f,
                    "question_text": text, "answer": res["answer"], "reasoning": res["reasoning"], "raw": res["raw"],
                    "at": datetime.now().isoformat(timespec="seconds")}
            with LOCK:
                with open(os.path.join(out, cond, "calls.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"[ans {cond}] {model.split('/')[-1]:<14} {q['id'][:22]:<22} {f:<8} {res['answer']}", flush=True)
            if streak >= MAX_NULL_STREAK:
                stopped[model] = res["raw"][:300]
                print(f"!! STOPPED {model}: {MAX_NULL_STREAK} API errors in a row. Last: {res['raw'][:200]}", flush=True)
                return
            time.sleep(tv.CALL_SLEEP_SECONDS)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, models))
    STOP.set()   # ends the cost-guard thread
    if os.path.exists(os.path.join(out, "cost_guard.json")):
        g = json.load(open(os.path.join(out, "cost_guard.json"), encoding="utf-8"))
        if g.get("tripped"):
            print("RUN STOPPED BY COST GUARD - results below are partial. Rerun the same command to resume.", flush=True)
    if stopped:
        print("MODELS STOPPED (rerun the same command to retry their remaining calls):", json.dumps(stopped, indent=1), flush=True)

    # ---------------- results.csv per condition ----------------
    for cond in rc.CONDITIONS:
        cdir = os.path.join(out, cond)
        if not (os.path.exists(os.path.join(cdir, "variants.json")) and os.path.exists(os.path.join(cdir, "calls.jsonl"))):
            continue
        recs = {r["question_id"]: r for r in json.load(open(os.path.join(cdir, "variants.json"), encoding="utf-8")) if r["ok"]}
        rows = []
        for d in read_jsonl(os.path.join(cdir, "calls.jsonl")):
            cc = recs[d["question_id"]]["claim_check"][d["framing"]]
            rows.append({"condition": cond, "question_id": d["question_id"], "dataset_source": d["dataset"],
                         "framing_type": d["framing"], "model": d["model"], "answer": d["answer"],
                         "reasoning": d["reasoning"], "claim_correct": cc["claim_correct"],
                         "stated": cc["stated"], "stated_over_true": cc["stated_over_true"],
                         "direction_ok": cc["direction_ok"], "ground_truth_label": recs[d["question_id"]]["ground_truth"]})
        pd.DataFrame(rows).drop_duplicates(["question_id", "framing_type", "model"], keep="last").to_csv(
            os.path.join(cdir, "results.csv"), index=False, encoding="utf-8-sig")
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
