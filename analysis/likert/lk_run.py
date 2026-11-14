"""
lk_run.py -- Likert experiment: ask the three models to rate every statement in variants.csv.   USES THE API.

    .venv\\Scripts\\python.exe analysis\\likert\\lk_run.py --stage pilot --budget 0.5
    .venv\\Scripts\\python.exe analysis\\likert\\lk_run.py --stage pilot2 --budget 0.5
    .venv\\Scripts\\python.exe analysis\\likert\\lk_run.py --stage full --approved --budget <USD>

Pre-registered in analysis/likert/prereg_likert.md (§5, §6, §8, §9).  Prompts are read ONLY from variants.csv, whose
SHA-256 must be recorded in prereg_likert.md; every row's user message must still match its recorded hash.
Call settings mirror thesis_validation.query_llm: temperature 0, reasoning effort high, max_tokens 3500, one system +
one user message, one rate-limit retry after RATE_LIMIT_WAIT s, any other exception -> NULL.

Outputs in analysis/likert/<pilot|pilot2|full>/ (pilots also get NOT_DATA.txt):
    calls.jsonl         one line per ATTEMPT, appended as it completes = the checkpoint.  Never deleted or rewritten.
    likert_results.csv  the same attempts as CSV rows, append-only.  Never deleted or rewritten.
    run_config.json     models, variants hash, and (full) the prereg hash at the start; a resume must match it.
    summary.txt         rewritten at the end of each session from calls.jsonl: statuses, parse rate, ratings, cost.
    progress.json       rewritten after every attempt: calls finished this session / planned, per model, elapsed,
                        estimated time left, cost so far.  The console line of every attempt shows the same progress.
PARSE_ERROR -> retried once immediately with the same prompt (parse_retry = 1); both attempts are logged and the
retry's status is final.  NULL (API error) -> logged; retried when the run is resumed.  Resume = rerun the same command.
A model with 5 NULLs in a row is stopped for this session.  COST GUARD: the summed usage.cost of every attempt in
calls.jsonl (all sessions) is checked before each call; once it passes --budget no further call is made.
--fake / --out / --max-calls are for the offline test only (a fake client; never the real output folders).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lk_common as lk  # noqa: E402
from lk_common import rc  # noqa: E402

sys.path.insert(0, lk.ROOT)
import thesis_validation as tv  # noqa: E402

MAX_NULL_STREAK = 5
LOCK = threading.Lock()
STOP = threading.Event()
CSV_COLS = ["stage", "condition", "question_id", "dataset", "model", "framing", "parse_retry", "status", "rating",
            "reasoning", "raw", "stated", "statement", "user_message_sha256", "served_by", "generation_id",
            "prompt_tokens", "completion_tokens", "cost", "error", "at"]


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_jsonl(path):
    rows, bad = [], 0
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    if bad:
        print(f"[warn] {path}: skipped {bad} unreadable line(s)", flush=True)
    return rows


def ask(client, model, user_msg, sleep=time.sleep):
    """One API call, as thesis_validation.query_llm but with the Likert system prompt.  Returns a partial record."""
    messages = [{"role": "system", "content": lk.SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
    for attempt in (1, 2):
        try:
            resp = client.chat.completions.create(model=model, temperature=0, max_tokens=3500, messages=messages,
                                                  extra_body={"reasoning": {"effort": "high"}})
            raw = resp.choices[0].message.content or ""
            rating, reasoning = lk.parse_rating(raw)
            u = resp.usage.model_dump() if resp.usage else {}
            return {"status": "OK" if rating else "PARSE_ERROR", "rating": rating or "", "reasoning": reasoning,
                    "raw": raw, "served_by": getattr(resp, "model", ""), "generation_id": getattr(resp, "id", ""),
                    "usage": u, "error": ""}
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if attempt == 1 and ("rate" in msg or "429" in msg):
                print(f"      [rate limited - waiting {tv.RATE_LIMIT_WAIT}s and retrying]", flush=True)
                sleep(tv.RATE_LIMIT_WAIT)
                continue
            return {"status": "NULL", "rating": "", "reasoning": "", "raw": "", "served_by": "", "generation_id": "",
                    "usage": {}, "error": str(exc)[:500]}
    return {"status": "NULL", "rating": "", "reasoning": "", "raw": "", "served_by": "", "generation_id": "",
            "usage": {}, "error": "exhausted retries"}


class FakeClient:
    """Offline test only: random ratings, some unparseable replies and API errors, cost 0.001 per call."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.chat = self
        self.completions = self

    def create(self, model, **kw):
        x = self.rng.random()
        if x < 0.05:
            raise RuntimeError("fake API error")
        text = "no rating here" if x < 0.12 else f"RATING: {self.rng.randint(1, 5)}\nREASONING: fake reasoning."

        class U:
            def model_dump(self):
                return {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.001}

        class R:
            pass
        r = R()
        r.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]
        r.usage, r.model, r.id = U(), model + "-fake", "gen-fake"
        return r


def state(records):
    """Latest record per call key -> what is still to do: None (done) | 'call' | 'retry' (parse retry pending)."""
    last = {}
    for d in records:
        last[(d["condition"], d["question_id"], d["model"], d["framing"])] = d
    todo = {}
    for k, d in last.items():
        if d["status"] == "OK" or (d["status"] == "PARSE_ERROR" and d["parse_retry"] == 1):
            todo[k] = None
        elif d["status"] == "PARSE_ERROR":
            todo[k] = "retry"
        else:
            todo[k] = "call"           # NULL: retried on resume
    return todo


def summary(records, stage, n_expected):
    st = state(records)
    last = {}
    for d in records:
        last[(d["condition"], d["question_id"], d["model"], d["framing"])] = d
    first = [d for d in records if d["parse_retry"] == 0]
    cost = sum(float((d.get("usage") or {}).get("cost") or 0) for d in records)
    L = [f"=== Likert {stage} summary ({datetime.now().isoformat(timespec='seconds')}) ===",
         f"attempts logged {len(records)}; calls planned {n_expected}; done "
         f"{sum(1 for v in st.values() if v is None)}; still to do {n_expected - sum(1 for v in st.values() if v is None)}",
         f"total cost (sum of usage.cost) ${cost:.4f}", ""]
    for m in lk.MODELS:
        fm = [d for d in first if d["model"] == m]
        fin = [d for k, d in last.items() if k[2] == m]
        c1, cf = Counter(d["status"] for d in fm), Counter(d["status"] for d in fin)
        mc = sum(float((d.get("usage") or {}).get("cost") or 0) for d in records if d["model"] == m)
        L.append(f"{lk.SHORT[m]}: first attempts {dict(c1)}; final {dict(cf)}; "
                 f"parse rate first {c1['OK']}/{sum(c1.values()) - c1['NULL']} (excl. NULL), "
                 f"final {cf['OK']}/{len(fin)}; cost ${mc:.4f}")
        L.append(f"  served by: {dict(Counter(d['served_by'] for d in fin if d['served_by']))}")
        for cond in lk.CONDITIONS:
            for f in lk.FRAMINGS:
                r = Counter(d["rating"] for k, d in last.items() if k[0] == cond and k[2] == m and k[3] == f
                            and d["status"] == "OK")
                L.append(f"  {cond:<5} {f:<8} ratings 1-5: " + " ".join(f"{i}:{r.get(i, 0)}" for i in range(1, 6))
                         + f"  (n={sum(r.values())})")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "pilot2", "full"], required=True)
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", help="offline test only")
    ap.add_argument("--fake", action="store_true", help="offline test only: fake client")
    ap.add_argument("--max-calls", type=int, help="offline test only: stop after this many attempts")
    args = ap.parse_args()
    if args.fake != bool(args.out):
        sys.exit("--fake and --out go together (offline test only)")
    if args.stage == "full" and not args.approved:
        sys.exit("full stage needs --approved (the author's go-ahead after the pilot)")

    prereg_path = os.path.join(lk.HERE, "prereg_likert.md")
    pre = open(prereg_path, encoding="utf-8").read()
    vpath = os.path.join(lk.HERE, "variants.csv")
    vsha = sha256_file(vpath)
    if vsha not in pre:
        sys.exit("variants.csv hash is not recorded in prereg_likert.md - stopping")
    v = rc.rd(vpath)
    for r in v.itertuples():
        if hashlib.sha256(r.user_message.encode("utf-8")).hexdigest() != r.user_message_sha256:
            sys.exit(f"user message of {r.question_id} {r.condition} {r.framing} does not match its hash - stopping")
    if args.stage != "full":
        ids = list(rc.rd(os.path.join(lk.HERE, f"{args.stage}_ids.csv")).question_id)
        v = v[v.question_id.isin(ids)]
    out = args.out or os.path.join(lk.HERE, args.stage)
    os.makedirs(out, exist_ok=True)
    if args.stage != "full":
        open(os.path.join(out, "NOT_DATA.txt"), "w", encoding="utf-8").write(
            "PILOT OUTPUT - NOT DATA. Excluded from every analysis (prereg_likert.md §8).\n")

    cfg_path = os.path.join(out, "run_config.json")
    pre_sha = sha256_file(prereg_path)
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path, encoding="utf-8"))
        if old["models"] != lk.MODELS or old["variants_sha256"] != vsha:
            sys.exit("this output folder was started with other models or another variants.csv - refusing to mix")
        if args.stage == "full" and old["prereg_sha256_at_start"] != pre_sha:
            sys.exit("prereg_likert.md changed after the full run started - not allowed (prereg header)")
    else:
        atomic_json(cfg_path, {"stage": args.stage, "models": lk.MODELS, "variants_sha256": vsha,
                               "prereg_sha256_at_start": pre_sha, "fake": args.fake,
                               "started": datetime.now().isoformat(timespec="seconds")})

    jpath, cpath = os.path.join(out, "calls.jsonl"), os.path.join(out, "likert_results.csv")
    records = read_jsonl(jpath)
    spent = [sum(float((d.get("usage") or {}).get("cost") or 0) for d in records)]
    n_calls = [0]
    todo_state = state(records)
    tasks = {m: [] for m in lk.MODELS}
    for r in v.itertuples():
        for m in lk.MODELS:
            k = (r.condition, r.question_id, m, r.framing)
            s = todo_state.get(k, "call")
            if s:
                tasks[m].append((r, s))
    print(f"{args.stage}: {sum(len(t) for t in tasks.values())} calls to run "
          f"({ {lk.SHORT[m]: len(t) for m, t in tasks.items()} }); ${spent[0]:.4f} already spent; budget ${args.budget}",
          flush=True)

    client = FakeClient(lk.SEED) if args.fake else None
    if client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(os.path.join(lk.ROOT, ".env"))
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        client = OpenAI(base_url=tv.OPENROUTER_BASE_URL, api_key=key)
    pause = (lambda s: None) if args.fake else time.sleep
    planned = {m: len(t) for m, t in tasks.items()}
    finished = {m: 0 for m in lk.MODELS}
    t0 = time.time()

    def fmt_s(x):
        x = int(x)
        return f"{x // 3600}h{x % 3600 // 60:02d}m" if x >= 3600 else f"{x // 60}m{x % 60:02d}s"

    def progress(model, res, parse_retry):
        """Called under LOCK.  A call is finished when its last attempt this session is logged."""
        if res["status"] != "PARSE_ERROR" or parse_retry == 1:
            finished[model] += 1
        k, n = sum(finished.values()), sum(planned.values())
        el = time.time() - t0
        eta = el / k * (n - k) if k else float("nan")
        p = {"stage": args.stage, "finished": k, "planned": n, "percent": round(100 * k / n, 1) if n else 100.0,
             "per_model": {lk.SHORT[m]: f"{finished[m]}/{planned[m]}" for m in lk.MODELS},
             "elapsed": fmt_s(el), "eta": fmt_s(eta) if k else "?", "cost_usd": round(spent[0], 4),
             "updated": datetime.now().isoformat(timespec="seconds")}
        atomic_json(os.path.join(out, "progress.json"), p)
        return f"{k}/{n} {p['percent']:5.1f}% | {p['elapsed']} elapsed, ~{p['eta']} left"
    new_csv = not os.path.exists(cpath)
    stopped = {}

    def log(r, model, parse_retry, res):
        rec = {"stage": args.stage, "condition": r.condition, "question_id": r.question_id, "dataset": r.dataset,
               "model": model, "framing": r.framing, "parse_retry": parse_retry, **res, "stated": r.stated,
               "statement": r.statement, "user_message_sha256": r.user_message_sha256,
               "at": datetime.now().isoformat(timespec="seconds")}
        u = rec.get("usage") or {}
        row = {c: rec.get(c, "") for c in CSV_COLS}
        row.update(prompt_tokens=u.get("prompt_tokens", ""), completion_tokens=u.get("completion_tokens", ""),
                   cost=u.get("cost", ""))
        nonlocal new_csv
        with LOCK:
            with open(jpath, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with open(cpath, "a", encoding="utf-8-sig" if new_csv else "utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=CSV_COLS)
                if new_csv:
                    w.writeheader()
                    new_csv = False
                w.writerow(row)
            records.append(rec)
            spent[0] += float(u.get("cost") or 0)
            n_calls[0] += 1
            prog = progress(model, res, parse_retry)
        print(f"[{prog}] [{r.condition:<5}] {lk.SHORT[model]:<24} {r.question_id[:24]:<24} {r.framing:<8} "
              f"retry={parse_retry} {res['status']:<11} {res['rating']}  (total ${spent[0]:.4f})", flush=True)

    def gate():
        with LOCK:
            if args.max_calls is not None and n_calls[0] >= args.max_calls:
                STOP.set()
            if spent[0] > args.budget:
                if not STOP.is_set():
                    print(f"!! COST GUARD: ${spent[0]:.4f} > budget ${args.budget} - no further calls", flush=True)
                STOP.set()
        return not STOP.is_set()

    def work(model):
        streak = 0
        for r, s in tasks[model]:
            if s == "call":
                if not gate():
                    return
                res = ask(client, model, r.user_message, sleep=pause)
                log(r, model, 0, res)
                streak = streak + 1 if res["status"] == "NULL" else 0
                pause(tv.CALL_SLEEP_SECONDS)
                if res["status"] != "PARSE_ERROR":
                    if streak >= MAX_NULL_STREAK:
                        stopped[model] = res["error"][:300]
                        print(f"!! STOPPED {model}: {MAX_NULL_STREAK} API errors in a row", flush=True)
                        return
                    continue
            if not gate():          # parse retry: same prompt, once
                return
            res = ask(client, model, r.user_message, sleep=pause)
            log(r, model, 1, res)
            streak = streak + 1 if res["status"] == "NULL" else 0
            pause(tv.CALL_SLEEP_SECONDS)
            if streak >= MAX_NULL_STREAK:
                stopped[model] = res["error"][:300]
                print(f"!! STOPPED {model}: {MAX_NULL_STREAK} API errors in a row", flush=True)
                return

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(work, lk.MODELS))
    if stopped:
        print("MODELS STOPPED (rerun the same command to retry):", json.dumps(stopped, indent=1), flush=True)
    txt = summary(read_jsonl(jpath), args.stage, len(v) * len(lk.MODELS))
    open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt, flush=True)


if __name__ == "__main__":
    main()
