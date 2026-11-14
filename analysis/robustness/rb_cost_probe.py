"""
rb_cost_probe.py -- measure the real cost per answering call for each model (pilot extension).   USES THE API.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_cost_probe.py

The pilot only measured gpt-oss-120b (the other two slugs returned 404 at no cost).  This sends the 6 pilot
condition-A variants (2 questions x 3 framings) to each of the three run models through the pipeline's own
query_llm, one model at a time, and reads the account's total usage (GET /api/v1/key) before and after each model.
Outputs: final_run_robustness/pilot/cost_probe/calls.jsonl and cost_probe.json.  Not used in any analysis.
"""
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc
import rb_run

tv = rb_run.tv
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3-235b-a22b-thinking-2507"]
OUT = os.path.join(rc.ROOT, "final_run_robustness", "pilot", "cost_probe")


def settled_usage(key, before, tries=12, wait=15):
    """Usage is reported with a short lag: poll until it has moved past `before` and is stable twice."""
    last = None
    for _ in range(tries):
        time.sleep(wait)
        u = rb_run.account_usage(key)
        if u > before and u == last:
            return u
        last = u
    return last


def main():
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(os.path.join(rc.ROOT, ".env"))
    key = os.environ["OPENROUTER_API_KEY"]
    client = OpenAI(base_url=tv.OPENROUTER_BASE_URL, api_key=key)
    os.makedirs(OUT, exist_ok=True)
    pilot = os.path.join(rc.ROOT, "final_run_robustness", "pilot")
    recs = json.load(open(os.path.join(pilot, "A", "variants.json"), encoding="utf-8"))
    ent, _ = rc.load_entries()
    items = []
    for r in recs:
        ds, e = ent[r["question_id"]]
        ctx = tv.build_context(e) if ds == "finqa" else tv.build_context_tatqa(e)
        items += [(r["question_id"], f, r["variants"][f], ctx) for f in rc.FRAMINGS]
    result = {"date": datetime.now().isoformat(timespec="seconds"), "calls_per_model": len(items), "models": {}}
    for m in MODELS:
        before = rb_run.account_usage(key)
        answers = []
        for qid, f, text, ctx in items:
            res = tv.query_llm(m, ctx, text, client)
            answers.append(res["answer"])
            with open(os.path.join(OUT, "calls.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"model": m, "question_id": qid, "framing": f, "answer": res["answer"],
                                     "reasoning": res["reasoning"], "raw": res["raw"]}, ensure_ascii=False) + "\n")
            print(f"{m:<40} {qid[:22]:<22} {f:<8} {res['answer']}", flush=True)
            time.sleep(tv.CALL_SLEEP_SECONDS)
        after = settled_usage(key, before)
        cost = after - before
        result["models"][m] = {"usage_before": before, "usage_after": after, "cost_usd": round(cost, 6),
                               "cost_per_call_usd": round(cost / len(items), 7), "answers": answers}
        print(f"  -> {m}: ${cost:.6f} for {len(items)} calls", flush=True)
        json.dump(result, open(os.path.join(OUT, "cost_probe.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
