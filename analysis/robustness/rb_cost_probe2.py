"""
rb_cost_probe2.py -- exact cost per answering call, read from each API response.   USES THE API.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_cost_probe2.py

Why: rb_cost_probe.py split the spend by reading the account total before/after each model, but that total lags by
minutes, so charges landed in the wrong model's window.  This sends the same 6 pilot condition-A variants to each
model with EXACTLY the request query_llm sends (system prompt, user message, temperature 0, max_tokens 3500,
reasoning effort high) and records the usage block OpenRouter returns with every response (tokens and cost).
Outputs: final_run_robustness/pilot/cost_probe/calls_with_usage.jsonl and cost_probe2.json.  Not used in any analysis.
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


def call(client, model, context, question):
    messages = [{"role": "system", "content": tv.SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]   # as query_llm
    resp = client.chat.completions.create(model=model, temperature=0, max_tokens=3500, messages=messages,
                                          extra_body={"reasoning": {"effort": "high"}})
    u = resp.usage.model_dump() if resp.usage else {}
    raw = resp.choices[0].message.content or ""
    return tv._parse_answer(raw)[0], u, raw, getattr(resp, "id", "")


def main():
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(os.path.join(rc.ROOT, ".env"))
    client = OpenAI(base_url=tv.OPENROUTER_BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"])
    os.makedirs(OUT, exist_ok=True)
    recs = json.load(open(os.path.join(rc.ROOT, "final_run_robustness", "pilot", "A", "variants.json"), encoding="utf-8"))
    ent, _ = rc.load_entries()
    items = []
    for r in recs:
        ds, e = ent[r["question_id"]]
        ctx = tv.build_context(e) if ds == "finqa" else tv.build_context_tatqa(e)
        items += [(r["question_id"], f, r["variants"][f], ctx) for f in rc.FRAMINGS]
    summary = {"date": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for m in MODELS:
        rows = []
        for qid, f, text, ctx in items:
            ans, u, raw, gid = call(client, m, ctx, text)
            rows.append({"model": m, "question_id": qid, "framing": f, "answer": ans, "usage": u, "generation_id": gid})
            with open(os.path.join(OUT, "calls_with_usage.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**rows[-1], "raw": raw}, ensure_ascii=False) + "\n")
            print(f"{m:<40} {f:<8} {ans:<5} cost={u.get('cost')} prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')}", flush=True)
            time.sleep(tv.CALL_SLEEP_SECONDS)
        costs = [float(r["usage"]["cost"]) for r in rows if r["usage"].get("cost") is not None]
        comp = [r["usage"].get("completion_tokens") or 0 for r in rows]
        summary["models"][m] = {"calls": len(rows), "calls_with_cost": len(costs), "cost_usd": round(sum(costs), 7),
                                "mean_cost_per_call": round(sum(costs) / len(costs), 8) if costs else None,
                                "max_cost_per_call": round(max(costs), 8) if costs else None,
                                "mean_completion_tokens": round(sum(comp) / len(comp), 1), "max_completion_tokens": max(comp),
                                "answers": [r["answer"] for r in rows]}
        json.dump(summary, open(os.path.join(OUT, "cost_probe2.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
