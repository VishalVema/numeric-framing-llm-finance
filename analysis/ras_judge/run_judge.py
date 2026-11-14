"""
run_judge.py -- the LLM judge of reasoning similarity (preregistration.md §3).   USES THE API.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\run_judge.py --stage pilot
    .venv\\Scripts\\python.exe analysis\\ras_judge\\run_judge.py --stage full --approved

Stages repilot (v2 prompt on repilot_sample.csv) and repilot_v1 (v1 prompt on its 3 NON_EQUIVALENT rows): prereg §8.
Stages j2_test / full_j2_low (prereg §14): judge 2 with reasoning effort low (test on G001-G003, then all 121).
Stage full_j2 (prereg §12): second judge mistralai/mistral-large-4-0, same v2 prompt and triplets, own $1 guard.
Judge: google/gemini-4-argon, temperature 0, response_format json_object, max_tokens 2000.  The prompt is
judge_prompt.txt with the three reasoning texts in place of [[A]] [[B]] [[C]]; nothing else is sent.
Refuses to run if judge_prompt.txt or sample.csv differ from the hashes in preregistration.md.
Every call (request messages, raw reply, parsed label/reason, usage incl. cost) is appended to
pilot_calls.jsonl (stage pilot) or judge_calls.jsonl (stage full).  Resumes: triplets with a valid label are skipped.
One retry if the call errors or the reply is not valid JSON with a valid label.
Cost guard (full): stops before the next call once the summed per-call cost passes $2.00.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
JUDGE = "google/gemini-4-argon"
JUDGE2 = "mistralai/mistral-large-4-0"
JUDGE3 = "deepseek/deepseek-v4-pro-0813"      # prereg §17: judge 2 from here on
LABELS = ["SAME", "SAME_LOGIC_DIFF_NUMBERS", "PARTLY_DIFFERENT", "DIFFERENT"]
BUDGET = 2.00
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    lab = str(d.get("label", "")).strip().upper()
    reason = str(d.get("reason", "")).strip()
    return {"label": lab, "reason": reason} if lab in LABELS and reason else None


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "repilot", "repilot_v1", "full", "full_v1", "full_j2", "j2_test", "full_j2_low", "ds_test", "full_ds"], required=True)
    ap.add_argument("--approved", action="store_true")
    a = ap.parse_args()
    pre = open(os.path.join(HERE, "preregistration.md"), encoding="utf-8").read()
    prompt_file = "judge_prompt_v1.txt" if a.stage in ("repilot_v1", "full_v1") else "judge_prompt.txt"
    sample_file = "repilot_sample.csv" if a.stage.startswith("repilot") else "sample.csv"
    for f in (prompt_file, sample_file):
        if sha(os.path.join(HERE, f)) not in pre:
            sys.exit(f"{f} does not match the hash recorded in preregistration.md")
    if a.stage in ("full", "full_v1", "full_j2", "full_j2_low", "full_ds") and not a.approved:
        sys.exit("full stage needs --approved (the author's go-ahead after the pilot)")
    template = open(os.path.join(HERE, prompt_file), encoding="utf-8", newline="").read()
    s = rd(os.path.join(HERE, sample_file))
    if a.stage == "pilot":
        s = s[s.group == "PILOT"]
    elif a.stage == "repilot_v1":
        s = s[s.group == "REPILOT_NONEQ"]
    elif a.stage in ("full", "full_v1", "full_j2", "full_j2_low", "full_ds"):
        s = s[s.group.isin(["GAP", "HIGH", "MID"])]
    elif a.stage in ("j2_test", "ds_test"):
        s = s[s.triplet_id.isin(["G001", "G002", "G003"])]
    judge = JUDGE3 if a.stage in ("ds_test", "full_ds") else JUDGE2 if a.stage in ("full_j2", "j2_test", "full_j2_low") else JUDGE
    budget = 1.00 if a.stage in ("full_j2", "j2_test", "full_j2_low", "ds_test", "full_ds") else BUDGET
    extra = {"reasoning": {"effort": "low"}} if a.stage in ("j2_test", "full_j2_low") else {}
    out = os.path.join(HERE, {"pilot": "pilot_calls.jsonl", "repilot": "repilot_calls.jsonl",
                              "repilot_v1": "repilot_v1_calls.jsonl", "full": "judge_calls.jsonl",
                              "full_v1": "judge_calls_v1.jsonl", "full_j2": "judge2_calls.jsonl",
                              "j2_test": "judge2_test_calls.jsonl", "full_j2_low": "judge2_calls_low.jsonl",
                              "ds_test": "judge2_ds_test_calls.jsonl", "full_ds": "judge2_ds_calls.jsonl"}[a.stage])
    prev = read_jsonl(out)
    done = {d["triplet_id"] for d in prev if d.get("parsed")}
    spent = sum(float(d.get("usage", {}).get("cost") or 0) for d in prev)
    if a.stage in ("full", "full_v1"):     # prereg §9: the $2 guard covers both full runs together
        other = os.path.join(HERE, "judge_calls_v1.jsonl" if a.stage == "full" else "judge_calls.jsonl")
        spent += sum(float(d.get("usage", {}).get("cost") or 0) for d in read_jsonl(other))

    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(os.path.join(ROOT, ".env"))
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    todo = [r for r in s.itertuples() if r.triplet_id not in done]
    print(f"{a.stage}: {len(todo)} triplets to judge, ${spent:.4f} already spent in {os.path.basename(out)}", flush=True)
    for r in todo:
        prompt = template.replace("[[A]]", r.text_A).replace("[[B]]", r.text_B).replace("[[C]]", r.text_C)
        messages = [{"role": "user", "content": prompt}]
        for attempt in (1, 2):
            if a.stage in ("full", "full_v1", "full_j2", "j2_test", "full_j2_low", "ds_test", "full_ds") and spent > budget:
                print(f"!! COST GUARD: ${spent:.4f} > ${budget:.2f} - stopping", flush=True)
                return
            rec = {"triplet_id": r.triplet_id, "group": r.group, "attempt": attempt, "judge": judge, "prompt_file": prompt_file,
                   "extra_body": extra,
                   "at": datetime.now().isoformat(timespec="seconds"), "messages": messages}
            try:
                resp = client.chat.completions.create(model=judge, temperature=0, max_tokens=2000, messages=messages,
                                                      response_format={"type": "json_object"},
                                                      **({"extra_body": extra} if extra else {}))
                raw = resp.choices[0].message.content or ""
                rec.update(raw=raw, served_by=resp.model, usage=resp.usage.model_dump() if resp.usage else {},
                           parsed=parse(raw))
            except Exception as exc:  # noqa: BLE001 - logged, retried once
                rec.update(raw="", error=str(exc)[:500], usage={}, parsed=None)
            spent += float(rec["usage"].get("cost") or 0)
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            p = rec["parsed"]
            print(f"{r.triplet_id} {r.group:<5} try {attempt}: {p['label'] if p else 'INVALID'}  "
                  f"(cost {rec['usage'].get('cost')}, total ${spent:.4f})", flush=True)
            if p:
                break
            time.sleep(2)
    print(f"DONE {a.stage}: total ${spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
