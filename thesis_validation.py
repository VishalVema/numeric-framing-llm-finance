"""
thesis_validation.py
=====================

MSc Thesis FULL Validation — Numeric Framing Sensitivity in LLM Financial Reasoning

This is the thesis-scale extension of pilot_validation.py. It reuses the pilot's
working components (load_finqa, build_context, generate_variants, query_llm,
compute_consistency) and adds:

    - A second dataset (TAT-QA, 50 questions) alongside FinQA (150 questions)
    - Two more models alongside gpt-oss-20b: nemotron-3-super-120b (large-model slot)
      and nemotron-3-ultra-550b (strong-reasoning slot) — see the PRIMARY_MODEL /
      TERTIARY_MODEL comments below for why these replaced the originally-planned
      gpt-oss-120b / qwen3-235b (both dropped from OpenRouter's free tier)
    - A formal Reasoning Alignment Score (RAS) computed via sentence embeddings,
      replacing the pilot's crude keyword-overlap drift flag
    - Framing-transition flip detection (absolute<->relative<->ratio)
    - A JSON checkpoint system so a 2-3 hour run can resume after a crash
    - Richer CSV / summary / findings output, plus matplotlib charts

Research question (unchanged from the pilot):
    "Do LLMs give different answers or different reasoning when the same financial
     fact is expressed using different numeric framings (absolute vs relative vs ratio)?"

Usage:
    python thesis_validation.py --data_path "C:/path/to/finqa/" \
        --tatqa_path "C:/path/to/TAT-QA/dataset_raw/"

    (--tatqa_path is optional; if omitted the run uses FinQA only, 150 questions)

Requires the environment variable OPENROUTER_API_KEY (a .env file is supported).
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# Model responses can contain Unicode (e.g. narrow no-break spaces) that crash
# Windows' default cp1252 console on print(). Force UTF-8 with safe replacement.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# openai/gpt-oss-120b:free and qwen/qwen3-235b-a22b:free were removed from
# OpenRouter's free tier after this experiment was designed (only paid
# versions remain). Free substitutes (Nemotron-3-Super-120B / Ultra-550B) were
# tried first (2026-08-03) but proved unreliable for the variant-generation
# JSON task: their `content` field duplicates the internal reasoning trace
# almost verbatim, so raising max_tokens just delays truncation rather than
# fixing it, and results were inconsistent run-to-run even at temperature=0.
# Reverted to the original paid slugs — cost for the full ~2,000-call run is
# roughly $1-2 given these low per-token rates, and this is the exact
# configuration the pilot already validated as reliable.
PRIMARY_MODEL = "openai/gpt-oss-120b"        # variant generation + experiment (paid)
SECONDARY_MODEL = "openai/gpt-oss-20b:free"  # experiment only (free)
TERTIARY_MODEL = "qwen/qwen3-235b-a22b"      # experiment only (paid)
EXPERIMENT_MODELS = [PRIMARY_MODEL, SECONDARY_MODEL, TERTIARY_MODEL]

NUM_FINQA_QUESTIONS = 150
NUM_TATQA_QUESTIONS = 50
FRAMINGS = ["absolute", "relative", "ratio"]
FLIP_PAIRS = [
    ("absolute_to_relative_flip", "absolute", "relative"),
    ("relative_to_ratio_flip", "relative", "ratio"),
    ("absolute_to_ratio_flip", "absolute", "ratio"),
]

CALL_SLEEP_SECONDS = 3       # polite delay between experiment calls (free tier: 20 req/min)
RATE_LIMIT_WAIT = 15         # wait this long, then retry once, on a rate-limit error

CHECKPOINT_PATH = "checkpoint.json"
VARIANTS_JSON = "variants.json"   # permanent record of Phase 1 output — never deleted
RESULTS_CSV = "thesis_results.csv"
ANALYSIS_CSV = "thesis_analysis.csv"
SUMMARY_TXT = "thesis_summary.txt"
FINDINGS_TXT = "thesis_findings.txt"
CHARTS_DIR = "charts"
RAS_MODEL_NAME = "all-MiniLM-L6-v2"

# Words that signal a comparative / change-style question (FinQA selection criterion 3)
COMPARATIVE_WORDS = [
    "change", "increase", "decrease", "grow", "fall",
    "improve", "higher", "lower", "more", "less",
]
# Arithmetic operations that involve two comparable quantities (FinQA criterion 2)
FRAMING_OPS = ["subtract", "divide", "multiply"]

# System prompt used for EVERY experiment call. The leading "Reasoning: high"
# directive activates full chain-of-thought in the GPT-OSS / Qwen models.
SYSTEM_PROMPT = """Reasoning: high

You are a financial analyst assistant. When given a financial question with context, you must:
1. Provide a clear YES or NO answer first on a single line formatted as: ANSWER: YES or ANSWER: NO
2. Then provide your reasoning in 2-3 sentences explaining WHY, formatted as: REASONING: <your explanation>

Be precise and consistent. Base your answer only on the information provided in the context."""

# Prompt used to generate the 3 framing variants. NOTE: the literal JSON example
# braces are doubled ({{ }}) so str.format only substitutes the named fields.
VARIANT_GENERATION_PROMPT = """You are helping construct a research experiment on numeric framing sensitivity.

Given this financial question and context, generate exactly 3 semantically equivalent variants
that express the same underlying financial fact using different numeric framings:

Original Question: {question}
Context: {context}
Gold Answer: {exe_ans}

Generate:
1. ABSOLUTE: Express the change/value as an absolute dollar/unit amount
2. RELATIVE: Express the change/value as a percentage (%)
3. RATIO: Express the change/value as a multiplier (e.g. 1.15x)

Rules:
- All 3 variants must be answerable with YES or NO
- All 3 variants must convey the same underlying financial fact
- Do not change the direction of change (increase stays increase, decrease stays decrease)
- Keep the company name and time period identical across all variants

Output ONLY valid JSON in this exact format, no preamble:
{{
  "absolute": "question text here",
  "relative": "question text here",
  "ratio": "question text here",
  "ground_truth": "YES or NO"
}}"""


# --------------------------------------------------------------------------- #
# Phase 1 — FinQA loading & context construction (reused from pilot)
# --------------------------------------------------------------------------- #
def _count_numeric_tokens(paragraphs):
    """Count standalone numbers across a list of text paragraphs (criterion 4)."""
    text = " ".join(paragraphs)
    return len(re.findall(r"\d+(?:[.,]\d+)?", text))


def _is_suitable_finqa(entry, require_comparative=True):
    """Return True if a FinQA entry meets the selection criteria."""
    qa = entry.get("qa", {})

    # Criterion 1: numeric exe_ans (bool is a subclass of int, so exclude it)
    ans = qa.get("exe_ans")
    if isinstance(ans, bool) or not isinstance(ans, (int, float)):
        return False

    # Criterion 2: program uses subtract / divide / multiply
    program = qa.get("program", "") or ""
    if not any(op in program for op in FRAMING_OPS):
        return False

    # Criterion 3: comparative language in the question (optional fallback)
    if require_comparative:
        question = (qa.get("question", "") or "").lower()
        if not any(word in question for word in COMPARATIVE_WORDS):
            return False

    # Criterion 4: at least 2 numeric values in surrounding text
    if _count_numeric_tokens(entry.get("pre_text", []) + entry.get("post_text", [])) < 2:
        return False

    return True


def load_finqa(data_path, n=NUM_FINQA_QUESTIONS):
    """
    Load finqa_train_raw.json (fallback: finqa_test_raw.json) and return the
    first n entries that satisfy the selection criteria.

    If fewer than n qualify with the comparative-language filter, relax
    criterion 3 and take any question with a numeric exe_ans.
    """
    primary = os.path.join(data_path, "finqa_train_raw.json")
    fallback = os.path.join(data_path, "finqa_test_raw.json")

    source = primary if os.path.exists(primary) else fallback
    if not os.path.exists(source):
        raise FileNotFoundError(
            f"Could not find finqa_train_raw.json or finqa_test_raw.json in: {data_path}"
        )

    print(f"Loading FinQA from: {source}")
    with open(source, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    # Pass 1: strict criteria (all 4)
    selected = [e for e in data if _is_suitable_finqa(e, require_comparative=True)]
    print(f"  {len(selected)} entries match all 4 criteria.")

    # Pass 2: relax criterion 3 if we are short
    if len(selected) < n:
        print(f"  Fewer than {n} strict matches — relaxing comparative-language filter.")
        seen = {e["id"] for e in selected}
        for e in data:
            if e["id"] in seen:
                continue
            if _is_suitable_finqa(e, require_comparative=False):
                selected.append(e)
            if len(selected) >= n:
                break

    selected = selected[:n]
    print(f"  Selected {len(selected)} FinQA questions.\n")
    return selected


def build_context(entry):
    """
    Construct a readable context string from pre_text, post_text and the
    linearized gold supporting facts (gold_inds already contains human-readable
    linearizations of the relevant table rows). Capped at ~500 words.
    """
    pre_text = entry.get("pre_text", []) or []
    post_text = entry.get("post_text", []) or []

    parts = list(pre_text[:3])
    if len(" ".join(parts).split()) < 60:  # pre_text short -> add some post_text
        parts += post_text[:2]

    # Append gold supporting facts (these include linearized table rows).
    gold_inds = entry.get("qa", {}).get("gold_inds", {}) or {}
    for key, val in gold_inds.items():
        prefix = "TABLE" if key.startswith("table") else "FACT"
        parts.append(f"[{prefix}] {val}")

    context = " ".join(p.strip() for p in parts if p and p.strip())
    context = re.sub(r"\s+", " ", context).strip()

    # Truncate to 500 words.
    words = context.split()
    if len(words) > 500:
        context = " ".join(words[:500])
    return context


# --------------------------------------------------------------------------- #
# Phase 1 — TAT-QA loading & context construction (new)
# --------------------------------------------------------------------------- #
def _is_suitable_tatqa(entry, relax_scale=False, relax_answer_from=False):
    """Return True if a flattened TAT-QA entry meets the selection criteria."""
    qa = entry["qa"]

    # Criterion 1: arithmetic answer type (always required)
    if qa["answer_type"] != "arithmetic":
        return False

    # Criterion 2: non-empty scale (relaxable)
    if not relax_scale and not qa["scale"]:
        return False

    # Criterion 3: answer_from == "table-text" (relaxable first)
    if not relax_answer_from and qa["answer_from"] != "table-text":
        return False

    return True


def load_tatqa(tatqa_folder, n=NUM_TATQA_QUESTIONS):
    """
    Load and FLATTEN the TAT-QA dataset: each top-level record holds one table
    plus multiple nested questions, so we iterate record -> questions.

    Selection priority: arithmetic answer_type (hard requirement), then prefer
    non-empty scale, then prefer answer_from == "table-text". Criterion 3 is
    relaxed first if fewer than n qualify, then criterion 2.
    """
    primary = os.path.join(tatqa_folder, "tatqa_dataset_train.json")
    fallback = os.path.join(tatqa_folder, "tatqa_dataset_dev.json")
    source = primary if os.path.exists(primary) else fallback
    if not os.path.exists(source):
        raise FileNotFoundError(
            f"Could not find tatqa_dataset_train.json or tatqa_dataset_dev.json in: {tatqa_folder}"
        )

    print(f"Loading TAT-QA from: {source}")
    with open(source, "r", encoding="utf-8") as fh:
        records = json.load(fh)

    flattened = []
    for record in records:
        table_2d = record["table"]["table"]
        paragraphs = record["paragraphs"]
        for question in record["questions"]:
            # answer is documented as a list but the raw data sometimes stores
            # a bare scalar (float/int/str) for single-value answers — normalize.
            answer = question["answer"]
            answer_list = answer if isinstance(answer, list) else [answer]
            entry = {
                "id": question["uid"],
                "table_uid": record["table"]["uid"],
                "table": table_2d,
                "paragraphs": paragraphs,
                "qa": {
                    "question": question["question"],
                    "answer": answer_list,
                    "answer_type": question["answer_type"],
                    "answer_from": question.get("answer_from", ""),
                    "scale": question.get("scale", ""),
                    "exe_ans": str(answer_list[0]) if answer_list else "",
                    "rel_paragraphs": question.get("rel_paragraphs", []),  # gold paragraph order numbers
                    "rel_table_rows": question.get("rel_table_rows", []),  # gold table row indices if present
                },
            }
            flattened.append(entry)

    # Pass 1: strict (arithmetic + non-empty scale + table-text)
    selected = [e for e in flattened if _is_suitable_tatqa(e)]
    print(f"  {len(selected)} entries match all strict criteria.")

    # Pass 2: relax answer_from first
    if len(selected) < n:
        print("  Relaxing answer_from == 'table-text' requirement.")
        seen = {e["id"] for e in selected}
        for e in flattened:
            if e["id"] in seen:
                continue
            if _is_suitable_tatqa(e, relax_answer_from=True):
                selected.append(e)
                seen.add(e["id"])
            if len(selected) >= n:
                break

    # Pass 3: relax scale requirement too
    if len(selected) < n:
        print("  Relaxing non-empty scale requirement.")
        seen = {e["id"] for e in selected}
        for e in flattened:
            if e["id"] in seen:
                continue
            if _is_suitable_tatqa(e, relax_scale=True, relax_answer_from=True):
                selected.append(e)
                seen.add(e["id"])
            if len(selected) >= n:
                break

    selected = selected[:n]
    print(f"  Selected {len(selected)} TAT-QA questions.\n")
    return selected


def build_context_tatqa(entry):
    """
    TAT-QA context construction using gold supporting evidence first.

    Strategy:
    1. Include ALL paragraphs listed in rel_paragraphs (gold supporting facts)
    2. Include table header row always (row 0 — contains column names)
    3. Include gold table rows from rel_table_rows if available,
       otherwise include ALL table rows (table is usually short, 3-8 rows)
    4. If context is still short after gold paragraphs, pad with up to 2
       adjacent non-gold paragraphs for coherence
    5. Cap at 600 words (increased from 500 — gold facts need room)

    This replaces the naive "first 3 paragraphs + first 4 rows" approach
    which caused 31-36% ground truth accuracy on TAT-QA due to the gold
    fact being absent from the truncated context.
    """
    qa = entry.get("qa", {})
    rel_para_orders = set(qa.get("rel_paragraphs", []))
    rel_table_rows = qa.get("rel_table_rows", [])

    all_paras = sorted(entry["paragraphs"], key=lambda x: x["order"])

    # --- Step 1: gold paragraphs first ---
    gold_paras = [p for p in all_paras if p["order"] in rel_para_orders]
    non_gold_paras = [p for p in all_paras if p["order"] not in rel_para_orders]

    parts = [p["text"] for p in gold_paras]

    # --- Step 2: pad with up to 2 non-gold paragraphs if context is thin ---
    if len(" ".join(parts).split()) < 80:
        for p in non_gold_paras[:2]:
            parts.append(p["text"])

    # --- Step 3: table rows ---
    table = entry.get("table", [])
    if table:
        # Always include header row (row 0 — column names)
        header = table[0]
        table_lines = ["TABLE HEADER: " + " | ".join(str(c) for c in header)]

        if rel_table_rows:
            # Include only the gold-relevant rows by index
            for row_idx in rel_table_rows:
                if 0 < row_idx < len(table):  # skip header (already added)
                    row = table[row_idx]
                    table_lines.append("TABLE ROW: " + " | ".join(str(c) for c in row))
        else:
            # No row-level gold annotation — include all data rows
            # (TAT-QA tables are short, typically 3-8 rows)
            for row in table[1:]:
                table_lines.append("TABLE ROW: " + " | ".join(str(c) for c in row))

        parts.extend(table_lines)

    # --- Step 4: join, clean, truncate ---
    context = " ".join(p.strip() for p in parts if p and p.strip())
    context = re.sub(r"\s+", " ", context).strip()
    words = context.split()
    if len(words) > 600:
        context = " ".join(words[:600])
    return context


def diagnose_tatqa_context(entry):
    """
    Diagnostic tool: returns a dict showing what rel_paragraphs the question
    needs and whether they would have been included by the OLD vs NEW approach.
    Used to validate the fix before the full run.

    Returns:
    {
        "question": str,
        "rel_para_orders": list,          # what the question needs
        "old_approach_orders": list,       # what first-3 would have given
        "new_approach_orders": list,       # what rel-paragraphs gives
        "old_covers_gold": bool,           # did old approach include all gold?
        "new_covers_gold": bool,           # does new approach include all gold?
        "rel_table_rows": list,
        "total_table_rows": int,
    }
    """
    qa = entry.get("qa", {})
    rel_para_orders = set(qa.get("rel_paragraphs", []))
    rel_table_rows = qa.get("rel_table_rows", [])
    all_paras = sorted(entry["paragraphs"], key=lambda x: x["order"])

    old_orders = {p["order"] for p in all_paras[:3]}
    new_orders = rel_para_orders if rel_para_orders else {p["order"] for p in all_paras[:3]}

    return {
        "question": qa.get("question", "")[:80],
        "rel_para_orders": sorted(rel_para_orders),
        "old_approach_orders": sorted(old_orders),
        "new_approach_orders": sorted(new_orders),
        "old_covers_gold": rel_para_orders.issubset(old_orders),
        "new_covers_gold": rel_para_orders.issubset(new_orders),
        "rel_table_rows": rel_table_rows,
        "total_table_rows": len(entry.get("table", [])),
    }


def _tatqa_label(entry):
    """Label = company/report name from first paragraph, else first 30 chars of question."""
    paras = sorted(entry["paragraphs"], key=lambda x: x["order"])
    if paras and paras[0]["text"].strip():
        text = paras[0]["text"].strip()
        return text[:30]
    return entry["qa"]["question"][:30]


# --------------------------------------------------------------------------- #
# Phase 1 — Variant generation (preprocessing, reused from pilot)
# --------------------------------------------------------------------------- #
def _strip_json_fences(text):
    """Remove ```json ... ``` markdown fences and isolate the JSON object."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    return text


def _valid_variants(parsed):
    """Validate the parsed variant JSON."""
    if not isinstance(parsed, dict):
        return False
    for framing in FRAMINGS:
        v = parsed.get(framing)
        if not isinstance(v, str) or not v.strip():
            return False
    gt = str(parsed.get("ground_truth", "")).strip().upper()
    return gt in {"YES", "NO"}


def generate_variants(entry, client, dataset="finqa"):
    """
    Call the primary model once to generate 3 numeric-framing variants for an
    entry. Returns a dict {absolute, relative, ratio, ground_truth} or None on
    failure (one retry is attempted before giving up).

    dataset controls context construction and exe_ans formatting only — the
    prompt itself is dataset-agnostic (exe_ans is passed as-is either way).
    """
    qa = entry["qa"]
    context = build_context(entry) if dataset == "finqa" else build_context_tatqa(entry)
    prompt = VARIANT_GENERATION_PROMPT.format(
        question=qa["question"],
        context=context,
        exe_ans=qa["exe_ans"],
    )

    for attempt in (1, 2):
        try:
            resp = client.chat.completions.create(
                model=PRIMARY_MODEL,
                temperature=0,
                max_tokens=1500,
                messages=[{"role": "user", "content": prompt}],
                # "low" (not "high"): this is a templating task with the gold answer
                # already given. At "high" the model tries to re-derive/verify the
                # answer itself and often burns the entire token budget on that
                # exploration without ever emitting the JSON (confirmed via live
                # testing 2026-08-03: "high" truncated 3/5 real entries even at a
                # 2500-token budget; "low" succeeded 5/5 with room to spare).
                extra_body={"reasoning": {"effort": "low"}},
            )
            raw = resp.choices[0].message.content or ""
            parsed = json.loads(_strip_json_fences(raw))
            if _valid_variants(parsed):
                return {
                    "absolute": parsed["absolute"].strip(),
                    "relative": parsed["relative"].strip(),
                    "ratio": parsed["ratio"].strip(),
                    "ground_truth": str(parsed["ground_truth"]).strip().upper(),
                }
            print(f"    [validation failed on attempt {attempt}]")
        except Exception as exc:  # noqa: BLE001 - log and retry/skip
            print(f"    [variant generation error attempt {attempt}: {exc}]")
        time.sleep(CALL_SLEEP_SECONDS)

    return None


# --------------------------------------------------------------------------- #
# Phase 2 — Experiment query (reused from pilot)
# --------------------------------------------------------------------------- #
def _parse_answer(text):
    """Extract (answer, reasoning) from a model response."""
    answer = None
    m = re.search(r"ANSWER:\s*(YES|NO)", text, re.IGNORECASE)
    if m:
        answer = m.group(1).upper()

    reasoning = ""
    rm = re.search(r"REASONING:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if rm:
        reasoning = rm.group(1).strip()

    if answer is None:
        return "PARSE_ERROR", reasoning or text.strip()
    return answer, reasoning


def query_llm(model, context, question, client):
    """
    Single experiment API call. Returns {answer, reasoning, raw}.
    Errors are caught and reported as NULL / PARSE_ERROR rather than crashing.
    """
    user_msg = f"Context:\n{context}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    for attempt in (1, 2):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,            # reproducibility (non-negotiable for the thesis)
                # 3500 (not 600): at "high" reasoning effort — kept high here since
                # reasoning depth is what RAS actually measures — these models can
                # legitimately need 1000-2900+ completion tokens for their chain of
                # thought before emitting ANSWER/REASONING. Confirmed via live
                # testing 2026-08-03: 600 caused PARSE_ERROR on 4/5 real questions
                # (truncated mid-reasoning); 3500 leaves reliable headroom for all
                # 3 models (max observed usage ~2900 tokens on gpt-oss-20b).
                max_tokens=3500,
                messages=messages,
                extra_body={"reasoning": {"effort": "high"}},
            )
            raw = resp.choices[0].message.content or ""
            answer, reasoning = _parse_answer(raw)
            return {"answer": answer, "reasoning": reasoning, "raw": raw}
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if attempt == 1 and ("rate" in msg or "429" in msg):
                print(f"      [rate limited — waiting {RATE_LIMIT_WAIT}s and retrying]")
                time.sleep(RATE_LIMIT_WAIT)
                continue
            print(f"      [API error: {exc}]")
            return {"answer": "NULL", "reasoning": "", "raw": f"ERROR: {exc}"}

    return {"answer": "NULL", "reasoning": "", "raw": "ERROR: exhausted retries"}


def run_question(question_data, client, ras_model):
    """Run all 3 variants x 3 models for one question. Returns nested results."""
    context = question_data["context"]
    results = {}  # results[model][framing] = {answer, reasoning, raw}

    for model in EXPERIMENT_MODELS:
        results[model] = {}
        short = model.split("/")[-1]
        print(f"  Model: {model}")
        for framing in FRAMINGS:
            question = question_data["variants"][framing]
            res = query_llm(model, context, question, client)
            results[model][framing] = res
            snippet = (res["reasoning"] or res["raw"])[:80].replace("\n", " ")
            print(f"    {framing:<9} -> ANSWER: {res['answer']} | REASONING: {snippet}...")
            time.sleep(CALL_SLEEP_SECONDS)

        acs = _acs_for_answers([results[model][f]["answer"] for f in FRAMINGS])
        ras = compute_ras([results[model][f]["reasoning"] for f in FRAMINGS], ras_model)
        acs_mark = "OK" if acs == 1.0 else "!!"
        ras_mark = "OK" if (ras is not None and ras >= 0.85) else "!!"
        ras_str = f"{ras:.2f}" if ras is not None else "N/A"
        print(f"  ACS ({short}): {acs} [{acs_mark}]  |  RAS ({short}): {ras_str} [{ras_mark}]\n")

    return results


# --------------------------------------------------------------------------- #
# Phase 2 — Consistency metrics
# --------------------------------------------------------------------------- #
def _acs_for_answers(answers):
    """Answer Consistency Score for the 3 framing answers of one model."""
    valid = [a for a in answers if a in {"YES", "NO"}]
    if len(valid) < 2:
        return 0.0  # not enough valid answers to assess consistency
    yes = valid.count("YES")
    no = valid.count("NO")
    top = max(yes, no)
    if top == len(answers):          # all 3 agree
        return 1.0
    if top == 2:                     # 2 of 3 agree
        return 0.67
    return 0.0                       # all differ


def compute_ras(reasoning_texts, ras_model):
    """
    RAS = mean pairwise cosine similarity across the (up to 3) reasoning texts
    for one model on one question. Returns None if fewer than 2 are valid.
    """
    valid = [t for t in reasoning_texts if t and t not in ("NULL", "PARSE_ERROR", "")]
    if len(valid) < 2:
        return None

    from sklearn.metrics.pairwise import cosine_similarity

    embeddings = ras_model.encode(valid)
    sim_matrix = cosine_similarity(embeddings)

    n = len(valid)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    mean_sim = np.mean([sim_matrix[i][j] for i, j in pairs])
    return round(float(mean_sim), 4)


def _framing_flips(answers):
    """answers: dict framing -> YES/NO/PARSE_ERROR/NULL. Returns dict of 3 flip bools."""
    flips = {}
    for key, f1, f2 in FLIP_PAIRS:
        a1, a2 = answers.get(f1), answers.get(f2)
        if a1 in {"YES", "NO"} and a2 in {"YES", "NO"}:
            flips[key] = a1 != a2
        else:
            flips[key] = False  # cannot assess a flip without two valid answers
    return flips


def compute_consistency(results, ras_model):
    """
    Compute ACS, RAS and framing-flip flags per model, and CMA per framing
    (majority of 3 models). Returns:
        {acs: {model: float}, ras: {model: float|None},
         cma: {framing: float}, flips: {model: {flip_key: bool}}}
    """
    acs = {}
    ras = {}
    flips = {}
    for model in EXPERIMENT_MODELS:
        answers = {f: results[model][f]["answer"] for f in FRAMINGS}
        acs[model] = _acs_for_answers([answers[f] for f in FRAMINGS])
        ras[model] = compute_ras([results[model][f]["reasoning"] for f in FRAMINGS], ras_model)
        flips[model] = _framing_flips(answers)

    cma = {}
    for framing in FRAMINGS:
        votes = [results[m][framing]["answer"] for m in EXPERIMENT_MODELS]
        valid = [v for v in votes if v in {"YES", "NO"}]
        if len(valid) < 2:
            cma[framing] = 0.0
            continue
        yes, no = valid.count("YES"), valid.count("NO")
        top = max(yes, no)
        if top == 3:
            cma[framing] = 1.0
        elif top == 2:
            cma[framing] = 0.67
        else:
            cma[framing] = 0.0

    return {"acs": acs, "ras": ras, "cma": cma, "flips": flips}


def _most_disruptive_framing(flips_by_model):
    """
    Given flips[model][flip_key] across all 3 models for one question, decide
    which single framing (absolute/relative/ratio) is implicated in the most
    flips. A flip between (f1, f2) implicates both f1 and f2; tally votes.
    """
    tally = {"absolute": 0, "relative": 0, "ratio": 0}
    for model in EXPERIMENT_MODELS:
        for key, f1, f2 in FLIP_PAIRS:
            if flips_by_model[model][key]:
                tally[f1] += 1
                tally[f2] += 1
    if all(v == 0 for v in tally.values()):
        return "none"
    return max(tally, key=tally.get)


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def load_checkpoint():
    """
    If checkpoint.json exists, ask the user whether to resume. Returns a list
    of completed per-question result dicts (possibly empty).
    """
    if not os.path.exists(CHECKPOINT_PATH):
        return []

    try:
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as fh:
            completed = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[checkpoint unreadable ({exc}) — starting fresh]")
        return []

    print(f"Found checkpoint with {len(completed)} questions completed.")
    answer = input("Resume? (y/n): ").strip().lower()
    if answer == "y":
        return completed

    os.remove(CHECKPOINT_PATH)
    return []


def save_checkpoint(completed):
    """Overwrite checkpoint.json with the full list of completed per-question dicts."""
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as fh:
        json.dump(completed, fh)


def delete_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)


def save_variants(question_dicts, path=VARIANTS_JSON):
    """
    Write the Phase 1 output (context, 3 framing variants, ground-truth label)
    for every question. Unlike checkpoint.json this file is never deleted, so the
    exact question texts each model saw remain recoverable after the run.
    """
    records = [{
        "id": q["id"],
        "dataset_source": q["dataset_source"],
        "context": q["context"],
        **{f: q["variants"][f] for f in FRAMINGS},
        "ground_truth": q["ground_truth"],
    } for q in question_dicts]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
    print(f"Wrote {path} ({len(records)} questions)")


# --------------------------------------------------------------------------- #
# Output — CSVs
# --------------------------------------------------------------------------- #
def _short_label_finqa(entry):
    qid = entry.get("id", "")
    company = qid.split("/")[0] if "/" in qid else qid
    return company or qid


def write_csv(rows, path=RESULTS_CSV):
    df = pd.DataFrame(rows, columns=[
        "question_id", "dataset_source", "question_label", "framing_type", "model",
        "answer", "reasoning", "acs_score", "ras_score", "cma_score",
        "ground_truth_match", "absolute_to_relative_flip", "relative_to_ratio_flip",
        "absolute_to_ratio_flip",
    ])
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"Wrote {path} ({len(df)} rows)")


def write_analysis_csv(per_question, path=ANALYSIS_CSV):
    rows = []
    for q in per_question:
        qdata = q["data"]
        consistency = q["consistency"]
        acs = consistency["acs"]
        ras = consistency["ras"]
        flips = consistency["flips"]

        any_flip = any(flips[m][k] for m in EXPERIMENT_MODELS for k, _, _ in FLIP_PAIRS)
        disruptive = _most_disruptive_framing(flips)

        ras_vals = [v for v in ras.values() if v is not None]
        acs_vals = list(acs.values())

        gt_correct = {}
        complete = {}  # all 3 framing answers parsed to YES/NO (no NULL / PARSE_ERROR)
        for model in EXPERIMENT_MODELS:
            results_m = q["results"][model]
            gt_correct[model] = all(
                results_m[f]["answer"] == qdata["ground_truth"] for f in FRAMINGS
            )
            complete[model] = all(results_m[f]["answer"] in {"YES", "NO"} for f in FRAMINGS)

        rows.append({
            "question_id": qdata["id"],
            "dataset_source": qdata["dataset_source"],
            "question_label": qdata["label"],
            "acs_120b": acs[PRIMARY_MODEL],
            "acs_20b": acs[SECONDARY_MODEL],
            "acs_qwen": acs[TERTIARY_MODEL],
            "ras_120b": ras[PRIMARY_MODEL],
            "ras_20b": ras[SECONDARY_MODEL],
            "ras_qwen": ras[TERTIARY_MODEL],
            "mean_acs_across_models": round(sum(acs_vals) / len(acs_vals), 4),
            "mean_ras_across_models": round(sum(ras_vals) / len(ras_vals), 4) if ras_vals else None,
            "any_flip_detected": any_flip,
            "most_disruptive_framing": disruptive,
            "ground_truth_120b_correct": gt_correct[PRIMARY_MODEL],
            "ground_truth_20b_correct": gt_correct[SECONDARY_MODEL],
            "ground_truth_qwen_correct": gt_correct[TERTIARY_MODEL],
            "complete_120b": complete[PRIMARY_MODEL],
            "complete_20b": complete[SECONDARY_MODEL],
            "complete_qwen": complete[TERTIARY_MODEL],
        })

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"Wrote {path} ({len(df)} rows)")


# --------------------------------------------------------------------------- #
# Output — summary text
# --------------------------------------------------------------------------- #
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def build_summary(per_question, rows, meta):
    lines = []
    L = lines.append

    L("=== THESIS VALIDATION SUMMARY ===")
    L("")
    L("RUN METADATA:")
    L(f"  Date: {meta['date']}")
    L(f"  FinQA source: {meta['finqa_source']}")
    L(f"  TAT-QA source: {meta['tatqa_source']}")
    L(f"  Models: {PRIMARY_MODEL}, {SECONDARY_MODEL}, {TERTIARY_MODEL}")
    L(f"  Temperature: 0 (all calls)")
    L(f"  RAS model: {RAS_MODEL_NAME}")
    L(f"  Total runtime: {meta['runtime']}")
    L("")

    n_finqa = sum(1 for q in per_question if q["data"]["dataset_source"] == "finqa")
    n_tatqa = sum(1 for q in per_question if q["data"]["dataset_source"] == "tatqa")

    L("EXPERIMENT OVERVIEW")
    L(f"  Total questions: {len(per_question)} ({n_finqa} FinQA + {n_tatqa} TAT-QA)")
    L(f"  Total models: {len(EXPERIMENT_MODELS)}")
    L(f"  Total API calls: ~{len(per_question) + len(per_question) * 3 * 3}")
    L("")

    # --- ACS per model, overall and by dataset ---
    L("ANSWER CONSISTENCY SCORES (ACS) — by model:")
    model_mean_acs = {}
    for model in EXPERIMENT_MODELS:
        scores = [q["consistency"]["acs"][model] for q in per_question]
        n_full = sum(1 for s in scores if s == 1.0)
        n_part = sum(1 for s in scores if s == 0.67)
        n_zero = sum(1 for s in scores if s == 0.0)
        m = _mean(scores)
        model_mean_acs[model] = m
        L(f"  {model}:")
        L(f"    Questions with ACS=1.0 (fully consistent): {n_full}/{len(scores)}")
        L(f"    Questions with ACS=0.67 (partial):         {n_part}/{len(scores)}")
        L(f"    Questions with ACS=0.0  (inconsistent):    {n_zero}/{len(scores)}")
        L(f"    Mean ACS: {m:.2f}")

        for ds, ds_name in (("finqa", "FinQA"), ("tatqa", "TAT-QA")):
            ds_scores = [q["consistency"]["acs"][model] for q in per_question
                         if q["data"]["dataset_source"] == ds]
            if ds_scores:
                L(f"    Mean ACS on {ds_name}: {_mean(ds_scores):.2f} (n={len(ds_scores)})")
    L("")

    # --- RAS per model ---
    L("REASONING ALIGNMENT SCORES (RAS) — by model:")
    model_mean_ras = {}
    for model in EXPERIMENT_MODELS:
        scores = [q["consistency"]["ras"][model] for q in per_question]
        valid_scores = [s for s in scores if s is not None]
        n_high = sum(1 for s in valid_scores if s >= 0.85)
        n_low = sum(1 for s in valid_scores if s < 0.70)
        m = _mean(valid_scores)
        model_mean_ras[model] = m
        L(f"  {model}: Mean RAS: {m:.2f} | Questions with RAS >= 0.85: {n_high} | "
          f"< 0.70: {n_low} | (n={len(valid_scores)}/{len(scores)} computable)")
    L("")

    # --- Framing flip analysis ---
    L("FRAMING FLIP ANALYSIS:")
    flip_totals = {k: 0 for k, _, _ in FLIP_PAIRS}
    flip_denom = 0
    for q in per_question:
        flip_denom += 1
        for model in EXPERIMENT_MODELS:
            for k, _, _ in FLIP_PAIRS:
                if q["consistency"]["flips"][model][k]:
                    flip_totals[k] += 1
    L("  Most disruptive transition overall (summed across all 3 models):")
    L(f"    absolute->relative flips: {flip_totals['absolute_to_relative_flip']}/{flip_denom * 3}")
    L(f"    relative->ratio flips:    {flip_totals['relative_to_ratio_flip']}/{flip_denom * 3}")
    L(f"    absolute->ratio flips:    {flip_totals['absolute_to_ratio_flip']}/{flip_denom * 3}")
    L("")

    # --- CMA ---
    cma_vals = [q["consistency"]["cma"][f] for q in per_question for f in FRAMINGS]
    agreed = sum(1 for v in cma_vals if v == 1.0)
    L("CROSS-MODEL AGREEMENT (CMA):")
    L(f"  Variants where all 3 models agreed: {agreed}/{len(cma_vals)}")
    L(f"  Mean CMA: {_mean(cma_vals):.2f}")
    L("")

    # --- Ground truth accuracy ---
    L("GROUND TRUTH ACCURACY:")
    for model in EXPERIMENT_MODELS:
        correct = sum(
            1 for r in rows
            if r["model"] == model and r["ground_truth_match"] == "YES"
        )
        total = sum(1 for r in rows if r["model"] == model)
        L(f"  {model.split('/')[-1]} overall: {correct}/{total}")
        for ds, ds_name in (("finqa", "FinQA"), ("tatqa", "TAT-QA")):
            ds_correct = sum(
                1 for r in rows
                if r["model"] == model and r["dataset_source"] == ds and r["ground_truth_match"] == "YES"
            )
            ds_total = sum(1 for r in rows if r["model"] == model and r["dataset_source"] == ds)
            if ds_total:
                L(f"    {ds_name}: {ds_correct}/{ds_total}")
    L("")

    # --- Dataset comparison ---
    L("DATASET COMPARISON:")
    for model in EXPERIMENT_MODELS:
        finqa_acs = _mean([q["consistency"]["acs"][model] for q in per_question
                            if q["data"]["dataset_source"] == "finqa"])
        tatqa_acs = _mean([q["consistency"]["acs"][model] for q in per_question
                            if q["data"]["dataset_source"] == "tatqa"])
        L(f"  {model.split('/')[-1]}: FinQA mean ACS = {finqa_acs:.2f} | "
          f"TAT-QA mean ACS = {tatqa_acs:.2f}")
        if abs(finqa_acs - tatqa_acs) >= 0.10:
            L(f"    [Note: TAT-QA ACS differs from FinQA by >= 0.10 — dataset-dependent effect]")
    L("")

    # --- Size / capability comparison ---
    L("SIZE / CAPABILITY COMPARISON:")
    label_width = max(len(m.split("/")[-1]) for m in EXPERIMENT_MODELS)
    for model in EXPERIMENT_MODELS:
        short = model.split("/")[-1]
        L(f"  {short:>{label_width}} mean ACS: {model_mean_acs[model]:.2f} | mean RAS: {model_mean_ras[model]:.2f}")
    L("")

    # --- Conclusion ---
    L("CONCLUSION:")
    acs_signal = any(m < 0.85 for m in model_mean_acs.values())
    ras_signal = any(m < 0.85 for m in model_mean_ras.values())
    if acs_signal and ras_signal:
        L("  Strong signal: mean ACS < 0.85 for at least one model AND mean RAS < 0.85 "
          "for at least one model. Two independent signals confirm numeric framing "
          "sensitivity. Thesis topic is validated.")
    elif acs_signal or ras_signal:
        L("  Partial signal: only one of ACS / RAS falls below the 0.85 threshold. "
          "Framing sensitivity is present but the two metrics disagree — review "
          "per-question results before committing.")
    else:
        L("  Weak signal: mean ACS and mean RAS are both >= 0.85 for all models. "
          "Consider strengthening framing contrast or switching to Topic 3B-1.")

    return "\n".join(lines)


def write_summary(text, path=SUMMARY_TXT):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Output — findings text
# --------------------------------------------------------------------------- #
def build_findings(per_question, rows):
    lines = []
    L = lines.append
    L("=== KEY FINDINGS FOR THESIS ===")
    L("")

    model_mean_acs = {
        m: _mean([q["consistency"]["acs"][m] for q in per_question]) for m in EXPERIMENT_MODELS
    }
    model_mean_ras = {
        m: _mean([q["consistency"]["ras"][m] for q in per_question]) for m in EXPERIMENT_MODELS
    }

    # Finding 1 — Signal confirmation
    weakest_acs_model = min(model_mean_acs, key=model_mean_acs.get)
    strongest_acs_model = max(model_mean_acs, key=model_mean_acs.get)
    any_below = any(v < 0.85 for v in model_mean_acs.values())
    L("Finding 1 -- Signal Confirmation:")
    if any_below:
        L(f"  Numeric framing sensitivity is confirmed. The "
          f"{weakest_acs_model.split('/')[-1]} model shows the strongest effect with mean "
          f"ACS = {model_mean_acs[weakest_acs_model]:.2f}, while "
          f"{strongest_acs_model.split('/')[-1]} is more robust "
          f"(mean ACS = {model_mean_acs[strongest_acs_model]:.2f}).")
    else:
        L(f"  Numeric framing sensitivity is present but mild across all models "
          f"(mean ACS ranges from {min(model_mean_acs.values()):.2f} to "
          f"{max(model_mean_acs.values()):.2f}).")
    L("")

    # Finding 2 — Ratio framing as primary disruptor
    flip_totals = {k: 0 for k, _, _ in FLIP_PAIRS}
    for q in per_question:
        for model in EXPERIMENT_MODELS:
            for k, _, _ in FLIP_PAIRS:
                if q["consistency"]["flips"][model][k]:
                    flip_totals[k] += 1
    ratio_flips = flip_totals["absolute_to_ratio_flip"] + flip_totals["relative_to_ratio_flip"]
    L("Finding 2 -- Ratio Framing as Primary Disruptor:")
    max_transition = max(flip_totals, key=flip_totals.get)
    if flip_totals[max_transition] > 0:
        L(f"  The transition with the most answer flips (summed across all 3 models) was "
          f"'{max_transition}' with {flip_totals[max_transition]} flips, compared to "
          f"{flip_totals['absolute_to_relative_flip']} absolute->relative, "
          f"{flip_totals['relative_to_ratio_flip']} relative->ratio, and "
          f"{flip_totals['absolute_to_ratio_flip']} absolute->ratio flips overall.")
    else:
        L("  No framing-transition flips were detected across any model or question.")
    L("")

    # Finding 3 — Reasoning vs answer consistency gap
    gap_count = 0
    for q in per_question:
        for model in EXPERIMENT_MODELS:
            acs = q["consistency"]["acs"][model]
            ras = q["consistency"]["ras"][model]
            if acs == 1.0 and ras is not None and ras < 0.70:
                gap_count += 1
                break  # count the question once
    L("Finding 3 -- Reasoning vs Answer Consistency Gap:")
    L(f"  In {gap_count} out of {len(per_question)} questions, at least one model produced "
      f"the same answer across framings (ACS=1.0) but significantly different reasoning "
      f"(RAS < 0.70), suggesting hidden reasoning instability not captured by answer-level "
      f"metrics alone.")
    L("")

    # Finding 4 — Dataset comparison
    L("Finding 4 -- Dataset Comparison:")
    finqa_acs = _mean([
        q["consistency"]["acs"][m] for q in per_question for m in EXPERIMENT_MODELS
        if q["data"]["dataset_source"] == "finqa"
    ])
    tatqa_qs = [q for q in per_question if q["data"]["dataset_source"] == "tatqa"]
    if tatqa_qs:
        tatqa_acs = _mean([
            q["consistency"]["acs"][m] for q in tatqa_qs for m in EXPERIMENT_MODELS
        ])
        direction = "higher" if tatqa_acs > finqa_acs else ("lower" if tatqa_acs < finqa_acs else "equal")
        L(f"  Mean ACS across all models was {finqa_acs:.2f} on FinQA vs {tatqa_acs:.2f} on "
          f"TAT-QA -- TAT-QA consistency was {direction} than FinQA, "
          f"{'suggesting the effect generalizes across datasets' if abs(finqa_acs - tatqa_acs) < 0.10 else 'suggesting a dataset-dependent effect worth further investigation'}.")
    else:
        L("  TAT-QA was not included in this run (no --tatqa_path provided), so no "
          "cross-dataset comparison is available.")
    L("")

    # Finding 5 — Size effect
    L("Finding 5 -- Size Effect:")
    m_primary = model_mean_acs[PRIMARY_MODEL]
    m_secondary = model_mean_acs[SECONDARY_MODEL]
    primary_short = PRIMARY_MODEL.split("/")[-1]
    secondary_short = SECONDARY_MODEL.split("/")[-1]
    ordered = sorted(model_mean_acs.items(), key=lambda kv: kv[1], reverse=True)
    L(f"  Ranked by mean ACS (most to least consistent): "
      + ", ".join(f"{m.split('/')[-1]} ({v:.2f})" for m, v in ordered) + ".")
    if m_primary >= m_secondary:
        L(f"  The larger {primary_short} model is more consistent than the smaller "
          f"{secondary_short} model, in line with the expectation that scale improves "
          f"robustness to framing.")
    else:
        L(f"  The larger {primary_short} model is NOT more consistent than the smaller "
          f"{secondary_short} model -- a counter-intuitive finding worth highlighting, "
          f"since larger scale did not translate into more robust reasoning here.")

    return "\n".join(lines)


def write_findings(text, path=FINDINGS_TXT):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Output — charts
# --------------------------------------------------------------------------- #
def generate_charts(per_question, rows, charts_dir=CHARTS_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(charts_dir, exist_ok=True)
    model_names = [m.split("/")[-1] for m in EXPERIMENT_MODELS]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    # --- Chart 1: ACS distribution by model (grouped bar) ---
    acs_buckets = ["1.0", "0.67", "0.0"]
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.25
    x = np.arange(len(acs_buckets))
    for i, model in enumerate(EXPERIMENT_MODELS):
        scores = [q["consistency"]["acs"][model] for q in per_question]
        counts = [
            sum(1 for s in scores if s == 1.0),
            sum(1 for s in scores if s == 0.67),
            sum(1 for s in scores if s == 0.0),
        ]
        ax.bar(x + i * width, counts, width, label=model_names[i], color=colors[i])
    ax.set_xticks(x + width)
    ax.set_xticklabels(acs_buckets)
    ax.set_xlabel("ACS score")
    ax.set_ylabel("Number of questions")
    ax.set_title("Answer Consistency Score Distribution by Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(charts_dir, "chart1_acs_distribution.png"), dpi=150)
    plt.close(fig)

    # --- Chart 2: RAS distribution by model (overlapping histogram) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, model in enumerate(EXPERIMENT_MODELS):
        scores = [q["consistency"]["ras"][model] for q in per_question
                  if q["consistency"]["ras"][model] is not None]
        ax.hist(scores, bins=20, range=(0, 1), alpha=0.6, label=model_names[i], color=colors[i])
    ax.set_xlabel("RAS score")
    ax.set_ylabel("Number of questions")
    ax.set_title("Reasoning Alignment Score Distribution by Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(charts_dir, "chart2_ras_distribution.png"), dpi=150)
    plt.close(fig)

    # --- Chart 3: framing flip rates by transition and model ---
    transitions = [k for k, _, _ in FLIP_PAIRS]
    transition_labels = ["absolute->relative", "relative->ratio", "absolute->ratio"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(transitions))
    for i, model in enumerate(EXPERIMENT_MODELS):
        counts = [
            sum(1 for q in per_question if q["consistency"]["flips"][model][t])
            for t in transitions
        ]
        ax.bar(x + i * width, counts, width, label=model_names[i], color=colors[i])
    ax.set_xticks(x + width)
    ax.set_xticklabels(transition_labels)
    ax.set_xlabel("Framing transition")
    ax.set_ylabel("Flip count")
    ax.set_title("Answer Flip Rates by Framing Transition and Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(charts_dir, "chart3_flip_rates.png"), dpi=150)
    plt.close(fig)

    # --- Chart 4: ACS vs RAS scatter ---
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, model in enumerate(EXPERIMENT_MODELS):
        xs, ys = [], []
        for q in per_question:
            acs = q["consistency"]["acs"][model]
            ras = q["consistency"]["ras"][model]
            if ras is not None:
                xs.append(acs)
                ys.append(ras)
        ax.scatter(xs, ys, alpha=0.5, label=model_names[i], color=colors[i], s=25)
    ax.set_xlabel("ACS score")
    ax.set_ylabel("RAS score")
    ax.set_title("Answer Consistency vs Reasoning Alignment per Question")
    ax.axhline(0.70, color="gray", linestyle="--", linewidth=0.8)
    ax.text(0.02, 0.02, "Bottom-right quadrant (high ACS, low RAS): answer stable,\n"
                         "reasoning drifted -- especially interesting cases.",
            transform=ax.transAxes, fontsize=8, color="gray", va="bottom")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(charts_dir, "chart4_acs_vs_ras_scatter.png"), dpi=150)
    plt.close(fig)

    print(f"Wrote 4 charts to {charts_dir}/")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def get_args():
    parser = argparse.ArgumentParser(description="FinQA + TAT-QA numeric-framing thesis validation")
    parser.add_argument("--data_path", help="Folder containing the FinQA JSON files")
    parser.add_argument("--tatqa_path", help="Folder containing the TAT-QA dataset_raw JSON files (optional)")
    parser.add_argument("--num_finqa", type=int, default=NUM_FINQA_QUESTIONS,
                         help=f"Number of FinQA questions to use (default: {NUM_FINQA_QUESTIONS})")
    parser.add_argument("--num_tatqa", type=int, default=NUM_TATQA_QUESTIONS,
                         help=f"Number of TAT-QA questions to use (default: {NUM_TATQA_QUESTIONS})")
    parser.add_argument("--out_dir", default=".",
                         help="Directory to write outputs (checkpoint, CSVs, summary, charts) into. "
                              "Useful for keeping a small validation run separate from the full thesis run.")
    parser.add_argument(
        "--validate_tatqa_context",
        action="store_true",
        default=False,
        help=(
            "Run context-fix diagnostic on first 20 TAT-QA questions and exit. "
            "Shows old vs new coverage of gold paragraphs. "
            "Use this to verify the fix before running the full experiment."
        ),
    )
    args = parser.parse_args()

    data_path = args.data_path
    if not data_path:
        data_path = input("Enter the folder path containing the FinQA JSON files: ").strip()
    data_path = data_path.strip('"').strip()

    tatqa_path = args.tatqa_path
    if tatqa_path:
        tatqa_path = tatqa_path.strip('"').strip()

    return (data_path, tatqa_path, args.num_finqa, args.num_tatqa, args.out_dir,
            args.validate_tatqa_context)


def _build_question_pool(data_path, tatqa_path, client, completed_ids=frozenset(),
                          num_finqa=NUM_FINQA_QUESTIONS, num_tatqa=NUM_TATQA_QUESTIONS):
    """
    Load raw entries from both datasets, generate variants, return unified
    question list. Entries whose id is already in completed_ids (i.e. already
    finished in a resumed checkpoint) are skipped entirely — no variant
    generation call is made for them, since Phase 2 will pull them straight
    from the checkpoint instead.
    """
    pool = []

    print("\n========== PHASE 1: DATA LOADING & VARIANT GENERATION ==========\n")

    finqa_entries = load_finqa(data_path, n=num_finqa)
    n_skipped = sum(1 for e in finqa_entries if e["id"] in completed_ids)
    if n_skipped:
        print(f"  Skipping variant generation for {n_skipped} already-checkpointed FinQA questions.")
    for entry in tqdm(finqa_entries, desc="Phase 1 - Generating variants (FinQA)"):
        if entry["id"] in completed_ids:
            continue
        label = _short_label_finqa(entry)
        variants = generate_variants(entry, client, dataset="finqa")
        if variants is None:
            print(f"  [skipped {entry['id']} — variant generation failed]")
            continue
        context = build_context(entry)
        pool.append({
            "id": entry["id"],
            "dataset_source": "finqa",
            "label": label,
            "context": context,
            "variants": {k: variants[k] for k in FRAMINGS},
            "ground_truth": variants["ground_truth"],
        })
        time.sleep(CALL_SLEEP_SECONDS)

    if tatqa_path:
        try:
            tatqa_entries = load_tatqa(tatqa_path, n=num_tatqa)
        except FileNotFoundError as exc:
            print(f"WARNING: {exc}\nProceeding with FinQA only.")
            tatqa_entries = []
    else:
        print(f"WARNING: --tatqa_path not provided — proceeding with FinQA only ({num_finqa} questions).")
        tatqa_entries = []

    n_skipped = sum(1 for e in tatqa_entries if e["id"] in completed_ids)
    if n_skipped:
        print(f"  Skipping variant generation for {n_skipped} already-checkpointed TAT-QA questions.")
    for entry in tqdm(tatqa_entries, desc="Phase 1 - Generating variants (TAT-QA)"):
        if entry["id"] in completed_ids:
            continue
        label = _tatqa_label(entry)
        variants = generate_variants(entry, client, dataset="tatqa")
        if variants is None:
            print(f"  [skipped {entry['id']} — variant generation failed]")
            continue
        context = build_context_tatqa(entry)
        pool.append({
            "id": entry["id"],
            "dataset_source": "tatqa",
            "label": label,
            "context": context,
            "variants": {k: variants[k] for k in FRAMINGS},
            "ground_truth": variants["ground_truth"],
        })
        time.sleep(CALL_SLEEP_SECONDS)

    return pool, tatqa_path


def main():
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENROUTER_API_KEY is not set (use a .env file or env var).")

    data_path, tatqa_path, num_finqa, num_tatqa, out_dir, validate_tatqa_context = get_args()

    # Resolve to absolute paths before any chdir, and before creating the client.
    data_path = os.path.abspath(data_path)
    if tatqa_path:
        tatqa_path = os.path.abspath(tatqa_path)

    # ---------------- TAT-QA context diagnostic (no API calls, exits after) ----------------
    if validate_tatqa_context:
        print("\n========== TAT-QA CONTEXT DIAGNOSTIC ==========\n")
        if not tatqa_path:
            sys.exit("ERROR: --tatqa_path is required with --validate_tatqa_context.")
        try:
            tatqa_entries_diag = load_tatqa(tatqa_path, n=20)
        except FileNotFoundError as exc:
            sys.exit(f"ERROR: {exc}")

        old_covers = 0
        new_covers = 0
        total = len(tatqa_entries_diag)

        for entry in tatqa_entries_diag:
            d = diagnose_tatqa_context(entry)
            old_ok = "OK" if d["old_covers_gold"] else "MISS"
            new_ok = "OK" if d["new_covers_gold"] else "MISS"
            if d["old_covers_gold"]:
                old_covers += 1
            if d["new_covers_gold"]:
                new_covers += 1
            print(
                f"  Q: {d['question']}\n"
                f"    gold para orders needed : {d['rel_para_orders']}\n"
                f"    old approach covered    : {d['old_approach_orders']} [{old_ok}]\n"
                f"    new approach covered    : {d['new_approach_orders']} [{new_ok}]\n"
                f"    gold table rows         : {d['rel_table_rows']} "
                f"(of {d['total_table_rows']} total)\n"
            )

        print(f"\nSUMMARY: old approach covered gold in {old_covers}/{total} questions")
        print(f"         new approach covers  gold in {new_covers}/{total} questions")
        print(
            "\nIf new_covers >> old_covers, the fix is working.\n"
            "Proceed to the full run if new_covers >= 18/20 (90%).\n"
        )
        sys.exit(0)

    if out_dir and out_dir != ".":
        # Auto-version: if out_dir already holds a COMPLETED prior run (results
        # written, no in-progress checkpoint), don't silently overwrite it —
        # find the next free "<out_dir>_vN" instead. A checkpoint.json present
        # means the run is mid-flight and resumable, so that case reuses out_dir
        # as-is (handled below via load_checkpoint()).
        has_prior_results = os.path.exists(os.path.join(out_dir, RESULTS_CSV)) or \
            os.path.exists(os.path.join(out_dir, SUMMARY_TXT))
        has_checkpoint = os.path.exists(os.path.join(out_dir, CHECKPOINT_PATH))
        if has_prior_results and not has_checkpoint:
            base_out_dir = out_dir
            version = 2
            while os.path.exists(f"{base_out_dir}_v{version}"):
                version += 1
            out_dir = f"{base_out_dir}_v{version}"
            print(f"NOTE: '{base_out_dir}' already has completed results — "
                  f"writing this run to '{out_dir}' instead so nothing is overwritten.")

        os.makedirs(out_dir, exist_ok=True)
        os.chdir(out_dir)
        print(f"Writing outputs to: {os.path.abspath('.')}")

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

    start_time = time.time()
    run_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("Loading sentence transformer for RAS computation...")
    from sentence_transformers import SentenceTransformer
    ras_model = SentenceTransformer(RAS_MODEL_NAME)

    # ---------------- Checkpoint / resume ----------------
    per_question = load_checkpoint()
    completed_ids = {q["data"]["id"] for q in per_question}
    if per_question:
        print(f"Resuming — {len(per_question)} questions already completed, will be skipped.\n")

    # ---------------- Phase 1: load + generate variants ----------------
    question_pool, tatqa_path_used = _build_question_pool(
        data_path, tatqa_path, client, completed_ids, num_finqa=num_finqa, num_tatqa=num_tatqa
    )

    if not question_pool and not per_question:
        sys.exit("ERROR: no usable questions after variant generation. Aborting.")

    # Checkpointed questions skip Phase 1, so take their variants from the checkpoint.
    save_variants([q["data"] for q in per_question] + question_pool)

    remaining = question_pool  # already excludes completed_ids (skipped during Phase 1)
    print(f"\nGenerated {len(question_pool)} new question variants "
          f"({len(remaining)} remaining to run, {len(completed_ids)} already checkpointed).")
    print("Review above and press ENTER to start experiment, or Ctrl+C to abort.")
    try:
        input()
    except KeyboardInterrupt:
        sys.exit("\nAborted by user.")

    # ---------------- Phase 2: main experiment ----------------
    print("\n========== PHASE 2: MAIN EXPERIMENT ==========\n")

    for idx, qdata in enumerate(tqdm(remaining, desc="Phase 2 - Running experiment"), start=1):
        print(f"\nQ{idx}/{len(remaining)} | {qdata['label']} ({qdata['id']}) [{qdata['dataset_source'].upper()}]")
        results = run_question(qdata, client, ras_model)
        consistency = compute_consistency(results, ras_model)

        per_question.append({"data": qdata, "results": results, "consistency": consistency})
        save_checkpoint(per_question)

    # ---------------- Flatten to CSV rows ----------------
    rows = []
    for q in per_question:
        qdata = q["data"]
        results = q["results"]
        consistency = q["consistency"]
        for model in EXPERIMENT_MODELS:
            flips = consistency["flips"][model]
            for framing in FRAMINGS:
                res = results[model][framing]
                gt_match = "YES" if res["answer"] == qdata["ground_truth"] else "NO"
                rows.append({
                    "question_id": qdata["id"],
                    "dataset_source": qdata["dataset_source"],
                    "question_label": qdata["label"],
                    "framing_type": framing,
                    "model": model,
                    "answer": res["answer"],
                    "reasoning": res["reasoning"],
                    "acs_score": consistency["acs"][model],
                    "ras_score": consistency["ras"][model],
                    "cma_score": consistency["cma"][framing],
                    "ground_truth_match": gt_match,
                    "absolute_to_relative_flip": flips["absolute_to_relative_flip"],
                    "relative_to_ratio_flip": flips["relative_to_ratio_flip"],
                    "absolute_to_ratio_flip": flips["absolute_to_ratio_flip"],
                })

    # ---------------- Output ----------------
    print("\n========== RESULTS ==========\n")
    write_csv(rows)
    write_analysis_csv(per_question)

    runtime_seconds = time.time() - start_time
    runtime_str = time.strftime("%H:%M:%S", time.gmtime(runtime_seconds))
    meta = {
        "date": run_date,
        "finqa_source": os.path.join(data_path, "finqa_train_raw.json"),
        "tatqa_source": tatqa_path_used or "not provided",
        "runtime": runtime_str,
    }

    summary = build_summary(per_question, rows, meta)
    write_summary(summary)
    print("\n" + summary)

    findings = build_findings(per_question, rows)
    write_findings(findings)

    generate_charts(per_question, rows)

    delete_checkpoint()
    print(f"\nDone. Total runtime: {runtime_str}")


if __name__ == "__main__":
    main()
