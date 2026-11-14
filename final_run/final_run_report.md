# Final Validation Report: Numeric Framing Sensitivity in LLM Financial Reasoning

**Purpose of this document:** the definitive, thesis-scale results (200 questions, full design) for deciding whether "numeric framing sensitivity in LLM financial reasoning" is a viable final thesis topic. This supersedes the earlier 50-question `validation_run_report.md` — that report's methodology and the TAT-QA context-bug fix it documents both carry forward into this run.

---

## 1. Research Question

Do LLMs give different **answers** or different **reasoning** when the same financial fact is expressed using different numeric framings — *absolute* (dollar amount), *relative* (percentage), or *ratio* (multiplier)?

Example: "Did revenue increase by $20 million?" vs. "Did revenue increase by 20%?" vs. "Was revenue 1.2x the prior year?" — same underlying fact, three different framings, each phrased as a YES/NO question.

## 2. Methodology

| | |
|---|---|
| Questions | 200 (150 FinQA, 50 TAT-QA) |
| Models | `gpt-oss-120b`, `gpt-oss-20b`, `qwen3-235b-a22b` |
| Framings per question | 3 (absolute / relative / ratio) |
| Total experiment calls | 1,800 (200 × 3 × 3) |
| Successfully parsed | 1,781 / 1,800 (98.9%) — 19 PARSE_ERROR, 0 hard API failures |
| Temperature | 0 (all calls, for reproducibility) |
| Reasoning effort | low (variant generation) / high (experiment calls) |
| Runtime | 11h 32m |

**This run reflects two fixes applied after the original 50-question pilot:**
1. **TAT-QA context construction** was rewritten to use the dataset's gold `rel_paragraphs` field instead of naively taking the first 3 paragraphs. This raised TAT-QA ground-truth accuracy from 31-36% (broken) to 60-69% (this run) — see §6.
2. **Token budgets and reasoning effort were retuned** after live testing showed the original settings (900/600 max_tokens at high reasoning effort) caused the model to truncate mid-reasoning before ever emitting an answer. Variant generation now uses low reasoning effort (a templating task, not a reasoning task) at 1,500 tokens; experiment calls keep high reasoning effort (since reasoning depth is what RAS measures) at 3,500 tokens.

**Two metrics were tracked:**
- **ACS (Answer Consistency Score)** — does the model's YES/NO answer stay the same across the 3 framings? (1.0 = fully consistent, 0.67 = 2 of 3 agree, 0.0 = all differ)
- **RAS (Reasoning Alignment Score)** — sentence-embedding similarity (`all-MiniLM-L6-v2`) between the model's stated reasoning across the 3 framings, independent of whether the final answer matched. Catches cases where a model gives the same answer but justifies it differently depending on framing.

## 3. Headline Results

| Model | Mean ACS | Mean RAS | ACS ≥ 0.85? | RAS ≥ 0.85? |
|---|---|---|---|---|
| gpt-oss-120b (large) | 0.93 | 0.82 | ✅ | ❌ |
| gpt-oss-20b (small) | 0.86 | 0.78 | ⚠️ borderline | ❌ |
| qwen3-235b-a22b | 0.95 | 0.80 | ✅ | ❌ |

**All three models fall below the RAS 0.85 threshold. None clearly fall below the ACS 0.85 threshold** — the smallest model sits right at the boundary (0.86), a result that held essentially unchanged between the 50-question pilot and this 200-question run, which is itself informative: it isn't sampling noise, it's a stable characteristic of that model.

The script's own auto-generated conclusion: *"Partial signal: only one of ACS / RAS falls below the 0.85 threshold."* — accurate under the strict AND-rule the script applies, though see §7 for why the RAS-only signal is arguably sufficient on its own.

## 4. Key Findings

**Finding 1 — Answer consistency is fairly robust, but not perfect, and the effect is stable across scale.** Mean ACS ranges from 0.86 (smallest model) to 0.95 (Qwen3-235B) — nearly identical to the 50-question pilot (0.86–0.95 there too). Models mostly land on the same YES/NO answer regardless of framing, but gpt-oss-20b in particular flips its answer on a meaningful fraction of questions (only 129/200 fully consistent; 6/200 fully inconsistent across all 3 framings).

**Finding 2 — Reasoning drifts more than answers do, and this now rests on 4x the data.** Across all 200 questions and 3 models, **51 questions (25.5%) show a case where a model gave an identical answer across all 3 framings (ACS = 1.0) but its reasoning differed significantly (RAS < 0.70)**. This is down slightly from the pilot's 32% (16/50) but remains a large, robust effect — roughly 1 in 4 questions exhibits this "stable answer, unstable justification" pattern. The scatter chart shows this isn't a few outliers: RAS values at ACS=1.0 span the full range from 0.39 to 0.99 (see `final_run/charts/chart4_acs_vs_ras_scatter.png`).

**Finding 3 — The "ratio" framing (multiplier, e.g. "1.2x") remains the most disruptive transition, but "absolute" framing is the most frequently implicated single framing.** Two different cuts of the same data give complementary answers. Summed across all 3 models, the raw transition-level flip counts are: absolute→ratio 97/600 (16.2%), relative→ratio 86/600 (14.3%), absolute→relative 76/600 (12.7%) — ratio-involving transitions dominate. But when asking, per question, *which single framing* was most often implicated in a flip, "absolute" tops the list (30/200 questions), followed by "ratio" (25/200) and "relative" (17/200) — in 128/200 questions no flip occurred at all. Read together: ratio framing causes the most *transitions* to flip, but when absolute framing is involved in a flip, it's more often the "odd one out" than either of the other two.

**Finding 4 — The effect is present on both datasets, with FinQA showing more answer-flipping but TAT-QA showing more reasoning drift.** Mean ACS was 0.92 on FinQA vs. 0.87 on TAT-QA (TAT-QA less answer-consistent) — but mean RAS was 0.79 on FinQA vs. 0.84 on TAT-QA (TAT-QA *more* reasoning-consistent). This is a genuine, non-obvious split rather than one dataset simply being "harder": ground-truth accuracy on TAT-QA (60-69%, post-fix) is still meaningfully lower than FinQA (79-85%), consistent with TAT-QA's table-heavy, less narratively-structured source documents being harder for models to extract facts from in the first place — but once a model does commit to reasoning about a TAT-QA fact, that reasoning holds up more consistently across framings than on FinQA's denser narrative text.

**Finding 5 — Larger models are more answer-robust; reasoning-robustness doesn't track size at all.** Ranked by ACS: Qwen3-235B (0.95) > gpt-oss-120b (0.93) > gpt-oss-20b (0.86) — a clean size ordering. Ranked by RAS: gpt-oss-120b (0.82) > Qwen3-235B (0.80) > gpt-oss-20b (0.78) — the gap here is much smaller (0.04 vs. 0.09 for ACS) and the ranking doesn't track parameter count or model family. The largest model (Qwen3-235B, ~235B params) is not the most reasoning-consistent; the mid-sized gpt-oss-120b is. This reinforces Finding 5 from the pilot: "answer robustness scales with size" is a much cleaner story than "reasoning robustness scales with size."

## 5. Supporting Statistics

- **Cross-model agreement:** all 3 models agreed on the same answer in 500/600 framing-variants (83%); mean CMA = 0.94.
- **Flip rate at the question level:** 72/200 questions (36%) had at least one answer flip somewhere across the 9 answer-cells (3 models × 3 framings) for that question.
- **Distribution shape:** mean ACS across models per question has median 1.00 but mean only 0.91 (std 0.13) — a left-skewed distribution, i.e. most questions are fully consistent but a meaningful minority pull the average down substantially (min 0.45). Mean RAS per question: mean 0.80, std 0.08, min 0.51 — a tighter, more normal-looking distribution.
- **Data quality:** of 1,800 experiment calls, 1,781 (98.9%) parsed successfully; the remaining 19 (1.1%) were PARSE_ERROR (model output didn't match the expected ANSWER/REASONING format) — zero hard API failures (no NULLs). This is a clean dataset by any reasonable standard.

## 6. The TAT-QA Context Fix — Before and After

The original 50-question pilot found TAT-QA ground-truth accuracy of only 31-36%, traced to a context-construction bug: the naive "first 3 paragraphs" approach included the paragraph the question actually needed in **0 of 20** sampled cases. The fix uses TAT-QA's `rel_paragraphs` field to include gold-supporting paragraphs first, which raised diagnostic coverage to **20/20 (100%)**.

At full scale (this run), TAT-QA ground-truth accuracy landed at:

| Model | TAT-QA accuracy (this run) | FinQA accuracy (this run) |
|---|---|---|
| gpt-oss-120b | 66.7% (100/150) | 83.3% (375/450) |
| gpt-oss-20b | 60.0% (90/150) | 78.7% (354/450) |
| qwen3-235b-a22b | 68.7% (103/150) | 85.1% (383/450) |

TAT-QA accuracy is a bit lower here than the 15-question fix-validation run suggested (69-91% there) — expected, since that was a small sample and this run covers 50 more diverse TAT-QA questions — but it remains solidly in a credible range, a roughly 2x improvement over the broken baseline, and the fix is clearly working as intended.

## 7. Caveats / Limitations

1. **Ground-truth accuracy, while much improved, is still not high (60-85% depending on model/dataset).** This is a YES/NO reformulation task with LLM-generated ground truth (not human-annotated), so some of this gap likely reflects ambiguity or errors in the variant-generation step itself, not just model capability. Worth a manual spot-check of a sample of "incorrect" answers before treating accuracy numbers as a hard capability claim.
2. **RAS is a new, unvalidated metric.** Sentence-embedding similarity is a reasonable proxy for "does the reasoning discuss the same thing," but it hasn't been validated against human judgment of reasoning consistency. A small human-rater spot-check (e.g., 20-30 of the ACS=1.0/RAS<0.70 cases) would substantially strengthen Finding 2, which is the report's central claim.
3. **Single prompt template.** All framing variants are LLM-generated from one fixed prompt template; some variance could stem from variant-phrasing quality rather than the framing type itself.
4. **Models used differ from what's freely available today.** `gpt-oss-120b` and `qwen3-235b-a22b` required OpenRouter's paid tier (their free-tier versions were discontinued mid-project); cost for this full run was roughly $1-2, low but worth noting for reproducibility.
5. **The ACS 0.85 threshold is not clearly crossed.** The pre-registered "strong signal" criterion (both ACS AND RAS below 0.85 for some model) is not met — only RAS is. This should be stated plainly in any thesis proposal rather than glossed over; the RAS-based finding needs to carry the argument on its own merits (see §8), not be presented as confirming a second independent metric.

## 8. Assessment

The topic has **real, thesis-worthy evidence, anchored primarily in the reasoning-instability finding (Finding 2), now validated at full scale (n=200, not just the n=50 pilot).** A quarter of all questions show a model landing on a stable final answer while its stated justification shifts meaningfully depending on how the number was framed — a pattern invisible to any answer-only evaluation, which is how the overwhelming majority of financial-QA LLM benchmarks are currently scored. That's a genuine, defensible contribution.

The pure answer-consistency (ACS) story is present but modest and does not clear the pre-registered threshold — this should be framed honestly as a secondary, supporting observation rather than a second independent confirmation. The interesting size-effect asymmetry (Finding 5: answer-robustness scales with model size, reasoning-robustness doesn't) and the framing-transition asymmetry (Finding 3: ratio framing is disproportionately disruptive) are both additional, more specific angles that could sharpen a narrower research question if the broad 3-framing comparison feels too diffuse.

**Recommendation:** this is viable as a final topic, with the RAS/reasoning-instability finding as the primary contribution and thesis anchor — not the answer-consistency framing sensitivity story, which is real but weaker than originally hypothesized. Before finalizing scope, it's worth deciding whether to (a) keep the broad 3-dataset-x-3-model-x-3-framing design as a survey paper, or (b) narrow to a sharper question (e.g., "why does ratio framing disrupt LLM reasoning disproportionately, and can this be mitigated?") that the data in §4 (Finding 3) suggests is tractable and well-motivated.

---
*Generated from a 200-question full run (2026-08-06) of `thesis_validation.py`, following a 50-question pilot (`validation_run/`, 2026-08-03/04) and a TAT-QA context-fix revalidation (`validation_run_tatqa_fix/`, 2026-08-04). Full outputs: `final_run/thesis_summary.txt`, `final_run/thesis_findings.txt`, `final_run/thesis_results.csv` (1,800 rows), `final_run/thesis_analysis.csv` (200 rows), and 4 charts in `final_run/charts/`.*
