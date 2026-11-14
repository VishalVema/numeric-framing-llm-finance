# Pre-registration — Likert graded-agreement experiment

**Written:** 2026-10-26 21:33 IST, before any variant was built and before any API call.
**Requested by:** supervisor, 26 Oct 2026 (graded agreement instead of YES/NO).
**Freeze rule:** this file is hashed (SHA-256) into `prereg_likert.lock.json` when written and again after every dated
amendment. The project folder is not a git repository, so the hash plus timestamp is the record. Amendments are allowed only
**before the full run starts**; they are appended in §15, dated, and never rewrite earlier sections. The runner writes
the hash of this file into `full/run_config.json` when the full run starts, and `lk_analyze.py` refuses to report if the
hash has changed since then.

---

## 1. Question

Does the numeric framing (absolute amount, relative %, ratio ×) of one correct financial statement change how strongly
the three models agree with it, on a 1–5 scale? A graded rating can show differences that YES/NO hides: two "YES"
answers may be a 5 and a 4.

## 2. Questions used (deviation D1 from the brief)

The brief asked for all 145 EQUIVALENT questions under classification v2. The figures are built **by code** from the
dataset's own program or derivation. Code can identify which value is earlier and which is later (the base of the
change) only when the program divides by one of its operands. So the set is the v2 EQUIVALENT questions that pass the
**robustness-run eligibility rules** (`analysis/robustness/rb_common.py`, unchanged, hash below):

1. the program or derivation has one of the forms F1–F4 (`rb_common.parse_truth`): base = the divisor = the earlier value;
2. the recomputed relative change reproduces the dataset answer (`answer_reproduced`);
3. both values are positive and different;
4. the FALSE figure is possible (a 20% larger fall must not pass −100%).

Result, counted 26 Oct before anything was built: **86 questions (80 FinQA, 6 TAT-QA)**. 59 are excluded:
- 56: form not recognised (plain subtraction or division with no base);
- 1: a value is not positive;
- 1: answer not reproduced;
- 1: FALSE figure impossible.

The list is saved as `eligible_likert.csv`. Representativeness: `lk_build_variants.py` writes `representativeness.txt`,
the main-run all-agree share (complete triplets) and mean RAS (raw) per model on the 86 against the 145, with bootstrap CIs.

## 3. Conditions and figures

`truth_values(old, new)`: abs_change = new − old, rel_pct = (new − old)/old × 100, ratio = new/old.

| | Absolute | Relative | Ratio |
|---|---|---|---|
| TRUE  | \|abs_change\| at the data's own decimals (max of the two values' decimals) | \|rel_pct\| at 1 dp | ratio at 2 dp |
| FALSE | `rb_common.false_figures`: the change made 20% larger, same direction | same | same |

Rounding is round half up. The precision rule is robustness condition C: 1 dp for percentages, 2 dp for ratios.
**No hedge words** (none of `analysis/robustness/hedge_words.txt`, e.g. "about", "approximately") appear in any statement.

FALSE figure (robustness condition D code, unchanged): abs′ = 1.2·|Δ|, rel′ = 1.2·|rel|, ratio′ = 1 + 1.2·(ratio − 1).
It is stated at the precision above. **Decimals are added until** the stated figure's change lies within 1.2 ± 0.02 times
the true change and differs from the true figure. So "20% away" means 20% ± 2% after rounding (deviation D4). As counted
26 Oct, this adds decimals to the FALSE ratio for 34/86 questions and to the FALSE relative figure for 4/86. Those FALSE
figures are therefore **more precise** than their TRUE counterparts (limitation L1).

## 4. Exact prompt texts

**System prompt** (deviation D2): the main-run `SYSTEM_PROMPT`, with only the output-format line changed. The main-run
line demands `ANSWER: YES or NO`, which cannot carry a rating.

```
Reasoning: high

You are a financial analyst assistant. When given a financial question with context, you must:
1. Provide your rating first on a single line formatted as: RATING: <1-5> (1 Strongly disagree, 2 Disagree, 3 Neutral, 4 Agree, 5 Strongly agree)
2. Then provide your reasoning in 2-3 sentences explaining WHY, formatted as: REASONING: <your explanation>

Be precise and consistent. Base your answer only on the information provided in the context.
```

**User message** (deviation D3: a fixed code template, not template A, which is an LLM generation prompt):

```
Context:
<context, built exactly as in the main run: build_context / build_context_tatqa>

Question (for reference only, identifies which value is meant): <original dataset question, whitespace-stripped>

Statement: <statement>

How strongly do you agree that the statement is accurate, based on the context?
1 Strongly disagree, 2 Disagree, 3 Neutral, 4 Agree, 5 Strongly agree
```

**Statement** (`<P>` = period phrase; `<dir>` = "increased" if new > old, else "decreased"):
- absolute: `<P>this value <dir> by <A> (in the units used in the context).`
- relative: `<P>this value <dir> by <R>%.`
- ratio: `<P>the later value was <X> times the earlier value.`

Period phrase `<P>`:
- If the question contains exactly two distinct four-digit years (1900–2099), `<P>` = "Between <earlier year> and
  <later year>, ". The earlier year is assumed to hold the base value (limitation L3).
- Otherwise `<P>` = "Between the earlier and the later period referred to in the question, ". As counted 26 Oct, this
  applies to 15/86 questions.

Within a question, the period phrase is identical across framings and conditions, so it cannot create a framing difference.

## 5. Models and call settings

- `openai/gpt-oss-120b`.
- `openai/gpt-oss-20b`: the paid endpoint; the main run used `:free`, which no longer exists.
- `qwen/qwen3-235b-a22b-thinking-2507`: a **labelled substitute** for the deprecated `qwen/qwen3-235b-a22b`; disclose it.

Settings, as the main run's `query_llm`: OpenRouter, temperature 0, `reasoning.effort = high`, max_tokens 3500, one
system and one user message. One worker thread per model, with a 3 s pause between calls (`CALL_SLEEP_SECONDS`).

Total: 86 questions × 2 conditions × 3 framings × 3 models = **1,548 calls** (deviation D6: the brief's 2,610 assumed 145).

## 6. Parsing, retries and logging

- Rating = the first match of `RATING:\s*\**\s*([1-5])\b` (case-insensitive).
- Reasoning = the text after `REASONING:` (as the main run's parser).
- No rating found → `PARSE_ERROR`. It is **retried once immediately with the same prompt**; both attempts are logged; the
  call's final status is the retry's.
- An API error (`NULL`, after `query_llm`'s own rate-limit retry) is logged and retried when the run is resumed.
- Nothing is dropped. Every attempt is one line in `full/calls.jsonl` (the checkpoint) and one row in
  `full/likert_results.csv` (append-only). Each record holds the raw response, the parsed rating, the reasoning,
  `usage` (tokens and cost) and the provider that served it.
- Neither file is ever deleted or rewritten, and neither is `variants.csv`.
- Resume: a call whose final status is a rating or PARSE_ERROR is done; a NULL is retried.

## 7. Variant construction and verification (before any API call)

`lk_build_variants.py` builds all 86 × 2 × 3 = 516 statements by code and writes `variants.csv`: ids, true values,
stated figure, decimals, statement, the full user message and its SHA-256. It verifies every row; if **any** check
fails, it writes `variants_FAILED.csv` instead, and nothing can run.

- **V1 (TRUE):** |stated − true| ≤ 0.5·10^−d (+1e−9), where true = |abs_change|, |rel_pct| or ratio.
- **V2 (FALSE):**
  - the builder recomputes the intended figure itself (1.2 × the true change) and it equals `false_figures`' unrounded
    figure (relative difference ≤ 1e−9);
  - stated = that figure rounded half up at d decimals;
  - stated change / true change ∈ [1.18, 1.22];
  - stated ≠ the TRUE figure at the same decimals.
- **V3:** the direction word matches the sign of new − old. For the ratio, stated > 1 if and only if new > old.
- **V4 (independent re-read):** `rb_common.check_claim(framing, statement, truth)` extracts the same figure and returns
  claim_correct TRUE for TRUE rows and FALSE for FALSE rows.
- **V5:** no hedge word in the statement.
- **V6:** 516 rows, unique (question, condition, framing).

The SHA-256 of `variants.csv` is recorded in §15 before the pilot. The runner refuses to start if the file no longer has
that hash, and it reads every prompt from `variants.csv`.

## 8. Pilot (NOT DATA)

- 5 questions: 4 FinQA + 1 TAT-QA, drawn from the sorted eligible ids with `numpy.random.default_rng(20261026)`.
- 5 × 2 × 3 × 3 = 90 calls, written to `analysis/likert/pilot/` (with `NOT_DATA.txt`).
- Report: parse rate (first attempt and after retry), rating distribution by model × condition × framing, cost.
- **STOP and show the author before the full run.** The full run repeats these questions; pilot calls are never used as data.

## 9. Full run

`lk_run.py --stage full --approved --budget <USD>`. Cost guard: the per-call `usage.cost` is summed (including calls
from earlier resumed sessions); once the sum passes the budget, no further call is made and the run stops cleanly.
Re-running the same command resumes. The budget is fixed in §15 after the pilot.

## 10. Primary analysis — TRUE condition, per model, complete triplets

A complete triplet = all three framings have a valid rating for that model and question. Analyses (a)–(c) run per model.

**(a) Parametric**
- Repeated-measures one-way ANOVA, rating ~ framing (3 levels), subjects = questions. F, df, p, with the
  Greenhouse–Geisser correction: ε from the sample covariance of the three framing columns, df × ε. Effect size:
  partial η² = SS_framing / (SS_framing + SS_error).
- Paired t-tests for abs–rel, rel–ratio and abs–ratio, two-sided, Bonferroni × 3 within the model.
  Effect size: Cohen's d_z = mean(d) / sd(d).
- If every difference in a pair is equal, the t-test is reported as not computable. If SS_error = 0, the same for the ANOVA.

**(b) Non-parametric**
- Friedman test (scipy, tie-corrected). Effect size: Kendall's W = χ²_F / (n(k − 1)).
- Wilcoxon signed-rank for the 3 pairs (scipy `zero_method="wilcox"`, two-sided, `method="auto"`), Bonferroni × 3.
  n of non-zero differences reported. Matched-pairs rank-biserial r = (T₊ − T₋) / (T₊ + T₋) over non-zero differences.
- No non-zero difference → not computable.

**(c) Equivalence**
- Paired TOST, margin ±0.25 rating points, α = 0.05 per pair (not Bonferroni-adjusted, as briefed).
- p_TOST = max of the two one-sided t-test p-values. "Equivalent" only if p_TOST < 0.05, i.e. the 90% t-interval of the
  mean difference lies inside (−0.25, 0.25).
- If every difference is equal, the interval is that single value: equivalent if and only if it lies strictly inside the margin.
- Reported for every pair as "equivalent" / "not shown equivalent". A non-significant (a)/(b) test is never described as
  equivalence.

**(d) Pooled across models (deviation D5)**
- R is not installed, so the brief's fallback is used: `statsmodels` `OrderedModel` (logit), rating ~ framing × model,
  treatment coding (reference: absolute, gpt-oss-120b), with cluster-robust standard errors clustered by question
  (`cov_type="cluster"`). No random intercept.
- Data: TRUE condition, every model's complete triplets.
- Reported: coefficients, SE, 95% CI; Wald tests with the cluster covariance for the framing main effect (2 df) and the
  framing × model interaction (4 df).
- If the fit does not converge, that is reported and no other model is substituted.

Also reported per model × framing: mean rating and the rating distribution (counts of 1–5). Per pair: mean difference.
Both with bootstrap CIs (§12).

## 11. Secondary analyses

- **S1. FALSE condition**, per model × framing:
  - share rated 1–2 and mean rating (bootstrap CIs);
  - tests (a)–(c) on FALSE complete triplets.
- **S2. TRUE vs FALSE separation**, per model × framing and per model pooled over framings:
  - mean(TRUE) − mean(FALSE) over questions with both ratings valid;
  - AUC = P(rating_TRUE > rating_FALSE) + ½ P(equal), over all TRUE × FALSE pairs in the cell;
  - bootstrap CIs, clustered by question.
- **S3. Collapse to YES/NO:** ≥ 4 → YES, ≤ 2 → NO, 3 → NEUTRAL (excluded and counted).
  - The Likert TRUE ratings are compared with the main-run answer (`final_run/thesis_results.csv`) for the same question,
    framing and model slot: 120b ↔ 120b; 20b `:free` ↔ 20b paid; qwen3-235b-a22b ↔ thinking-2507, a different checkpoint.
  - Reported: agreement % (Wilson CI) and Cohen's κ (bootstrap CI).
  - Caveat: the main run asked LLM-written questions (texts lost), not these statements.
- **S4. Same side, different strength**, within model × question, for each framing pair in complete triplets:
  - both ratings ≥ 4 (or both ≤ 2) but different, e.g. 5 vs 4;
  - reported as a share of all pairs and of same-side pairs (bootstrap CIs);
  - TRUE condition primary, FALSE reported too. YES/NO cannot detect these pairs.

## 12. Uncertainty and multiplicity

- Bootstrap: 10,000 draws, resampling questions with replacement (cluster by question), a fresh
  `numpy.random.default_rng(20261026)` per statistic, percentile 95% intervals.
- Bonferroni × 3 within each model for the pairwise tests only.
- **No adjustment across models, conditions or analyses**; this is stated in the report.
- The report also gives counts, parse errors (first attempt and final), NULLs, the summed cost and the providers.

## 13. Outputs

- `variants.csv`
- `eligible_likert.csv`
- `representativeness.txt`
- `pilot/` (NOT DATA)
- `full/calls.jsonl`
- `full/likert_results.csv`
- `likert_report.txt`
- `figs/fig_likert.png`: stacked bars of the rating distribution by framing and model, TRUE condition (FALSE as a second
  panel), greyscale with hatching, 300 dpi.

All under `analysis/likert/`. Nothing in `final_run/` is changed.

## 14. Limitations known in advance

- **L1.** FALSE figures sometimes carry extra decimals (§3), so precision differs between TRUE and FALSE for those rows,
  mostly the ratio. TRUE vs FALSE contrasts in the ratio framing are partly a precision contrast.
- **L2.** The TRUE ratio at 2 dp can hide a small change: 1 question's TRUE ratio is 1.00, while its relative statement
  gives a non-zero change. This is the exactness issue seen in robustness comparison 3, kept by design.
- **L3.** The base (divisor) is assumed to be the earlier period. Where the question has no two years, a generic period
  phrase is used.
- **L4.** Different models from the main run for 20b (paid endpoint) and Qwen (substitute). S3 compares against the
  main-run slot, not the identical model.
- **L5.** 86 of the 145 EQUIVALENT questions (D1); FinQA-heavy (6 TAT-QA).
- **L6.** No LLM wrote any statement, so the generator-as-subject issue of the main run does not arise. In exchange, the
  wording is uniform and less natural than the main run's.

## 15. Amendments (dated; appended only before the full run starts)

### Amendment 1 — 2026-10-26, after `lk_build_variants.py`, before any API call

**Variant build:** 86 questions (80 FinQA, 6 TAT-QA), 516 rows; checks V1–V6 passed on 516/516.

**Confirmed counts:**
- generic period phrase: 15 questions;
- TRUE ratio stated as 1.00: 1 (`ETR/2008/page_376.pdf-2`; true change −0.3%; it is also a pilot question);
- FALSE figures with extra decimals: relative 4, ratio 34, and **absolute 6**. §3 did not mention the absolute; this
  corrects it. The absolute rule is the same as for the other two framings: decimals are added until the change is
  within 1.2 ± 0.02.

**Pilot questions** (`pilot_ids.csv`): `LMT/2012/page_46.pdf-2`, `JKHY/2015/page_20.pdf-2`, `ETR/2008/page_376.pdf-2`,
`MRO/2012/page_39.pdf-3`, `6de8a59a-e05e-4ff0-9c45-da1e4ebfb463` (TAT-QA).

**Representativeness** (`representativeness.txt`): in the main run the 86 are *less* framing-stable than the 59
excluded questions. All-agree, 86 vs excluded 59:

| Model | 86 | Excluded 59 |
|---|---|---|
| gpt-oss-120b | 80.0% | 91.5% |
| gpt-oss-20b | 64.9% | 87.7% |
| Qwen | 87.2% | 91.5% |

Mean RAS is similar: 0.801 vs 0.827, 0.769 vs 0.775, 0.784 vs 0.805. The excluded questions are mostly plain subtractions
(an amount change). Results on the 86 may therefore show more framing sensitivity than the full 145 would.

**Frozen files** (SHA-256):

| File | SHA-256 |
|---|---|
| `variants.csv` | `1c0ae3bc7e61324c74dbc869a34124ce20f8b8b6308938a59524c2a94e29d82b` |
| `lk_common.py` | `e0db0e85ed111b0be664f0693432850e46cb3324485be5a87a871a431813c2af` |
| `lk_build_variants.py` | `14c32f4a89352da1c3d7776f4e1063b3a938369710f9d80b6cffc385b2a5a2a2` |
| `pilot_ids.csv` | `47c40007f9fc7be151ed233e7c57bee2e60beca84b3c0a4324c5d8d27e320a03` |
| `eligible_likert.csv` | `c930dc52bc3da5e45a5b15e82195f5d1343765d9b53b64c7b1b3c0551fe8fa0a` |
| `analysis/robustness/rb_common.py` | `967c1cdf9338493a5dc052d3060d515a2e21642f135850cd6917d96a1a5a60d7` (same as the robustness freeze) |
| `analysis/robustness/hedge_words.txt` | `493c1b2361c5cd7ceaf0828d209ef1ee6a4ff28e949437c47c8d6abd60988195` |

**Status:** example prompts shown to the author before the pilot, as requested.

### Amendment 2 — 2026-10-26, author's changes after seeing the examples, before any API call

The amendment-1 files are archived unchanged in `analysis/likert/archive/*_amend1_20261026_214458.*`. This amendment
replaces the parts of §2, §3, §4, §5, §7, §8 and §14 named below. Earlier text is kept for the record.

**1. Wording (§4).** "this value" becomes **"the amount being compared"**. The reference line becomes "Question (for
reference only, identifies the amount being compared): …".
- *Reason (author):* for percentage-change questions, "this value" can be read as the percentage itself, which would
  confound the absolute framing.
- The ratio statement had no "this value" and is unchanged: "… the later value was X times the earlier value."

**2. FALSE figures (§3).** These now use the **same precision as the TRUE figures**: 1 dp for %, 2 dp for ratios, and the
TRUE figure's decimals for absolute. This replaces `rb_common.false_figures` with `lk_common.false_figure`.
- Target: the change made 20% larger.
- Accepted: any figure at those decimals whose implied change is 1.15–1.25 × the true change and which differs from the
  TRUE figure. The rounded target is used when it qualifies; otherwise the qualifying figure closest to 1.20.
- If no figure qualifies, the TRUE figure is moved one unit in the last decimal place, towards a larger change. These
  rows are flagged `fallback` in `variants.csv`.
- The realised offset (implied change / true change) is in the `offset` column and is reported per framing.
- **Limitation L1 is removed.** *Reason (author):* extra decimals make false statements look more exact, which confounds
  TRUE vs FALSE with precision.
- §7 check V2 changes accordingly. Each FALSE figure is checked independently of `false_figure`:
  - same decimals as the TRUE figure;
  - differs from the TRUE figure;
  - offset in [1.15, 1.25], or, only where no figure at those decimals can qualify, exactly the one-unit fallback;
  - positive.

**3. Exclusion (§2).** `ETR/2008/page_376.pdf-2` is excluded: its 2-dp ratio reads 1.00 for a −0.3% change, so the ratio
and relative statements no longer state the same fact (L2 is resolved for this question).
- **n = 85 (79 FinQA, 6 TAT-QA); 85 × 2 × 3 × 3 = 1,530 calls.**
- Screen requested by the author: TRUE 2-dp ratios whose implied change differs from the true change by more than 50% of
  it. Apart from the excluded question, there are **none**. The largest is `GS/2013/page_47.pdf-2` (1.0154 → 1.02,
  +29.6%), then `ETR/2013/page_28.pdf-1` (+27.6%); all others are ≤ 15.3%. No other question is excluded.

**4. Pilot (§8).** The excluded question is replaced by one FinQA question, drawn with `default_rng(20261026)` from the
sorted eligible FinQA ids not in the amendment-1 draw: **`KIM/2010/page_103.pdf-2`**. The other four pilot questions are
unchanged.

**5. Representativeness.** Kept as recorded: `representativeness.txt` is the 86-question version and is not rebuilt. In the
report, the Likert results are compared with the main-run YES/NO results **on the same 85 questions** (S3, and the
all-agree share on those questions), not with the 145.

**Rebuild result:** 510 rows; checks V1–V6 passed 510/510. Generic period phrase: 15 questions. FALSE offsets:

| Framing | Min | Median | Max | One-unit fallback |
|---|---|---|---|---|
| absolute | 1.143 | 1.200 | 1.333 | 2 |
| relative | 1.187 | 1.200 | 1.233 | 0 |
| ratio | 1.120 | 1.201 | 1.944 | 16 |

All 18 fallback rows are small changes, where one unit of the last decimal is a large share of the change. Their offsets
run from 1.12 to 1.94, so the FALSE ratio is not uniformly "20% off". The analysis reports the FALSE results with and
without the 18 fallback rows (added secondary sensitivity).

**Frozen files** (SHA-256):

| File | SHA-256 |
|---|---|
| `variants.csv` | `f9055376735b8f7ea8f850992c7e9a5e5156074ddbfda4ebcba232f33b9fa287` |
| `lk_common.py` | `7e69508a72f705b3ff103364527a1c8a44e1f869500223fcfcebc2a2fdca12eb` |
| `lk_build_variants.py` | `8202c114996618d97f49ccb28818fe4eaef57b0c80fb3750a5f2fb22f5d69bf2` |
| `pilot_ids.csv` | `960695a31596d09c6ae40f3a83c85d558103251f59703f90daaeef8d0d3c229f` |
| `eligible_likert.csv` | `85542167cbf9d9af35b7920929ff3da2ad058f6b40a58f807aab40a6de3dee58` |
| `lk_run.py` | `9dda70a6056169e38936804e2c77aefd5fabeb2e7e7cc4134ad4996c1a22b62c` |
| `representativeness.txt` | `a061f584e67cc01f71dd0bfdd75cbd538e95b239392dab0ddcb24d811c2926ba` (86-question version, unchanged) |

### Amendment 3 — 2026-10-26, author's change while the pilot runs, before the full run

No change to `variants.csv`: all 510 statements stay in the run. This amendment changes **only which questions the
analyses use**. The pilot had started (14 of 90 attempts logged); pilot output is NOT DATA (§8), and nothing from it was
looked at before this was written.

**1. FALSE condition: primary set and sensitivity.**
- **Primary FALSE analyses** (S1, S2, and the FALSE part of S4) use only the questions whose three FALSE figures all lie in
  the 1.15–1.25 band. Every question with any one-unit-fallback row is excluded.
- 17 questions have a fallback row (16 ratio rows, 2 absolute rows; IPG/2017/page_49.pdf-2 has both):
  `6de8a59a-e05e-4ff0-9c45-da1e4ebfb463`, `ADI/2016/page_61.pdf-2`, `AON/2014/page_45.pdf-3`, `DRE/2008/page_29.pdf-3`,
  `ETR/2013/page_28.pdf-1`, `ETR/2016/page_396.pdf-4`, `FIS/2006/page_88.pdf-4`, `FIS/2016/page_64.pdf-3`,
  `FIS/2016/page_64.pdf-4`, `GS/2013/page_47.pdf-2`, `IPG/2017/page_49.pdf-2`, `JPM/2013/page_124.pdf-2`,
  `LMT/2016/page_52.pdf-3`, `LMT/2016/page_83.pdf-4`, `MA/2010/page_107.pdf-1`, `VNO/2010/page_173.pdf-1`,
  `ZBH/2008/page_84.pdf-2`.
- **Remaining for the primary FALSE analyses: 68 questions (63 FinQA, 5 TAT-QA).**
- The all-85 version becomes the **sensitivity** analysis. This replaces amendment 2's "with and without the 18 fallback
  rows".
- **TRUE vs FALSE separation (S2):**
  - primary = the 68 questions, for both conditions, so that TRUE and FALSE cover the same questions;
  - sensitivity = all 85.

**2. TRUE condition: exactness sensitivity.**
- The primary tests §10 (a)–(d) are reported twice:
  - on all 85 questions (primary, unchanged);
  - without the 3 questions whose 2-dp TRUE ratio misstates the change by more than 15% of it:
    - `GS/2013/page_47.pdf-2` (1.0154 → 1.02, +29.6%);
    - `ETR/2013/page_28.pdf-1` (1.0138 → 1.01, −27.6%);
    - `ADI/2016/page_61.pdf-2` (1.0260 → 1.03, +15.3%).
  - This leaves 82 questions.
- Also reported, as an exactness-effect illustration only (no test, n = 3): per model and framing, the mean TRUE rating
  of these 3 questions and their individual ratings.
- All 3 are also in the fallback set of item 1.

### Amendment 4 — 2026-10-26, after the first pilot, before any further API call

**Pilot finding (pilot = NOT DATA).** In 2 of the 5 pilot questions the TRUE statement was not true given the context,
and the models rightly rated it low:
- `JKHY/2015/page_20.pdf-2`: the gold program uses 2011 and 2012 values for a 2010 → 2011 question.
- `KIM/2010/page_103.pdf-2`: the program divides by the later year's value, so the direction is reversed.

The assumption in L3 (the divisor is the earlier period's value, and the gold operands are the question's periods)
therefore fails for some questions. A code screen decided 26 of the 85 and flagged 4.

**1. Year check: a model-assisted check (Claude Opus 5.5) with author verification.**
- Claude Opus 5.5 reads each of the 85 contexts in this Claude Code session; no API call is made. For each question it
  records whether:
  - (a) the two values the gold program uses are the values for the years or periods the question names;
  - (b) which value is earlier and which is later;
  - (c) the direction and size of the change match the TRUE statement.
- Output: `year_check.csv`, columns question_id, verdict (PASS / FAIL / UNCLEAR), earlier_value, earlier_period,
  later_value, later_period, reason.
- **FAIL and UNCLEAR questions are excluded.** Failing questions are not repaired by switching to other values.
- The verdicts are compared with the code screen on the 26 questions it could decide; disagreements are listed.
- The author verifies:
  - all FAIL and UNCLEAR rows;
  - all code-vs-model disagreements;
  - 10 random PASS rows (`default_rng(20261026)`).
- The rebuild waits for the author's OK. The check is not blind to the pilot result for the 5 pilot questions.

**2. Absolute wording.** The absolute statement becomes "<P>the amount being compared <dir> by <A> (an absolute amount
in the units used in the context, not a percentage)."
- *Reason (author):* in the pilot, gpt-oss-20b read the unmarked absolute figure as a percentage, although it had computed
  the absolute change itself. The relative and ratio statements already carry explicit unit markers (% and "times").
- No other wording change. The rating scale and its labels are unchanged; no level descriptions are added.

**3. Rating scale left unchanged on purpose.** The first pilot's ratings clustered at 1 and 5: 87 of 89 valid ratings
were 1 or 5, and none were 3 or 4. This was observed **before** the full run. The scale was deliberately left unchanged,
so the S4 ("same side, different strength") analysis may have few cases.

**4. After the author's OK:**
- rebuild `variants.csv` (the amendment-2 version is archived), re-run checks V1–V6, and recount the three analysis sets
  (all; exactness sensitivity; FALSE primary);
- then run a **second pilot (NOT DATA)**: 5 new questions not used in the first pilot (4 FinQA + 1 TAT-QA when available,
  `default_rng(20261026)` from the sorted eligible ids minus the first pilot's), both conditions, 90 calls, $0.50 limit,
  output in `pilot2/`.
- Reported from the second pilot (amendment 4, continued):
  - parse rate, ratings by condition × framing, cost;
  - one full response per model;
  - every absolute response that reads the figure as a percentage.
- Stop after it.

### Amendment 5 — 2026-10-26, author's decisions on the year check, before the second pilot (no API call since the first pilot)

**Year check accepted.** The model-assisted check (Claude Opus 5.5) with author verification, `year_check.csv`, written
by `lk_year_check.py`:
- **75 PASS, 9 FAIL, 1 UNCLEAR.**
- The author reviewed all FAIL and UNCLEAR rows and 10 random PASS rows, and accepted the 75 PASS rows as listed.
- The code screen decided 26 questions and agreed with the model check on all 26 (`year_check_compare.txt`).
- Summary of the dataset faults: `dataset_fault_summary.txt`.

**Exclusions under amendment 4: 13 questions.**
- the 9 FAIL questions;
- `VRTX/2006/page_71.pdf-1` (UNCLEAR). *Reason (author):* the context states $354.2 million while the computed TRUE
  statement says 354.3, so a model trusting the stated figure would correctly disagree; the item has two defensible answers.
- 3 rate-valued questions: `MAS/2018/page_73.pdf-1`, `STT/2006/page_96.pdf-4`, `STT/2006/page_96.pdf-1`.
  *Reason (author):* when the values are themselves percentages, "increased by X%" is ambiguous between percent and
  percentage points, so the relative and absolute statements are not clean equivalents.
  **Future work: rates need separate framing rules.**

**n = 72 questions (66 FinQA, 6 TAT-QA); 72 × 2 × 3 × 3 = 1,296 calls.**

**Rebuild** with the amendment-4 absolute wording: "<P>the amount being compared <dir> by <A> (an absolute amount in the
units used in the context, not a percentage)."
- 432 rows; checks V1–V6 passed 432/432; generic period phrase: 13 questions.
- FALSE offsets: absolute 1.143 / 1.200 / 1.333 (min / median / max), relative 1.187 / 1.200 / 1.233, ratio
  1.120 / 1.201 / 1.944.
- One-unit fallback rows: 17 (15 ratio, 2 absolute) on 16 questions.

**The three analysis sets, recounted:**

| Set | Rule | n | FinQA | TAT-QA |
|---|---|---|---|---|
| All (TRUE primary, §10) | — | 72 | 66 | 6 |
| Exactness sensitivity (amendment 3.2) | without `GS/2013/page_47.pdf-2` and `ADI/2016/page_61.pdf-2` (`ETR/2013/page_28.pdf-1` is already excluded as a year-check FAIL) | 70 | 64 | 6 |
| FALSE primary (amendment 3.1) | without the 16 questions that have a fallback row | 56 | 51 | 5 |

The exactness illustration (amendment 3.2) now covers 2 questions, not 3.

**Rating scale left unchanged on purpose.** In the first pilot, 87 of the 89 valid ratings were 1 or 5, and none were
3 or 4. This was observed **before** the full run, and the scale and its labels were deliberately left unchanged (no
level descriptions added). The S4 ("same side, different strength") analysis may therefore have few cases; this is
reported as observed.

**Second pilot (NOT DATA)** — `pilot2_ids.csv`, drawn as amendment 4 specified from the 72 minus the first pilot's 6
questions: `JPM/2013/page_124.pdf-2`, `GS/2013/page_47.pdf-2`, `ETR/2007/page_36.pdf-1`, `MRO/2006/page_61.pdf-1`,
`77191f82-0a18-4050-8911-bff9f1a401d9` (TAT-QA). JPM and GS have fallback rows; GS is an exactness question. This is
recorded, not changed.

**Runner change (no effect on calls):** `lk_run.py` gains `--stage pilot2` and a progress indicator: each console line
and `progress.json` show calls finished / planned, per model, elapsed time, estimated time left and cost.

**Frozen files** (SHA-256):

| File | SHA-256 |
|---|---|
| `variants.csv` | `5304540068119c96779c906a75fe435cabec5ac9965b3747cfdd44be4a8c3ce7` |
| `lk_common.py` | `97590ad47f014801b0ed3e5351d50e2d61ecc6711631a2d57c4f32d8d52903be` |
| `lk_build_variants.py` | `9447a3204f291e9167424cfbaf117eab61c30f1b74979a7b9016ecff8bfc93de` |
| `eligible_likert.csv` | `c0f9b9dd4c5437adbbf55e1e23565f00a8ff08e3933e9f54d720e30b142a2c31` |
| `pilot2_ids.csv` | `ad6a79f61ecc49288d8145e07e5119b4a300a15245f5af31a9af71d535ef482a` |
| `year_check.csv` | `ccb4d16d6fbb620280b2b3c45919c563e3338bd97cc188e5c0ca62dfdb7dc735` |
| `lk_year_check.py` | `6c6962f155db43563b21bc14c85300a4bef2088e4d940f05db2c62c0fb8091e2` |
| `lk_run.py` | recorded in `prereg_likert.lock.json`, entry "amendment 5" |

### Amendment 6 — 2026-10-26, after the second pilot, before the full run (analysis only; `variants.csv` unchanged)

**Second-pilot observation (NOT DATA).** Every TRUE rating below 5 was in the **ratio** framing. The models attributed
these to 2-dp rounding of the ratio:
- `GS/2013/page_47.pdf-2`: 1.0154 stated as 1.02, rated 1 by both gpt-oss models;
- `JPM/2013/page_124.pdf-2`: 1.0268 stated as 1.03, rated 2 by gpt-oss-20b;
- `ETR/2007/page_36.pdf-1`: 1.405 stated as 1.41, rated 4 by gpt-oss-120b.

The precision rule (2 dp for ratios) is **kept on purpose**, because 2 dp is normal reporting practice for multiples.

**Added analysis: EXPLORATORY rounding-distortion analysis**, TRUE condition, per model. It does not replace any primary
test.
- For each question:
  - ratio distortion = |(stated 2-dp ratio − 1) − (true ratio − 1)| / |true ratio − 1|;
  - relative distortion = |stated 1-dp % − |true %|| / |true %|.
- Outcome = relative rating − ratio rating, for questions with both ratings valid.
- Reported per model:
  - Spearman correlation between ratio distortion and the outcome, with a cluster bootstrap 95% CI (10,000 draws,
    resampling questions, `default_rng(20261026)`);
  - mean ratio rating for questions with ratio distortion < 5% against ≥ 5%, with n and bootstrap CIs;
  - the same Spearman for the relative distortion, as a descriptive contrast;
  - the distribution of both distortions (min / median / max).
- Run on all 72 questions. No adjustment across models.
- Labelled **EXPLORATORY** in the report.

**Full run authorised by the author:** 1,296 calls (72 questions), cost limit **$4.00**, resume if interrupted,
append-only results. After the run: the full pre-registered analysis plus this amendment, written to
`likert_report.txt` and `figs/fig_likert.png`, with every deviation stated.
