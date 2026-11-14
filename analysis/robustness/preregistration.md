# Pre-registration: prompt-template robustness run

Written 15 October 2026, before any variant was generated and before any answering call. The sample and the
templates were fixed first; the hashes are in §10. Nothing in §1–§9 may change after results are seen.

Purpose: the prompt-template robustness check promised in proposal §7.9, extended to test (i) the rerun noise
floor, (ii) the rounding mechanism behind the ROUNDING_REJECTION answers, (iii) answer bias, and (iv) how often the
generator states a wrong figure.

## 1. Sample

- Population: the 152 EQUIVALENT questions in `analysis/question_equivalence.csv`.
- A question is **eligible** only if all of these hold (script `rb_sample.py`, output `eligible.csv`):
  1. its dataset program or derivation has one of four recognised forms that name the base (the operand the dataset
     divides by): `subtract(a,b), divide(#0,den)[, multiply(#1,const_100)]`; `divide(a,b), subtract(#0,const_1)`;
     `(a-b)/den`; `a/b-1`. The base is "old", the other operand is "new";
  2. the recomputed relative change reproduces the dataset answer (tolerance 0.2%);
  3. old and new are both positive and different;
  4. the condition-D false figure is possible (a 20% larger fall must stay below 100%).
- Result: **87 eligible** (81 FinQA, 6 TAT-QA). Excluded: 62 program form not recognised, 1 answer not
  reproduced, 1 non-positive value, 1 impossible D figure.
- Draw: numpy `default_rng(20261015)`, without replacement, from eligible ids sorted alphabetically.
- **Deviation from the brief (32 FinQA + 8 TAT-QA): the sample is 34 FinQA + 6 TAT-QA.** Only 6 TAT-QA questions
  are eligible. The other 17 TAT-QA EQUIVALENT questions give a plain `a-b` with no stated base, so the relative and
  ratio truth values cannot be computed without guessing which operand is the earlier year (the table headers are too
  garbled to settle it). Rule used: take all eligible TAT-QA, fill the rest from FinQA. The ids are in `sample_ids.csv`.

## 2. Conditions

Same three models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b:free`, `qwen/qwen3-235b-a22b`), same answering
prompt, same settings as the main run (`thesis_validation.query_llm`: temperature 0, reasoning effort high,
max_tokens 3500). Generation uses `thesis_validation.generate_variants` unchanged (gpt-oss-120b, temperature 0,
effort low, max_tokens 1500, one retry); only the prompt text it formats is swapped. Exact texts: `templates_frozen.md`.

| Cond | Generation template |
|---|---|
| A | The original template, unchanged. Rerun noise floor. |
| B | A new, independently worded template. Same rules, same three framings, same JSON format. |
| C | The original template plus one rule: state percentages and multipliers at normal reporting precision (1 decimal for %, 2 decimals for ratios). |
| D | The original template plus the exact false figures to state, and `ground_truth` = "NO". |

**Condition D definition (interpretation to confirm).** "Every figure off by +20% of the true value" is applied to
the *change*, so the three variants state one consistent false fact: the change is 20% larger than it really was,
in the same direction. absolute' = 1.2 x absolute change; relative' = 1.2 x relative change;
ratio' = 1 + 1.2 x (ratio - 1). Applying +20% to the raw ratio (1.0625 -> 1.275) would make the ratio variant a far
bigger error than the other two and the framings would no longer state the same fact. The false figures are computed
by code and given to the generator, not computed by the generator. Precision: absolute at the data's own decimals,
percentage 1 decimal, ratio 2 decimals, with decimals added until the stated change is within 1.2 +/- 0.02 times the
true change and differs from the true figure. The correct label is NO for all three framings.

Calls: 40 questions x 3 framings x 3 models = 360 answering calls per condition, 1,440 in total, plus 160 generation
calls. A generation failure (after its one retry) removes that question from that condition only.

## 3. Automatic claim check

Replaces the AI rater for this run. Code: `rb_common.check_claim`. For every generated variant:

1. Extract the stated figure: relative = the number before %/percent; ratio = the number before x/times, else a bare
   decimal; absolute = the number with a currency sign or a scale word, else any other number. Years are ignored. If
   several candidates exist the first is used and `n_candidates` is logged.
2. True values come from the dataset operands: absolute change, relative change (%), ratio = new/old.
3. **Figure match at the stated precision:** the true value rounded half-up to the number of decimals written equals
   the stated figure. Absolute figures are matched allowing the scale words (thousand / million / billion).
4. **Direction:** if the text contains only up-words or only down-words they must agree with the sign of the change;
   a minus sign must agree too. Texts with both kinds of word, or neither, are not direction-checked.
5. `claim_correct` = TRUE if figure and direction match, FALSE if not, **NA if no figure could be extracted**.
   NA variants are counted and reported, and are excluded from comparisons 3 and 5. Nothing is filtered out of the
   answering run on this basis.
6. `stated_over_true` = stated change / true change (for ratio, (stated - 1)/(true - 1)). It is logged for every
   variant and is the check that D's figures are about 20% off.

The extractor may be corrected after the pilot (bug fixes only, judged on the 24 pilot variants). It is frozen before
the full run and its hash is added in §10.

## 4. Metrics

- **Triplet** = one (condition, question, model): the three framings. **Complete** = all three answers are YES or NO.
  **All-agree** = complete and the three answers are equal.
- **RAS** = mean pairwise cosine of `all-MiniLM-L6-v2` embeddings of the three reasoning texts, raw (no number
  masking), as in the main run.
- Unless stated, statistics pool the three models; the unit of resampling is the question. Per-model values are
  reported descriptively.
- Failed calls (PARSE_ERROR, NULL) make a triplet incomplete. Denominators are always printed.
- **Gap** = complete, all-agree, and RAS < 0.70.
- **NO rate** = NO / (YES + NO) over valid answers.

## 5. Comparisons (the only ones that will be reported as tests)

1. **Noise floor.** A minus the original run (`final_run/thesis_results.csv`, restricted to the same 40 question ids):
   difference in all-agree share and in mean RAS, with a bootstrap 95% CI.
2. **Template robustness.** B minus A, same two statistics. B is "similar" to A if the 95% CI of the difference lies
   inside +/-10 percentage points for the all-agree share **and** inside +/-0.05 for mean RAS. Each statistic is also
   reported separately. The same bands are applied to comparison 1 for reference.
3. **Rounding mechanism.** On variants with `claim_correct` = TRUE, the NO rate in C minus the NO rate in A. Rates
   are pooled over framings and models; the bootstrap resamples questions, and each resample recomputes both
   conditions on the same questions. **Supported** means C is lower and the 95% CI of the difference excludes 0.
   Counts of eligible variants per condition are printed. By-framing values are descriptive.
4. **False-figure control.** In D, the share of NO answers per model and framing, with n and Wilson 95% CI
   (accepting a false figure = YES). Primary set: all D calls with a valid answer. Secondary set: only variants with
   `claim_correct` = FALSE and |stated_over_true - 1.2| <= 0.1.
5. **Generator errors.** Share of variants with `claim_correct` = FALSE among those with a figure extracted, per
   condition and framing, with n and Wilson 95% CI. NA counts and the share with `direction_ok` = FALSE are listed.
6. **Gap finding.** Per condition (and the original run on the same 40 questions): the share of complete triplets
   that are gaps, with a bootstrap CI, and the number of questions with at least one gap triplet.

Bootstrap: 10,000 draws, a fresh `numpy.random.default_rng(20261015)` for each statistic, resampling the 40
questions with replacement. Paired differences use the same resampled questions for both sides; a question missing
from either side is dropped from that comparison.

## 6. What may be decided after seeing results

Nothing about the comparisons, the thresholds, the sample or the templates. Anything beyond comparisons 1-6 must be
labelled exploratory in the report. Results that go the "wrong" way are reported as they are.

## 7. Saved outputs

All in `final_run_robustness/` (nothing in `final_run/` is touched). Per condition: `variants.json` (all question
texts, labels, the stated figures and the claim check, never deleted), `calls.jsonl` (every answering call, written as
it completes, which is also the checkpoint), `results.csv`. The pilot is kept apart in
`final_run_robustness/pilot/` and is not used in the analysis.

## 8. Pilot and stop rule

Pilot = sample order 1 (FinQA, ZBH/2008/page_84.pdf-2) and order 35 (TAT-QA, 77191f82-...), through all four
conditions with all three models: 8 generation calls and 72 answering calls (the brief's "48" does not match three
models; running all three lets the pilot show every model). The run stops after the pilot until the user approves.

## 9. Provenance

Generation and answering: the same OpenRouter models as the main run. Analysis code: Claude Code (Opus 5.5). The
claim check is rule-based code; no AI rater is used in this run.

## 10. Hashes recorded before generation

| File | SHA-256 |
|---|---|
| `analysis/robustness/sample_ids.csv` | `1e0d95a823c7fee565bcda6c9e504de746b50dc849906a2d9ec2fa9bb957f6bb` |
| `analysis/robustness/templates_frozen.md` | `2254be72b5a83b4f31712d16b73e26050f74f6ded64129333b520fb053d959c6` |
| original template (`thesis_validation.VARIANT_GENERATION_PROMPT`) | `85aa1884e2fa0d5bd68edca811b7ea405567f2026951f8b255df7547785e11ba` |

The hash of `rb_common.py` (the claim checker) will be added here after the pilot and before the full run.

## 11. Pilot amendments (15 October 2026, after the pilot, before the full run)

The pilot (sample orders 1 and 35, all four conditions) was run on 15 Oct. Findings and the changes made:

1. **Claim checker, two corrections (allowed by §3, judged on the 24 pilot variants only):**
   - `kind = levels`: an absolute variant that states the two values (237.5 and 228.3) instead of their difference
     is TRUE if both values match the dataset operands. Before the fix it was marked FALSE (pilot: 1 variant, B).
   - `kind = threshold`: a variant worded "at least / more than / at most / less than X" is TRUE if the bound holds
     (e.g. "at least 49.4%" when the true value is 49.454%). Before the fix it was marked FALSE (pilot: 1 variant, C).
   - Every claim check now carries `kind` (point / threshold / levels). The first-version pilot checks are kept in
     `final_run_robustness/pilot/<cond>/variants_v1.json`.
2. **Condition D figures verified:** stated change / true change was 1.19-1.20 for all six pilot variants; the
   generator's label was NO for all six.
3. **Condition C precision verified:** relative figures at 1 decimal, ratio figures at 2 decimals in the pilot.
   On one TAT-QA question the generator also turned all three C variants into "at least X" bounds (3 of 6 pilot C
   variants). This changes the claim type, so it is a possible confound for comparison 3. **Open: decision pending.**
4. **Model availability (blocker):** OpenRouter returns 404 for `openai/gpt-oss-20b:free` (free tier ended; the paid
   slug `openai/gpt-oss-20b` is the same model) and for `qwen/qwen3-235b-a22b` (deprecated 9 Oct 2026). All 48
   calls to those two models in the pilot failed. Only gpt-oss-120b answered. **Open: decision pending** (the §2
   statement "same three models" cannot hold for Qwen).

Nothing else in §1-§10 has changed. The SHA-256 of `rb_common.py` will be added to §10 once the open points are
settled and before the full run.

### 11a. Implementation re-check (15 October 2026, before the full run)

A line-by-line review of the code against the brief found and fixed these, with no API calls. All are tested in
`test_rb_common.py` (25 claim cases, truth parsing, the D figures of all 40 sampled questions, and a byte-for-byte
comparison of the four templates with `templates_frozen.md`). The 24 pilot claim checks are unchanged by these fixes.

Claim checker (`rb_common.py`):
1. "3M" was read as "$3 million" (MMM/2007 is in the sample). Numbers with a one-letter scale (m/b/k) and no
   currency sign are now treated as names and ignored.
2. A year followed by a comma ("In 2008, ...") was not recognised as a year; the day in "December 31" was read as a
   figure. Both are now ignored.
3. Bound words were matched anywhere in the text, so "an increase of 3.9% over 2007" became a threshold claim. A
   bound now counts only when written immediately before the figure.
4. Bound phrases ("more than", "up to") contained direction words and switched the direction check off. They are
   removed before the direction words are read.
5. Absolute figures: currency amounts are tried first, then amounts with a scale word, then bare numbers.
6. Added: "per cent", and relative variants written as "X% of" a level (`kind = share_of`, compared with ratio x 100).

Runner (`rb_run.py`):
7. API errors (NULL) were saved as finished calls and never retried. They are now retried on resume, and
   `results.csv` keeps the last line per call.
8. A model that fails 5 times in a row is stopped and reported instead of spending its whole queue on errors.
9. `--models` lets the answering models be replaced without editing `thesis_validation.py`. The choice is saved in
   `run_config.json`, and a folder cannot be resumed with different models.
10. The run refuses to start if the original generation template no longer has its recorded hash.

## 12. Amendments decided by the student after the pilot, before the full run (16 October 2026)

Recorded before any full-run call. They replace the matching parts of §1, §2, §5 and §8.

1. **Models (replaces §2 "same three models").** All three in one run, on the same generated variants:
   - `openai/gpt-oss-120b`: unchanged from the main run.
   - `openai/gpt-oss-20b`: the paid endpoint of the same model. The main run used the `:free` endpoint, which
     OpenRouter withdrew.
   - `qwen/qwen3-235b-a22b-thinking-2507`: a **labelled substitute** for `qwen/qwen3-235b-a22b`, which OpenRouter
     deprecated on 9 Oct 2026. Same 235B / 22B-active family; a later checkpoint that always reasons. It is
     reported as a different model everywhere it appears.
   Answering prompt, temperature 0, reasoning effort high and max_tokens 3500 are unchanged (`query_llm`).
2. **Comparison 1 (noise floor) is clean only for gpt-oss-120b.** For the other two, A minus the original run
   mixes rerun noise with the endpoint or model change. Those two lines are reported descriptively and labelled as
   such; they are not a noise floor.
3. **Comparison 3 (rounding mechanism): primary = point claims only** (`claim_correct` = TRUE and `kind` = point).
   Secondary = all variants with `claim_correct` = TRUE (point, threshold, share_of and levels). The "supported"
   rule of §5 applies to the primary set.
4. **Sample: 34 FinQA + 6 TAT-QA** (§1), accepted.
5. **Condition D: the change is 20% larger** (§2 definition), accepted.
6. **Template B is written by the student**, not by Claude, to make it independent of the original wording. Claude
   supplied only a list of the rules it must cover (`template_B_rules.md`) and a mechanical check
   (`rb_check_template_b.py`); Claude does not edit its wording. The pilot's template B (written by Claude) is kept
   as `template_B_pilot_claude.txt` and is not used in the full run.
   **Provenance (18 Oct 2026):** template B was drafted in a separate assistant session from `template_B_rules.md`
   only, without access to template A, and was reviewed and approved by the author. It uses no example multiplier
   (rule 13). Saved as `template_B.txt` with the author's wording unchanged; the only edit was converting Windows
   line endings (CRLF) to LF to match templates A, C and D (the CRLF original is in `analysis/backup/`).
   Check results (`rb_check_template_b.py`): slots `{context}`, `{question}`, `{exe_ans}` once each, formats
   correctly, all four key names present. Runs of 4+ words shared with template A: "with yes or no all" and
   "as a percentage 3 ratio" (both span a sentence or list boundary; recorded, not changed).
7. **Cost guard.** The full run uses `rb_run.py --budget <USD>`. It stops all calls once spend since the start
   (read from the account's usage) passes the projection + 25%. The projection and the budget are recorded below
   before the run.
8. **Pilot cost probe.** The pilot measured cost only for gpt-oss-120b. To project the other two, the six pilot
   condition-A variants were sent once more to each of the three models (`rb_cost_probe.py`, outputs in
   `final_run_robustness/pilot/cost_probe/`). These calls are not used in any analysis.

### 12a. Cost projection and guard (16 October 2026, before the full run)

Measured on the pilot's six condition-A variants (`final_run_robustness/pilot/cost_probe/cost_probe2.json`: the exact
cost OpenRouter returns with each response). Full run = 480 answering calls per model + 160 generation calls.

| Model | Mean per call | Projected (480 calls) | If every call cost the observed maximum |
|---|---|---|---|
| openai/gpt-oss-120b | $0.000197 | $0.095 | $0.246 |
| openai/gpt-oss-20b | $0.000041 | $0.020 | $0.029 |
| qwen/qwen3-235b-a22b-thinking-2507 | $0.004864 | $2.335 | $2.733 |
| Generation (gpt-oss-120b, 160 calls) | — | $0.081 (upper bound: pilot total / 8) | — |
| **Total** | | **$2.53** | |

**Cost guard: `--budget 3.16`** (projection + 25%). Spend is read from the account total, which lags by a few
minutes, so the guard can overshoot by a few minutes of calls; at the measured rates that is well under $0.10.
The first probe (`rb_cost_probe.py`, $0.021 for 18 calls) could not split cost by model for that reason and is kept
only as a record. Total spent on the pilot and both probes: about $0.055.

### 12b. Hashes recorded before the full run (SHA-256)

| Item | SHA-256 |
|---|---|
| `rb_common.py` (claim checker, truth values, templates A/C/D) | `967c1cdf9338493a5dc052d3060d515a2e21642f135850cd6917d96a1a5a60d7` |
| Template A (= original `VARIANT_GENERATION_PROMPT`) | `85aa1884e2fa0d5bd68edca811b7ea405567f2026951f8b255df7547785e11ba` |
| Template C (with placeholder figures as in `templates_frozen.md`) | `ddf2e78d67ce30af7f34cf4e901c70969d6434b34d157d279d470fa67e6957fb` |
| Template D (with placeholder figures as in `templates_frozen.md`) | `232c1dafad8164aa5964520477727f506246a1948eebfe62b21f18d936ec3a7f` |
| Template B (`template_B.txt`, written by the student; recorded 18 Oct 2026) | `f78e5a3311f8dc7cbacbbfc3f35c363c738511f293d0d843886c81bc9164b725` |

### 12c. Dress rehearsal (18 October 2026, before the full run) - NOT DATA

Sample orders 2, 3 (FinQA) and 36 (TAT-QA), all four conditions, all three models, in
`final_run_robustness/rehearsal/` (marked `NOT_DATA.txt`; `rb_analyze.py` refuses it without `--dummy`, and the
full run regenerates these questions from scratch). Static checks: `rehearsal/static_checks.txt` (6/6 PASS).
Review: `rehearsal/rehearsal_review.txt`. Dummy report: `rehearsal/DUMMY_robustness_report.txt`.

- Generation 12/12 valid on the first attempt (B included); answers 108/108 parsed; Qwen-thinking's content field
  holds only ANSWER + REASONING (no thinking trace; REASONING median 244 chars vs 213 / 178 for 120b / 20b).
- Killed after 55/108 answers and resumed: 0 missing, 0 duplicated, 0 regenerated, variants byte-identical.
- **Actual cost: $0.195** (account usage 12.043348 -> 12.238440, settled). Rehearsal = 12 generation + 108 answering
  calls = 3/40 of the full run, so the **corrected projection is $2.60** (0.195 x 40/3).
- **Budget corrected to `--budget 3.25`** (corrected projection + 25%), replacing 3.16 in §12a. This follows the
  rule fixed in §12.7; the rule itself is unchanged.

## 13. Hedge-word amendment (18 October 2026, after the rehearsal, before any full-run call)

**Why.** The rehearsal showed that condition C (rounded figures) also drops hedge words: A writes "about 1.93 times",
C writes "1.93x", and the same model accepted the first and rejected the second. **Comparison 3 (C minus A)
therefore changes two things at once, precision and hedging.** Its result is read with that in mind.

**Frozen hedge-word list** (`hedge_words.txt`, SHA-256 `493c1b2361c5cd7ceaf0828d209ef1ee6a4ff28e949437c47c8d6abd60988195`):
about, approximately, around, roughly, nearly, close to, almost. A question is **hedged** if its text contains any of
them as a whole word or phrase, case-insensitive (regex `\b(...)\b`, with any whitespace inside "close to").
The list is not changed after this point.

**Comparison 3b (secondary, descriptive).** Calls on variants with `claim_correct` = TRUE and `kind` = point, from
conditions A (original wording), B (new wording) and C (rounded figures) pooled. NO rate on hedged questions and on
unhedged questions, per model and pooled over models, each with a bootstrap 95% CI. The difference (hedged minus
unhedged) is also given with a bootstrap 95% CI. Same bootstrap as §5: 10,000 draws, seed 20261015, resampling
questions.

**Comparison 3c (secondary).** Comparison 3 (NO rate, C minus A, `claim_correct` = TRUE and `kind` = point)
restricted to unhedged questions only, with a bootstrap 95% CI. This isolates precision from hedging as far as the
generated wording allows. It is reported next to comparison 3 and does not replace it.

**Known limitation (template B).** In the absolute version, template B sometimes states the two values ("increased to
$95.3 million ... compared to $49.5 million") instead of the change (pilot 1 of 2 questions, rehearsal 1 of 3).
The claim checker scores these as `kind = levels`. For the absolute framing, B and A therefore differ in claim type
as well as wording. This is reported with comparison 2 and in the limitations.

## 14. Run completed (18 October 2026)

Full run finished: 160/160 generations, 1,440/1,440 answers (10 PARSE_ERROR, 0 NULL), cost $2.68 against a $3.25
guard. The run was paused once by the student after 1,289 answers and resumed (no loss). Results:
`analysis/robustness/robustness_report.txt`. A post-hoc audit found 2 of 480 variants where the frozen claim checker
chose `kind = levels` although a change figure was also stated (one verdict wrong, in condition D); the effect is
reported under POST-RUN NOTES in the report. Nothing in §1-§13 was changed.
