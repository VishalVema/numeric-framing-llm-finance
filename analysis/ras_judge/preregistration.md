# Pre-registration: LLM-judge audit of RAS (replaces the manual RAS audit)

Written 18 October 2026, **before any judge call**. Supersedes `final_run/rescore/audit_sheet.csv` (drawn on 30 Sep,
before equivalence v2); that sheet and `audit_key.csv` are not used.

## 1. Question

Does a low RAS (reasoning similarity) mean the reasoning really differs? Above all: in the headline gap cases
(all three answers agree, RAS < 0.70), is the reasoning actually different, or only the numbers quoted?

## 2. Sample (`build_sample.py` -> `sample.csv`, drawn before this file was finalised; hash in §7)

Pool: main-run model-question pairs (`final_run/rescore/rescore_pairs.csv`) on questions that are EQUIVALENT under
v2 (`analysis/equivalence_v2/question_equivalence_v2.csv`), complete triplets whose three answers agree. RAS =
`ras_raw` (recomputed RAS; matches the stored value, rescore report §4).

| Group | Rule | n |
|---|---|---|
| GAP | every pair with RAS < 0.70 | 61 |
| HIGH | random pairs with RAS >= 0.85 | 30 |
| MID | random pairs with 0.70 <= RAS < 0.85 | 30 |
| PILOT | 5 further random pairs from the rest of the pool; **not counted in any result** | 5 |

Random draws: `numpy.random.default_rng(20261019)` on pairs sorted by (question_id, model), HIGH first, then MID,
then PILOT. The three reasoning texts of each triplet are put in a fixed random order A/B/C
(`random.Random("20261019|question_id|model")`).

## 3. Judge

- **Model: `google/gemini-4-argon` via OpenRouter**, chosen as a strong current model from a family not tested in
  this study (not gpt-oss, not Qwen) and not the family (Claude) that produced the earlier AI labels.
- Temperature 0, `response_format` JSON object, max_tokens 2000, no other parameters. One call per triplet; one
  retry only if the call errors or the reply is not valid JSON with a valid label. A triplet still invalid after the
  retry is excluded and counted.
- **Frozen prompt: `judge_prompt.txt`** (hash in §7). The three texts replace `[[A]]`, `[[B]]`, `[[C]]`.
- The judge sees **only the three reasoning texts**, in the shuffled order: no RAS, no model names, no answers, no
  group, no question.
- Labels and ordinal score: SAME = 3, SAME_LOGIC_DIFF_NUMBERS = 2, PARTLY_DIFFERENT = 1, DIFFERENT = 0.
  Output: JSON with `label` and a one-sentence `reason`.
- Every request and reply is saved (`judge_calls.jsonl`), with the cost OpenRouter reports per call.
- **Cost guard: $2** for the full run, summed from the per-call cost in the replies; the run stops before the next
  call once the sum passes $2.

## 4. Decision rules (fixed now)

Let D = PARTLY_DIFFERENT or DIFFERENT. Bootstrap: 10,000 draws, a fresh `numpy.random.default_rng(20261019)` per
statistic, resampling triplets (within each group for group comparisons).

- **(a) Headline supported** if BOTH hold:
  1. at least 50% of GAP triplets are D;
  2. the D share is higher in GAP than in HIGH, and the bootstrap 95% CI of (GAP share - HIGH share) excludes 0.
- **(b) Metric validity:** Spearman correlation between RAS and the judge's ordinal score over all judged GAP, MID
  and HIGH triplets, with a bootstrap 95% CI. (The sample is stratified by RAS, so this measures agreement across
  the RAS range sampled, not in the population of pairs.)
- **(c)** The share of GAP judged SAME_LOGIC_DIFF_NUMBERS is reported separately. It is the "different numbers, same
  reasoning" case and **counts against the headline**.

Also reported: label distribution per group (GAP / MID / HIGH) and per model; 3 example GAP triplets with the judge's
reasons (the first 3 GAP triplets by triplet_id, chosen now so they are not picked for effect).

## 5. Author check

10 triplets (`author_check_order` in `sample.csv`): 5 GAP + 5 from HIGH and MID, `numpy.random.default_rng(20261020)`,
shown in a shuffled order. The author judges each from the three texts only (same four labels and definitions),
before seeing the judge's label; the judge's label is shown after the click; the first click is kept.
**Primary: first-click agreement with the judge on the exact label, with a Wilson 95% CI.** Secondary (descriptive):
agreement on D versus not-D.

## 6. Pilot

5 PILOT triplets are judged first (not counted) to check the prompt, the JSON output and the cost. The prompt is
not changed after the pilot unless the output cannot be parsed; any change would be recorded here with a new hash.

## 7. Hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `judge_prompt.txt` | `78a18cf12de79d575939c63fe12a56fc50c7993c3dc55aeb702bcc178511a967` |
| `sample.csv` | `97b6a2715b760dcc03905e91a8f4b92055dd3125baec48fd5acc37d7e1a1490f` |
| `build_sample.py` | `4a28157f2b120f86e46b4b10db4439cd061e7d7f4a3608a364072ee26ca69d1f` |

## 8. Amendment: judge prompt v2 (18 October 2026, after the pilot, before the full run and before the re-pilot)

**Reason.** In the pilot (5 triplets, `pilot_calls_v1.jsonl`), the judge labelled every triplet DIFFERENT or
PARTLY_DIFFERENT, including triplets with RAS 0.81-0.85. Its reasons show it counted the **form-forced arithmetic** as a
different method: checking an amount requires a subtraction, while checking a percentage or a multiplier requires a
division. That difference is imposed by the framing, not a difference in reasoning, and the label
SAME_LOGIC_DIFF_NUMBERS was meant to cover it. With the v1 prompt the audit could not separate real reasoning
differences from framing-forced arithmetic.

**Change (approved by the author).** `judge_prompt.txt` now states that the three questions express the same fact as an
amount, a percentage and a multiplier; that the arithmetic each form requires counts as SAME_LOGIC_DIFF_NUMBERS; and that
PARTLY_DIFFERENT / DIFFERENT apply only to differences beyond that: different data used, an extra or missing check, a
different interpretation, or a different justification for the YES/NO. Nothing else in §1-§7 changes (labels, ordinal
scores, decision rules, sample, judge model and settings).

| File | SHA-256 |
|---|---|
| `judge_prompt.txt` (v2, used from now on) | `1ea4f35ca41412645384fe46e23512faba56e3e51424b8771d46112c941679e2` |
| `judge_prompt_v1.txt` (the original prompt, kept) | `78a18cf12de79d575939c63fe12a56fc50c7993c3dc55aeb702bcc178511a967` |
| `pilot_calls_v1.jsonl` (the 5 v1 pilot outputs, kept) | `26a7b667cd8fafdf9d4d87a470949e323a779a56a600c9e4c006fc324aee2695` |

**Re-pilot (not counted).** 8 triplets, none in GAP/HIGH/MID (`build_repilot.py` -> `repilot_sample.csv`, SHA-256
`23e3066cbde19926a91b5bbf59fefcdee58fd1bc5f11d97f423aca24afd9b460`): the same 5 PILOT triplets, plus 3 all-agree
triplets with RAS < 0.70 on NON_EQUIVALENT (v2) questions (`numpy.random.default_rng(20261021)`, from 11 such pairs).
Purpose: check that the v2 prompt still returns PARTLY_DIFFERENT / DIFFERENT where something real differs. For a
side-by-side comparison the v1 prompt is also run on the 3 new triplets (the 5 PILOT triplets already have v1 labels).
The full run waits for the author's "go".

## 9. Amendment: primary and sensitivity runs; author-check display (18 October 2026, before the full run)

Decided by the author after the re-pilot (§8), before any full-run call.

1. **Primary analysis = the v2 prompt** (`judge_prompt.txt`, `1ea4f35c...`). **Secondary (sensitivity) = the v1 prompt**
   (`judge_prompt_v1.txt`, `78a18cf1...`) run on the same 121 GAP/HIGH/MID triplets. Rules (a), (b) and (c) are
   reported for both, side by side, with v2 as the headline. Same judge model, temperature 0, same settings, same
   seed for the bootstraps. Outputs: `judge_calls.jsonl` (v2) and `judge_calls_v1.jsonl` (v1).
2. **Cost guard: $2 in total** across both full runs (the per-call costs of both files are summed).
3. **Author-check tool:** shows the label definitions exactly as the v2 judge saw them, read from `judge_prompt.txt`
   (including the paragraph that the arithmetic each form requires counts as SAME_LOGIC_DIFF_NUMBERS); the three texts
   only, in the same A/B/C order the judge saw; the judge's v2 label and reason hidden until the author clicks; the first
   click kept. Agreement is computed against the v2 label (primary); against v1 as a descriptive line.

## 10. Full runs completed (18 October 2026), before the author check and before any analysis

- v2 (primary): `judge_calls.jsonl`, 121/121 triplets with a valid label; 1 retry (M110: the first reply was cut off
  mid-JSON; the retry was valid). Cost $0.2583.
- v1 (sensitivity): `judge_calls_v1.jsonl`, 121/121 valid, no retries. Cost $0.2155.
- Total $0.47 against the $2 guard. All calls served by `google/gemini-4-argon`.
- No label counts have been looked at yet; the analysis runs after the author check.

## 11. Note on the author-check procedure (18 October 2026, before the author labelled any row)

Changed at the author's request, replacing the display rule in §5 and §9.3:
- **No judge label or reason is shown while labelling.** All judge labels stay hidden until the author has labelled all
  10 rows; the tool then shows a summary page with the author's label and the judge's v2 label (and reason) per row.
- **First click only:** a labelled row cannot be changed (the tool refuses a second click). `first_label` = `my_label`.
- Everything else is unchanged: same 10 triplets, the v2 definitions exactly as the judge saw them, three texts only.
  Agreement = exact label match with the v2 judge, Wilson 95% CI (primary); D vs not-D and agreement with v1 as
  descriptive lines.

## 12. Amendment: second judge and a non-blind author review replace the blind author check (18 October 2026)

(Requested by the author as "§11"; §11 was already used for the procedure note, so it is recorded here as §12.)
Recorded before the second judge was run and before the author reviewed any row. The blind tool had been opened but no
row was labelled (`author_check.csv` is kept with 10 empty rows as a record).

**Reason.** The author chose to replace the blind single-rater check with (1) an inter-judge check, which gives a
reproducible reliability figure across all 121 triplets, and (2) a review of the judge's labels with plain-English
explanations, which is easier to carry out reliably than labelling from scratch. The review is **not blind** and is
labelled that way in every output; it is not an independent accuracy estimate.

**1. Second judge (inter-judge check).**
- Model: **`mistralai/mistral-large-4-0`** via OpenRouter: not gpt-oss, Qwen or Google, and not Anthropic, because
  Claude (Anthropic) writes the plain-English explanations for the author review and made the earlier AI labels.
- Identical v2 prompt (`judge_prompt.txt`, `1ea4f35c...`), the same 121 GAP/HIGH/MID triplets with the same A/B/C order,
  temperature 0, `response_format` JSON object, max_tokens 2000, one retry on an error or invalid reply.
  Output `judge2_calls.jsonl`. **Cost guard $1.**
- Reported: judge-1 (Gemini, v2) vs judge-2 exact agreement; **Cohen's kappa** (unweighted, 4 labels) with a bootstrap
  95% CI (10,000 draws, `default_rng(20261019)`, resampling triplets); agreement and kappa on the binary split
  D = PARTLY_DIFFERENT/DIFFERENT vs not-D = SAME/SAME_LOGIC_DIFF_NUMBERS. Judge 2 does not replace judge 1: rules (a)-(c)
  stay on judge 1 (v2 primary, v1 sensitivity).

**2. Author review (NOT BLIND).**
- Same 10 triplets (`author_check_order`). Each shows the three explanations, judge 1's v2 label, and a plain-English
  explanation of that label written by **Claude Opus 5.5** in this session (`plain_reasons.csv`: what each explanation
  does and why that leads to the label, no jargon). The explanations are written before the author's review and are
  not changed afterwards.
- Buttons: Agree / Disagree, with an optional comment when disagreeing. First click only. Output
  `author_review_judge.csv`. Reported as "author review of judge labels (not blind): x/10 agreed", with every
  disagreement listed. No accuracy CI is presented as if it were an independent check.

## 13. Notes (18 October 2026)

- `plain_reasons.csv` (plain-English explanations of judge 1's labels for the 10 review rows, Claude Opus 5.5) was
  written and fixed before the author's review: SHA-256 `11399cb800f4c7a1abd493336adb9aa397d748fefb94f2621998069cbbf2e095`.
  Review tool: `author_review_tool.py` (NOT BLIND; output `author_review_judge.csv`).
- **Judge 2 stopped after 4 calls.** `mistralai/mistral-large-4-0` reasons internally by default; on 3 of 4 calls its
  hidden reasoning used the whole 2,000-token reply limit (completion 2000, of which 1999 reasoning) and the reply
  was empty, but the calls were still charged. 1 valid, 3 empty, $0.0173 spent. The run was stopped so the empty
  calls would neither waste the budget nor leave missing labels. These 4 calls stay in `judge2_calls.jsonl` as a
  record. **How judge 2 is configured from here is decided by the author and recorded before any further call.**

## 14. Amendment: judge-2 settings and a new author-review sample (19 October 2026, before any further call)

Decided by the author after §13.

**1. Judge 2 (`mistralai/mistral-large-4-0`).** Reasoning set to **low effort** (`reasoning: {"effort": "low"}`), all else
as §12: identical v2 prompt, temperature 0, `response_format` JSON object, **max_tokens 2000**, one retry.
- **Test first** on 3 triplets: G001 and G003 (the 2 triplets whose 3 calls came back empty; §13 said "3 failed", which
  was 3 calls on 2 triplets) and G002 (the third early triplet). Output `judge2_test_calls.jsonl`, not counted.
- **If all 3 return valid labels**, re-run all 121 GAP/HIGH/MID triplets with identical settings into
  `judge2_calls_low.jsonl`. **Cost guard $1.** The 4 earlier calls (`judge2_calls.jsonl`) and the test calls are kept on
  file and excluded from the analysis. **If the test fails, stop** and report to the author.

**2. Author review sample replaced** (the 10-row sample of §5/§12 is retired and kept on file: `author_check_order`
in `sample.csv`, empty `author_review_judge_retired.csv`, `plain_reasons.csv`).
- New 10 rows, stratified by **judge 1's v2 label** over all 121 triplets, `numpy.random.default_rng(20261021)`:
  5 judged SAME or SAME_LOGIC_DIFF_NUMBERS and 5 judged PARTLY_DIFFERENT or DIFFERENT. Within each label stratum the
  ids are shuffled with that generator and taken round-robin over GAP, MID, HIGH (skipping an empty group) so the rows mix
  the three RAS groups where possible. If fewer than 5 "different" triplets exist, all are taken and the number is
  stated.
- Plain-English explanations for the new rows are written the same way (`plain_reasons_v2.csv`, Claude Opus 5.5), hashed
  before the author's review. The review tool (NOT BLIND) is reloaded with the new rows; output `author_review_judge.csv`.
- No label counts are shown to the author before the review.

## 15. Judge-2 test failed (19 October 2026)

With `reasoning: {"effort": "low"}` and max_tokens 2000, the test on G001-G003 (`judge2_test_calls.jsonl`) gave a valid
label for G001 only; G002 and G003 came back empty twice each (completion 2000 tokens, 1999 of them hidden reasoning).
The low-effort setting did not reduce Mistral's reasoning. 5 calls, $0.0223. Per §14 the full re-run was **not** started;
judge 2 is stopped pending the author's decision. Part 2 of §14 (new author-review sample) goes ahead; it uses no
API calls and does not depend on judge 2.

## 16. New author-review sample fixed (19 October 2026), before the author's review

`build_review_sample_v2.py` (§14 part 2): 5 same-side + 5 different-side rows (at least 5 different-side triplets
existed, so none was short). Plain-English explanations written by Claude Opus 5.5 before the review. Review tool
`author_review_tool.py` (NOT BLIND) now reads these files; output `author_review_judge.csv`.

| File | SHA-256 |
|---|---|
| `author_review_sample_v2.csv` | `f257628c5de667791d2d060f799219caee18e7d81564336b51dcc8e13750db8d` |
| `plain_reasons_v2.csv` | `31051ac53c5c425835c127c7050774e67950bcec76ce71b43c06baa831efcbaa` |
| `build_review_sample_v2.py` | `baf98386c3d4eae040e9cea855d573f08a6a3b0d7a7d6b7e82b9abbbd49e0cc1` |

## 17. Amendment: judge 2 = DeepSeek, with a fallback rule (19 October 2026, before any DeepSeek call)

Decided by the author after §15.
- **Judge 2 = `deepseek/deepseek-v4-pro-0813`** (DeepSeek; not gpt-oss, Qwen, Google or Anthropic; no hidden reasoning).
  Identical v2 prompt (`judge_prompt.txt`, `1ea4f35c...`), the same 121 triplets and A/B/C order, temperature 0,
  `response_format` JSON object, max_tokens 2000, one retry, no reasoning parameter. Mistral (§12-§15) is dropped; its
  calls stay on file and are excluded.
- **Test** on G001, G002, G003 (`judge2_ds_test_calls.jsonl`, not counted). If all 3 are valid, run all 121 at once
  (`judge2_ds_calls.jsonl`), **cost guard $1**.
- **Fallback rule (fixed now):** if DeepSeek fails the test, judge 2 is dropped entirely, recorded as a limitation, and
  **no other model is tried**.
- Reported (as §12): exact agreement and Cohen's kappa between judge 1 (v2) and judge 2, with a bootstrap 95% CI
  (10,000 draws, `default_rng(20261019)`, resampling triplets), and agreement plus kappa on the binary split
  D vs not-D. Label counts are not shown to the author before the author's review is finished.

## 18. Judge 2 (DeepSeek) completed (19 October 2026)

- Test (§17): 3/3 valid, $0.0075. DeepSeek does reason internally on some calls (1,837 and 1,145 hidden tokens on G001
  and G003, 0 on G002); the "no hidden reasoning" assumption in §17 was wrong, but each test reply fitted the limit.
- Full run (`judge2_ds_calls.jsonl`): **117/121 valid**, $0.1034. The 4 missing (G001, G045, G059, M114: 3 GAP, 1 MID)
  each used the whole 2,000-token limit on hidden reasoning twice and returned an empty reply. G001 had been valid in
  the test, so DeepSeek is not fully repeatable at temperature 0. Missing triplets are excluded and counted, as fixed
  in §3; they are not random (long-reasoning cases).
- Inter-judge agreement on the 117 (`judge_agreement.txt`): exact 62.4% [53.8%, 70.9%]; Cohen's kappa 0.127
  [0.040, 0.235]; binary (D vs not-D) agreement 62.4% [53.8%, 70.9%], kappa 0.117 [0.027, 0.224].

## 19. Results (19 October 2026)

Report: `ras_judge_report.txt` (`ras_judge_report.py`). Under the pre-registered rules, with the v2 prompt as primary:
- (a) **Headline NOT supported**: GAP share judged PARTLY_DIFFERENT/DIFFERENT 8.2% [1.6%, 16.4%] (< 50%); GAP - HIGH
  4.9% [-5.1%, 14.7%] (CI includes 0). v1 sensitivity: GAP 98.4% D, but GAP - HIGH 1.7% [-4.9%, 10.0%]: also NO.
- (b) Spearman RAS vs judged score: v2 +0.060 [-0.082, +0.185]; v1 +0.311 [+0.146, +0.465].
- (c) GAP share SAME_LOGIC_DIFF_NUMBERS (counts against the headline): v2 90.2% [82.0%, 96.7%]; v1 0.0%.
- Judge 1 vs judge 2: exact 62.4%, kappa 0.127 [0.040, 0.235]; binary kappa 0.117 [0.027, 0.224].
- Author review (NOT BLIND): 10/10 agreed with judge 1 (5/5 same-side, 5/5 different-side).
