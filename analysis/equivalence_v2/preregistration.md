# Pre-registration: equivalence classification v2 (rule-based script + author review)

Written 18 October 2026, **before any rule was written** and before the old classification was opened for this work.

## 1. What changes

- The equivalence classification used so far (`analysis/question_equivalence.csv`, made by Claude Opus 5.5 by hand
  on 11 Oct 2026) is **replaced** as the basis of the PRIMARY analysis by a new one:
  a rule-based script (`classify_v2.py`, rules in `rules_v2.md`) plus the author's review.
- The old AI classification is **archived, not used** for any v2 result. It is opened only at the final step, to
  list which questions changed group.
- The primary/secondary structure of CLAUDE.md §6 item 1d is kept: the PRIMARY analysis is the EQUIVALENT subset, now
  defined by v2; all 200 questions remain SECONDARY.

## 2. How the rules are made

- Rules are written from the **dataset formats only** (FinQA `program`, TAT-QA `derivation`, and the question text).
  They are not tuned to reproduce the old labels; the old file is not opened while writing, testing or running them.
- Inputs per question: the program or derivation, the question text, and the dataset answer (shown in review only).
- Outputs per question: `EQUIVALENT`, `NON_EQUIVALENT` or `FLAG`, plus the rule that fired.
- `rules_v2.md` and `classify_v2.py` are frozen and hashed (§5) before the script is run on the 200 questions.

## 3. Author review

- Reviewed by the author: **every FLAG question**, plus **a random 15** of the script's EQUIVALENT and NON_EQUIVALENT
  decisions (`numpy.random.default_rng(20261018)`), to measure the script's accuracy.
- The review tool shows only the dataset question, the program/derivation and the dataset answer. The script's
  decision is hidden until the author has clicked; the old label is not shown at all.
- Author verdicts: EQUIVALENT / NON_EQUIVALENT / AMBIGUOUS, plus notes.
- **Final label** = the author's verdict for reviewed questions, the script's decision for the rest
  (`question_equivalence_v2.csv`). AMBIGUOUS questions are not in the EQUIVALENT subset.
- Script accuracy = agreement with the author on the random 15, with a Wilson 95% CI. FLAG rows are not part of the
  accuracy figure (the script made no decision on them).

## 4. What is reported

1. Counts of EQUIVALENT / NON_EQUIVALENT / FLAG from the script, before review.
2. Script accuracy on the random 15 (Wilson 95% CI).
3. The questions whose group changed versus the old classification (listed), after the review.
4. `equivalence_analysis.py` and `equivalence_supplement.py` rerun with `question_equivalence_v2.csv` into a new report,
   `analysis/equivalence_v2/equivalence_report_v2.txt`. The old report is not overwritten.
5. **The robustness-run results additionally reported restricted to sample questions that remain EQUIVALENT under
   v2** (comparisons 2, 3, 3b and 6 of `analysis/robustness/preregistration.md`). The robustness sample was drawn from
   the old EQUIVALENT group, so this restriction checks that its conclusions do not rest on questions v2 rejects.

## 5. Hashes (filled in when the rules and script are frozen, before the run)

| File | SHA-256 |
|---|---|
| `rules_v2.md` | `d7d360418c435c05bce9544147f139ea3f0e40c91a4ad93fef230b0100fb2acf` |
| `classify_v2.py` | `fb6fd1d7b0f57574b387128e2e1a7989dce1a2ddf8cb2a23c809f7e6765c9e73` |

Frozen 18 October 2026 14:20, before the script was run on the 200 questions. Before the freeze the code was tested only on made-up examples of the two formats (`test_classify_v2.py`, 32 cases); that testing fixed one bug (a data value equal to 100 was being removed as if it were percentage scaling) and the rules text was corrected to match. Neither the 200 questions nor the old classification were used.

## 6. Script run and review set (18 October 2026 14:22)

Script counts on the 200 questions (`classify_v2_output.csv`): EQUIVALENT 109, NON_EQUIVALENT 33, FLAG 58.
Review set drawn before any review (`review_set.csv`, 58 FLAG + 15 random decided = 73 rows, shuffled with seed 20261018): SHA-256 `b4ad314ea3dc29a9808912709691c7683b6d7433298d574ee2dae06737ef3195`. Tool: `review_tool_v2.py` (verdict blind to the script; old classification never shown); final labels by `build_v2.py`.

## 7. Amendment: change of plan (18 October 2026, before any FLAG row was classified by Claude)

Decided by the author after reviewing 7 of the 73 rows (5 FLAG, 2 random). Replaces §3 from this point on.

**Final label, by source** (`label_source` in `question_equivalence_v2.csv`):
- `author`: the 7 rows already reviewed in the tool keep the author's verdict.
- `script`: every question the frozen script decided (EQUIVALENT / NON_EQUIVALENT) and the author did not review keeps
  the script's decision, unchanged.
- `llm`: every remaining FLAG question (53) is classified by **Claude Opus 5.5** (`claude-opus-5-5`, in this Claude
  Code session, no API call) as EQUIVALENT / NON_EQUIVALENT / AMBIGUOUS. It uses `rules_v2.md` and the three on-screen
  definitions only, sees only the question, the calculation, the dataset answer and the script's FLAG reason, and
  writes a one-line reason per row (`llm_flag_decisions.csv`). It does not open the old `question_equivalence.csv`.

**Disclosure.** The same model, in the same long session, made the old classification on 11 Oct 2026. Its context
still holds a summary of that work (counts and a few named examples), so the `llm` decisions are **not blind to the
old labels**. The author check below is the safeguard; this is stated in the limitations.

**Author check (replaces the random-15 accuracy check).** 10 rows drawn with `numpy.random.default_rng(20261018)`:
5 from the `script` decisions and 5 from the `llm` decisions (each drawn from ids sorted alphabetically), shown in
one shuffled order in the existing review tool, blind (the decision is hidden until the author clicks). Agreement =
author verdict equals the decision; reported overall with a Wilson 95% CI, and by source as counts. The 2 random rows
the author had already reviewed are reported separately (descriptive). AMBIGUOUS questions are not in the
EQUIVALENT subset. §4 (what is reported) is unchanged.

## 8. Labels built and author check drawn (18 October 2026 18:23), before the author check

`llm_flag_decisions.csv` (53 FLAG rows, Claude Opus 5.5, one-line reason each) and `question_equivalence_v2.csv` (`build_v2.py`):

| group | author | llm | script | total |
|---|---|---|---|---|
| EQUIVALENT | 5 | 33 | 107 | 145 |
| NON_EQUIVALENT | 1 | 18 | 33 | 52 |
| AMBIGUOUS | 1 | 2 | 0 | 3 |
| total | 7 | 53 | 140 | 200 |

Hashes (SHA-256), fixed before the author check:

| File | SHA-256 |
|---|---|
| `llm_flag_decisions.csv` | `9a048e357785e29f42b7ad30131935e8257ae1f455c8fa26b1554d52f1fce9af` |
| `question_equivalence_v2.csv` | `66792998e6e166611db7c87d226f781e6afe775aafc16caafd56b72f65a433ef` |
| `author_check_set.csv` (5 script + 5 llm, `make_author_check.py`) | `4be4864f5cba783435d6cd9e877c2a97ef072d92950ccca831571fdcb9d25b8e` |

## 9. Results (18 October 2026)

- **Author check, with assistance** (not an independent check: the author discussed most of the 10 rows with an
  assistant; all 10 are marked `discussed = TRUE` in `author_check.csv`): **9/10 = 90%, Wilson 95% CI [59.6%, 98.2%]**;
  by source script 5/5, llm 4/5. The author's first click agreed in 6/10; 3 verdicts were changed after the
  decision was revealed. The one disagreement (LMT/2006/page_54.pdf-4: llm NON_EQUIVALENT, author EQUIVALENT) is
  reported; its v2 label was not changed, because §7 makes the check a measurement, not a relabelling.
- **Changed group versus the old classification:** 11 of 200 (`changed_vs_old.csv`).
- **New report:** `equivalence_report_v2.txt` (`equivalence_analysis.py` and `equivalence_supplement.py` run with
  `--classification question_equivalence_v2.csv`; the old report and outputs are unchanged, hashes checked).
- **Robustness restricted to v2-EQUIVALENT sample questions:** all 40 sample questions are EQUIVALENT under v2, so
  comparisons 2, 3, 3b and 6 are identical to the pre-registered report (`robustness_restricted_v2.txt`, checked
  line by line).
