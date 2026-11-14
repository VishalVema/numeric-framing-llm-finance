# How `verify_tool.py` works: what each value on the page is, where it comes from, and whether it is right

Checked on 4 October 2026 against the live files. Every value the page shows was compared with its
source for all 34 rows of `analysis/ai_rater/verification.csv`, and every check passed (results in
[section 4](#4-are-the-values-correct)).

Start the tool with:

```
.venv\Scripts\python.exe analysis\verify_tool.py
```

It opens http://127.0.0.1:8770/.

---

## 1. What the tool is for

The AI (Claude Opus 5.5) has classified all 168 "flip" rows, and written its working in four steps.
You check a sample of 34 of those rows. For each row you either **Agree** with the AI's verdict or pick
the verdict you think is right. Your answers go to `analysis/ai_rater/verification.csv`. The agreement
rate on the 30 `random` rows is the number that tells you how far to trust the AI's labels on the
other 138.

A "row" is one answer, not one question. It is one model's **NO** to one framing of one question.
For example: "gpt-oss-20b said NO to the ratio version of question ETR/2008/page_313.pdf-3".

## 2. Where the data comes from

The tool **reads** four files and **writes** one.

| File | Used for | Read or write |
|---|---|---|
| `analysis/ai_rater/verification.csv` | the 34 rows to check, and your answers | read **and write** |
| `analysis/ai_rater/flip_ai_explained.csv` | the AI's Steps 1–4, verdict and confidence | read only |
| `analysis/flip_manual_sheet.csv` | context, reasoning and answers for `main` rows (row ids `O…`) | read only |
| `analysis/flip_manual_sheet_twoNO.csv` | the same for `twoNO` rows (row ids `T…`) | read only |
| `data/finqa/finqa_train_raw.json`, `data/tatqa/tatqa_dataset_train.json` | the original question, the dataset's answer and its calculation (the "Dataset annotation" card) | read only |

The two sheets were built earlier from the experiment results (`final_run/thesis_results.csv`) and from
the run's own context-building code. So everything on the page traces back to the experiment and to
the AI's explanation file.

When the tool starts, it copies `verification.csv` to `analysis/backup/verification_<date_time>.csv`
before changing anything.

## 3. The page, top to bottom

**Layout redesign, 10 Oct 2026.** The page is now organised around the decision rather than around
data sources:

0. **Task box.** "The model answered NO to the *X* version of this question. Why?", followed by the
   4-step decision guide.
1. **Original question:** the dataset's question, its answer and its calculation.
2. **The three versions:** absolute, relative and ratio. Each row shows the model's YES/NO and its
   reasoning for *that* version, both taken from `final_run/thesis_results.csv`. The judged row is
   highlighted and shows Claude's recovered claim. The generator's exact wording is still lost, so
   the claims for the other two versions are visible only through the model's reasoning.
3. **Claude's check:** Steps 1–4, then Claude's verdict and confidence.
4. **Context the model saw** (reference).
5. **Your verdict.**

The card-by-card description below covers the earlier layout. The values and their sources are
unchanged; only their order and grouping changed.

**Provenance on the page (added 10 Oct 2026).** Every row now opens with a **"How this row was made"**
box showing the chain: dataset → question generator (gpt-oss-120b) → answering model (name hidden) →
Claude → you. It also says plainly that the generated question texts were lost. Every card carries an
italic **"from: …"** line naming its source file and who produced it, and every AI step ends with a
**"How made: …"** line saying whether a script computed it or Claude judged it.

**Units in the dataset's answer.** FinQA stores a rounded answer such as "-19%" and an exact value.
The exact value is sometimes a fraction (-0.18638) and sometimes already a percentage (42.59574,
when the program multiplies by 100). The tool decides which by comparing it with the rounded answer,
and shows e.g. `-19%  (exact: -0.18638, i.e. -18.638%)` or `42.6%  (exact: 42.59574%)`. FinQA's own
rounded answer sometimes truncates instead of rounding (e.g. "109%" for 109.794%). Trust the exact
value.

**Tracing a claimed figure back.** Take "fell 18.64%". The dataset's exact answer -0.18638 = -18.638%
→ the generator wrote "18.64%" (rounded) in the lost question → the model quotes it in its reasoning
("differs from the stated 18.64%") → Step 1 quotes that sentence → Step 2 recomputes the true value
from the Context: (19.47 − 23.93) / 23.93 = −18.6377%.

### Header (always visible)

| What you see | Where it comes from | What it means |
|---|---|---|
| The four definitions | Fixed text written into the tool | The rules for classifying a NO answer. They are the same wording as in your brief. |
| **x / N done** | Count of rows in `verification.csv` that have a `my_verdict` | x = rows you have answered, N = 34. A row counts as done as soon as you click a choice, even before you press Next. |

### Card 1: Framing being judged

| What you see | Where it comes from | What it means |
|---|---|---|
| e.g. **ratio (multiplier)** | `framing` column of the sheet row, put into plain words | Which version of the question the model said NO to. *absolute (dollar amount)*: the fact stated as an amount, e.g. "$31.9 million lower". *relative (percentage)*: stated as a percentage, e.g. "3.2% lower". *ratio (multiplier)*: stated as a multiple, e.g. "0.968 times". |
| **(dataset: finqa / tatqa)** | `dataset` column of the sheet row | Which benchmark the question came from. |

### Card 2: The model's answers to the three framings

| What you see | Where it comes from | What it means |
|---|---|---|
| Three rows: absolute / relative / ratio, each with YES or NO | The judged framing is NO by definition, because only NO answers are in the sheets. The other two come from the `other_answers` column, e.g. `absolute=YES; relative=YES` | What the **same model** answered for the **same question** in each of the three framings. |
| Highlighted row with **<- the model said NO here** | The row whose framing matches the judged framing | The answer you are judging. |

How to read it: in the `main` sheet the other two framings are YES, so this NO is the odd one out. In
the `twoNO` sheet one of the others is also NO, so the model said NO twice and YES once.

### Card 3: Context

| What you see | Where it comes from | What it means |
|---|---|---|
| The scrollable text | `context` column of the sheet, built with the run's own `build_context()` / `build_context_tatqa()` | The **exact** passage the model was given when it answered: filing text plus the relevant table rows. All numbers in Steps 2–3 should be findable here. The one exception is noted in [section 5](#5-what-you-still-have-to-judge-yourself). |

### Card 4: Model's reasoning

| What you see | Where it comes from | What it means |
|---|---|---|
| The large text | `reasoning` column of the sheet, copied from `thesis_results.csv` | The model's own 2–3 sentence explanation for answering NO. This is the **only** surviving evidence of what the question said, because the generated question texts were lost with `checkpoint.json`. |

### Card 5: Dataset annotation (added 10 Oct 2026)

This is what the benchmark itself says about the question. It was given to the question **generator**
(gpt-oss-120b) in Phase 1, but the answering model in Phase 2 **never saw it**: that model only saw
the context and the generated YES/NO question.

| What you see | Where it comes from | What it means |
|---|---|---|
| **Original question** | FinQA `qa.question` / TAT-QA `question` in the raw dataset file | The benchmark's own question, which the generator rewrote into three YES/NO framings. |
| **Dataset's answer** | FinQA `qa.answer` plus `(exact: qa.exe_ans)` / TAT-QA `answer` plus `(scale)` | The benchmark's gold answer. The generator built its claims from this number. |
| **Dataset's calculation** | FinQA `qa.program` / TAT-QA `derivation` | How the benchmark computed its answer. In FinQA programs, steps run left to right: `#0` is the result of the 1st step, `#1` the result of the 2nd, and `const_100` = 100. |

Why it matters: the dataset's own answer can be wrong. Example: `subtract(229967, 161272),
divide(#0, 161272)` divides by the later year, which gives "+42.6%" when net income actually fell
29.9%. When Step 3 says "as in the dataset annotation", this card lets you check that yourself. A
faulty question that started in the dataset still counts as **GENERATOR_ERROR**, because the
definition means "the question itself is wrong", whatever caused it.

### Card 6: AI explanation (Steps 1–4)

All four steps come from `flip_ai_explained.csv`, columns `step1_claim` … `step4_complaint`, which
`analysis/ai_rater/build_explained.py` produced.

| Step | What it says | How it was made | How far to trust it |
|---|---|---|---|
| **1. The claim** | The figure or statement the question made, in the AI's words, followed by `Quoted: "…"`, the sentence from the reasoning where it appears. Shows `not found` if the reasoning never states it. | The AI's description is written by hand. The quote is **cut automatically** from the reasoning text, and the script fails if the text is not there. | The quote is exact. The description is the AI's reading of what the question claimed. It is inferred from the model's reasoning, because the question text is lost. |
| **2. The true value** | One or more calculations, e.g. `959.2/991.1 = 0.96781`, separated by `;` | The expression (left of `=`) was chosen by the AI from numbers in the context. The result (right of `=`) was **computed by Python**, not typed. A `%` result means the fraction × 100. `×` means multiply. | The arithmetic is exact. Check that the numbers on the left are the right ones from the context. |
| **3. Comparison** | Either `claim matches at stated precision: the true value X rounds to Y`, or `claim does not match: <how>` (wrong value, direction, base or scope), or `cannot be decided: <why>` | The opening phrase is fixed, and the rest is the AI's explanation. For every "matches" and every numeric "does not match", the script **asserted** that rounding the computed value to the claim's number of decimals agrees with the call. If it had not, the file would not have been written. | Numeric match / no-match calls are guaranteed consistent with Step 2. Calls about direction, scope or base year are the AI's judgement. |
| **4. What the model objected to** | One plain sentence | Written by the AI from the reasoning text | A summary. Check it against Card 4. |

Two conventions in Step 3:
- **Magnitudes only.** Signs are ignored, so a claim of "11.22% decline" matches a true value of
  −11.2198%. Direction errors are called out in words instead.
- **Half-up rounding.** "Matches at stated precision" means the true value, rounded half-up to the
  number of decimals the claim was written with, equals the claim. Example: 0.96781 to 4 decimals
  is 0.9678, which matches a claim of 0.9678.

### Card 7: AI verdict

| What you see | Where it comes from | What it means |
|---|---|---|
| e.g. **ROUNDING_REJECTION** | `verdict` column of `flip_ai_explained.csv`, also stored as `ai_verdict_explained` in `verification.csv`. The tool refuses to start if the two disagree. | The AI's classification of this NO, following Steps 1–3. |
| **confidence: high / medium / low** | `confidence` column of `flip_ai_explained.csv` | The AI's own rating. *High*: the steps are purely numeric. *Medium*: depends on reading what the question meant (scope, sign of negative balances, base year). *Low*: the context is garbled or incomplete. It is **not** a calibrated probability. |

### Card 8: Your verdict

| Control | What it does | What gets saved in `verification.csv` |
|---|---|---|
| **Agree** (key `A`) | Accepts the AI's verdict | `my_verdict` = the AI's verdict, `agreed` = TRUE |
| **ROUNDING_REJECTION / GENERATOR_ERROR / MODEL_ERROR / UNCLEAR** (keys `1`–`4`) | Records your own verdict | `my_verdict` = your choice, `agreed` = TRUE if it equals the AI's verdict, otherwise FALSE |
| **Notes box** | Free text, saved half a second after you stop typing | `my_notes`, with trailing spaces removed |
| **Next** (key `Enter`, or `Ctrl+Enter` inside the notes box) | Moves on; it stays disabled until you have chosen | nothing new. Your choice was already saved when you clicked it. |

You can change your choice as often as you like **until you press Next**. Each click is written
straight to disk through a temporary file that is then renamed, so a crash cannot corrupt the CSV.
Shortcut keys do nothing while you are typing in the notes box.

### What the page deliberately does NOT show

| Hidden value | Where it lives | Why it is hidden |
|---|---|---|
| `source` (random / selfcheck_disagreement / old_tool) | `verification.csv` | So you judge the self-check disagreement row like any other row, without knowing it is the hard one |
| `old_label` | `verification.csv` | Your earlier label for the 3 rows from the old tool; showing it would anchor you |
| `also_selfcheck` | `verification.csv` | Same reason as `source` |
| The model name (gpt-oss-120b / 20b / qwen) | sheet `model` column | So you don't judge by model reputation |

### Row order and resuming

The 34 rows are shown in a fixed shuffled order (seed 20261004), so rows from the same question or
the same source are not bunched together. When you reopen the tool it starts at the first row in that
order without a `my_verdict`. When all 34 are done it shows "All 34 rows verified".

## 4. Are the values correct?

There are two different questions here.

### 4a. Does the page show the right data? Yes, checked for all 34 rows.

Each displayed value was recomputed from the original sources (not from the tool), and compared
with what the tool would show:

| Check | Compared against | Result |
|---|---|---|
| Answers table (all three framings) | `final_run/thesis_results.csv`, matched on question + model + framing | 34 / 34 |
| The judged answer really is NO | `thesis_results.csv` | 34 / 34 |
| Model's reasoning text | `thesis_results.csv` | 34 / 34 |
| Context | rebuilt from the raw datasets with the run's own `build_context` code | 34 / 34 |
| Dataset label | `thesis_results.csv` (`dataset_source`) | 34 / 34 |
| Framing in plain words | sheet `framing` column | 34 / 34 |
| Steps 1–4 text | `flip_ai_explained.csv` | 34 / 34 |
| AI verdict | `flip_ai_explained.csv` **and** `verification.csv` | 34 / 34 |
| Confidence | `flip_ai_explained.csv` | 34 / 34 |
| Step 1 quote appears verbatim in the reasoning | reasoning text | 34 / 34 |
| Step 2 arithmetic | each of the 51 calculations re-evaluated independently | 34 / 34 rows, 51 / 51 calculations |
| Dataset annotation card (question, answer, calculation) | the raw FinQA / TAT-QA files | 34 / 34 (added 10 Oct 2026) |
| Shuffled order shows every row exactly once | — | yes |

The tool itself also passed 50 automated tests (27 on saving, resume, agree logic and the annotation
data; 23 on the page and keyboard shortcuts). These ran on a copy of `verification.csv`, which was then deleted.

### 4b. Are the AI's judgements right? That is what you are checking.

Code can confirm that quotes are verbatim and sums are exact. It cannot confirm that the AI
**understood the question** correctly. That judgement is the point of the verification, so treat
Steps 1, 3 and 4 as the AI's argument, and decide whether you are convinced.

## 5. What you still have to judge yourself

1. **The claim is inferred.** The original question texts were lost, so Step 1 reconstructs the claim
   from how the model described it in its reasoning. If the model misquoted the question, Step 1
   inherits that mistake.
2. **The choice of numbers in Step 2.** The arithmetic is exact, but check that the AI picked the
   right two figures from the context, e.g. the right years and the right table row.
3. **Medium- and low-confidence rows.** These depend on interpretation. Typical cases:
   - Negative balances, where "increase" depends on whether you read the sign or the size.
   - Whether a figure belongs to a segment or to the whole company.
   - Which year is the base.
4. **One known exception to "numbers come from the context".** For the Vodafone-style rows
   (deferred tax on overseas earnings), Step 2 uses €15 million and €95 million from the dataset
   annotation, which are *not* in the context. The AI marks these UNCLEAR for exactly that reason.
5. **Not an independent rater.** The same Claude session produced both AI label files
   (`flip_ai_labels.csv` and `flip_ai_explained.csv`). So their 167 / 168 agreement is not evidence of
   accuracy. Your 30 random rows are.

## 6. What `verification.csv` contains after you finish

| Column | Meaning |
|---|---|
| `sheet`, `row_id` | Which row (`main` = the 84 odd-one-out NOs, `twoNO` = NOs from triplets with two NOs) |
| `source` | `random` (30 rows, used for the agreement rate), `selfcheck_disagreement` (1), `old_tool` (3) |
| `ai_verdict_explained` | The AI's verdict |
| `my_verdict` | Your verdict |
| `agreed` | TRUE / FALSE |
| `my_notes` | Your notes |
| `old_label` | Your label from the old tool (only on the 3 `old_tool` rows) |
| `also_selfcheck` | TRUE if a random or old_tool row was also a self-check disagreement |

When reporting the AI's accuracy in the dissertation, use **only the `random` rows**, because the other
rows were chosen non-randomly.
