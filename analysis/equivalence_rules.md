# Equivalence rules for the 200 experiment questions

Written 11 Oct 2026, **before** any question was classified (pre-registration recorded in CLAUDE.md §6,
item 1d). The primary analysis uses the EQUIVALENT group; all 200 questions are reported as secondary.

## Why this matters

The experiment asks one fact in three framings: absolute (dollar amount), relative (percentage) and
ratio (multiplier). The three framings are only the *same fact* when the dataset's answer is a
**comparison of two values of the same quantity**. Then "rose by $X", "rose by Y%" and "was Z times"
are three ways of saying one thing.

When the dataset's answer is a single amount, a sum, an average or a share, there is no natural
percentage or multiplier form. The question generator then has to *invent* a comparison for the
relative and ratio versions, and the three versions become different facts.

## Groups

**EQUIVALENT.** The dataset answer is a change between two values of the **same quantity**:
- a difference (`a − b`), a percentage change (`(a − b) / b`) or a ratio (`a / b`)
- of the same line item at two dates (e.g. net revenue 2008 vs 2007), **or**
- of the same measure for two comparable entities (e.g. operating-profit increase of segment A vs segment B).

**NON_EQUIVALENT.** Any of:
- a single value (e.g. "what is the 2018 total of …")
- a sum of values (`a + b`)
- an average (`(a + b) / 2`)
- a share of a total (part ÷ whole, e.g. "what percentage of total obligations is due within one year")
- a ratio or difference of **different** line items (e.g. total assets vs goodwill; FX impact vs asset value)
- multi-step arithmetic beyond one comparison (e.g. a difference of differences, a product of rates)

**AMBIGUOUS.** Cannot be decided from the FinQA program / TAT-QA derivation and the question text. Examples:
- the program and the question disagree about what is compared
- the operands cannot be matched to two values of one quantity from the question text

## How each question is classified

1. Read the FinQA `qa.program` or the TAT-QA `derivation`, and the dataset's question text.
2. **Structure.** Identify the arithmetic: a single subtraction or division (one comparison), a
   subtraction followed by a division by one of its operands (a percentage change), or anything else.
3. **Quantity.** From the question text, decide whether the two operands are the **same quantity**
   (same line item at two dates, or the same measure for comparable entities). A pre-computed change
   divided by its base value (e.g. FinQA `divide(13, 167)` where 13 is the change in ATOI and 167 the
   prior ATOI) counts as a percentage change of the same quantity.
4. Assign the group and record a one-line reason.
5. Where a rule-based first pass is used, every question is reviewed by hand. Hand decisions are marked
   in the reason column.

Shares of a total are NON_EQUIVALENT even though they are a single division. "Part ÷ whole" compares two
different quantities, and its relative and ratio forms are not interchangeable restatements of a change.
