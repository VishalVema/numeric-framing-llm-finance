# Equivalence rules v2 (frozen before the run; see preregistration.md §5 for the hash)

Inputs per question: the FinQA `program` or the TAT-QA `derivation`, and the question text. Nothing else.
Output: `EQUIVALENT`, `NON_EQUIVALENT` or `FLAG`, and the id of the rule that fired. Rules are applied **in the order
below**; the first that fires decides.

## A. Reading the calculation

The program or derivation is turned into one expression tree.

- **FinQA program**: steps `op(arg1, arg2)` separated by commas. `#n` = the result of step n; `const_k` = the
  constant k. `add` = +, `subtract` = -, `multiply` = x, `divide` = /. Any other op (`exp`, `greater`, `table_max`,
  `table_min`, `table_sum`, `table_average`) is kept by name. The last step is the answer.
- **TAT-QA derivation**: an arithmetic string. Before parsing: `$` and thousands commas are removed, `%` is dropped,
  and `(x)` around a lone number means a negative number.
- **Scaling is ignored**: in FinQA, a final multiplication or division by the *constant* `const_100`,
  `const_1000` or `const_1000000` (percentage or unit conversion); in TAT-QA, a final `* 100`. These are removed
  before the shape is read. A data value that happens to equal 100 is never treated as scaling. A minus sign on a
  single number keeps it a single value.

Shapes of one comparison of two values (a and b are data values, not constants):

| Shape | Form |
|---|---|
| S1 | a - b |
| S2 | (a - b) / b  or  (a - b) / a  (the divisor equals one of the two values) |
| S3 | a / b |
| S4 | a / b - 1  (the same comparison as S2, written as a ratio minus one) |

## B. Reading the question text (lower-cased)

- **Share wording**: "percentage of", "percent of", "portion", "proportion", "share of", "as a percent of total".
- **Change or comparison wording**: change, increase, decrease, growth / grow / grew, decline, difference,
  "from ... to ...", "compared to" / "compared with", "ratio of ... to ...". Inflections of these words count.
- **Two periods**: at least two different years (four-digit, 1900-2099), or a year range such as "2018-2019".
- **Two non-period entities**: "between ... and ...", "compared to/with", "versus" / "vs", or "from ... to ..."
  without two years.

## C. Rules, in order

| Id | Condition | Result |
|---|---|---|
| F0 | The calculation cannot be parsed | FLAG |
| N1 | No operation: a single value | NON_EQUIVALENT |
| N2 | Any addition, `table_sum`, `table_average`, or a division by the constant 2 (sum or average) | NON_EQUIVALENT |
| F2 | Share wording **and** the calculation is a comparison shape (S1-S4): conflicting signals | FLAG |
| N4 | Share wording (calculation not a comparison shape) | NON_EQUIVALENT |
| E1-E4 | Shape S1-S4 **and** change/comparison wording **and** two periods | EQUIVALENT |
| F3 | Shape S1-S4 and change/comparison wording, but the two sides are not two periods (two line items or entities the rules cannot tell apart) | FLAG |
| F4 | Shape S1-S4 without change/comparison wording, or without two periods/entities | FLAG |
| N3 | More than one comparison step (two or more subtractions/divisions between data values that do not form S1-S4) | NON_EQUIVALENT |
| F1 | Anything else (for example a product of two values, `exp`, `greater`, `table_max`, `table_min`) | FLAG |

Notes:
- "From ... to ..." with two years counts as both change wording and two periods.
- E-rules require years because a comparison of two different line items (e.g. two segments in one year) looks the
  same as a change over time in the calculation. Those go to the author as FLAG (F3) instead of being guessed.
