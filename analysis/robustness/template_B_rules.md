# Template B: what it must cover

> **Used (18 Oct 2026):** template B (`template_B.txt`) was drafted in a separate assistant session from this
> rules file only, without access to template A, and reviewed and approved by the author. No example multiplier
> is used (rule 13). SHA-256 `f78e5a3311f8dc7cbacbbfc3f35c363c738511f293d0d843886c81bc9164b725`.

Template B is written by the student (pre-registration amendment 12). It must ask the generator for exactly what
condition A asks for, in independent wording. These rules describe requirements; they are deliberately not
phrased like the original prompt, so do not copy sentences from here either.

## Inputs (fixed by the code)

1. It contains the three slots `{question}`, `{context}` and `{exe_ans}`, each at least once, and no other
   `{...}` slot. They are filled with the dataset's question, the text passage the models will see, and the
   dataset's answer.
2. Any literal curly bracket (for example in a JSON example) is written doubled: `{{` and `}}`.

## Task content (must match condition A, nothing more, nothing less)

3. Ask for three yes/no questions built from the one fact in the dataset answer.
4. One question per numeric form:
   - an amount in money or in the data's own unit;
   - a percentage;
   - a multiplier (a "times" figure).
5. Each question can be answered with YES or NO.
6. The three questions state the same fact.
7. The direction of the change is kept: a rise stays a rise and a fall stays a fall.
8. The entity (company) and the period(s) are the same in all three.

## Output format (fixed by the code)

9. The reply is a JSON object and nothing else (no text before or after it).
10. It has exactly four keys, spelled exactly `absolute`, `relative`, `ratio`, `ground_truth`. The first three hold
    the question texts for the amount, percentage and multiplier forms respectively.
11. `ground_truth` holds `YES` or `NO`: the correct answer to the questions.

## Leave out (would make B differ from A in more than wording)

12. No guidance on rounding, decimal places or precision.
13. Example figures: condition A shows one example multiplier. Either give one example of the multiplier form
    using a number of your own (not A's), or give none. Both are acceptable; the choice will be noted, because an
    example number can nudge the figures the generator writes.
14. No added rules (for example about wording style, length, or which figure to choose) and none of A's rules dropped.

## What the check will do (part b)

- Automatic: slots, brackets, `str.format` with test values, the four key names, and any run of 4+ words shared
  with the original template (reported, not rewritten).
- By reading: whether rules 3-14 are each covered. Only gaps are reported; your wording is not changed.
