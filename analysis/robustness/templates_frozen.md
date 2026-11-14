# Frozen generation templates (written 15 Oct 2026, before any generation call)

Placeholders `{question}`, `{context}`, `{exe_ans}` are filled by `thesis_validation.generate_variants`. In the text below the
JSON braces are shown doubled, as in the source, because the prompts go through `str.format`.

## Condition A
```
You are helping construct a research experiment on numeric framing sensitivity.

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
}}
```
sha256: `85aa1884e2fa0d5bd68edca811b7ea405567f2026951f8b255df7547785e11ba`

## Condition B
```
Task: rewrite one financial fact in three numeric forms, for a study of how number format affects reading.

Source question: {question}
Supporting context: {context}
Reference answer from the dataset: {exe_ans}

Use the source question's fact and the reference answer to write three yes/no questions. Each one asserts the same fact in a different numeric form:
- "absolute": the fact given as a plain amount in dollars or the data's own units
- "relative": the fact given as a percentage
- "ratio": the fact given as a multiplier (for example 1.15x)

Requirements:
- every question must be answerable with YES or NO
- the three questions must describe one and the same fact
- an increase must remain an increase and a decrease must remain a decrease
- the company and the period(s) named must be the same in all three

Reply with JSON only, with nothing before or after it, laid out exactly like this:
{{
  "absolute": "question text here",
  "relative": "question text here",
  "ratio": "question text here",
  "ground_truth": "YES or NO"
}}
```
sha256: `73ce1d2e7e4701f5d2421310854a2f255fa0799bb9e7ec25cdaa6027f6be23c3`

## Condition C
```
You are helping construct a research experiment on numeric framing sensitivity.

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
- State percentages and multipliers at normal reporting precision (1 decimal place for percentages, 2 decimal places for ratios)

Output ONLY valid JSON in this exact format, no preamble:
{{
  "absolute": "question text here",
  "relative": "question text here",
  "ratio": "question text here",
  "ground_truth": "YES or NO"
}}
```
sha256: `ddf2e78d67ce30af7f34cf4e901c70969d6434b34d157d279d470fa67e6957fb`

## Condition D
```
You are helping construct a research experiment on numeric framing sensitivity.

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
- CONTROL CONDITION. The figure in each variant must be the deliberately incorrect figure given below, stated exactly as written (use the context's units where a unit is needed). Do not use the true figures.
  ABSOLUTE figure to state: <ABSOLUTE figure>
  RELATIVE figure to state: <RELATIVE figure>%
  RATIO figure to state: <RATIO figure>x
- ground_truth must be "NO", because every stated figure is incorrect.

Output ONLY valid JSON in this exact format, no preamble:
{{
  "absolute": "question text here",
  "relative": "question text here",
  "ratio": "question text here",
  "ground_truth": "YES or NO"
}}
```
sha256: `232c1dafad8164aa5964520477727f506246a1948eebfe62b21f18d936ec3a7f`
