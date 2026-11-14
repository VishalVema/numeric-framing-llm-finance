# Numeric Framing Sensitivity in LLM Financial Reasoning

Code, outputs and analysis for the MSc dissertation (Liverpool John Moores University, MSc Machine Learning & AI)
*Numeric Framing Sensitivity in Large Language Model Financial Reasoning: Measuring Answer and Reasoning Stability
Across Equivalent Representations*.

**Research question:** do LLMs give different answers, or different reasoning, when the same financial fact is stated
in absolute, relative or ratio form?

- **Main experiment:** 200 questions (150 FinQA, 50 TAT-QA) × 3 framings × 3 models = 1,800 calls via OpenRouter
  (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3-235b-a22b`).
- **Metrics:** answer consistency across framings (all-agree share, flip rates) and reasoning alignment (RAS, mean
  pairwise cosine similarity of `all-MiniLM-L6-v2` embeddings).
- **Follow-up studies:** equivalence classification of the questions, a prompt-template robustness run, an LLM-judge
  audit of RAS, and a graded-agreement (Likert) experiment.

Every number in the dissertation traces to a file in this repository.

## Layout

```
thesis_validation.py      main experiment pipeline: variant generation, 1,800-call run, ACS/RAS/flips, charts
final_run/                main-run outputs (thesis_results.csv, thesis_analysis.csv, summary, charts)
  diagnostics/            FinQA context truncation check
  rescore/                post-hoc rescoring: corrected all-agree shares, number-masked RAS, bootstrap CIs
analysis/                 post-hoc analysis scripts and their reports (no API calls unless stated)
  ai_rater/               classification of the NO answers in disagreeing triplets
  equivalence_v2/         rule-based + reviewed equivalence classification (PRIMARY analysis subset)
  robustness/             prompt-template robustness run: pre-registration, code, report
  ras_judge/              LLM-judge audit of RAS: pre-registration, prompts, judge outputs, report
  likert/                 graded-agreement (1-5 Likert) experiment: pre-registration, code, outputs, report
final_run_robustness/     outputs of the robustness run (pilot/ and rehearsal/ are NOT DATA)
reports/                  figures used in the dissertation and the verification-tool guide
data/                     dataset download instructions (raw data not included)
```

Each study folder under `analysis/` has its own pre-registration (`preregistration.md` or `prereg_likert.md`), with
dated amendments and SHA-256 hashes of the frozen files. Folders or files marked NOT DATA are pilots or rehearsals and
are not used in any result.

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows; use .venv/bin/pip elsewhere
cp .env.example .env                               # then set OPENROUTER_API_KEY (only needed for API runs)
```

Download the datasets as described in `data/README.md`.

## Running

Each script's docstring gives its exact command line. The main entry points:

```
# report scripts (no API calls; they rewrite the report next to them from the stored outputs)
python analysis/rescore_ras.py
python analysis/robustness/rb_analyze.py
python analysis/ras_judge/ras_judge_report.py
python analysis/likert/lk_analyze.py

# experiments (PAID API calls; need OPENROUTER_API_KEY; write to a new folder, never over the stored outputs)
python thesis_validation.py --data_path data/finqa --tatqa_path data/tatqa --out_dir <new_folder>
python analysis/robustness/rb_run.py --help
python analysis/likert/lk_run.py --help
```

## Known limitations

- The 600 framed question texts of the main run were not saved (the checkpoint was deleted at the end of the run), so
  they cannot be quoted or audited. The pipeline now writes `variants.json`; the robustness and Likert runs saved
  every variant.
- Re-running the experiments will not reproduce the stored answers exactly: two of the original models are no longer
  served on OpenRouter, and hosted models can change. The robustness run documents the substitutes it used.
- The variant validation gate checks structure only, not numeric equivalence (see the dissertation, Methodology).
