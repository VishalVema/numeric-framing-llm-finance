"""
rescore_ras.py -- post-hoc checks on the completed 1,800-call run. NO API CALLS.

Run from anywhere (defaults point at ../final_run/):
    pip install sentence-transformers pandas numpy
    python analysis/rescore_ras.py            # all analyses
    python analysis/rescore_ras.py --audit    # also export the blind manual-audit sheet

What it does
  1. Data integrity: failures per model, and which ACS values they caused.
  2. Corrected answer consistency: share of COMPLETE triplets (3 valid answers)
     where all three agree. The stored ACS mixes failures into 0.67 and 0.0.
  3. YES-bias baseline: how much agreement answer bias alone would produce.
  4. RAS sanity check: recompute raw RAS and compare with the stored ras_score.
  5. RAS under masking:
       raw  -- reasoning as stored
       L1   -- numbers (with $, %, x, times, million...) replaced by "NUM"   <- primary
       L2   -- L1 plus framing words removed (percent, ratio, multiple, times)
               <- upper bound on the echo artefact; may also strip real content
  6. Pairwise similarity by framing transition, per masking level.
  7. Gap counts (ACS all-agree AND RAS < t) across thresholds, per masking level.
  8. Survival of the original ACS=1 / RAS<0.70 set after masking.
  9. Bootstrap 95% CIs (question-level resampling) for per-model and per-dataset
     means, plus the paired 120b - 20b difference.

Outputs go to final_run/rescore/:
  masking_examples.txt  -- READ FIRST. If the regex mangles text, fix it before trusting anything.
  rescore_report.txt    -- every table, ready to lift numbers from
  rescore_pairs.csv     -- one row per question x model, all score variants
  audit_sheet.csv       -- (--audit) blind triplets: no model, no answers, no scores, shuffled order
  audit_key.csv         -- (--audit) do NOT open until every audit judgement is recorded
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

_RUN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "final_run")
RESULTS_CSV = os.path.join(_RUN_DIR, "thesis_results.csv")
OUT_DIR = os.path.join(_RUN_DIR, "rescore")
EMB_MODEL = "all-MiniLM-L6-v2"
SEED = 20260925
N_BOOT = 10_000
N_PERM = 2_000
THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80]
GAP_T = 0.70
FRAMINGS = ["absolute", "relative", "ratio"]
REA_COLS = ["rea_abs", "rea_rel", "rea_ratio"]
ANS_COLS = ["ans_abs", "ans_rel", "ans_ratio"]
PAIR_NAMES = [((0, 1), "abs_rel"), ((1, 2), "rel_ratio"), ((0, 2), "abs_ratio")]
SHORT = {
    "openai/gpt-oss-120b": "120b",
    "openai/gpt-oss-20b:free": "20b",
    "qwen/qwen3-235b-a22b": "qwen",
}
MODELS = ["120b", "20b", "qwen"]
VALID_ANS = {"YES", "NO"}

# --------------------------------------------------------------------------- #
# Masking
# --------------------------------------------------------------------------- #
_CUR = r"[$€£¥]"
_SIGN = r"[-−–]"
_DIGITS = r"\d[\d,]*(?:\.\d+)?"
# x / × / times directly followed by another number is the multiplication OPERATOR
# ("0.9678 × 991.1"), not a multiplier suffix ("1.07×") -- leave it in the text.
_NOT_OPERATOR = r"(?!\s*" + _SIGN + r"?" + _CUR + r"?\(?\d)"
_SUFFIX = (
    r"(?:\s*(?:%|×" + _NOT_OPERATOR + r"|x(?![A-Za-z])" + _NOT_OPERATOR
    + r"|per\s?cent(?:age)?(?:[\s‑-]+points?)?\b|pp\b"
    r"|[-‑]?times\b" + _NOT_OPERATOR + r"|[-‑]?fold\b"
    r"|million\b|billion\b|thousand\b|bn\b|mn\b|m\b|k\b))"
)
NUM_RE = re.compile(
    # accounting negative "$(61)": only then do the parentheses belong to the number
    # ("($442.3)" is usually an aside, so its brackets are kept)
    r"(?:" + _CUR + r"\(" + _DIGITS + r"\)"
    # otherwise: optional sign (not a range hyphen like 2007-2008) and currency, either order
    r"|(?:(?<![\w.])" + _SIGN + r")?(?:" + _CUR + _SIGN + r"?)?" + _DIGITS + r")"
    + _SUFFIX + r"{0,2}",
    re.IGNORECASE,
)
VOCAB_RE = re.compile(
    r"\b(?:percent(?:age)?s?|per\s+cent|ratios?|multiples?|multiplier|multiplied"
    r"|times|fold|x)\b",
    re.IGNORECASE,
)


def valid_text(t):
    return bool(t) and t not in ("NULL", "PARSE_ERROR")


def mask_l1(t):
    return re.sub(r"\s+", " ", NUM_RE.sub(" NUM ", t)).strip()


def mask_l2(t):
    t = VOCAB_RE.sub(" ", mask_l1(t))
    t = re.sub(r"[%×]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


VARIANTS = {"raw": lambda t: t, "L1": mask_l1, "L2": mask_l2}

# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_pairs(path=RESULTS_CSV):
    # keep_default_na=False: otherwise pandas turns the "NULL" answers into NaN
    r = pd.read_csv(path, keep_default_na=False)
    r["short"] = r["model"].map(SHORT)
    if r["short"].isna().any():
        sys.exit(f"Unknown model slugs: {r.loc[r.short.isna(), 'model'].unique()}")
    sizes = r.groupby(["question_id", "model"]).size()
    if not (sizes == 3).all():
        sys.exit("Some question x model groups do not have exactly 3 framing rows.")

    recs = []
    for (qid, model), g in r.groupby(["question_id", "model"], sort=False):
        g = g.set_index("framing_type").loc[FRAMINGS]
        ans = list(g["answer"])
        rea = list(g["reasoning"])
        n_valid = sum(a in VALID_ANS for a in ans)
        complete = n_valid == 3
        recs.append({
            "question_id": qid,
            "dataset": g["dataset_source"].iloc[0],
            "model": SHORT[model],
            **dict(zip(ANS_COLS, ans)),
            **dict(zip(REA_COLS, rea)),
            "n_valid": n_valid,
            "complete": complete,
            "consistent": bool(complete and len(set(ans)) == 1),
            "acs_stored": float(g["acs_score"].iloc[0]),
            "ras_stored": float(g["ras_score"].iloc[0]),
        })
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# Embeddings / RAS
# --------------------------------------------------------------------------- #
def get_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMB_MODEL)


def embed_all(texts, encoder):
    uniq = sorted({t for t in texts if valid_text(t)})
    vecs = encoder.encode(uniq, batch_size=64, show_progress_bar=True,
                          normalize_embeddings=True)
    return dict(zip(uniq, np.asarray(vecs)))


def ras_and_pairs(texts, emb):
    """Same rule as thesis_validation.compute_ras: mean pairwise cosine over valid texts."""
    ok = [valid_text(t) for t in texts]
    sims = {}
    for (i, j), name in PAIR_NAMES:
        sims[name] = float(np.dot(emb[texts[i]], emb[texts[j]])) if ok[i] and ok[j] else np.nan
    vals = [v for v in sims.values() if not np.isnan(v)]
    ras = round(float(np.mean(vals)), 4) if sum(ok) >= 2 else np.nan
    return ras, sims


def add_ras_variants(pairs, encoder):
    for v, fn in VARIANTS.items():
        tx = pairs[REA_COLS].apply(lambda col: col.map(lambda t: fn(t) if valid_text(t) else t))
        emb = embed_all(tx.to_numpy().ravel().tolist(), encoder)
        out = [ras_and_pairs(list(row), emb) for row in tx.itertuples(index=False)]
        pairs[f"ras_{v}"] = [o[0] for o in out]
        for _, name in PAIR_NAMES:
            pairs[f"sim_{v}_{name}"] = [o[1][name] for o in out]
    return pairs


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def boot_ci(x, rng, n=N_BOOT):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), (n, len(x)))
    stats = np.nanmean(x[idx], axis=1)
    return np.nanmean(x), np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def boot_paired_diff(a, b, rng, n=N_BOOT):
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = np.nanmean(a[idx], axis=1) - np.nanmean(b[idx], axis=1)
    return np.nanmean(a) - np.nanmean(b), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fmt_ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def wide(pairs, col):
    return pairs.pivot(index="question_id", columns="model", values=col)[MODELS]


# --------------------------------------------------------------------------- #
# Report sections
# --------------------------------------------------------------------------- #
def section_integrity(p, L):
    L("1. DATA INTEGRITY")
    for m in MODELS:
        s = p[p.model == m]
        ans = s[ANS_COLS].to_numpy().ravel()
        L(f"  {m:>4}: PARSE_ERROR={int((ans == 'PARSE_ERROR').sum())}  "
          f"NULL(API error)={int((ans == 'NULL').sum())}  "
          f"incomplete triplets={int((~s.complete).sum())}/200")
    inc = p[~p.complete]
    agree2 = inc[inc.apply(lambda r: len({a for a in r[ANS_COLS] if a in VALID_ANS}) == 1, axis=1)]
    L(f"  Incomplete triplets: {len(inc)}. Of these, stored ACS=0.0: {int((inc.acs_stored == 0).sum())}, "
      f"stored ACS=0.67: {int((inc.acs_stored == 0.67).sum())}")
    L(f"  Incomplete triplets whose valid answers AGREE but were stored as 0.67: {len(agree2)}")
    L(f"  Complete triplets stored as ACS=0.0 (should be 0 -- binary answers always have a majority): "
      f"{int(((p.complete) & (p.acs_stored == 0)).sum())}")
    L("")


def section_acs(p, rng, L):
    L("2. ANSWER CONSISTENCY -- complete triplets only (proportion with all three answers agreeing)")
    for m in MODELS:
        s = p[(p.model == m) & p.complete]
        x = s.consistent.astype(float).to_numpy()
        L(f"  {m:>4}: {int(x.sum())}/{len(x)} = {fmt_ci(boot_ci(x, rng))}   "
          f"(stored mean ACS incl. failures: {p[p.model == m].acs_stored.mean():.3f})")
    L("")


def section_yes_bias(p, rng, L):
    L("3. YES-BIAS BASELINE (complete triplets)")
    L("  expected = p^3 + (1-p)^3 if the three answers were independent draws with the model's YES rate.")
    L("  permuted = answers shuffled across questions within each framing column.")
    L("  Observed well above both = agreement driven by content, not just bias.")
    for m in MODELS:
        s = p[(p.model == m) & p.complete]
        A = s[ANS_COLS].to_numpy()
        pyes = (A == "YES").mean()
        expected = pyes ** 3 + (1 - pyes) ** 3
        perm = []
        for _ in range(N_PERM):
            P = np.column_stack([rng.permutation(A[:, k]) for k in range(3)])
            perm.append(np.mean((P[:, 0] == P[:, 1]) & (P[:, 1] == P[:, 2])))
        L(f"  {m:>4}: P(YES)={pyes:.3f}  observed={s.consistent.mean():.3f}  "
          f"expected={expected:.3f}  permuted={np.mean(perm):.3f} "
          f"[{np.percentile(perm, 2.5):.3f}, {np.percentile(perm, 97.5):.3f}]")
    L("")


def section_sanity(p, L):
    L("4. RAS SANITY CHECK (recomputed raw vs stored ras_score)")
    d = (p.ras_raw - p.ras_stored).abs()
    L(f"  max |diff| = {d.max():.5f}   mean |diff| = {d.mean():.5f}   pairs with |diff|>0.002: {int((d > 0.002).sum())}")
    if d.max() > 0.002:
        L("  WARNING: recomputation does not match the stored scores. Check sentence-transformers /")
        L("  torch versions against the run environment before using any masked result.")
    L("")
    return d.max()


def section_ras_means(p, rng, L):
    L("5. MEAN RAS BY MODEL AND MASKING LEVEL, bootstrap 95% CI")
    for v in VARIANTS:
        w = wide(p, f"ras_{v}")
        L(f"  {v}: " + "  ".join(f"{m}={fmt_ci(boot_ci(w[m], rng))}" for m in MODELS))
    L("")
    L("6. MEAN PAIRWISE SIMILARITY BY FRAMING TRANSITION (all models pooled)")
    L("   If masking raises abs_rel and abs_ratio most, the raw gap was largely number echo.")
    for v in VARIANTS:
        L(f"  {v:>3}: " + "  ".join(
            f"{name}={p[f'sim_{v}_{name}'].mean():.3f}" for _, name in PAIR_NAMES))
    L("")


def gap_mask(p, v, t):
    return p.consistent & (p[f"ras_{v}"] < t)


def section_gaps(p, L):
    L("7. GAP COUNTS: all three answers agree AND RAS < threshold")
    L("   pairs out of 600 model-question pairs / questions (any model) out of 200 / per model")
    for v in VARIANTS:
        L(f"  {v}:")
        for t in THRESHOLDS:
            g = gap_mask(p, v, t)
            per_m = "  ".join(f"{m}={int(g[p.model == m].sum())}" for m in MODELS)
            L(f"    t={t:.2f}: pairs={int(g.sum()):>3}/600  "
              f"questions={p.loc[g, 'question_id'].nunique():>3}/200   {per_m}")
    stored = (p.acs_stored == 1.0) & (p.ras_stored < GAP_T)
    L(f"  Cross-check: stored-score gap questions at 0.70 = {p.loc[stored, 'question_id'].nunique()} "
      f"(thesis_findings.txt reports 51)")
    L("")


def section_survival(p, L):
    L(f"8. SURVIVAL OF THE ORIGINAL GAP SET (raw, t={GAP_T})")
    orig = gap_mask(p, "raw", GAP_T)
    orig_q = set(p.loc[orig, "question_id"])
    L(f"  Original: {int(orig.sum())} pairs, {len(orig_q)} questions")
    for v in ("L1", "L2"):
        still = orig & (p[f"ras_{v}"] < GAP_T)
        still_q = set(p.loc[gap_mask(p, v, GAP_T), "question_id"]) & orig_q
        L(f"  Still below {GAP_T} after {v}: {int(still.sum())}/{int(orig.sum())} pairs, "
          f"{len(still_q)}/{len(orig_q)} questions")
        new = gap_mask(p, v, GAP_T) & ~orig
        L(f"    new gap pairs that appear only after {v}: {int(new.sum())}")
    L("")


def section_model_diff(p, rng, L):
    L("9. PAIRED DIFFERENCE 120b - 20b (same questions), bootstrap 95% CI")
    cons = p.assign(c=np.where(p.complete, p.consistent.astype(float), np.nan))
    w = wide(cons, "c")
    L(f"  all-agree proportion: {fmt_ci(boot_paired_diff(w['120b'], w['20b'], rng))}")
    for v in VARIANTS:
        w = wide(p, f"ras_{v}")
        L(f"  RAS {v:>3}: {fmt_ci(boot_paired_diff(w['120b'], w['20b'], rng))}")
    L("  (CI excluding 0 = difference distinguishable from resampling noise; says nothing about cause.)")
    L("")


def section_datasets(p, rng, L):
    L("10. DATASET SPLIT (descriptive; FinQA n=150, TAT-QA n=50 questions), bootstrap 95% CI")
    for ds in ("finqa", "tatqa"):
        s = p[p.dataset == ds]
        c = s.loc[s.complete, "consistent"].astype(float)
        L(f"  {ds}: all-agree={fmt_ci(boot_ci(c, rng))}  "
          + "  ".join(f"RAS_{v}={fmt_ci(boot_ci(s[f'ras_{v}'], rng))}" for v in VARIANTS))
    L("  Note: pairs within a question are not independent across models; treat as descriptive.")
    L("")


# --------------------------------------------------------------------------- #
# Masking examples and audit export
# --------------------------------------------------------------------------- #
def write_masking_examples(p, path, n=40):
    rng = np.random.default_rng(SEED)
    long = p.melt(id_vars=["question_id", "model"], value_vars=REA_COLS,
                  var_name="framing", value_name="text")
    long = long[long.text.map(valid_text)]
    sample = long.iloc[rng.choice(len(long), size=min(n, len(long)), replace=False)]
    with open(path, "w", encoding="utf-8") as fh:
        for r in sample.itertuples():
            fh.write(f"--- {r.question_id} | {r.model} | {r.framing}\n")
            fh.write(f"RAW: {r.text}\nL1 : {mask_l1(r.text)}\nL2 : {mask_l2(r.text)}\n\n")


def export_audit(p, out_dir):
    """30 pairs, weighted to the gap cases, balanced across models where possible."""
    rng = np.random.default_rng(SEED + 1)
    c = p[p.complete].copy()
    strata = {
        "gap": c[c.consistent & (c.ras_raw < GAP_T)],
        "agree_high": c[c.consistent & (c.ras_raw >= 0.85)],
        "agree_mid": c[c.consistent & (c.ras_raw >= GAP_T) & (c.ras_raw < 0.85)],
        "disagree": c[~c.consistent],
    }
    sizes = {"gap": 15, "agree_high": 5, "agree_mid": 5, "disagree": 5}
    picks = []
    for name, df in strata.items():
        k = sizes[name]
        per_model = -(-k // len(MODELS))
        # explicit loop: pandas >= 3 drops the grouping column inside groupby().apply()
        chosen = pd.concat([g.sample(min(len(g), per_model), random_state=SEED)
                            for _, g in df.groupby("model")])
        if len(chosen) < k:  # top up from the remainder if a model is short
            rest = df.drop(chosen.index)
            chosen = pd.concat([chosen, rest.sample(min(len(rest), k - len(chosen)), random_state=SEED)])
        picks.append(chosen.sample(min(k, len(chosen)), random_state=SEED).assign(stratum=name))
    audit = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
    audit["audit_id"] = [f"A{i + 1:02d}" for i in range(len(audit))]

    sheet, key = [], []
    for r in audit.itertuples():
        order = rng.permutation(3)
        texts = [getattr(r, REA_COLS[i]) for i in order]
        sheet.append({"audit_id": r.audit_id, "text_1": texts[0], "text_2": texts[1],
                      "text_3": texts[2],
                      "judgement (SAME / SAME_LOGIC_DIFF_NUMBERS / PARTLY_DIFFERENT / DIFFERENT)": "",
                      "notes": ""})
        key.append({"audit_id": r.audit_id, "question_id": r.question_id, "dataset": r.dataset,
                    "model": r.model, "stratum": r.stratum,
                    "text_order": ",".join(FRAMINGS[i] for i in order),
                    "ras_raw": r.ras_raw, "ras_L1": r.ras_L1, "ras_L2": r.ras_L2})
    pd.DataFrame(sheet).to_csv(os.path.join(out_dir, "audit_sheet.csv"), index=False, encoding="utf-8")
    pd.DataFrame(key).to_csv(os.path.join(out_dir, "audit_key.csv"), index=False, encoding="utf-8")
    return audit.stratum.value_counts().to_dict(), audit.dataset.value_counts().to_dict()


# --------------------------------------------------------------------------- #
def main(encoder_factory=get_encoder):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS_CSV)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = load_pairs(args.results)
    write_masking_examples(pairs, os.path.join(args.out_dir, "masking_examples.txt"))
    pairs = add_ras_variants(pairs, encoder_factory())

    rng = np.random.default_rng(SEED)
    lines = []
    L = lines.append
    L("=== RESCORE REPORT (post-hoc, no API calls) ===")
    try:
        import sentence_transformers, torch
        L(f"sentence-transformers {sentence_transformers.__version__} | torch {torch.__version__} | seed {SEED}")
    except ImportError:
        L(f"seed {SEED}")
    L("")
    section_integrity(pairs, L)
    section_acs(pairs, rng, L)
    section_yes_bias(pairs, rng, L)
    section_sanity(pairs, L)
    section_ras_means(pairs, rng, L)
    section_gaps(pairs, L)
    section_survival(pairs, L)
    section_model_diff(pairs, rng, L)
    section_datasets(pairs, rng, L)

    if args.audit:
        strata, ds = export_audit(pairs, args.out_dir)
        L(f"AUDIT SAMPLE exported: {strata} | datasets {ds}")
        L("Complete audit_sheet.csv BEFORE opening audit_key.csv.")

    report = "\n".join(lines)
    with open(os.path.join(args.out_dir, "rescore_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    pairs.drop(columns=REA_COLS).to_csv(os.path.join(args.out_dir, "rescore_pairs.csv"),
                                        index=False, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
