"""
ras_judge_report.py -- writes ras_judge_report.txt (preregistration.md §4, §9, §12, §14, §17).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\ras_judge_report.py

Judge 1 = google/gemini-4-argon; v2 prompt = PRIMARY (judge_calls.jsonl), v1 prompt = sensitivity (judge_calls_v1.jsonl).
Judge 2 = deepseek/deepseek-v4-pro-0813, v2 prompt (judge2_ds_calls.jsonl).  Author review (NOT BLIND):
author_review_judge.csv.  Bootstrap: 10,000 draws, a fresh numpy default_rng(20261019) per statistic, resampling
triplets (within each group for group comparisons).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge_agreement as ja

SEED, N_BOOT = 20261019, 10_000
LABELS = ["SAME", "SAME_LOGIC_DIFF_NUMBERS", "PARTLY_DIFFERENT", "DIFFERENT"]
SCORE = {"SAME": 3, "SAME_LOGIC_DIFF_NUMBERS": 2, "PARTLY_DIFFERENT": 1, "DIFFERENT": 0}
SHORT = {"SAME": "SAME", "SAME_LOGIC_DIFF_NUMBERS": "SLDN", "PARTLY_DIFFERENT": "PART_DIFF", "DIFFERENT": "DIFF"}
rd = lambda p: pd.read_csv(os.path.join(HERE, p), dtype=str, keep_default_na=False, encoding="utf-8-sig")
L = []
P = L.append


def parsed(path):
    out = {}
    for line in open(os.path.join(HERE, path), encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if d.get("parsed"):
                out[d["triplet_id"]] = d["parsed"]
    return out


def cost(path):
    return sum(float(json.loads(l).get("usage", {}).get("cost") or 0) for l in open(os.path.join(HERE, path), encoding="utf-8") if l.strip())


def rng():
    return np.random.default_rng(SEED)


def boot_share(x):
    x = np.asarray(x, float)
    idx = rng().integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_diff(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = rng()
    ix, iy = g.integers(0, len(x), (N_BOOT, len(x))), g.integers(0, len(y), (N_BOOT, len(y)))
    d = x[ix].mean(1) - y[iy].mean(1)
    return x.mean() - y.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng().integers(0, len(a), (N_BOOT, len(a)))
    v = np.array([spearman(a[i], b[i]) for i in idx])
    return spearman(a, b), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def pc(t):
    return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}%, {100 * t[2]:.1f}%]"


def rules(df, lab):
    """Rules (a), (b), (c) for one set of labels. df has group, ras; lab maps triplet_id -> label."""
    d = df[df.triplet_id.isin(lab)].copy()
    d["label"] = d.triplet_id.map(lab)
    d["D"] = d.label.isin(["PARTLY_DIFFERENT", "DIFFERENT"]).astype(float)
    gap, high = d[d.group == "GAP"], d[d.group == "HIGH"]
    a1 = boot_share(gap.D)
    a2 = boot_diff(gap.D, high.D)
    ok = a1[0] >= 0.5 and a2[0] > 0 and a2[1] > 0
    b = boot_spearman(d.ras.astype(float), d.label.map(SCORE))
    c = boot_share((gap.label == "SAME_LOGIC_DIFF_NUMBERS").astype(float))
    return {"n": len(d), "n_gap": len(gap), "n_high": len(high), "a1": a1, "a2": a2, "a_ok": ok, "b": b, "c": c, "d": d}


def dist(d, by):
    t = pd.crosstab(d[by], d.label).reindex(columns=LABELS, fill_value=0)
    return t


def main():
    s = rd("sample.csv")
    s = s[s.group.isin(["GAP", "MID", "HIGH"])].copy()
    v2, v1, j2 = parsed("judge_calls.jsonl"), parsed("judge_calls_v1.jsonl"), parsed("judge2_ds_calls.jsonl")
    lab = lambda m: {t: x["label"] for t, x in m.items()}
    R2, R1 = rules(s, lab(v2)), rules(s, lab(v1))

    P("=== RAS LLM-JUDGE AUDIT: REPORT ===")
    P("Pre-registration: analysis/ras_judge/preregistration.md (sections 1-18). No numbers below are typed by hand;")
    P("all are computed by ras_judge_report.py from the saved judge outputs and the author's review file.")
    P("")
    P("Sample: main-run model-question pairs on EQUIVALENT (v2) questions, complete triplets, all three answers agree.")
    P(f"  GAP (all pairs with RAS < 0.70) {int((s.group == 'GAP').sum())} | MID (0.70-0.85, random) "
      f"{int((s.group == 'MID').sum())} | HIGH (>= 0.85, random) {int((s.group == 'HIGH').sum())}   (seed 20261019)")
    P("Judge 1: google/gemini-4-argon, temperature 0, JSON. PRIMARY = v2 prompt (form-specific arithmetic counts as")
    P("  SAME_LOGIC_DIFF_NUMBERS; prereg §8); SENSITIVITY = v1 prompt (original wording). Judge sees only the 3 texts.")
    P(f"  valid labels: v2 {len(v2)}/121, v1 {len(v1)}/121 | cost v2 ${cost('judge_calls.jsonl'):.4f}, "
      f"v1 ${cost('judge_calls_v1.jsonl'):.4f}")
    P(f"Judge 2: deepseek/deepseek-v4-pro-0813, v2 prompt: {len(j2)}/121 valid, cost ${cost('judge2_ds_calls.jsonl'):.4f}")
    P("Ordinal score: SAME=3, SAME_LOGIC_DIFF_NUMBERS=2, PARTLY_DIFFERENT=1, DIFFERENT=0. D = PARTLY_DIFFERENT or DIFFERENT.")
    P(f"Bootstrap: {N_BOOT:,} draws, fresh default_rng({SEED}) per statistic, resampling triplets.")
    P("")

    P("--- Decision rules: v2 prompt (PRIMARY) vs v1 prompt (sensitivity), judge 1 ---")
    w = 44
    P(f"  {'':<{w}}{'v2 (primary)':<34}{'v1 (sensitivity)'}")
    P(f"  {'(a1) GAP share judged D':<{w}}{pc(R2['a1']):<34}{pc(R1['a1'])}")
    P(f"  {'      (rule: >= 50%)':<{w}}{('met' if R2['a1'][0] >= .5 else 'NOT met'):<34}{'met' if R1['a1'][0] >= .5 else 'NOT met'}")
    P(f"  {'(a2) D share GAP minus HIGH':<{w}}{pc(R2['a2']):<34}{pc(R1['a2'])}")
    P(f"  {'      (rule: > 0, CI excludes 0)':<{w}}{('met' if R2['a2'][0] > 0 and R2['a2'][1] > 0 else 'NOT met'):<34}"
      f"{'met' if R1['a2'][0] > 0 and R1['a2'][1] > 0 else 'NOT met'}")
    P(f"  {'(a)  HEADLINE SUPPORTED (a1 and a2)':<{w}}{('YES' if R2['a_ok'] else 'NO'):<34}{'YES' if R1['a_ok'] else 'NO'}")
    fb = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    P(f"  {'(b)  Spearman RAS vs ordinal score':<{w}}{fb(R2['b']):<34}{fb(R1['b'])}")
    P(f"  {'      (n triplets)':<{w}}{str(R2['n']):<34}{R1['n']}")
    P(f"  {'(c)  GAP share SAME_LOGIC_DIFF_NUMBERS':<{w}}{pc(R2['c']):<34}{pc(R1['c'])}")
    P("       ((c) is the 'same reasoning, different numbers' case and counts AGAINST the headline)")
    P("  Note: the sample is stratified by RAS, so (b) measures agreement across the sampled RAS range, not the population.")
    P("")

    P("--- Label counts per group (judge 1) ---")
    for name, R in (("v2 (primary)", R2), ("v1 (sensitivity)", R1)):
        t = dist(R["d"], "group").reindex(["GAP", "MID", "HIGH"])
        P(f"  {name}:  {'':<6}" + "".join(f"{SHORT[c]:>11}" for c in LABELS) + f"{'n':>6}")
        for g, row in t.iterrows():
            P(f"  {'':<16}{g:<6}" + "".join(f"{int(v):>11}" for v in row) + f"{int(row.sum()):>6}")
    P("")
    P("--- Label counts per answering model (judge 1, v2 primary; all groups) ---")
    t = dist(R2["d"], "model").reindex(["120b", "20b", "qwen"])
    P(f"  {'':<6}" + "".join(f"{SHORT[c]:>11}" for c in LABELS) + f"{'n':>6}")
    for m, row in t.iterrows():
        P(f"  {m:<6}" + "".join(f"{int(v):>11}" for v in row) + f"{int(row.sum()):>6}")
    P("  by model, GAP only (v2):")
    t = dist(R2["d"][R2["d"].group == "GAP"], "model").reindex(["120b", "20b", "qwen"]).fillna(0)
    for m, row in t.iterrows():
        P(f"  {m:<6}" + "".join(f"{int(v):>11}" for v in row) + f"{int(row.sum()):>6}")
    P("")

    P("--- Inter-judge check: judge 1 (Gemini, v2) vs judge 2 (DeepSeek, v2) ---")
    r = ja.compute()
    f4 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    P(f"  triplets labelled by both: {r['n']} of 121 (judge 2 missing: {', '.join(r['missing_j2']) or 'none'};"
      " empty replies after hidden reasoning used the whole token limit, twice)")
    P(f"  exact agreement (4 labels)        {pc(r['exact'])}")
    P(f"  Cohen's kappa (4 labels)          {f4(r['kappa'])}")
    P(f"  binary agreement (D vs not-D)     {pc(r['bin_agree'])}")
    P(f"  Cohen's kappa (binary)            {f4(r['bin_kappa'])}")
    both = sorted(set(v2) & set(j2))
    d2 = pd.DataFrame({"t": both, "j1": [v2[t]["label"] for t in both], "j2": [j2[t]["label"] for t in both]})
    d2["D1"], d2["D2"] = d2.j1.isin(["PARTLY_DIFFERENT", "DIFFERENT"]), d2.j2.isin(["PARTLY_DIFFERENT", "DIFFERENT"])
    gmap = dict(zip(s.triplet_id, s.group))
    d2["g"] = d2.t.map(gmap)
    P("  judge 2 on its own, same decision rules (descriptive; judge 1 stays primary):")
    g2 = {k: d2[d2.g == k] for k in ("GAP", "HIGH")}
    a1 = boot_share(g2["GAP"].D2.astype(float))
    a2 = boot_diff(g2["GAP"].D2.astype(float), g2["HIGH"].D2.astype(float))
    P(f"    GAP share D {pc(a1)} | GAP - HIGH {pc(a2)} | (a) {'YES' if a1[0] >= .5 and a2[0] > 0 and a2[1] > 0 else 'NO'}")
    P("  cross-table (rows judge 1, columns judge 2):")
    ct = pd.crosstab(d2.j1, d2.j2).reindex(index=LABELS, columns=LABELS, fill_value=0)
    P(f"  {'':<11}" + "".join(f"{SHORT[c]:>11}" for c in LABELS))
    for i, row in ct.iterrows():
        P(f"  {SHORT[i]:<11}" + "".join(f"{int(v):>11}" for v in row))
    P("")

    P("--- Author review of judge-1 labels (NOT BLIND: the author saw the judge's label and a plain-English explanation) ---")
    ar = rd("author_review_judge.csv")
    sv = rd("author_review_sample_v2.csv").set_index("triplet_id")
    ar["stratum"] = ar.triplet_id.map(sv["stratum"])
    k = int((ar.my_decision == "AGREE").sum())
    P(f"  agreed {k}/10 with judge 1's label (rows stratified: 5 judged SAME/SLDN, 5 judged PART_DIFF/DIFF; seed 20261021)")
    for st in ("SAME_SIDE", "DIFF_SIDE"):
        x = ar[ar.stratum == st]
        P(f"    {st}: {int((x.my_decision == 'AGREE').sum())}/{len(x)}")
    dis = ar[ar.my_decision == "DISAGREE"]
    if len(dis):
        P("  disagreements:")
        for r_ in dis.itertuples():
            P(f"    {r_.triplet_id} ({sv.at[r_.triplet_id, 'group']}, {sv.at[r_.triplet_id, 'model']}): judge 1 {r_.judge1_label}; "
              f"author comment: {r_.my_comment or '(none)'}")
    else:
        P("  disagreements: none")
    P("  This is a review, not an independent accuracy estimate; no CI is given for it.")
    P("")

    P("--- 3 example GAP triplets (the first 3 GAP triplets by id, fixed in advance, prereg §4) ---")
    for tid in ("G001", "G002", "G003"):
        row = s[s.triplet_id == tid].iloc[0]
        P(f"  {tid} | {row.question_id} | model {row.model} | RAS {row.ras}")
        for kk in "ABC":
            P(f"    {kk} ({row['framing_' + kk]}): {row['text_' + kk]}")
        P(f"    judge 1 v2: {v2[tid]['label']} - {v2[tid]['reason']}")
        P(f"    judge 1 v1: {v1[tid]['label']} - {v1[tid]['reason']}")
        P(f"    judge 2:    {(j2[tid]['label'] + ' - ' + j2[tid]['reason']) if tid in j2 else '(no valid reply)'}")
        P("")
    txt = "\n".join(L)
    open(os.path.join(HERE, "ras_judge_report.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
