"""
lk_analyze.py -- Likert experiment analysis (prereg_likert.md §10-§12, amendments 3-6).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\likert\\lk_analyze.py
    .venv\\Scripts\\python.exe analysis\\likert\\lk_analyze.py --dir <folder> --out <report> --fig <png>   (offline test)

Reads analysis/likert/full/calls.jsonl (final record per call = its last attempt), variants.csv, final_run/thesis_results.csv.
Refuses to report the real run if prereg_likert.md changed after the full run started (run_config.json) or if the
folder is a pilot (NOT_DATA.txt).  Writes analysis/likert/likert_report.txt and analysis/likert/figs/fig_likert.png.

Question sets: ALL = the 72 questions; EXACT = ALL minus the TRUE-ratio questions whose 2-dp ratio misstates the change
by > 15% (amendment 3.2); FALSE_PRIMARY = ALL minus questions with a one-unit fallback FALSE row (amendment 3.1).
Bootstrap: 10,000 draws, questions resampled with replacement, a fresh default_rng(20261026) per statistic, percentile CI.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lk_common as lk  # noqa: E402
from lk_common import rc  # noqa: E402

warnings.filterwarnings("ignore")
N_BOOT = 10_000
FR = lk.FRAMINGS
PAIRS = [("absolute", "relative", "abs-rel"), ("relative", "ratio", "rel-ratio"), ("absolute", "ratio", "abs-ratio")]
MARGIN = 0.25
EXACT_OUT = ["GS/2013/page_47.pdf-2", "ETR/2013/page_28.pdf-1", "ADI/2016/page_61.pdf-2"]
MAIN_SLOT = {"openai/gpt-oss-120b": "openai/gpt-oss-120b", "openai/gpt-oss-20b": "openai/gpt-oss-20b:free",
             "qwen/qwen3-235b-a22b-thinking-2507": "qwen/qwen3-235b-a22b"}


# ------------------------------------------------------------------------------------------------ helpers
def fp(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def f3(x):
    return "NA" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def boot(fn, n_items):
    """Percentile CI of fn(idx) over N_BOOT resamples of item indices (fresh rng per statistic)."""
    rng = np.random.default_rng(lk.SEED)
    vals = []
    for _ in range(N_BOOT):
        v = fn(rng.integers(0, n_items, n_items))
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ci(est, lo_hi, pct=False):
    k = 100 if pct else 1
    d = 1 if pct else 3
    return f"{k * est:.{d}f} [{k * lo_hi[0]:.{d}f}, {k * lo_hi[1]:.{d}f}]"


# ------------------------------------------------------------------------------------------------ tests
def rm_anova(x):
    n, k = x.shape
    gm = x.mean()
    ss_s = k * ((x.mean(axis=1) - gm) ** 2).sum()
    ss_f = n * ((x.mean(axis=0) - gm) ** 2).sum()
    ss_t = ((x - gm) ** 2).sum()
    ss_e = ss_t - ss_s - ss_f
    df1, df2 = k - 1, (k - 1) * (n - 1)
    if ss_e <= 1e-12:
        return {"ok": False, "why": "SS_error = 0 (no within-question variation beyond the framing means)"}
    F = (ss_f / df1) / (ss_e / df2)
    S = np.cov(x, rowvar=False)
    C = np.eye(k) - np.ones((k, k)) / k
    Sc = C @ S @ C
    den = (k - 1) * np.trace(Sc @ Sc)
    eps = min(1.0, max(1 / (k - 1), np.trace(Sc) ** 2 / den)) if den > 0 else float("nan")
    p = stats.f.sf(F, df1, df2)
    p_gg = stats.f.sf(F, eps * df1, eps * df2) if not math.isnan(eps) else float("nan")
    return {"ok": True, "F": F, "df1": df1, "df2": df2, "eps": eps, "p": p, "p_gg": p_gg,
            "eta_p": ss_f / (ss_f + ss_e)}


def paired_t(d):
    n = len(d)
    if n < 2 or np.all(d == d[0]):
        return {"ok": False}
    t, p = stats.ttest_rel(d, np.zeros(n))
    return {"ok": True, "t": t, "df": n - 1, "p": p, "dz": d.mean() / d.std(ddof=1)}


def tost(d):
    n, m = len(d), d.mean()
    if n < 2 or np.all(d == d[0]):
        return {"ci": (m, m), "p": float("nan"), "equiv": abs(m) < MARGIN}
    se = d.std(ddof=1) / math.sqrt(n)
    tc = stats.t.ppf(0.95, n - 1)
    p_lo = stats.t.sf((m + MARGIN) / se, n - 1)
    p_hi = stats.t.cdf((m - MARGIN) / se, n - 1)
    p = max(p_lo, p_hi)
    return {"ci": (m - tc * se, m + tc * se), "p": p, "equiv": p < 0.05}


def wilcoxon(d):
    nz = d[d != 0]
    if len(nz) == 0:
        return {"ok": False, "n_nz": 0}
    r = stats.rankdata(np.abs(nz))
    tp, tm = r[nz > 0].sum(), r[nz < 0].sum()
    res = stats.wilcoxon(d, zero_method="wilcox", method="auto")
    return {"ok": True, "n_nz": len(nz), "W": res.statistic, "p": res.pvalue, "r_rb": (tp - tm) / (tp + tm)}


def friedman(x):
    n, k = x.shape
    if np.all(x == x[:, [0]]):
        return {"ok": False}
    try:
        chi, p = stats.friedmanchisquare(*[x[:, j] for j in range(k)])
    except Exception:  # noqa: BLE001
        return {"ok": False}
    if math.isnan(chi):
        return {"ok": False}
    return {"ok": True, "chi2": chi, "df": k - 1, "p": p, "W": chi / (n * (k - 1))}


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    gt = (a[:, None] > b[None, :]).mean()
    eq = (a[:, None] == b[None, :]).mean()
    return gt + 0.5 * eq


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in ("YES", "NO"))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ------------------------------------------------------------------------------------------------ data
def load(folder):
    recs = [json.loads(l) for l in open(os.path.join(folder, "calls.jsonl"), encoding="utf-8") if l.strip()]
    last = {}
    for d in recs:
        last[(d["condition"], d["question_id"], d["model"], d["framing"])] = d
    fin = pd.DataFrame([{"condition": k[0], "question_id": k[1], "model": k[2], "framing": k[3],
                         "status": d["status"], "rating": int(d["rating"]) if d["status"] == "OK" else np.nan}
                        for k, d in last.items()])
    return recs, fin


def wide(fin, model, cond, qs):
    d = fin[(fin.model == model) & (fin.condition == cond) & fin.question_id.isin(qs)]
    w = d.pivot_table(index="question_id", columns="framing", values="rating", aggfunc="first")
    for f in FR:
        if f not in w:
            w[f] = np.nan
    return w[FR]


# ------------------------------------------------------------------------------------------------ report blocks
def block_tests(L, x, ids, title):
    """(a)-(c) plus descriptives on an n x 3 array of complete triplets."""
    n = len(x)
    L.append(f"    {title}: complete triplets n = {n}")
    if n < 3:
        L.append("      too few complete triplets - tests not run")
        return {}
    out = {"n": n}
    for j, f in enumerate(FR):
        m = x[:, j].mean()
        c = boot(lambda idx, j=j: x[idx, j].mean(), n)
        cnt = Counter(x[:, j].astype(int))
        out[f] = (m, c, cnt)
        L.append(f"      {f:<8} mean {ci(m, c)}   ratings 1-5: " + " ".join(f"{i}:{cnt.get(i, 0)}" for i in range(1, 6)))
    a = rm_anova(x)
    if a["ok"]:
        L.append(f"      (a) RM-ANOVA F({a['df1']}, {a['df2']}) = {a['F']:.3f}, p = {fp(a['p'])}; Greenhouse-Geisser "
                 f"eps = {a['eps']:.3f}, df ({a['eps'] * a['df1']:.2f}, {a['eps'] * a['df2']:.2f}), p_GG = {fp(a['p_gg'])}; "
                 f"partial eta^2 = {a['eta_p']:.3f}")
    else:
        L.append(f"      (a) RM-ANOVA not computable: {a['why']}")
    fr = friedman(x)
    L.append(f"      (b) Friedman chi2({fr['df']}) = {fr['chi2']:.3f}, p = {fp(fr['p'])}, Kendall's W = {fr['W']:.3f}"
             if fr["ok"] else "      (b) Friedman not computable (every question rated identically across framings)")
    for a_, b_, lab in PAIRS:
        ia, ib = FR.index(a_), FR.index(b_)
        d = x[:, ia] - x[:, ib]
        md = d.mean()
        mc = boot(lambda idx, ia=ia, ib=ib: (x[idx, ia] - x[idx, ib]).mean(), n)
        t = paired_t(d)
        w = wilcoxon(d)
        e = tost(d)
        ts = (f"t({t['df']}) = {t['t']:.3f}, p = {fp(t['p'])}, Bonf p = {fp(min(1, 3 * t['p']))}, d_z = {t['dz']:.3f}"
              if t["ok"] else "t not computable (all differences equal)")
        ws = (f"Wilcoxon W = {w['W']:.1f} (non-zero n = {w['n_nz']}), p = {fp(w['p'])}, Bonf p = {fp(min(1, 3 * w['p']))}, "
              f"r_rb = {w['r_rb']:.3f}" if w["ok"] else "Wilcoxon not computable (no non-zero difference)")
        es = (f"TOST +/-{MARGIN}: 90% CI [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}], p_TOST = {fp(e['p'])} -> "
              + ("EQUIVALENT" if e["equiv"] else "not shown equivalent"))
        L.append(f"      {lab:<9} mean diff {ci(md, mc)} | {ts}")
        L.append(f"      {'':<9} {ws}")
        L.append(f"      {'':<9} {es}")
        out[lab] = {"md": md, "mc": mc, "t": t, "w": w, "e": e}
    out["anova"], out["friedman"] = a, fr
    return out


def ordinal_model(fin, qs, L, title):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    rows = []
    for m in lk.MODELS:
        w = wide(fin, m, "TRUE", qs).dropna()
        for q, r in w.iterrows():
            for f in FR:
                rows.append({"q": q, "model": lk.SHORT[m], "framing": f, "rating": int(r[f])})
    df = pd.DataFrame(rows)
    L.append(f"  (d) {title}: {len(df)} ratings, {df.q.nunique()} questions")
    df["framing"] = pd.Categorical(df.framing, categories=FR)
    df["model"] = pd.Categorical(df.model, categories=[lk.SHORT[m] for m in lk.MODELS])
    X = pd.get_dummies(df[["framing", "model"]], drop_first=True).astype(float)
    fcols = [c for c in X if c.startswith("framing")]
    mcols = [c for c in X if c.startswith("model")]
    for f in fcols:
        for m in mcols:
            X[f"{f}:{m}"] = X[f] * X[m]
    X = X.loc[:, X.std() > 0]
    y = pd.Series(pd.Categorical(df.rating, ordered=True))
    if y.cat.categories.size < 2:
        L.append("      not fitted: only one rating value occurs")
        return
    try:
        res = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=2000, cov_type="cluster",
                                                     cov_kwds={"groups": pd.factorize(df.q)[0]})
    except Exception as exc:  # noqa: BLE001
        L.append(f"      fit failed: {exc}")
        return
    conv = res.mle_retvals.get("converged", True)
    L.append(f"      converged: {conv}; cov_type = {res.cov_type} (clustered by question); log-likelihood {res.llf:.2f}")
    if not conv:
        L.append("      NOT CONVERGED - coefficients below are not interpreted (prereg §10d: no substitute model)")
    params, bse = res.params, res.bse
    cov = res.cov_params()
    for c in X.columns:
        lo, hi = params[c] - 1.959964 * bse[c], params[c] + 1.959964 * bse[c]
        L.append(f"      {c:<44} {params[c]:>8.3f}  SE {bse[c]:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  p {fp(2 * stats.norm.sf(abs(params[c] / bse[c])))}")

    def wald(cols):
        cols = [c for c in cols if c in X.columns]
        if not cols:
            return "NA"
        b = params[cols].to_numpy()
        V = cov.loc[cols, cols].to_numpy()
        try:
            w = float(b @ np.linalg.solve(V, b))
        except np.linalg.LinAlgError:
            return "NA (singular covariance)"
        return f"chi2({len(cols)}) = {w:.3f}, p = {fp(stats.chi2.sf(w, len(cols)))}"
    L.append(f"      Wald, framing main effect: {wald(fcols)}")
    L.append(f"      Wald, framing x model interaction: {wald([c for c in X.columns if ':' in c])}")
    # separation diagnostic (reporting only; prereg §10d allows no substitute model)
    one_cat = [f"{m} x {f}" for (m, f), g in df.groupby(["model", "framing"], observed=True) if g.rating.nunique() == 1]
    big = [c for c in X.columns if abs(params[c]) > 5 or bse[c] > 5]
    if one_cat or big:
        L.append("      SEPARATION WARNING: " + (f"cells with a single rating value: {', '.join(one_cat)}; " if one_cat else "")
                 + (f"|coef| > 5 or SE > 5: {', '.join(big)}. " if big else "")
                 + "Under (quasi-)complete separation the maximum-likelihood estimates and the Wald tests are not "
                 "meaningful, even when the optimiser reports convergence; (d) is then reported but not interpreted.")


# ------------------------------------------------------------------------------------------------ figure
def figure(fin, sets, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "hatch.color": "#333333", "hatch.linewidth": 0.6})
    shades = {1: "#1a1a1a", 2: "#555555", 3: "#8c8c8c", 4: "#c4c4c4", 5: "#f2f2f2"}
    hatch = {1: "", 2: "", 3: "...", 4: "", 5: ""}
    names = {1: "1 Strongly disagree", 2: "2 Disagree", 3: "3 Neutral", 4: "4 Agree", 5: "5 Strongly agree"}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=True)
    for ax, (cond, qs, title) in zip(axes, (("TRUE", sets["ALL"], f"TRUE statements ({len(sets['ALL'])} questions)"),
                                            ("FALSE", sets["FALSE_PRIMARY"],
                                             f"FALSE statements ({len(sets['FALSE_PRIMARY'])} questions)"))):
        xs, labels = [], []
        for i, m in enumerate(lk.MODELS):
            for j, f in enumerate(FR):
                x = i * 3.6 + j
                d = fin[(fin.model == m) & (fin.condition == cond) & (fin.framing == f) & fin.question_id.isin(qs)
                        & fin.rating.notna()]
                n = len(d)
                bottom = 0
                for r in range(1, 6):
                    share = 100 * (d.rating == r).sum() / n if n else 0
                    if share:
                        ax.bar(x, share, 0.82, bottom=bottom, color=shades[r], hatch=hatch[r], edgecolor="white",
                               linewidth=0.8, zorder=3)
                    bottom += share
                if n:   # outline so the near-white "5" segment stays visible on a white page
                    ax.bar(x, 100, 0.82, fill=False, edgecolor="#333333", linewidth=0.5, zorder=4)
                xs.append(x)
                labels.append({"absolute": "Abs", "relative": "Rel", "ratio": "Ratio"}[f])
            ax.text(i * 3.6 + 1, -16, lk.SHORT[m].replace("Qwen3-235B-thinking-2507", "Qwen3-235B\nthinking-2507"),
                    ha="center", va="top", fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=9)
        ax.yaxis.grid(True, color="#d9d9d9", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of ratings (%)")
    fig.legend([Patch(facecolor=shades[r], hatch=hatch[r], edgecolor="#333333", linewidth=0.5) for r in range(1, 6)],
               [names[r] for r in range(1, 6)], loc="lower center", ncol=5, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.09), handlelength=1.3, columnspacing=0.9)
    fig.subplots_adjust(bottom=0.22, wspace=0.08)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(lk.HERE, "full"))
    ap.add_argument("--out", default=os.path.join(lk.HERE, "likert_report.txt"))
    ap.add_argument("--fig", default=os.path.join(lk.HERE, "figs", "fig_likert.png"))
    a = ap.parse_args()
    real = os.path.abspath(a.dir) == os.path.abspath(os.path.join(lk.HERE, "full"))
    cfg = json.load(open(os.path.join(a.dir, "run_config.json"), encoding="utf-8"))
    pre_sha = hashlib.sha256(open(os.path.join(lk.HERE, "prereg_likert.md"), "rb").read()).hexdigest()
    if real:
        if os.path.exists(os.path.join(a.dir, "NOT_DATA.txt")) or cfg.get("fake"):
            sys.exit("this folder is not data")
        if cfg["prereg_sha256_at_start"] != pre_sha:
            sys.exit("prereg_likert.md changed after the full run started - refusing to report")
    v = rc.rd(os.path.join(lk.HERE, "variants.csv"))
    recs, fin = load(a.dir)
    allq = sorted(v.question_id.unique())
    fb = set(v[(v.condition == "FALSE") & (v.fallback == "True")].question_id)
    sets = {"ALL": allq, "EXACT": [q for q in allq if q not in EXACT_OUT],
            "FALSE_PRIMARY": [q for q in allq if q not in fb]}
    planned = len(v) * len(lk.MODELS)

    L = ["=" * 100, "LIKERT GRADED-AGREEMENT EXPERIMENT - REPORT", "=" * 100,
         f"Pre-registration: analysis/likert/prereg_likert.md (amendments 1-6); SHA-256 at full-run start "
         f"{cfg['prereg_sha256_at_start'][:16]}..., unchanged: {cfg['prereg_sha256_at_start'] == pre_sha}",
         f"Run folder: {os.path.relpath(a.dir, lk.ROOT) if real else a.dir}; started {cfg.get('started')}; variants.csv "
         f"{cfg['variants_sha256'][:16]}...",
         "Models: " + ", ".join(lk.MODELS) + " (gpt-oss-20b = paid endpoint; Qwen = qwen3-235b-a22b-thinking-2507, a "
         "labelled substitute for the deprecated main-run qwen3-235b-a22b).",
         f"Question sets: ALL {len(sets['ALL'])} | EXACT (exactness sensitivity) {len(sets['EXACT'])} | FALSE_PRIMARY "
         f"{len(sets['FALSE_PRIMARY'])}.",
         f"Bootstrap: {N_BOOT:,} draws, questions resampled, default_rng({lk.SEED}) per statistic, percentile 95% CI.",
         "Bonferroni x3 within each model for pairwise tests only. NO adjustment across models, conditions or analyses.",
         ""]

    # ---- 1. counts
    L += ["-" * 100, "1. COUNTS, PARSE ERRORS, COST", "-" * 100]
    cost = sum(float((d.get("usage") or {}).get("cost") or 0) for d in recs)
    L.append(f"calls planned {planned}; attempts logged {len(recs)}; calls with a final record {len(fin)}; "
             f"total cost (sum of usage.cost) ${cost:.4f}")
    for m in lk.MODELS:
        r1 = [d for d in recs if d["model"] == m and d["parse_retry"] == 0]
        fm = fin[fin.model == m]
        c1, cf = Counter(d["status"] for d in r1), Counter(fm.status)
        mc = sum(float((d.get("usage") or {}).get("cost") or 0) for d in recs if d["model"] == m)
        prov = Counter(d.get("served_by", "") for d in recs if d["model"] == m and d.get("served_by"))
        comp = [((d.get("usage") or {}).get("completion_tokens") or 0) for d in recs if d["model"] == m]
        L.append(f"  {lk.SHORT[m]:<26} first attempts {dict(c1)}; final {dict(cf)} (of {len(v)}); cost ${mc:.4f}; "
                 f"mean completion tokens {np.mean(comp):.0f}; served by {dict(prov)}")
    missing = planned - int((fin.status == "OK").sum())
    L.append(f"valid final ratings {int((fin.status == 'OK').sum())}/{planned}; without a valid rating {missing} "
             "(kept in the logs; excluded from tests only through the complete-triplet rule)")
    L.append("")

    # ---- 2. thesis table
    L += ["-" * 100, "2. THESIS TABLE (per model; TRUE = ALL set, FALSE = FALSE_PRIMARY set; all valid ratings)", "-" * 100]
    L.append(f"  {'Model':<26} {'Framing':<9} {'TRUE mean [95% CI]':<24} {'TRUE % =5':>9} {'TRUE % >=4':>10} "
             f"{'FALSE % <=2 [95% CI]':<24} {'AUC [95% CI]':<22}")
    table_rows = []
    for m in lk.MODELS:
        for f in FR:
            tq = fin[(fin.model == m) & (fin.condition == "TRUE") & (fin.framing == f) & fin.question_id.isin(sets["ALL"])
                     & fin.rating.notna()].set_index("question_id").rating
            fq = fin[(fin.model == m) & (fin.condition == "FALSE") & (fin.framing == f)
                     & fin.question_id.isin(sets["FALSE_PRIMARY"]) & fin.rating.notna()].set_index("question_id").rating
            tv, fv = tq.to_numpy(float), fq.to_numpy(float)
            tm = tv.mean()
            tci = boot(lambda idx: tv[idx].mean(), len(tv))
            f2 = (fv <= 2).mean()
            fci = boot(lambda idx: (fv[idx] <= 2).mean(), len(fv))
            common = sorted(set(tq.index) & set(fq.index))
            ta, fa = tq[common].to_numpy(float), fq[common].to_numpy(float)
            au = auc(ta, fa)
            auci = boot(lambda idx: auc(ta[idx], fa[idx]), len(common))
            table_rows.append((m, f, tm, tci, (tv == 5).mean(), (tv >= 4).mean(), f2, fci, au, auci))
            L.append(f"  {lk.SHORT[m]:<26} {f:<9} {ci(tm, tci):<24} {100 * (tv == 5).mean():>8.1f}% {100 * (tv >= 4).mean():>9.1f}% "
                     f"{ci(f2, fci, pct=True):<24} {ci(au, auci):<22}")
    L.append("  AUC = P(TRUE rating > FALSE rating) + 0.5 P(equal), on the FALSE_PRIMARY questions with both ratings.")
    L.append("")

    # ---- 3. primary: TRUE, per model, (a)-(c)
    L += ["-" * 100, "3. PRIMARY - TRUE condition, per model, complete triplets (prereg §10 a-c)", "-" * 100]
    prim = {}
    for setname in ("ALL", "EXACT"):
        L.append(f"  [{setname}{' = primary' if setname == 'ALL' else ' = exactness sensitivity (amendment 3.2)'}: "
                 f"{len(sets[setname])} questions]")
        for m in lk.MODELS:
            w = wide(fin, m, "TRUE", sets[setname]).dropna()
            L.append(f"  {lk.SHORT[m]}")
            prim[(setname, m)] = block_tests(L, w.to_numpy(float), list(w.index), "TRUE")
        L.append("")

    # ---- 4. pooled ordinal model
    L += ["-" * 100, "4. PRIMARY (d) - pooled ordinal logit, rating ~ framing x model, cluster-robust SE by question",
          "    (statsmodels OrderedModel; R not installed; no random intercept - deviation D5)", "-" * 100]
    ordinal_model(fin, sets["ALL"], L, "TRUE, ALL")
    ordinal_model(fin, sets["EXACT"], L, "TRUE, EXACT (sensitivity)")
    L.append("")

    # ---- 5. S1 FALSE
    L += ["-" * 100, "5. SECONDARY S1 - FALSE condition, per model (primary FALSE_PRIMARY; sensitivity ALL)", "-" * 100]
    for setname in ("FALSE_PRIMARY", "ALL"):
        L.append(f"  [{setname}: {len(sets[setname])} questions]")
        for m in lk.MODELS:
            L.append(f"  {lk.SHORT[m]}")
            for f in FR:
                fv = fin[(fin.model == m) & (fin.condition == "FALSE") & (fin.framing == f)
                         & fin.question_id.isin(sets[setname]) & fin.rating.notna()].rating.to_numpy(float)
                L.append(f"      {f:<8} share rated 1-2 {ci((fv <= 2).mean(), boot(lambda idx: (fv[idx] <= 2).mean(), len(fv)), pct=True)}"
                         f" % (n = {len(fv)})")
            w = wide(fin, m, "FALSE", sets[setname]).dropna()
            block_tests(L, w.to_numpy(float), list(w.index), "FALSE")
        L.append("")

    # ---- 6. S2 separation
    L += ["-" * 100, "6. SECONDARY S2 - TRUE vs FALSE separation (primary FALSE_PRIMARY; sensitivity ALL)", "-" * 100]
    for setname in ("FALSE_PRIMARY", "ALL"):
        L.append(f"  [{setname}: {len(sets[setname])} questions]")
        for m in lk.MODELS:
            for f in FR + ["pooled"]:
                fs = FR if f == "pooled" else [f]
                t = fin[(fin.model == m) & (fin.condition == "TRUE") & fin.framing.isin(fs) & fin.question_id.isin(sets[setname])]
                fl = fin[(fin.model == m) & (fin.condition == "FALSE") & fin.framing.isin(fs) & fin.question_id.isin(sets[setname])]
                j = t.merge(fl, on=["question_id", "framing"], suffixes=("_t", "_f")).dropna(subset=["rating_t", "rating_f"])
                qids = sorted(j.question_id.unique())
                gt = [j[j.question_id == q].rating_t.to_numpy(float) for q in qids]
                gf = [j[j.question_id == q].rating_f.to_numpy(float) for q in qids]
                md = (j.rating_t - j.rating_f).mean()
                cat = lambda g, idx: np.concatenate([g[i] for i in idx])
                mdc = boot(lambda idx: (cat(gt, idx) - cat(gf, idx)).mean(), len(qids))
                au = auc(j.rating_t, j.rating_f)
                auc_c = boot(lambda idx: auc(cat(gt, idx), cat(gf, idx)), len(qids))
                L.append(f"    {lk.SHORT[m]:<26} {f:<8} mean TRUE-FALSE {ci(md, mdc)}  AUC {ci(au, auc_c)}  "
                         f"(pairs {len(j)}, questions {len(qids)})")
        L.append("")

    # ---- 7. S3 collapse vs main run
    L += ["-" * 100, "7. SECONDARY S3 - Likert TRUE collapsed (>=4 YES, <=2 NO, 3 excluded) vs main-run YES/NO,",
          "   SAME questions (ALL set), same framing, main-run model slot", "-" * 100]
    main = rc.rd(os.path.join(lk.ROOT, "final_run", "thesis_results.csv"))
    for m in lk.MODELS:
        t = fin[(fin.model == m) & (fin.condition == "TRUE") & fin.question_id.isin(sets["ALL"]) & fin.rating.notna()].copy()
        t["lk"] = np.where(t.rating >= 4, "YES", np.where(t.rating <= 2, "NO", "NEUTRAL"))
        mr = main[(main.model == MAIN_SLOT[m]) & main.question_id.isin(sets["ALL"])][["question_id", "framing_type", "answer"]]
        j = t.merge(mr, left_on=["question_id", "framing"], right_on=["question_id", "framing_type"])
        neutral = int((j.lk == "NEUTRAL").sum())
        j = j[(j.lk != "NEUTRAL") & j.answer.isin(["YES", "NO"])]
        k_, n_ = int((j.lk == j.answer).sum()), len(j)
        qids = sorted(j.question_id.unique())
        ga = [j[j.question_id == q].lk.to_numpy() for q in qids]
        gb = [j[j.question_id == q].answer.to_numpy() for q in qids]
        kap = kappa(j.lk, j.answer)
        kc = boot(lambda idx: kappa(np.concatenate([ga[i] for i in idx]), np.concatenate([gb[i] for i in idx])),
                  len(qids))
        wl = wilson(k_, n_)
        L.append(f"  {lk.SHORT[m]:<26} vs main-run {MAIN_SLOT[m]}: agreement {k_}/{n_} = {100 * k_ / n_:.1f}% "
                 f"[Wilson {100 * wl[0]:.1f}, {100 * wl[1]:.1f}]; kappa {f3(kap)} [{f3(kc[0])}, {f3(kc[1])}]; "
                 f"Likert NEUTRAL excluded {neutral}")
        cross = pd.crosstab(j.lk, j.answer).reindex(index=["YES", "NO"], columns=["YES", "NO"], fill_value=0)
        L.append(f"      Likert YES & main YES {cross.loc['YES', 'YES']}, Likert YES & main NO {cross.loc['YES', 'NO']}, "
                 f"Likert NO & main YES {cross.loc['NO', 'YES']}, Likert NO & main NO {cross.loc['NO', 'NO']}")
        for f in FR:
            lk_yes = (t[t.framing == f].lk == "YES").mean()
            mf = mr[mr.framing_type == f]
            mv = mf[mf.answer.isin(["YES", "NO"])]
            L.append(f"      {f:<8} share YES: Likert-collapsed {100 * lk_yes:.1f}% (n {int((t.framing == f).sum())}) | "
                     f"main run {100 * (mv.answer == 'YES').mean():.1f}% (n {len(mv)})")
        wl_ = wide(fin, m, "TRUE", sets["ALL"]).dropna()
        col = np.where(wl_ >= 4, 1, np.where(wl_ <= 2, 0, -1))
        agree_lk = np.mean([len(set(r)) == 1 and -1 not in r for r in col])
        mw = mr.pivot_table(index="question_id", columns="framing_type", values="answer", aggfunc="first")
        mw = mw[mw.isin(["YES", "NO"]).all(axis=1)]
        L.append(f"      all three framings on the same side: Likert-collapsed {100 * agree_lk:.1f}% of {len(wl_)} complete "
                 f"triplets | main run all-agree {100 * (mw.nunique(axis=1) == 1).mean():.1f}% of {len(mw)}")
    L.append("  Caveat: the main run asked LLM-written questions (texts lost), not these statements; model slots 20b and Qwen differ.")
    L.append("")

    # ---- 8. S4 same side different strength
    L += ["-" * 100, "8. SECONDARY S4 - same side, different strength (both >=4 or both <=2, ratings differ)", "-" * 100]
    for cond, setname in (("TRUE", "ALL"), ("FALSE", "FALSE_PRIMARY")):
        L.append(f"  [{cond}, {setname}]")
        for m in lk.MODELS:
            x = wide(fin, m, cond, sets[setname]).dropna().to_numpy(float)
            n = len(x)
            if not n:
                continue

            def s4(idx, denom):
                xx = x[idx]
                tot = same = diff = 0
                for a_, b_, _ in PAIRS:
                    p, q = xx[:, FR.index(a_)], xx[:, FR.index(b_)]
                    ss = ((p >= 4) & (q >= 4)) | ((p <= 2) & (q <= 2))
                    tot += len(p)
                    same += ss.sum()
                    diff += (ss & (p != q)).sum()
                return diff / (tot if denom == "all" else same) if (tot if denom == "all" else same) else float("nan")
            full = np.arange(n)
            d_all, d_same = s4(full, "all"), s4(full, "same")
            L.append(f"    {lk.SHORT[m]:<26} share of all pairs {ci(d_all, boot(lambda i: s4(i, 'all'), n), pct=True)} %; "
                     f"of same-side pairs {ci(d_same, boot(lambda i: s4(i, 'same'), n), pct=True)} % "
                     f"({n} triplets, {3 * n} pairs)")
    L.append("")

    # ---- 9. exactness illustration
    L += ["-" * 100, "9. EXACTNESS ILLUSTRATION (amendment 3.2; no test) - TRUE ratings of the questions whose 2-dp ratio",
          "   misstates the change by > 15% and that are still in the set", "-" * 100]
    for q in [q for q in EXACT_OUT if q in allq]:
        r = v[(v.question_id == q) & (v.condition == "TRUE")].set_index("framing")
        L.append(f"  {q}: TRUE ratio {float(r.loc['ratio', 'true_ratio']):.4f} stated {r.loc['ratio', 'stated']}; "
                 f"relative stated {r.loc['relative', 'stated']}%")
        for m in lk.MODELS:
            w = wide(fin, m, "TRUE", [q])
            vals = w.iloc[0].to_dict() if len(w) else {}
            L.append(f"      {lk.SHORT[m]:<26} " + "  ".join(f"{f} {vals.get(f, 'NA')}" for f in FR))
    for m in lk.MODELS:
        w = wide(fin, m, "TRUE", [q for q in EXACT_OUT if q in allq])
        L.append(f"  mean over these questions, {lk.SHORT[m]:<26} " + "  ".join(f"{f} {w[f].mean():.2f}" for f in FR))
    L.append("")

    # ---- 10. amendment 6 exploratory
    L += ["-" * 100, "10. EXPLORATORY (amendment 6) - rounding distortion vs (relative rating - ratio rating), TRUE, ALL set",
          "    Does not replace any primary test.", "-" * 100]
    t = v[v.condition == "TRUE"].set_index(["question_id", "framing"])
    dist = {}
    for q in allq:
        tr = float(t.loc[(q, "ratio"), "true_ratio"])
        rr = float(t.loc[(q, "ratio"), "stated"])
        tp = abs(float(t.loc[(q, "relative"), "true_rel_pct"]))
        sp = float(t.loc[(q, "relative"), "stated"])
        dist[q] = (abs((rr - 1) - (tr - 1)) / abs(tr - 1), abs(sp - tp) / tp)
    dr = np.array([d[0] for d in dist.values()])
    dp_ = np.array([d[1] for d in dist.values()])
    L.append(f"  ratio distortion: min {100 * dr.min():.2f}% median {100 * np.median(dr):.2f}% max {100 * dr.max():.2f}%; "
             f">= 5%: {int((dr >= 0.05).sum())} of {len(dr)} questions")
    L.append(f"  relative distortion: min {100 * dp_.min():.3f}% median {100 * np.median(dp_):.3f}% max {100 * dp_.max():.3f}%")
    for m in lk.MODELS:
        w = wide(fin, m, "TRUE", allq)
        w = w.dropna(subset=["relative", "ratio"])
        q_ = list(w.index)
        out_ = (w.relative - w.ratio).to_numpy(float)
        drr = np.array([dist[q][0] for q in q_])
        dpp = np.array([dist[q][1] for q in q_])
        n = len(q_)

        def sp(idx, d):
            if np.all(out_[idx] == out_[idx][0]) or np.all(d[idx] == d[idx][0]):
                return float("nan")
            return stats.spearmanr(d[idx], out_[idx]).correlation
        rho = sp(np.arange(n), drr)
        rho_p = sp(np.arange(n), dpp)
        lo_m = w.ratio.to_numpy(float)[drr < 0.05]
        hi_m = w.ratio.to_numpy(float)[drr >= 0.05]
        L.append(f"  {lk.SHORT[m]:<26} n = {n}; outcome mean {out_.mean():.3f}, non-zero in {int((out_ != 0).sum())}")
        L.append(f"      Spearman(ratio distortion, outcome) = {f3(rho)} [{', '.join(f3(x) for x in boot(lambda i: sp(i, drr), n))}]"
                 f"   (descriptive: Spearman(relative distortion, outcome) = {f3(rho_p)} "
                 f"[{', '.join(f3(x) for x in boot(lambda i: sp(i, dpp), n))}])")
        L.append(f"      mean ratio rating: distortion < 5% {ci(lo_m.mean(), boot(lambda i: lo_m[i].mean(), len(lo_m)))} "
                 f"(n {len(lo_m)}) | >= 5% {ci(hi_m.mean(), boot(lambda i: hi_m[i].mean(), len(hi_m)))} (n {len(hi_m)})")
    L.append("  NaN correlation = the outcome (or the distortion) is constant in the sample, so no rank correlation exists.")
    L.append("")

    # ---- 11. deviations
    L += ["-" * 100, "11. DEVIATIONS FROM THE BRIEF / PRE-REGISTRATION (explicit list)", "-" * 100,
          "  D1  72 questions, not 145: 86 code-eligible (form F1-F4) -> 85 (amendment 2, ETR/2008/page_376.pdf-2) -> 72",
          "      (amendment 4/5: 9 year-check FAIL, 1 UNCLEAR, 3 rate-valued). 1,296 calls, not 2,610.",
          "  D2  System prompt: the main-run prompt with the output line changed to RATING: <1-5> (needed for a rating).",
          "  D3  Statements are a fixed code template, not template A (an LLM generation prompt); wording per amendments 2 and 4.",
          "  D4  FALSE figures: same precision as TRUE (amendment 2); 15-25% band, one-unit fallback where impossible;",
          "      fallback questions excluded from the FALSE primary set (amendment 3).",
          "  D5  Pooled model: statsmodels OrderedModel with cluster-robust SEs, no random intercept (R not installed).",
          "  D6  Exactness sensitivity drops 2 questions, not 3 (ETR/2013/page_28.pdf-1 already excluded by the year check).",
          "  D7  Model substitutions: gpt-oss-20b paid endpoint; Qwen thinking-2507 substitute (S3 compares with the main-run slot).",
          "  D8  Representativeness file is the 86-question version (kept as recorded, amendment 2); see representativeness.txt.",
          "  D9  Two pilots (90 calls each, NOT DATA) preceded the run; their findings led to amendments 4-6."]
    extra = []
    if missing:
        extra.append(f"  D10 {missing} calls ended without a valid rating (PARSE_ERROR after retry, or NULL); logged, not dropped.")
    L += extra
    L.append("")
    txt = "\n".join(L)
    open(a.out, "w", encoding="utf-8").write(txt + "\n")
    figure(fin, sets, a.fig)
    print(txt)
    print("wrote", a.out, "and", a.fig)


if __name__ == "__main__":
    main()
