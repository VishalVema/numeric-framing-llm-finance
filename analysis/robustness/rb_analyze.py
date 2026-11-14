"""
rb_analyze.py -- the six pre-registered comparisons of the robustness run.   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\robustness\\rb_analyze.py                       (real run: final_run_robustness/)
    .venv\\Scripts\\python.exe analysis\\robustness\\rb_analyze.py --run final_run_robustness/rehearsal --dummy

Definitions follow analysis/robustness/preregistration.md §4-§5 as amended in §12:
  triplet   = (condition, question, model): the three framings.  complete = all three answers YES/NO.
  all-agree = complete and the three answers equal.  RAS = thesis_validation.compute_ras on the three reasoning
              texts (exactly as the main run).  gap = complete, all-agree and RAS < 0.70.
  NO rate   = NO / (YES + NO) over valid answers.
  Bootstrap = 10,000 draws, fresh numpy default_rng(20261015) per statistic, resampling QUESTIONS; paired
              differences use the same resampled questions on both sides (questions present on both sides only).
The model roles are matched by position: [gpt-oss-120b, gpt-oss-20b, qwen] in the run and in the main run.

A folder holding NOT_DATA.txt (pilot, rehearsal) is refused unless --dummy is given; with --dummy the report is
written INSIDE that folder, headed DUMMY, and never to analysis/robustness/robustness_report.txt.
"""
import argparse
import contextlib
import io
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rb_common as rc

sys.path.insert(0, rc.ROOT)
import thesis_validation as tv  # noqa: E402

SEED, N_BOOT = 20261015, 10_000
ROLES = ["120b", "20b", "qwen"]
ORIGINAL_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b:free", "qwen/qwen3-235b-a22b"]
BAND_SHARE, BAND_RAS = 0.10, 0.05
HEDGE_FILE = os.path.join(rc.HERE, "hedge_words.txt")
HEDGE_SHA = "493c1b2361c5cd7ceaf0828d209ef1ee6a4ff28e949437c47c8d6abd60988195"   # frozen, preregistration §13


def hedge_regex():
    import hashlib
    import re
    b = open(HEDGE_FILE, "rb").read()
    if hashlib.sha256(b).hexdigest() != HEDGE_SHA:
        raise SystemExit("hedge_words.txt does not match its pre-registered hash")
    words = [w.strip() for w in b.decode("utf-8").splitlines() if w.strip()]
    return re.compile(r"\b(" + "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in words) + r")\b", re.I)
L = []
P = L.append


# --------------------------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def boot_one(num, den):
    """Pooled ratio sum(num)/sum(den) over questions, with a question-resampling 95% CI."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(SEED).integers(0, len(num), (N_BOOT, len(num)))
    r = _ratio(num[idx].sum(1), den[idx].sum(1))
    return num.sum() / den.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def boot_diff(na, da, nb, db):
    """(sum na / sum da) - (sum nb / sum db) over the same resampled questions."""
    na, da, nb, db = (np.asarray(x, float) for x in (na, da, nb, db))
    if da.sum() == 0 or db.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(SEED).integers(0, len(na), (N_BOOT, len(na)))
    d = _ratio(na[idx].sum(1), da[idx].sum(1)) - _ratio(nb[idx].sum(1), db[idx].sum(1))
    return na.sum() / da.sum() - nb.sum() / db.sum(), np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)


def ALL(df):
    return pd.Series(True, index=df.index)


def rel(path):
    try:
        return os.path.relpath(path, rc.ROOT)
    except ValueError:      # different drive
        return path


def pct(x):
    return "n/a" if x != x else f"{100 * x:.1f}%"


def pp(x):
    return "n/a" if x != x else f"{100 * x:+.1f} pp"


def f3(x):
    return "n/a" if x != x else f"{x:+.3f}"


# --------------------------------------------------------------------------------------------- loading
def last_calls(path):
    """calls.jsonl -> one row per (question, model, framing): the last line written (NULL retries are appended)."""
    rows = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[(d["question_id"], d["model"], d["framing"])] = d
    return list(rows.values())


def load_run(run):
    cfg = json.load(open(os.path.join(run, "run_config.json"), encoding="utf-8"))
    role_of = dict(zip(cfg["answering_models"], ROLES))
    calls, claims = [], []
    for cond in rc.CONDITIONS:
        vp, cp = os.path.join(run, cond, "variants.json"), os.path.join(run, cond, "calls.jsonl")
        if not os.path.exists(vp):
            continue
        for r in json.load(open(vp, encoding="utf-8")):
            if not r["ok"]:
                continue
            for f in rc.FRAMINGS:
                cc = r["claim_check"][f]
                again = rc.check_claim(f, r["variants"][f], r["truth"])
                if again["claim_correct"] != cc["claim_correct"] or again["kind"] != cc["kind"]:
                    raise SystemExit(f"stored claim check differs from rb_common for {cond} {r['question_id']} {f}")
                claims.append({"condition": cond, "question_id": r["question_id"], "framing": f, **cc,
                               "ground_truth_label": r["ground_truth"], "text": r["variants"][f]})
        if os.path.exists(cp):
            for d in last_calls(cp):
                calls.append({"condition": cond, "question_id": d["question_id"], "role": role_of[d["model"]],
                              "model": d["model"], "framing": d["framing"], "answer": d["answer"],
                              "reasoning": d["reasoning"]})
    return cfg, pd.DataFrame(calls), pd.DataFrame(claims)


def load_original(qids):
    res = rc.rd(os.path.join(rc.ROOT, "final_run", "thesis_results.csv"))
    res = res[res.question_id.isin(qids)]
    role_of = dict(zip(ORIGINAL_MODELS, ROLES))
    return pd.DataFrame({"condition": "ORIG", "question_id": res.question_id, "role": res.model.map(role_of),
                         "model": res.model, "framing": res.framing_type, "answer": res.answer,
                         "reasoning": res.reasoning})


def triplets(calls, encoder):
    """One row per (condition, question, role): complete, allagree, ras, gap."""
    out = []
    for (cond, q, role), g in calls.groupby(["condition", "question_id", "role"]):
        g = g.set_index("framing").reindex(rc.FRAMINGS)
        ans = g["answer"].fillna("MISSING").tolist()
        complete = all(a in ("YES", "NO") for a in ans)
        allagree = complete and len(set(ans)) == 1
        texts = [t if isinstance(t, str) else "" for t in g["reasoning"].tolist()]
        ras = tv.compute_ras(texts, encoder)
        out.append({"condition": cond, "question_id": q, "role": role, "complete": complete, "allagree": allagree,
                    "ras": np.nan if ras is None else ras,
                    "gap": bool(allagree and ras is not None and ras < 0.70)})
    return pd.DataFrame(out)


def per_question(df, num, den, qids):
    """Per-question sums of two boolean/float columns, in the order of qids (missing question -> 0/0)."""
    g = df.groupby("question_id")[[num, den]].sum().reindex(qids).fillna(0)
    return g[num].to_numpy(float), g[den].to_numpy(float)


# --------------------------------------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(rc.ROOT, "final_run_robustness"))
    ap.add_argument("--dummy", action="store_true", help="allow a NOT_DATA folder; report is written inside it")
    ap.add_argument("--restrict", help="classification CSV: keep only sample questions whose group is EQUIVALENT there")
    ap.add_argument("--sections", help="comma list of section ids to keep, e.g. 2,3,3b,6")
    ap.add_argument("--out", help="report path (required with --restrict; the pre-registered report is never overwritten)")
    args = ap.parse_args()
    run = os.path.abspath(args.run)
    not_data = os.path.exists(os.path.join(run, "NOT_DATA.txt"))
    if not_data and not args.dummy:
        sys.exit(f"{run} is marked NOT_DATA (pilot/rehearsal); use --dummy for a test report")
    if args.dummy and not not_data:
        sys.exit("--dummy is only for folders marked NOT_DATA")
    if args.restrict and not args.out:
        sys.exit("--restrict needs --out")
    out_path = args.out if args.out else (os.path.join(run, "DUMMY_robustness_report.txt") if args.dummy
                else os.path.join(rc.HERE, "robustness_report.txt"))

    from sentence_transformers import SentenceTransformer
    with contextlib.redirect_stderr(io.StringIO()):
        encoder = SentenceTransformer(tv.RAS_MODEL_NAME)

    cfg, calls, claims = load_run(run)
    if args.restrict:
        keep = rc.rd(args.restrict)
        keep = set(keep[keep.group == "EQUIVALENT"].question_id)
        n_before = calls.question_id.nunique()
        calls = calls[calls.question_id.isin(keep)].copy()
        claims = claims[claims.question_id.isin(keep)].copy()
        P(f"RESTRICTED to sample questions that are EQUIVALENT in {rel(args.restrict)}: "
          f"{calls.question_id.nunique()} of {n_before} questions kept.")
    qids = sorted(calls.question_id.unique())
    orig = load_original(qids)
    calls["valid"] = calls.answer.isin(["YES", "NO"])
    calls["is_no"] = calls.answer == "NO"
    trip = triplets(pd.concat([calls, orig], ignore_index=True), encoder)
    trip["c"] = trip.complete.astype(float)
    trip["a"] = trip.allagree.astype(float)
    trip["has_ras"] = trip.ras.notna().astype(float)
    trip["ras0"] = trip.ras.fillna(0.0)
    trip["g"] = trip.gap.astype(float)

    if args.dummy:
        P("#" * 100)
        P("DUMMY REPORT - REHEARSAL/PILOT OUTPUT - NOT DATA. Numbers are meaningless; this only shows that every")
        P("pre-registered comparison computes. Never cite anything from this file.")
        P("#" * 100)
    P("=== ROBUSTNESS RUN: PRE-REGISTERED COMPARISONS 1-6 ===")
    P(f"Run folder: {rel(run)} | answering models: {', '.join(cfg['answering_models'])}")
    P(f"Generator: {cfg['generator']} | rb_common.py sha256 at start: {cfg['rb_common_sha256'][:16]}...")
    P(f"Questions answered: {len(qids)} | bootstrap {N_BOOT:,} draws, seed {SEED}, resampling questions")
    P("Calls per condition (valid / all; failures = PARSE_ERROR or NULL):")
    for cond in rc.CONDITIONS:
        c = calls[calls.condition == cond]
        P(f"  {cond}: {int(c.valid.sum())} / {len(c)}" + (f"   failures: {c[~c.valid].answer.value_counts().to_dict()}" if (~c.valid).any() else ""))
    P("")

    # ---- 1. noise floor ---------------------------------------------------------------------------------------
    P("--- 1. Noise floor: condition A minus the original run (same questions) ---")
    P("  all-agree share = all-agree / complete triplets; mean RAS over triplets with a RAS value.")
    P("  Clean noise floor ONLY for 120b (amendment 12.2). 20b (paid endpoint) and qwen (substitute model) lines mix")
    P("  rerun noise with the endpoint/model change: descriptive only.")
    for label, roles in (("120b  [clean noise floor]", ["120b"]), ("20b   [descriptive]", ["20b"]),
                         ("qwen  [descriptive: different model]", ["qwen"]), ("pooled [descriptive]", ROLES)):
        a = trip[(trip.condition == "A") & trip.role.isin(roles)]
        o = trip[(trip.condition == "ORIG") & trip.role.isin(roles)]
        na, da = per_question(a, "a", "c", qids); no, do = per_question(o, "a", "c", qids)
        e1 = boot_diff(na, da, no, do)
        ra, ha = per_question(a, "ras0", "has_ras", qids); ro, ho = per_question(o, "ras0", "has_ras", qids)
        e2 = boot_diff(ra, ha, ro, ho)
        P(f"  {label:<38} all-agree A {pct(na.sum() / da.sum() if da.sum() else float('nan'))} vs orig "
          f"{pct(no.sum() / do.sum() if do.sum() else float('nan'))}: diff {pp(e1[0])} [{pp(e1[1])}, {pp(e1[2])}]"
          f" | RAS diff {f3(e2[0])} [{f3(e2[1])}, {f3(e2[2])}]"
          f" | inside +/-10pp & +/-0.05: {inside(e1, e2)}")
    P("")

    # ---- 2. template robustness -----------------------------------------------------------------------------
    P("--- 2. Template robustness: B minus A (same models both sides) ---")
    P("  'Similar' = 95% CI of the all-agree difference inside +/-10 pp AND of the RAS difference inside +/-0.05.")
    for label, roles in (("pooled [primary]", ROLES), ("120b", ["120b"]), ("20b", ["20b"]), ("qwen", ["qwen"])):
        b = trip[(trip.condition == "B") & trip.role.isin(roles)]
        a = trip[(trip.condition == "A") & trip.role.isin(roles)]
        nb, db = per_question(b, "a", "c", qids); na, da = per_question(a, "a", "c", qids)
        e1 = boot_diff(nb, db, na, da)
        rb, hb = per_question(b, "ras0", "has_ras", qids); ra, ha = per_question(a, "ras0", "has_ras", qids)
        e2 = boot_diff(rb, hb, ra, ha)
        verdict = ({"yes": "SIMILAR", "no": "NOT SHOWN SIMILAR", "n/a": "CANNOT BE COMPUTED"}[inside(e1, e2)]
                   if label.startswith("pooled") else "(descriptive)")
        P(f"  {label:<18} all-agree diff {pp(e1[0])} [{pp(e1[1])}, {pp(e1[2])}] | RAS diff {f3(e2[0])} "
          f"[{f3(e2[1])}, {f3(e2[2])}] -> {verdict}")
    P("")

    # ---- 3. rounding mechanism ------------------------------------------------------------------------------
    P("--- 3. Rounding mechanism: NO rate on correct claims, C minus A ---")
    P("  'Supported' (primary set only) = C lower AND the 95% CI of the difference excludes 0.")
    cl = claims.set_index(["condition", "question_id", "framing"])
    hre = hedge_regex()
    claims["hedged"] = claims.text.map(lambda t: bool(hre.search(t)))
    cl = claims.set_index(["condition", "question_id", "framing"])
    cj = calls.join(cl[["claim_correct", "kind", "hedged"]], on=["condition", "question_id", "framing"])
    for label, mask in (("primary: claim_correct TRUE and kind = point", (cj.claim_correct == "TRUE") & (cj.kind == "point")),
                        ("secondary: claim_correct TRUE, any kind", cj.claim_correct == "TRUE")):
        sub = cj[mask & cj.valid]
        s = {c: sub[sub.condition == c] for c in ("A", "C")}
        nc, dc = per_question(s["C"].assign(v=1.0), "is_no", "v", qids)
        na, da = per_question(s["A"].assign(v=1.0), "is_no", "v", qids)
        e = boot_diff(nc, dc, na, da)
        verdict = ""
        if label.startswith("primary"):
            verdict = (" -> CANNOT BE COMPUTED (no eligible answers on one side)" if e[0] != e[0]
                       else " -> SUPPORTED" if (e[0] < 0 and e[2] < 0) else " -> NOT SUPPORTED")
        nvar = {c: int(((claims.condition == c) & (claims.claim_correct == "TRUE") &
                        ((claims.kind == "point") if label.startswith("primary") else True)).sum()) for c in ("A", "C")}
        P(f"  {label}")
        P(f"    variants: A {nvar['A']}, C {nvar['C']} | valid answers: A {int(da.sum())}, C {int(dc.sum())}")
        P(f"    NO rate A {pct(na.sum() / da.sum() if da.sum() else float('nan'))}, C "
          f"{pct(nc.sum() / dc.sum() if dc.sum() else float('nan'))} | C - A {pp(e[0])} [{pp(e[1])}, {pp(e[2])}]{verdict}")
        for f in rc.FRAMINGS:
            x = {c: s[c][s[c].framing == f] for c in ("A", "C")}
            P(f"      {f:<8} (descriptive) A {int(x['A'].is_no.sum())}/{len(x['A'])}  C {int(x['C'].is_no.sum())}/{len(x['C'])}")
    P("")

    # ---- 3b / 3c. hedge words (amendment §13) ------------------------------------------------------------------
    pt = cj[(cj.claim_correct == "TRUE") & (cj.kind == "point") & cj.valid].assign(v=1.0)
    P("--- 3b. Hedge words (secondary, descriptive): NO rate on hedged vs unhedged questions ---")
    P("  claim_correct TRUE and kind = point; conditions A, B, C pooled; hedge list frozen in hedge_words.txt (§13).")
    nh = {c: int(claims[(claims.condition == c) & (claims.claim_correct == "TRUE") & (claims.kind == "point")].hedged.sum())
          for c in ("A", "B", "C")}
    nu = {c: int(((claims.condition == c) & (claims.claim_correct == "TRUE") & (claims.kind == "point") & ~claims.hedged).sum())
          for c in ("A", "B", "C")}
    P(f"  variants hedged / unhedged: A {nh['A']}/{nu['A']}, B {nh['B']}/{nu['B']}, C {nh['C']}/{nu['C']}")
    for label, roles in (("120b", ["120b"]), ("20b", ["20b"]), ("qwen", ["qwen"]), ("pooled", ROLES)):
        x = pt[pt.condition.isin(["A", "B", "C"]) & pt.role.isin(roles)]
        nhq, dhq = per_question(x[x.hedged], "is_no", "v", qids)
        nuq, duq = per_question(x[~x.hedged], "is_no", "v", qids)
        eh, eu, ed = boot_one(nhq, dhq), boot_one(nuq, duq), boot_diff(nhq, dhq, nuq, duq)
        P(f"  {label:<7} hedged {int(nhq.sum())}/{int(dhq.sum())} {pct(eh[0])} [{pct(eh[1])}, {pct(eh[2])}] | "
          f"unhedged {int(nuq.sum())}/{int(duq.sum())} {pct(eu[0])} [{pct(eu[1])}, {pct(eu[2])}] | "
          f"hedged - unhedged {pp(ed[0])} [{pp(ed[1])}, {pp(ed[2])}]")
    P("")
    P("--- 3c. Comparison 3 restricted to UNHEDGED questions: NO rate, C minus A (secondary) ---")
    u = pt[~pt.hedged]
    nc, dc = per_question(u[u.condition == "C"], "is_no", "v", qids)
    na, da = per_question(u[u.condition == "A"], "is_no", "v", qids)
    e = boot_diff(nc, dc, na, da)
    P(f"  valid answers: A {int(da.sum())}, C {int(dc.sum())} | NO rate A {pct(na.sum() / da.sum() if da.sum() else float('nan'))}, "
      f"C {pct(nc.sum() / dc.sum() if dc.sum() else float('nan'))} | C - A {pp(e[0])} [{pp(e[1])}, {pp(e[2])}]")
    P("  (comparison 3 changes precision AND hedging; this line holds hedging out, as far as the wording allows)")
    P("")

    # ---- 4. false-figure control ---------------------------------------------------------------------------
    P("--- 4. False-figure control (condition D): share of NO answers (the correct answer is NO) ---")
    d = cj[(cj.condition == "D") & cj.valid]
    dj = d.join(cl[["stated_over_true"]], on=["condition", "question_id", "framing"])
    dj["sot"] = pd.to_numeric(dj.stated_over_true, errors="coerce")
    for label, sub in (("primary: all valid D answers", dj),
                       ("secondary: claim_correct FALSE and |stated/true - 1.2| <= 0.1",
                        dj[(dj.claim_correct == "FALSE") & ((dj.sot - 1.2).abs() <= 0.1)])):
        P(f"  {label}")
        for role in ROLES + ["all"]:
            row = []
            for f in rc.FRAMINGS + ["all"]:
                x = sub[((sub.role == role) if role != "all" else ALL(sub)) & ((sub.framing == f) if f != "all" else ALL(sub))]
                k, n = int(x.is_no.sum()), len(x)
                lo, hi = wilson(k, n)
                row.append(f"{f}: {k}/{n} {pct(k / n if n else float('nan'))} [{pct(lo)}, {pct(hi)}]")
            P(f"    {role:<5} " + " | ".join(row))
    P("")

    # ---- 5. generator errors ---------------------------------------------------------------------------------
    P("--- 5. Generator errors: share of variants with claim_correct = FALSE (figure extracted) ---")
    for cond in rc.CONDITIONS:
        x = claims[claims.condition == cond]
        parts = []
        for f in rc.FRAMINGS + ["all"]:
            y = x[(x.framing == f) if f != "all" else ALL(x)]
            ok = y[y.claim_correct.isin(["TRUE", "FALSE"])]
            k, n = int((ok.claim_correct == "FALSE").sum()), len(ok)
            lo, hi = wilson(k, n)
            parts.append(f"{f}: {k}/{n} {pct(k / n if n else float('nan'))} [{pct(lo)}, {pct(hi)}]")
        na_ = int((x.claim_correct == "NA").sum())
        dir_bad = int((x.direction_ok.astype(str) == "False").sum())
        kinds = x[x.claim_correct != "NA"].kind.value_counts().to_dict()
        P(f"  {cond} " + " | ".join(parts) + f" | NA {na_} | direction wrong {dir_bad} | kinds {kinds}")
    P("  (D is false by design: its FALSE share should be 100%.)")
    P("")

    # ---- 6. gap finding -----------------------------------------------------------------------------------------
    P("--- 6. Gap finding: complete triplets with all answers agreeing AND RAS < 0.70 ---")
    for cond in ["ORIG"] + rc.CONDITIONS:
        x = trip[trip.condition == cond]
        ng, nc_ = per_question(x, "g", "c", qids)
        e = boot_one(ng, nc_)
        qn = int(x[x.gap].question_id.nunique())
        per_role = {r: int(x[(x.role == r) & x.gap].shape[0]) for r in ROLES}
        name = "original run (same questions)" if cond == "ORIG" else f"condition {cond}"
        P(f"  {name:<30} {int(ng.sum())}/{int(nc_.sum())} = {pct(e[0])} [{pct(e[1])}, {pct(e[2])}] | "
          f"questions with >=1 gap triplet: {qn} | per model {per_role}")
    P("")
    P("Every number above is computed by rb_analyze.py from the run folder and final_run/thesis_results.csv.")

    if args.sections:
        want = set(args.sections.split(","))
        kept, on = [], True
        for line in L:
            if line.startswith("--- "):
                sec = line[4:].split(".")[0].strip()
                on = sec in want
            if on:
                kept.append(line)
        L[:] = kept
    txt = "\n".join(L)
    open(out_path, "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    print(f"\n[written to {rel(out_path)}]")


def inside(e_share, e_ras):
    if any(v != v for v in (e_share[1], e_share[2], e_ras[1], e_ras[2])):
        return "n/a"
    ok = (-BAND_SHARE <= e_share[1] and e_share[2] <= BAND_SHARE and -BAND_RAS <= e_ras[1] and e_ras[2] <= BAND_RAS)
    return "yes" if ok else "no"


if __name__ == "__main__":
    main()
