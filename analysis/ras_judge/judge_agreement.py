"""
judge_agreement.py -- judge 1 (Gemini, v2 prompt) vs judge 2 (DeepSeek, v2 prompt): preregistration.md §12, §17.
NO API CALLS.  Prints agreement figures only (no label counts); writes judge_agreement.txt.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\judge_agreement.py

Exact agreement and unweighted Cohen's kappa over the 4 labels; agreement and kappa on the binary split
D = PARTLY_DIFFERENT/DIFFERENT vs not-D.  Bootstrap 95% CI: 10,000 draws, numpy default_rng(20261019) per statistic,
resampling triplets.  Triplets without a valid label from both judges are excluded and counted.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["SAME", "SAME_LOGIC_DIFF_NUMBERS", "PARTLY_DIFFERENT", "DIFFERENT"]
SEED, N_BOOT = 20261019, 10_000


def labels(path):
    out = {}
    for line in open(os.path.join(HERE, path), encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if d.get("parsed"):
                out[d["triplet_id"]] = d["parsed"]["label"]
    return out


def kappa(a, b, k):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in range(k))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(a, b, k, fn):
    a, b = np.asarray(a), np.asarray(b)
    idx = np.random.default_rng(SEED).integers(0, len(a), (N_BOOT, len(a)))
    v = np.array([fn(a[i], b[i], k) for i in idx])
    return fn(a, b, k), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def agree(a, b, k):
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def compute():
    j1, j2 = labels("judge_calls.jsonl"), labels("judge2_ds_calls.jsonl")
    ids = sorted(set(j1) & set(j2))
    a = [LABELS.index(j1[t]) for t in ids]
    b = [LABELS.index(j2[t]) for t in ids]
    ab, bb = [int(x >= 2) for x in a], [int(x >= 2) for x in b]
    return {"n": len(ids), "missing_j2": sorted(set(j1) - set(j2)),
            "exact": boot(a, b, 4, agree), "kappa": boot(a, b, 4, kappa),
            "bin_agree": boot(ab, bb, 2, agree), "bin_kappa": boot(ab, bb, 2, kappa)}


def main():
    r = compute()
    f = lambda t, pct: (f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}%, {100 * t[2]:.1f}%]" if pct
                        else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]")
    lines = ["=== Judge 1 (google/gemini-4-argon, v2) vs judge 2 (deepseek/deepseek-v4-pro-0813, v2) ===",
             f"triplets with a valid label from both judges: {r['n']} of 121"
             + (f" (judge 2 missing: {', '.join(r['missing_j2'])})" if r["missing_j2"] else ""),
             f"exact agreement (4 labels):          {f(r['exact'], True)}",
             f"Cohen's kappa (4 labels, unweighted): {f(r['kappa'], False)}",
             f"binary agreement (D vs not-D):        {f(r['bin_agree'], True)}",
             f"Cohen's kappa (binary):               {f(r['bin_kappa'], False)}",
             f"bootstrap: {N_BOOT:,} draws, seed {SEED}, resampling triplets"]
    txt = "\n".join(lines)
    open(os.path.join(HERE, "judge_agreement.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
