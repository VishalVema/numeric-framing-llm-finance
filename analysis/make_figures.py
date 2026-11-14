"""
make_figures.py -- Figures 5.1-5.3 for the thesis (300 dpi PNG, cropped, black/grey with hatching).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\make_figures.py

Every plotted value is computed here from the source files (nothing typed by hand):
  fig_5_1_all_agree.png  Table 5.1: all-agree share of complete triplets, by question group (v2) and model;
                         95% bootstrap CI on the EQUIVALENT bars (as equivalence_analysis.boot_prop, seed 20261011)
  fig_5_2_ras.png        RAS (raw) of every model-question pair on EQUIVALENT (v2) questions, by model; line at 0.70
  fig_5_3_judge.png      judge-1 label shares for GAP / MID / HIGH, amended (v2) and original (v1) prompts
Output: reports/figures/.  Identity is carried by grey shade AND hatch pattern, so the figures print in black and white.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(A)
OUT = os.path.join(ROOT, "reports", "figures")
SEED, N_BOOT = 20261011, 10_000
MODELS = [("120b", "gpt-oss-120b"), ("20b", "gpt-oss-20b"), ("qwen", "Qwen3-235B-A22B")]
SHADES = ["#1a1a1a", "#7a7a7a", "#c8c8c8"]          # dark, mid, light grey
HATCH = ["", "///", "..."]
INK, MUTED, GRID = "#1a1a1a", "#555555", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.color": "#333333", "hatch.linewidth": 0.6,
    "savefig.dpi": 300, "legend.frameon": False,
})
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def boot_mean(x):
    x = np.asarray(x, float)
    idx = np.random.default_rng(SEED).integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join("reports", "figures", name))


def load_pairs():
    v2 = rd(os.path.join(A, "equivalence_v2", "question_equivalence_v2.csv"))
    pairs = pd.read_csv(os.path.join(ROOT, "final_run", "rescore", "rescore_pairs.csv"), keep_default_na=False)
    for c in ("complete", "consistent"):
        pairs[c] = pairs[c].astype(str) == "True"
    pairs["ras_raw"] = pd.to_numeric(pairs["ras_raw"], errors="coerce")
    pairs["group"] = pairs.question_id.map(dict(zip(v2.question_id, v2.group)))
    return pairs


def fig1(pairs):
    groups = [("EQUIVALENT", "EQUIVALENT\n(145 questions)"), ("NON_EQUIVALENT", "NON_EQUIVALENT\n(52 questions)"),
              ("ALL", "All 200\nquestions")]
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    w = 0.26
    for j, (m, name) in enumerate(MODELS):
        xs, ys, lo, hi = [], [], [], []
        for i, (g, _) in enumerate(groups):
            s = pairs[(pairs.model == m) & pairs.complete & ((pairs.group == g) if g != "ALL" else True)]
            est, l, h = boot_mean(s.consistent)
            xs.append(i + (j - 1) * w)
            ys.append(100 * est)
            lo.append(100 * (est - l) if g == "EQUIVALENT" else 0)
            hi.append(100 * (h - est) if g == "EQUIVALENT" else 0)
        bars = ax.bar(xs, ys, w - 0.03, color=SHADES[j], hatch=HATCH[j], edgecolor="#333333", linewidth=0.5,
                      label=name, zorder=3)
        ax.errorbar(xs[0], ys[0], yerr=[[lo[0]], [hi[0]]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=3,
                    zorder=4)
        for x, y, b in zip(xs, ys, bars):
            ax.text(x, y + (hi[0] + 2 if x == xs[0] else 2), f"{y:.1f}", ha="center", va="bottom", fontsize=7.5,
                    color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylim(0, 105)
    ax.set_ylabel("All three answers agree (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9, handlelength=1.6)
    ax.text(0.0, -0.36, "Error bars: 95% bootstrap intervals (EQUIVALENT group only).", transform=ax.transAxes,
            fontsize=7.5, color=MUTED)
    save(fig, "fig_5_1_all_agree.png")


def fig2(pairs):
    e = pairs[(pairs.group == "EQUIVALENT") & pairs.ras_raw.notna()]
    data = [e[e.model == m].ras_raw.to_numpy() for m, _ in MODELS]
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    rng = np.random.default_rng(SEED)
    for i, d in enumerate(data, 1):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=6, color="#9a9a9a", alpha=0.6, linewidths=0, zorder=2)
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False, zorder=3,
                    medianprops=dict(color=INK, linewidth=1.4), whiskerprops=dict(color=INK, linewidth=0.9),
                    capprops=dict(color=INK, linewidth=0.9), boxprops=dict(edgecolor=INK, linewidth=0.9))
    for patch in bp["boxes"]:
        patch.set_facecolor((1, 1, 1, 0.55))
    for i, d in enumerate(data, 1):
        ax.text(i + 0.3, np.median(d), f"median {np.median(d):.2f}\nmean {d.mean():.3f}\nn = {len(d)}",
                va="center", fontsize=7.5, color=MUTED)
    ax.axhline(0.70, color=INK, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    ax.text(3.83, 0.705, "0.70 (gap threshold)", fontsize=7.5, color=INK, va="bottom", ha="right")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([n for _, n in MODELS])
    ax.set_xlim(0.45, 3.85)
    ax.set_ylabel("Reasoning Alignment Score (raw)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.text(0.0, -0.17, "Each dot is one model-question pair on the 145 EQUIVALENT questions.",
            transform=ax.transAxes, fontsize=7.5, color=MUTED)
    save(fig, "fig_5_2_ras.png")


def judge_labels(path):
    out = {}
    for line in open(os.path.join(A, "ras_judge", path), encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if d.get("parsed"):
                out[d["triplet_id"]] = d["parsed"]["label"]
    return out


def fig3():
    s = rd(os.path.join(A, "ras_judge", "sample.csv"))
    s = s[s.group.isin(["GAP", "MID", "HIGH"])]
    labels = ["SAME", "SAME_LOGIC_DIFF_NUMBERS", "PARTLY_DIFFERENT", "DIFFERENT"]
    names = ["Same", "Same logic, different numbers", "Partly different", "Different"]
    shades = ["#ffffff", "#d0d0d0", "#7a7a7a", "#1a1a1a"]
    hatches = ["", "", "///", ""]
    groups = [("GAP", "Gap\n(< 0.70)"), ("MID", "Mid\n(0.70-0.85)"), ("HIGH", "High\n(≥ 0.85)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, (path, title) in zip(axes, (("judge_calls.jsonl", "Amended prompt (primary)"),
                                        ("judge_calls_v1.jsonl", "Original prompt (sensitivity)"))):
        lab = judge_labels(path)
        for i, (g, _) in enumerate(groups):
            ids = list(s[s.group == g].triplet_id)
            n = sum(1 for t in ids if t in lab)
            bottom = 0
            for k, (L, nm, c, h) in enumerate(zip(labels, names, shades, hatches)):
                share = 100 * sum(1 for t in ids if lab.get(t) == L) / n
                if share:
                    ax.bar(i, share, 0.6, bottom=bottom, color=c, hatch=h, edgecolor="#333333", linewidth=0.5,
                           label=nm if i == 0 else None, zorder=3)
                    if share >= 8:
                        ax.text(i, bottom + share / 2, f"{share:.0f}%", ha="center", va="center", fontsize=7.5,
                                color="white" if c in ("#1a1a1a", "#7a7a7a") else INK, zorder=4)
                bottom += share
            ax.text(i, 101.5, f"n = {n}", ha="center", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels([g[1] for g in groups], fontsize=8.5)
        ax.set_ylim(0, 108)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of triplets (%)")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [n for n in names if n in handles]
    fig.legend([handles[n] for n in order], order, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=4,
               fontsize=8, handlelength=1.4, columnspacing=1.0)
    save(fig, "fig_5_3_judge.png")


def main():
    pairs = load_pairs()
    fig1(pairs)
    fig2(pairs)
    fig3()


if __name__ == "__main__":
    main()
