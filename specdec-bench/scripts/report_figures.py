#!/usr/bin/env python
"""Figures for the ACL report, drawn at their printed size so that no scaling happens in LaTeX:
one column = 3.03 in (7.7 cm), the full text width = 6.30 in (16 cm). Text is 6-7.5 pt Times,
matching the body font; the background is white and panel titles are short, because the
captions carry the explanation. Same data as the README and poster figures.

  python scripts/report_figures.py --vllm-results ../vllm-bench/results --out ../report/figures

`--vllm-results` is the DFlash study's results folder (on the `dflash` branch); without it the
DFlash figure is drawn from results/figures/dflash_vllm_h200.csv, which plot_dflash.py writes.
Each figure is written as <name>.pdf (fonts embedded as TrueType, as aclpubcheck wants).
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from analyze_per_question import BENCH_NAMES, ORDER, analyse, cost_matrix, load, mt_bench_category  # noqa: E402
from plot_trees import label  # noqa: E402
from theme import AXIS, DFLASH, EAGLE, GRID, INK, INK_2, NULL_BAND, OTHER, RAMP, SERIES, TALON  # noqa: E402

IN_REPORT = ["cost", "steps", "batch", "dflash"]
COL, TW = 3.03, 6.30           # inches: ACL column width and text width
FS, FS_S, FS_T = 7, 6.3, 7.5   # labels, ticks/legends/annotations, panel titles
F = "results/figures"
PB = ["results/template_sweep_humaneval_h200", "results/template_sweep_gsm8k_h200",
      "results/template_sweep_qa_h200", "results/template_sweep_sum_h200",
      "results/depth_grid_humaneval_gsm8k_mt_bench_h200", "results/width_grid_humaneval_gsm8k_mt_bench_h200"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS_S, "axes.titlesize": FS_T, "axes.labelsize": FS,
    "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "legend.fontsize": FS_S,
    "axes.titlelocation": "left", "axes.titlepad": 4, "axes.labelpad": 2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 2, "ytick.major.size": 0,
    "xtick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2,
    "legend.columnspacing": 1.0, "legend.handletextpad": 0.4, "legend.labelspacing": 0.25,
    "lines.linewidth": 1.2, "lines.markersize": 3, "grid.color": GRID, "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
})


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def out(fig, d, name):
    path = os.path.join(d, name + ".pdf")
    fig.savefig(path)
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f"wrote {path} ({w:.2f} x {h:.2f} in)")


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------
def fig_cost(d):
    """(a) measured vs modelled wall time; (b) HumanEval width-10 trees, time per token split."""
    data = load(PB)
    benches = [b for b in ORDER if len(data.get(b, {})) >= 5]
    fits = {b: cost_matrix(b, data[b]) for b in benches}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 2.3), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.28})
    style(a1, "both")
    style(a2)

    hi = 0.0
    for b in benches:              # one colour: the fit, not the workload, is the point of this panel
        m = fits[b]
        a1.scatter(m["pred"].ravel(), m["T"].ravel(), s=1.5, alpha=0.35, color=EAGLE, linewidths=0,
                   rasterized=True)
        hi = max(hi, m["T"].max(), m["pred"].max())
    r2 = [fits[b]["r2"] for b in benches]
    a1.text(0.04, 0.96, f"{len(benches)} workloads, every answer × fixed tree\n"
            f"$R^2$ {min(r2):.3f}–{max(r2):.3f} per workload", transform=a1.transAxes,
            ha="left", va="top", fontsize=FS_S, color=INK)
    a1.plot([0, hi], [0, hi], color=INK_2, linewidth=0.7, linestyle=(0, (4, 3)))
    a1.set_xlim(0, hi * 1.02)
    a1.set_ylim(0, hi * 1.02)
    a1.set_xlabel("modelled wall time per answer (s)")
    a1.set_ylabel("measured wall time per answer (s)")
    a_ms = np.mean([fits[b]["coef"][0] for b in benches]) * 1e3
    b_ms = np.mean([fits[b]["coef"][1] for b in benches]) * 1e3
    a1.set_title(f"(a) time ≈ {a_ms:.0f} ms × steps + {b_ms:.1f} ms × draft passes + prefill")

    bench = "humaneval"
    m, runs = fits[bench], data[bench]
    shapes = ["eagle3_s2_k10_b60", "eagle3_s3_k10_b60", "eagle3_s5_k10_b60", "eagle3_s7_k10_b60",
              "eagle3_s9_k10_b60", "eagle3_s13_k10_b60", "eagle3_s21_k10_b60"]
    cfgs = [c for c in shapes if c in m["cfgs"]]
    depth = [int(c.split("_")[1][1:]) - 1 for c in cfgs]
    tot = lambda c, k: sum(runs[c][q][k] for q in m["qs"])
    N = np.array([tot(c, "new_tokens") for c in cfgs], float)
    V = np.array([tot(c, "verify_steps") for c in cfgs], float)
    D = np.array([tot(c, "draft_forwards") for c in cfgs], float)
    T = np.array([tot(c, "wall_time") for c in cfgs], float) - m["coef"][2] * len(m["qs"])
    ver, dra = m["coef"][0] * V / N * 1e3, m["coef"][1] * D / N * 1e3
    xs = np.arange(len(cfgs))
    a2.bar(xs, ver, color=OTHER, width=0.62, label="verify: one target pass per step")
    a2.bar(xs, dra, bottom=ver, color=TALON, width=0.62, label="draft: one pass per tree layer")
    a2.plot(xs, T / N * 1e3, color=INK, marker="o", markersize=2.5, linewidth=0.9,
            label="measured (prefill removed)")
    for x, t in zip(xs, N / V):
        a2.text(x, 0.25, f"τ {t:.1f}", ha="center", fontsize=5.6, color="white")
    best = int(np.argmin(ver + dra))
    a2.annotate("fastest", (xs[best], (ver + dra)[best]), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=FS_S, color=INK, fontweight="bold")
    a2.set_xticks(xs, [f"{x}×10" for x in depth])
    a2.tick_params(axis="x", length=0)
    a2.set_xlabel("tree depth × width (budget 60)")
    a2.set_ylabel("decode time per token (ms)")
    a2.set_ylim(0, (ver + dra).max() * 1.38)
    a2.legend(loc="upper center", ncol=1)
    a2.set_title(f"(b) {BENCH_NAMES[bench]}: deeper trees accept more but draft longer")
    fig.subplots_adjust(left=0.065, right=0.995, top=0.91, bottom=0.165)
    out(fig, d, "cost_model_h200")


# ---------------------------------------------------------------------------------------------
def fig_steps(d, cols=64, lines=16, fs=5.7):
    """Two responses with every verification step shaded by the drafts it accepted."""
    from matplotlib.colors import LinearSegmentedColormap
    from plot_steps import find, layout
    folders = ["results/step_log_humaneval_h200", "results/step_log_mt_bench_h200"]
    rows = [find(folders, "eagle3_s9_k10_b60", q) for q in ("humaneval:23:0", "mt_bench:84:0")]
    top = max(s[1] for r in rows for s in r["step_log"])
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    shade = [cmap(i / top) for i in range(top + 1)]
    dark = lambda k: k >= 0.5 * top
    cw, lh = 0.6, 1.55                                 # character width, line height (font-size units)
    gap, title_h, key_h = 0.12, 0.2, 0.2               # inches
    pw = cols * cw * fs / 72                           # panel width
    ph = lines * lh * fs / 72
    W, H = 2 * pw + gap, ph + title_h + key_h
    fig = plt.figure(figsize=(W, H))
    for i, row in enumerate(rows):
        ax = fig.add_axes([i * (pw + gap) / W, key_h / H, pw / W, ph / H])
        ax.set_xlim(0, cols * cw)
        ax.set_ylim(lines * lh, 0)
        ax.axis("off")
        for line, c0, c1, text, acc, leaf in layout(row, cols, lines):
            k = min(acc, top)
            y = line * lh
            ax.add_patch(Rectangle((c0 * cw + 0.08, y + 0.12), (c1 - c0) * cw - 0.16, lh - 0.24,
                                   facecolor=shade[k], edgecolor="none"))
            ax.text(c0 * cw + 0.04, y + lh / 2, text, fontsize=fs, family="DejaVu Sans Mono", va="center",
                    ha="left", color="white" if dark(k) else INK)
            if leaf:
                ax.plot([c0 * cw + 0.08, c1 * cw - 0.08], [y + lh - 0.05] * 2, color=INK, linewidth=0.6)
        steps = row["step_log"]
        ax.set_title(f'{BENCH_NAMES[row["bench"]]} (question {row["question_id"]}): {row["new_tokens"]} tokens, '
                     f'{len(steps)} steps, τ = {row["new_tokens"] / len(steps):.1f}', fontsize=FS_S, pad=2)
    key = fig.add_axes([0, 0, 1, (key_h - 0.04) / H])
    key.axis("off")
    key.set_xlim(0, W * 72)                            # points
    key.set_ylim(0, 1)
    key.text(0, 0.5, "drafts accepted in the step:", fontsize=FS_S, color=INK_2, va="center")
    x0, bw = 88, 9
    for i, c in enumerate(shade):
        key.add_patch(Rectangle((x0 + i * (bw + 1), 0.1), bw, 0.8, facecolor=c, edgecolor="none"))
        key.text(x0 + i * (bw + 1) + bw / 2, 0.5, str(i), fontsize=5.5, ha="center", va="center",
                 color="white" if dark(i) else INK)
    key.text(x0 + (top + 1) * (bw + 1) + 8, 0.5, "underlined: the accepted path reached the end of the tree",
             fontsize=FS_S, color=INK_2, va="center")
    out(fig, d, "steps_examples")


# ---------------------------------------------------------------------------------------------
def fig_batch(d):
    """SGLang speedup against batch size (geometric mean of HumanEval and Alpaca)."""
    # SGLang counts draft passes (steps); the report writes depth D = steps - 1, as for the EAGLE code
    short = {"Chain, 7 deep (budget 8)": "chain, 7 tokens (dashed)", "Chain, 3 deep (budget 4)": "chain, 3 tokens",
             "Tree 7 × 2 (budget 16)": "tree 6×2 (16 tokens)", "Tree 6 × 3 (budget 32)": "tree 5×3 (32 tokens)",
             "Tree 9 × 10 (budget 60, EAGLE-3)": "tree 8×10 (60 tokens)"}
    curves = defaultdict(list)
    for r in read_csv(os.path.join(F, "batch_curve_h200.csv")):
        curves[r["shape"]].append((int(r["batch_size"]), float(r["speedup_geomean_humaneval_alpaca"])))
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    style(ax)
    ax.plot([0.85, 32], [1.0, 1.0], color=INK_2, linewidth=0.7, linestyle=(0, (4, 3)))  # stops before the labels
    ax.text(1.0, 1.03, "plain decoding", fontsize=FS_S, color=INK_2, va="bottom", ha="left")
    look = {"Chain, 7 deep (budget 8)": (TALON, (0, (3, 1.5))), "Chain, 3 deep (budget 4)": (TALON, "-"),
            "Tree 7 × 2 (budget 16)": (OTHER, "-"), "Tree 6 × 3 (budget 32)": (DFLASH, "-"),
            "Tree 9 × 10 (budget 60, EAGLE-3)": (EAGLE, "-")}
    ends = []
    for lab, pts in curves.items():
        xs, ys = zip(*sorted(pts))
        c, ls = look[lab]
        ax.plot(xs, ys, color=c, linestyle=ls, marker="o", markersize=2.5)
        ends.append([ys[-1], xs[-1], short.get(lab, lab), c])
    ends.sort(key=lambda e: -e[0])                     # dodge end labels that would overlap
    for j in range(1, len(ends)):
        ends[j][0] = min(ends[j][0], ends[j - 1][0] - 0.2)
    for y, x, lab, c in ends:
        ax.text(x * 1.12, y, lab, color=INK, fontsize=FS_S, va="center")
    xt = sorted({b for pts in curves.values() for b, _ in pts})
    ax.set_xscale("log", base=2)
    ax.set_xticks(xt, [str(x) for x in xt])
    ax.minorticks_off()
    ax.set_xlim(0.85, xt[-1] * 6.5)
    ax.set_ylim(0, 3.3)
    ax.set_xlabel("batch size (concurrent requests)")
    ax.set_ylabel("speedup over plain decoding")
    ax.spines["bottom"].set_bounds(1, xt[-1])
    fig.subplots_adjust(left=0.115, right=0.995, top=0.97, bottom=0.17)
    out(fig, d, "batch_curve_h200")


# ---------------------------------------------------------------------------------------------
def dflash_data(vllm_results):
    """(draft ms per (method, k), best (speedup, k) per (method, bench), speedup per (method, k, batch))."""
    draft, best, curve = {}, {}, {}
    if vllm_results:
        tmp = os.path.join(F, "dflash_vllm_h200.png")
        subprocess.run([sys.executable, "scripts/plot_dflash.py", vllm_results, "--out", tmp], check=True)
    for r in read_csv(os.path.join(F, "dflash_vllm_h200.csv")):
        m, k, x, v = r["method"], int(r["k"]), r["bench_or_batch"], float(r["value"])
        if r["panel"] == "draft_ms_mean":
            draft[(m, k)] = v
        elif r["panel"] == "best_speedup_bs1":
            best[(m, x)] = (v, k)
        else:
            curve[(m, k, int(x))] = v
    return draft, best, curve


def fig_dflash(d, vllm_results):
    draft, best, curve = dflash_data(vllm_results)
    methods = [("eagle3", "EAGLE-3 (chain)", "o"), ("dflash", "DFlash (block)", "D")]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(TW, 1.95),
                                     gridspec_kw={"width_ratios": [1, 1.45, 1.15], "wspace": 0.36})
    for ax in (a1, a2, a3):
        style(ax)
    for i, (m, lab, mk) in enumerate(methods):
        ks = sorted(k for mm, k in draft if mm == m)
        a1.plot(ks, [draft[(m, k)] for k in ks], color=(EAGLE, DFLASH)[i], marker=mk, markersize=2.5, label=lab)
    a1.set_xticks([1, 3, 5, 7, 9])
    a1.set_ylim(0, 2.5)
    a1.set_xlabel("draft length $k$ (tokens)")
    a1.set_ylabel("drafting ms per step")
    a1.legend(loc="upper left")
    a1.set_title("(a) drafting cost, batch 1")

    benches = [b for b in ORDER if ("dflash", b) in best]
    xs = np.arange(len(benches))
    bw = 0.38
    for i, (m, lab, _) in enumerate(methods):
        vals = [best[(m, b)] for b in benches]
        a2.bar(xs + (i - 0.5) * bw, [v for v, _ in vals], width=bw * 0.92, color=(EAGLE, DFLASH)[i], label=lab)
        for x, (v, k) in zip(xs + (i - 0.5) * bw, vals):
            a2.text(x, v + 0.05, f"{k}", ha="center", va="bottom", fontsize=5.5, color=INK_2)
    a2.set_xticks(xs, [BENCH_NAMES[b] for b in benches], rotation=25, ha="right", rotation_mode="anchor")
    a2.tick_params(axis="x", length=0)
    a2.set_ylim(0, 4.3)
    a2.set_ylabel("best speedup over plain")
    a2.set_title("(b) best $k$ per workload, batch 1")

    styles = {0: (0, (3, 1.5)), 1: "-"}
    rank = defaultdict(int)
    batches = sorted({b for _, _, b in curve})
    for m, k in sorted({(m, k) for m, k, _ in curve}, key=lambda c: (c[0] != "eagle3", c[1])):
        c = EAGLE if m == "eagle3" else DFLASH
        ls = styles[rank[m]]
        rank[m] += 1
        a3.plot(batches, [curve[(m, k, b)] for b in batches], color=c, linestyle=ls, marker="o",
                markersize=2, label=("EAGLE-3" if m == "eagle3" else "DFlash") + f" $k$={k}")
    a3.set_xscale("log", base=2)
    a3.set_xticks(batches, [str(b) for b in batches])
    a3.minorticks_off()
    a3.set_ylim(1.4, 3.2)
    a3.set_xlabel("batch size")
    a3.set_ylabel("speedup (mean of 6)")
    a3.legend(loc="lower left", handlelength=2.2)
    a3.set_title("(c) batch curve")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.9, bottom=0.24)
    out(fig, d, "dflash_vllm_h200")


# ---------------------------------------------------------------------------------------------
def fig_dxw80(d):
    """Speed of every depth x width = 80 tree, relative to 8 x 10."""
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    style(ax)
    ax.axhline(1.0, color=INK_2, linewidth=0.6)
    for i, b in enumerate(["humaneval", "gsm8k", "sum", "qa"]):
        rows = read_csv(f"results/dxw80_sweep_{b}_h200/summary.csv")
        ref = next(float(r["throughput_tok_s"]) for r in rows if r["config"] == "eagle3_s9_k10_b60")
        pts = sorted((int(m[1]) - 1, int(m[2]), float(r["throughput_tok_s"]) / ref)
                     for r in rows if (m := re.fullmatch(r"eagle3_s(\d+)_k(\d+)_b60", r["config"])))
        ax.plot(range(len(pts)), [s for *_, s in pts], color=SERIES[i], marker=markers[i], markersize=2.5,
                label=BENCH_NAMES[b])
    ax.set_xticks(range(len(pts)), [f"{dd}×{w}" for dd, w, _ in pts])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("tree depth × width (deeper and narrower to the right)")
    ax.set_ylabel("speed relative to 8×10")
    ax.legend(loc="lower center", ncol=2)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.97, bottom=0.18)
    out(fig, d, "dxw80_speed_h200")


# ---------------------------------------------------------------------------------------------
def fig_per_question(d):
    """How many questions gain how much from their own best tree, one panel per workload."""
    data = load(PB)
    results = [analyse(b, data[b], groups=mt_bench_category if b == "mt_bench" else None)[0]
               for b in ORDER if len(data.get(b, {})) >= 5]
    fig, axes = plt.subplots(1, len(results), figsize=(TW, 1.6), sharey=True, gridspec_kw={"wspace": 0.12})
    hi = 40.0
    bins = np.arange(0, hi + 2.5, 2.5)
    for ax, r in zip(axes, results):
        style(ax)
        g = np.clip((r["gain"] - 1) * 100, 0, hi - 0.01)
        ax.hist(g, bins=bins, color=SERIES[0], edgecolor="white", linewidth=0.4)
        ax.set_title(f'{BENCH_NAMES[r["bench"]]}: all +{(r["oracle_vs_single"] - 1) * 100:.1f}%')
        ax.text(0.97, 0.95, f'best single {label(r["best_single"]).replace("EAGLE-3 ", "")}\n'
                            f'{r["share_gain_10"] * 100:.0f}% gain >10%',
                transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=INK_2)
        ax.set_xticks([0, 10, 20, 30, 40], ["0", "10", "20", "30", "40+"])
        ax.set_xlabel("gain (%)")
    axes[0].set_ylabel("questions")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.88, bottom=0.21)
    out(fig, d, "per_question_gain")


# ---------------------------------------------------------------------------------------------
def fig_subtypes(d):
    """One tree per sub-type or cluster: chosen after the fact, held out, and random groups."""
    rows = [r for r in read_csv(os.path.join(F, "subtypes.csv")) if not r["group"]]
    benches = [b for b in ORDER if any(r["bench"] == b for r in rows)]
    fig, axes = plt.subplots(1, len(benches), figsize=(TW, 1.75), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.1})
    pct = lambda r, k: (float(r[k]) - 1) * 100
    for ax, b in zip(axes, benches):
        style(ax, "x")
        rs = [r for r in rows if r["bench"] == b]
        ys = np.arange(len(rs))[::-1]
        for y, r in zip(ys, rs):
            ax.plot([pct(r, "null_mean"), pct(r, "null_p95")], [y, y], color=NULL_BAND, linewidth=3.5,
                    solid_capstyle="round", zorder=1)
            ax.scatter(pct(r, "in_sample"), y, s=12, facecolor="white", edgecolor=SERIES[0], linewidth=0.9, zorder=3)
            ax.scatter(pct(r, "held_out"), y, s=10, color=SERIES[1], marker="D", zorder=3, linewidth=0)
        ax.axvline(0, color=INK_2, linewidth=0.6)
        ax.set_yticks(ys, ["sub-type"] + [r["grouping"] for r in rs[1:]])
        ax.set_title(f'{BENCH_NAMES[b]}\n' + r"$\it{sub}$-$\it{type}$: " + rs[0]["grouping"], fontsize=FS)
        ax.set_xlabel("vs one tree (%)")
        ax.set_ylim(-0.6, len(rs) - 0.4)
    h = [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=SERIES[0], markersize=3.5),
         Line2D([], [], marker="D", linestyle="", color=SERIES[1], markersize=3),
         Line2D([], [], color=NULL_BAND, linewidth=3.5)]
    fig.legend(h, ["chosen after the fact", "held-out choice", "random groups of the same sizes (mean to 95th pct.)"],
               loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, handlelength=2.2, handletextpad=0.6)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.74, bottom=0.19)
    out(fig, d, "subtypes")


# ---------------------------------------------------------------------------------------------
def fig_variable_depth(d):
    """Replayed variable-depth policies against the best fixed depth."""
    rows = read_csv(os.path.join(F, "variable_depth.csv"))
    names = [("prev_test", "previous step (held out)", SERIES[1]),
             ("pos_test", "position in response (held out)", SERIES[2]),
             ("per_question", "per question, after the fact", INK_2),
             ("per_step", "per step, clairvoyant", SERIES[0])]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    style(ax)
    x = np.arange(len(rows))
    wbar = 0.2
    for i, (key, lab, c) in enumerate(names):
        ax.bar(x + (i - 1.5) * wbar, [(float(r[key]) - 1) * 100 for r in rows], wbar * 0.92, color=c, label=lab)
    ax.axhline(0, color=INK_2, linewidth=0.6)
    ax.set_xticks(x, [BENCH_NAMES[r["bench"]] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("speed vs best fixed depth (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.83, bottom=0.1)
    out(fig, d, "variable_depth")


# ---------------------------------------------------------------------------------------------
def fig_widths(d):
    """Mean verified nodes per depth, EAGLE-3 vs TALON, one panel per workload."""
    rows = read_csv(os.path.join(F, "widths_eagle_vs_talon_h200.csv"))
    benches = list(dict.fromkeys(r["bench"] for r in rows))
    configs = [("eagle3_s9_k10_b60", "EAGLE-3 8×10"), ("adaptive_n60_mu0.03_k10", "TALON"),
               ("eagle3_s6_k16_b60", "EAGLE-3 5×16")]
    fig, axes = plt.subplots(1, len(benches), figsize=(TW, 1.6), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, b in zip(axes, benches):
        style(ax)
        for i, (cfg, lab) in enumerate(configs):
            pts = [(int(r["depth"]), float(r["mean_width"])) for r in rows if r["bench"] == b and r["config"] == cfg]
            if pts:
                ax.plot(*zip(*pts), color=SERIES[i], marker="o", markersize=2, label=lab)
        ax.set_title(BENCH_NAMES[b])
        ax.set_xlabel("depth")
        ax.set_xlim(0, None)
    axes[0].set_ylabel("mean nodes at this depth")
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.0))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.8, bottom=0.22)
    out(fig, d, "widths_eagle_vs_talon_h200")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="the report's figures folder")
    p.add_argument("--vllm-results", help="the dflash branch's vllm-bench/results (optional)")
    p.add_argument("--only", nargs="*", help="figure names to draw (default: the four in the report: "
                   "cost steps batch dflash; also dxw80 per_question subtypes variable_depth widths)")
    a = p.parse_args()
    d = os.path.abspath(a.out)
    vllm = os.path.abspath(a.vllm_results) if a.vllm_results else None
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    os.makedirs(d, exist_ok=True)
    figs = {"cost": fig_cost, "steps": fig_steps, "batch": fig_batch,
            "dflash": lambda dd: fig_dflash(dd, vllm), "dxw80": fig_dxw80,
            "per_question": fig_per_question, "subtypes": fig_subtypes,
            "variable_depth": fig_variable_depth, "widths": fig_widths}
    for name, fn in figs.items():
        if name in (a.only or IN_REPORT):
            fn(d)


if __name__ == "__main__":
    main()
