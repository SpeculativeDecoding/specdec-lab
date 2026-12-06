#!/usr/bin/env python
"""Figures for the 40 x 30 in poster, drawn at their printed size (one column = 8.85 in) with
18-22 pt text, so they read from a few feet away. Same data as the report figures.

  python scripts/poster_figures.py --vllm-results ../vllm-bench/results --out results/figures/poster

`--vllm-results` is the DFlash study's results folder (on the `dflash` branch); without it the
DFlash figure reads the committed means in results/figures/dflash_vllm_h200.csv. Each figure is written as .svg, .pdf and .png.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_per_question import BENCH_NAMES, ORDER, analyse, cost_matrix, load  # noqa: E402
from figsave import save  # noqa: E402
from plot_trees import find, layout, rows  # noqa: E402

from theme import AXIS, DFLASH, EAGLE, GRID, INK, INK_2, OTHER, RAMP, SERIES, SURFACE, TALON  # noqa: E402

FONT = "Helvetica Neue"

COL = 8.85                     # inches: one poster column
FS, FS_S, FS_T = 20, 17, 21    # labels, ticks/annotations, panel titles
PB = ["results/template_sweep_humaneval_h200", "results/template_sweep_gsm8k_h200",
      "results/template_sweep_qa_h200", "results/template_sweep_sum_h200",
      "results/depth_grid_humaneval_gsm8k_mt_bench_h200", "results/width_grid_humaneval_gsm8k_mt_bench_h200"]

plt.rcParams.update({"font.size": FS_S, "axes.titlesize": FS_T, "axes.labelsize": FS,
                     "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "legend.fontsize": FS_S,
                     "svg.fonttype": "path", "font.family": FONT})


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(1.2)
    ax.tick_params(colors=INK_2, length=0, pad=6)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def out(fig, d, name):
    fig.patch.set_facecolor(SURFACE)
    paths = save(fig, os.path.join(d, name + ".png"), dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", ", ".join(paths))


def fig_trees(d):
    """Three verified trees of 60 nodes each, side by side on one depth scale."""
    folder = "results/template_sweep_humaneval_h200"
    picks = [("eagle3_s5_k20_b60", "wide and shallow"), ("eagle3_s9_k10_b60", "EAGLE-3 default"),
             ("eagle3_s17_k5_b60", "deep and narrow")]
    trees = []
    for cfg, name in picks:
        r = next(rows(find(folder, cfg, "humaneval")))
        trees.append((cfg, name, r["sample_trees"][1]))
    top = max(max(t["depths"]) for _, _, t in trees)
    fig, axes = plt.subplots(1, 3, figsize=(COL, 5.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, (ax, (cfg, name, t)) in enumerate(zip(axes, trees)):
        parents, depths = t["parents"], t["depths"]
        x = layout(parents, depths)
        span = max(x.values()) or 1
        for j, p in enumerate(parents):
            if p >= 0:
                ax.plot([x[p] / span, x[j] / span], [depths[p], depths[j]], color=AXIS, linewidth=1.1,
                        zorder=1)
        ax.scatter([x[j] / span for j in x], [depths[j] for j in x], s=26, color=EAGLE if cfg == "eagle3_s9_k10_b60" else OTHER,
                   edgecolors=SURFACE, linewidths=0.6, zorder=2)
        s, k = cfg.split("_")[1:3]
        ax.set_title(f"{int(s[1:]) - 1} × {k[1:]}\n{name}", color=INK, loc="center", fontsize=FS_S + 1)
        ax.set_xlim(-0.08, 1.08)
        ax.set_xticks([])
        ax.set_ylim(top + 0.6, -0.6)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_visible(i == 0)
        ax.spines["left"].set_color(AXIS)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].set_yticks([0, 4, 8, 12])
    axes[0].set_ylabel("depth", color=INK_2)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.02)
    out(fig, d, "trees")


def fig_cost(d, data):
    """HumanEval width-10 trees: modelled time per token = verify part + draft part."""
    m = cost_matrix("humaneval", data["humaneval"])
    cfgs = [f"eagle3_s{s}_k10_b60" for s in (2, 3, 5, 7, 9, 13, 21)]
    runs = data["humaneval"]
    tot = lambda c, k: sum(runs[c][q][k] for q in m["qs"])
    depth = [int(c.split("_")[1][1:]) - 1 for c in cfgs]
    N = np.array([tot(c, "new_tokens") for c in cfgs], float)
    V = np.array([tot(c, "verify_steps") for c in cfgs], float)
    D = np.array([tot(c, "draft_forwards") for c in cfgs], float)
    T = np.array([tot(c, "wall_time") for c in cfgs], float) - m["coef"][2] * len(m["qs"])
    ver, dra = m["coef"][0] * V / N * 1e3, m["coef"][1] * D / N * 1e3
    xs = np.arange(len(cfgs))
    fig, ax = plt.subplots(figsize=(COL, 4.8))
    style(ax)
    ax.bar(xs, ver, color=OTHER, width=0.66, label="verify (target model)")
    ax.bar(xs, dra, bottom=ver, color=TALON, width=0.66, label="draft (one pass per layer)")
    ax.plot(xs, T / N * 1e3, color=INK, marker="o", markersize=8, linewidth=2, label="measured")
    for x, t in zip(xs, N / V):
        ax.text(x, 0.3, f"τ\n{t:.1f}", ha="center", va="bottom", fontsize=FS_S - 1, color=SURFACE,
                linespacing=1.0)
    best = int(np.argmin(ver + dra))
    ax.annotate("fastest", (xs[best], (ver + dra)[best]), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=FS_S, color=INK, fontweight="bold")
    ax.set_xticks(xs, [f"{dd}×10" for dd in depth])
    ax.set_xlabel("tree depth × width (60 draft tokens)")
    ax.set_ylabel("ms per generated token")
    ax.set_ylim(0, 11.5)
    leg = ax.legend(frameon=False, loc="upper right", handlelength=1.4)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout()
    out(fig, d, "cost_depth")


def fig_widths(d):
    """Mean nodes at each depth: EAGLE-3 widens with depth, TALON narrows."""
    w = defaultdict(list)
    with open("results/figures/widths_eagle_vs_talon_h200.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w[(r["bench"], r["config"])].append((int(r["depth"]), float(r["mean_width"])))
    lines = [("eagle3_s9_k10_b60", "EAGLE-3 8 × 10", EAGLE, "o"),
             ("eagle3_s6_k16_b60", "EAGLE-3 5 × 16", OTHER, "s"),
             ("adaptive_n60_mu0.03_k10", "TALON", TALON, "D")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 4.0), sharey=True)
    for ax, bench in zip(axes, ["humaneval", "qa"]):
        style(ax)
        for cfg, lab, c, mk in lines:
            pts = w.get((bench, cfg))
            if not pts:
                continue
            pts = [p for p in pts if p[0] <= 16]
            ax.plot(*zip(*pts), color=c, marker=mk, markersize=6, linewidth=2.4, label=lab)
        ax.set_title(BENCH_NAMES[bench], color=INK, loc="left")
        ax.set_xlabel("depth")
        ax.set_xticks([1, 4, 8, 12, 16])
    axes[0].set_ylabel("nodes at this depth")
    h, l = axes[1].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
                     handlelength=1.6, columnspacing=1.2)
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out(fig, d, "widths")


def fig_finer(d, data):
    """Gain over the workload's best single tree, from coarse (sub-type) to fine (step)."""
    pq = {}
    for b in ORDER:
        if len(data.get(b, {})) >= 5:
            pq[b] = analyse(b, data[b])[0]["oracle_vs_single"]
    natural = {"humaneval": "prompt length", "gsm8k": "solution steps", "mt_bench": "category",
               "sum": "prompt length", "qa": "question word"}
    sub = {}
    with open("results/figures/subtypes.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if natural.get(r["bench"]) == r["grouping"] and r["held_out"]:
                sub[r["bench"]] = float(r["held_out"])
    prev, step = {}, {}
    with open("results/figures/variable_depth.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prev[r["bench"]] = float(r["prev_test"])
            step[r["bench"]] = float(r["per_step_vs_logged"])
    series = [("per sub-type (held out)", sub, SERIES[0], None),
              ("per step, from last step (held out)", prev, SERIES[2], None),
              ("per question (oracle)", pq, SERIES[1], "//"),
              ("per step (oracle)", step, SERIES[3], "//")]
    benches = ORDER
    fig, ax = plt.subplots(figsize=(COL, 7.8))
    style(ax, grid="x")
    h = 0.2
    for i, (lab, vals, c, hatch) in enumerate(series):
        ys = [j + (i - 1.5) * h for j in range(len(benches))]
        for y, b in zip(ys, benches):
            if b not in vals:
                continue
            g = (vals[b] - 1) * 100
            ax.barh(y, g, height=h * 0.92, color=c if not hatch else SURFACE, edgecolor=c,
                    hatch=hatch, linewidth=1.6, label=lab if b == next(bb for bb in benches if bb in vals) else None)
            ax.text(g + (0.4 if g >= 0 else -0.4), y, "0" if abs(g) < 0.05 else f"{g:+.1f}", va="center",
                    ha="left" if g >= 0 else "right", fontsize=FS_S - 3, color=INK_2)
    ax.axvline(0, color=INK, linewidth=1.4)
    ax.set_yticks(range(len(benches)), [BENCH_NAMES[b] for b in benches])
    ax.invert_yaxis()
    ax.set_xlim(-4.5, 27)
    ax.set_xlabel("speed gain over the workload's best single tree (%)")
    for j, b in enumerate(benches):
        if b not in sub and b not in pq:
            ax.text(0.6, j - 0.3, "not run on the shape grid", va="center", fontsize=FS_S - 3, color=INK_2,
                    style="italic")
    h_, l_ = ax.get_legend_handles_labels()
    leg = fig.legend(h_, l_, frameon=False, loc="upper center", ncol=2, handlelength=1.4,
                     fontsize=FS_S - 1, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out(fig, d, "finer")


def fig_batch(d):
    """SGLang speedup against batch size (geometric mean of HumanEval and Alpaca), as in the report."""
    look = {"Chain, 3 deep (budget 4)": ("chain, 3 tokens", TALON, "-"),
            "Chain, 7 deep (budget 8)": ("chain, 7 tokens (dashed)", TALON, (0, (3, 1.5))),
            "Tree 7 × 2 (budget 16)": ("tree, 16 tokens", OTHER, "-"),
            "Tree 6 × 3 (budget 32)": ("tree, 32 tokens", DFLASH, "-"),
            "Tree 9 × 10 (budget 60, EAGLE-3)": ("default 8 × 10 tree (60)", EAGLE, "-")}
    curves = defaultdict(list)
    with open("results/figures/batch_curve_h200.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            curves[r["shape"]].append((int(r["batch_size"]), float(r["speedup_geomean_humaneval_alpaca"])))
    fig, ax = plt.subplots(figsize=(COL, 4.2))
    style(ax)
    ax.plot([0.85, 32], [1, 1], color=INK_2, linewidth=1.4, linestyle=(0, (5, 4)))
    ax.text(1.0, 1.05, "no speculation", fontsize=FS_S - 1, color=INK_2, va="bottom")
    ends = []
    for shape, pts in curves.items():
        lab, c, ls = look[shape]
        xs, ys = zip(*sorted(pts))
        ax.plot(xs, ys, color=c, linestyle=ls, marker="o", markersize=7, linewidth=3)
        ends.append([ys[-1], lab, c])
    ends.sort(key=lambda e: -e[0])                       # dodge end labels that would overlap
    for j in range(1, len(ends)):
        ends[j][0] = min(ends[j][0], ends[j - 1][0] - 0.24)
    for y, lab, c in ends:
        ax.text(32 * 1.13, y, lab, color=INK, fontsize=FS_S - 1, va="center")
    xt = [1, 2, 4, 8, 16, 32]
    ax.set_xscale("log", base=2)
    ax.set_xticks(xt, [str(x) for x in xt])
    ax.minorticks_off()
    ax.set_xlim(0.85, 32 * 7.5)
    ax.set_ylim(0, 3.3)
    ax.spines["bottom"].set_bounds(1, 32)
    ax.set_xlabel("batch size (concurrent requests)")
    ax.set_ylabel("speedup")
    fig.subplots_adjust(left=0.1, right=0.995, top=0.97, bottom=0.17)
    out(fig, d, "batch")


def fig_dflash(d, root):
    """vLLM, batch 1: drafting time per step against draft length, and each method's best speedup
    per workload (over its draft lengths), labelled with the draft length that gave it."""
    if root:
        with open(os.path.join(root, "vllm_e1_h200", "summary_mean.csv"), encoding="utf-8") as f:
            rows_ = [r for r in csv.DictReader(f) if r["method"] != "ar"]
        draft, best = defaultdict(list), {}
        for r in rows_:
            draft[(r["method"], int(r["k"]))].append(float(r["draft_ms"]))
            key, v = (r["method"], r["bench"]), float(r["speedup"])
            if key not in best or v > best[key][0]:
                best[key] = (v, int(r["k"]))
        draft = {mk: sum(v) / len(v) for mk, v in draft.items()}
    else:                      # the means written by plot_dflash.py, committed with the results
        draft, best = {}, {}
        with open("results/figures/dflash_vllm_h200.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m, k, x, v = r["method"], int(r["k"]), r["bench_or_batch"], float(r["value"])
                if r["panel"] == "draft_ms_mean":
                    draft[(m, k)] = v
                elif r["panel"] == "best_speedup_bs1":
                    best[(m, x)] = (v, k)
    methods = [("eagle3", "EAGLE-3 (chain)", EAGLE, "o"), ("dflash", "DFlash (block)", DFLASH, "D")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 5.7), gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.62})
    for ax in (a1, a2):
        style(ax)
    for m, lab, c, mk in methods:
        ks = sorted(k for mm, k in draft if mm == m)
        a1.plot(ks, [draft[(m, k)] for k in ks], color=c, marker=mk, markersize=8, linewidth=3, label=lab)
    a1.set_xlabel("draft length k (tokens)")
    a1.set_ylabel("draft ms per step")
    a1.set_xticks([1, 3, 5, 7, 9])
    a1.set_ylim(0, 2.6)
    leg = a1.legend(frameon=False, loc="upper left", handlelength=1.4)
    for t in leg.get_texts():
        t.set_color(INK_2)
    benches = [b for b in ORDER if ("dflash", b) in best]
    xs = np.arange(len(benches))
    w = 0.38
    for i, (m, lab, c, _) in enumerate(methods):
        vals = [best[(m, b)] for b in benches]
        a2.bar(xs + (i - 0.5) * w, [v for v, _ in vals], width=w * 0.92, color=c, label=lab)
        for x, (v, k) in zip(xs + (i - 0.5) * w, vals):
            a2.text(x, v + 0.05, f"k{k}", ha="center", va="bottom", fontsize=FS_S - 4, color=INK_2)
    a2.set_xticks(xs, [BENCH_NAMES[b] for b in benches], fontsize=FS_S - 2)
    a2.set_ylabel("best speedup")
    a2.set_ylim(0, 4.5)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.98, bottom=0.07)
    out(fig, d, "dflash")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vllm-results", help="the dflash branch's vllm-bench/results")
    p.add_argument("--out", default="results/figures/poster")
    a = p.parse_args()
    data = load(PB)
    fig_trees(a.out)
    fig_cost(a.out, data)
    fig_widths(a.out)
    fig_finer(a.out, data)
    fig_batch(a.out)
    fig_dflash(a.out, a.vllm_results)
    fig_steps(a.out)


def fig_steps(d):
    """One HumanEval answer, every token shaded by the drafts accepted in its step (plot_steps.py)."""
    import subprocess
    subprocess.run([sys.executable, "scripts/plot_steps.py", "results/step_log_humaneval_h200",
                    "--config", "eagle3_s9_k10_b60", "--show", "humaneval:23:0", "--cols", "56", "--lines", "9",
                    "--font-size", "18", "--no-key", "--tight", "--ramp", ",".join(RAMP), "--surface", SURFACE,
                    "--family", FONT, "--out", os.path.join(d, "steps.png")], check=True)


if __name__ == "__main__":
    main()
