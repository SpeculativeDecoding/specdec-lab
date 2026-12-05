#!/usr/bin/env python
"""The two-number cost model behind the batch-1 results (Path B, H200).

  wall time = a x verify steps + b x draft passes + c

is fitted per workload over every (question, shape) pair (`analyze_per_question.cost_matrix`).

  Left:  measured against modelled wall time, every (question, shape) pair of every workload.
  Right: one workload's width-10 trees at increasing depth: modelled decode time per token split
         into its verify part (a V / N) and its draft part (b D / N), with the measured time per
         token. Deeper trees accept more per step, so the verify part falls, but each extra layer
         is one more draft pass, so the draft part rises.

  python scripts/plot_cost_model.py results/template_sweep_*_h200 \
      results/depth_grid_humaneval_gsm8k_mt_bench_h200 results/width_grid_humaneval_gsm8k_mt_bench_h200 \
      --out results/figures/cost_model_h200.png

Also writes <out>.csv (coefficients and fit per workload), <out>.pdf and <out>.svg.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_per_question import BENCH_NAMES, ORDER, cost_matrix, load  # noqa: E402

DEPTH_SHAPES = ["eagle3_s2_k10_b60", "eagle3_s3_k10_b60", "eagle3_s5_k10_b60", "eagle3_s7_k10_b60",
                "eagle3_s9_k10_b60", "eagle3_s13_k10_b60", "eagle3_s21_k10_b60"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--bench", default="humaneval", help="workload of the right panel")
    p.add_argument("--min-shapes", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_trees import GRID, INK, INK_2, SERIES, SURFACE

    data = load(a.folders)
    benches = [b for b in ORDER if len(data.get(b, {})) >= a.min_shapes]
    fits = {b: cost_matrix(b, data[b]) for b in benches}

    base = os.path.splitext(a.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bench", "shapes", "turns", "verify_ms", "draft_pass_ms", "prefill_ms", "r2",
                    "median_abs_err"])
        for b, m in fits.items():
            err = float(np.median(np.abs(m["T"] - m["pred"]) / m["T"]))
            w.writerow([b, len(m["cfgs"]), len(m["qs"]), round(m["coef"][0] * 1e3, 2),
                        round(m["coef"][1] * 1e3, 3), round(m["coef"][2] * 1e3, 1),
                        round(m["r2"], 4), round(err, 4)])
            print(f'{b:10s} {len(m["cfgs"]):2d} shapes  verify {m["coef"][0] * 1e3:5.1f} ms  '
                  f'draft {m["coef"][1] * 1e3:4.2f} ms  R2 {m["r2"]:.4f}  median err {err * 100:.1f}%')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1, 1.15]})
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8, length=0)

    # Left: measured vs modelled
    hi = 0.0
    for i, b in enumerate(benches):
        m = fits[b]
        ax1.scatter(m["pred"].ravel(), m["T"].ravel(), s=5, alpha=0.35, color=SERIES[i], linewidths=0,
                    label=f'{BENCH_NAMES[b]} (R² {m["r2"]:.3f})')
        hi = max(hi, m["T"].max(), m["pred"].max())
    ax1.plot([0, hi], [0, hi], color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax1.set_xlim(0, hi * 1.02)
    ax1.set_ylim(0, hi * 1.02)
    ax1.set_xlabel("modelled wall time per answer (s)", fontsize=9, color=INK_2)
    ax1.set_ylabel("measured wall time per answer (s)", fontsize=9, color=INK_2)
    leg = ax1.legend(fontsize=7.5, frameon=False, loc="upper left", markerscale=3, handletextpad=0.3)
    for t in leg.get_texts():
        t.set_color(INK_2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    a_ms = np.mean([fits[b]["coef"][0] for b in benches]) * 1e3
    b_ms = np.mean([fits[b]["coef"][1] for b in benches]) * 1e3
    ax1.set_title(f"time ≈ {a_ms:.0f} ms × verify steps + {b_ms:.1f} ms × draft passes + prefill",
                  fontsize=9, color=INK, loc="left")

    # Right: decomposition against depth for one workload
    m = fits[a.bench]
    cfgs = [c for c in DEPTH_SHAPES if c in m["cfgs"]]
    idx = [m["cfgs"].index(c) for c in cfgs]
    depth = np.array([int(c.split("_")[1][1:]) - 1 for c in cfgs])
    runs = data[a.bench]
    tot = lambda c, k: sum(runs[c][q][k] for q in m["qs"])
    N = np.array([tot(c, "new_tokens") for c in cfgs], float)
    V = np.array([tot(c, "verify_steps") for c in cfgs], float)
    D = np.array([tot(c, "draft_forwards") for c in cfgs], float)
    T = np.array([tot(c, "wall_time") for c in cfgs], float) - m["coef"][2] * len(m["qs"])
    ver, dra = m["coef"][0] * V / N * 1e3, m["coef"][1] * D / N * 1e3
    tau = N / V
    xs = np.arange(len(cfgs))
    ax2.bar(xs, ver, color=SERIES[0], width=0.62, label="verify: one target pass per step")
    ax2.bar(xs, dra, bottom=ver, color=SERIES[1], width=0.62, label="draft: one pass per tree layer")
    ax2.plot(xs, T / N * 1e3, color=INK, marker="o", markersize=4, linewidth=1.2,
             label="measured (prefill removed)")
    for x, v, d, t in zip(xs, ver, dra, tau):
        ax2.text(x, 0.25, f"τ {t:.1f}", ha="center", fontsize=7.5, color=SURFACE)
    best = int(np.argmin(ver + dra))
    ax2.annotate("fastest", (xs[best], (ver + dra)[best]), xytext=(0, 14), textcoords="offset points",
                 ha="center", fontsize=8, color=INK, fontweight="bold")
    ax2.set_xticks(xs, [f"{d}×10" for d in depth])
    ax2.set_xlabel("tree depth × width (budget 60)", fontsize=9, color=INK_2)
    ax2.set_ylabel("decode time per token (ms)", fontsize=9, color=INK_2)
    ax2.set_ylim(0, (ver + dra).max() * 1.32)
    ax2.grid(axis="x", visible=False)
    leg = ax2.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=1)
    for t in leg.get_texts():
        t.set_color(INK_2)
    ax2.set_title(f"{BENCH_NAMES[a.bench]}: deeper trees accept more but pay a draft pass per layer",
                  fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    from figsave import save
    save(fig, a.out, dpi=200, facecolor=SURFACE)
    print("wrote", a.out, "and its .pdf, .svg, .csv")
    for d, v, dr, t, meas in zip(depth, ver, dra, tau, T / N * 1e3):
        print(f"  depth {d:2d}: verify {v:5.2f} + draft {dr:5.2f} = {v + dr:5.2f} ms/token "
              f"(measured {meas:5.2f}), tau {t:.2f}")


if __name__ == "__main__":
    main()
