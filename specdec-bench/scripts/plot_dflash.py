#!/usr/bin/env python
"""vLLM (H200): DFlash's parallel block drafter against EAGLE-3's chain, from the dflash branch's
vllm-bench results (E1 matched-k sweep at batch 1, E2 batch curve).

Three panels: (a) GPU drafting time per decode step against draft length k, mean over the six
workloads; (b) each method's best speedup per workload at batch 1, labelled with the k that gave
it; (c) speedup against batch size, mean over the six workloads, for the four E2 configurations.

  python scripts/plot_dflash.py <dflash branch>/vllm-bench/results --out results/figures/dflash_vllm_h200.png

Also writes <out>.csv, <out>.pdf and <out>.svg.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ORDER = ["humaneval", "gsm8k", "mt_bench", "alpaca", "sum", "qa"]
NAMES = {"humaneval": "HumanEval", "gsm8k": "GSM8K", "mt_bench": "MT-Bench", "alpaca": "Alpaca",
         "sum": "Sum", "qa": "QA"}
METHODS = [("eagle3", "EAGLE-3 (chain)", "o"), ("dflash", "DFlash (block)", "D")]


def rows(root, run):
    with open(os.path.join(root, run, "summary_mean.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["method"] != "ar"]


def mean(xs):
    return sum(xs) / len(xs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="the dflash branch's vllm-bench/results")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from plot_trees import GRID, INK, INK_2, SERIES, SURFACE

    e1, e2 = rows(a.results, "vllm_e1_h200"), rows(a.results, "vllm_e2_h200")
    draft, best = defaultdict(list), {}
    for r in e1:
        draft[(r["method"], int(r["k"]))].append(float(r["draft_ms"]))
        key, v = (r["method"], r["bench"]), float(r["speedup"])
        if key not in best or v > best[key][0]:
            best[key] = (v, int(r["k"]))
    curve = defaultdict(list)
    for r in e2:
        curve[(r["method"], int(r["k"]), int(r["batch_size"]))].append(float(r["speedup"]))
    configs = sorted({(m, k) for m, k, _ in curve}, key=lambda c: (c[0] != "eagle3", c[1]))
    batches = sorted({b for _, _, b in curve})

    base = os.path.splitext(a.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "method", "k", "bench_or_batch", "value"])
        for (m, k), v in sorted(draft.items()):
            w.writerow(["draft_ms_mean", m, k, "", round(mean(v), 3)])
        for (m, b), (v, k) in sorted(best.items()):
            w.writerow(["best_speedup_bs1", m, k, b, round(v, 3)])
        for (m, k, b), v in sorted(curve.items()):
            w.writerow(["speedup_mean_over_benches", m, k, b, round(mean(v), 3)])

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1, 1.45, 1.15], "wspace": 0.42})
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=7, length=0)
    a1, a2, a3 = axes

    for i, (m, lab, mk) in enumerate(METHODS):
        ks = sorted(k for mm, k in draft if mm == m)
        a1.plot(ks, [mean(draft[(m, k)]) for k in ks], color=SERIES[i], marker=mk, markersize=3.5,
                linewidth=1.6, label=lab)
    a1.set_xticks([1, 3, 5, 7, 9])
    a1.set_ylim(0, 2.5)
    a1.set_xlabel("draft length k (tokens)", fontsize=7.5, color=INK_2)
    a1.set_ylabel("drafting ms per step", fontsize=7.5, color=INK_2)
    a1.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.5, labelcolor=INK_2)
    a1.set_title("(a) drafting cost, batch 1", fontsize=8, color=INK, loc="left")

    benches = [b for b in ORDER if ("dflash", b) in best]
    xs = np.arange(len(benches))
    bw = 0.38
    for i, (m, lab, _) in enumerate(METHODS):
        vals = [best[(m, b)] for b in benches]
        a2.bar(xs + (i - 0.5) * bw, [v for v, _ in vals], width=bw * 0.92, color=SERIES[i], label=lab)
        for x, (v, k) in zip(xs + (i - 0.5) * bw, vals):
            a2.text(x, v + 0.05, f"{k}", ha="center", va="bottom", fontsize=5.5, color=INK_2)
    a2.set_xticks(xs, [NAMES[b] for b in benches], fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor")
    a2.set_ylim(0, 4.4)
    a2.set_ylabel("best speedup over plain", fontsize=7.5, color=INK_2)
    a2.set_title("(b) best k per workload, batch 1", fontsize=8, color=INK, loc="left")

    styles = {("eagle3", 0): (SERIES[0], (0, (3, 1.5))), ("eagle3", 1): (SERIES[0], "-"),
              ("dflash", 0): (SERIES[1], (0, (3, 1.5))), ("dflash", 1): (SERIES[1], "-")}
    rank = defaultdict(int)
    for m, k in configs:
        c, ls = styles[(m, rank[m])]
        rank[m] += 1
        ys = [mean(curve[(m, k, b)]) for b in batches]
        lab = ("EAGLE-3" if m == "eagle3" else "DFlash") + f" k={k}"
        a3.plot(batches, ys, color=c, linestyle=ls, linewidth=1.5, marker="o", markersize=2.5, label=lab)
    a3.set_xscale("log", base=2)
    a3.set_xticks(batches, [str(b) for b in batches])
    a3.set_ylim(1.4, 3.2)
    a3.set_xlabel("batch size", fontsize=7.5, color=INK_2)
    a3.set_ylabel("speedup (mean of 6)", fontsize=7.5, color=INK_2)
    a3.legend(frameon=False, fontsize=6, loc="lower left", handlelength=2.2, labelcolor=INK_2)
    a3.set_title("(c) batch curve", fontsize=8, color=INK, loc="left")

    fig.subplots_adjust(left=0.065, right=0.995, top=0.88, bottom=0.24)
    from figsave import save
    save(fig, a.out, dpi=200, facecolor=SURFACE)
    print("wrote", a.out, "and its .pdf, .svg, .csv")


if __name__ == "__main__":
    main()
