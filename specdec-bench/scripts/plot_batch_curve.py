#!/usr/bin/env python
"""Path A (SGLang, H200): speedup over plain decoding against batch size, one line per draft shape.

Batch 1, 8 and 32 come from the 21-shape sweep (`sglang_h200/`), batch 2, 4 and 16 from the
batch-size curve (`sglang_bscurve_humaneval_alpaca_h200/`), which ran HumanEval and Alpaca only.
Each point is the geometric mean of the two workloads' speedups.

  python scripts/plot_batch_curve.py results/sglang_h200 results/sglang_bscurve_humaneval_alpaca_h200 \
      --out results/figures/batch_curve_h200.png

Also writes <out>.csv, <out>.pdf and <out>.svg.
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# (label, config names; the EAGLE-3 reference tree has a different suffix in each folder)
SHAPES = [
    ("Chain, 7 deep (budget 8)", ["eagle3_s7_k1_b8_chain"]),
    ("Chain, 3 deep (budget 4)", ["eagle3_s3_k1_b4_chain"]),
    ("Tree 7 × 2 (budget 16)", ["eagle3_s7_k2_b16"]),
    ("Tree 6 × 3 (budget 32)", ["eagle3_s6_k3_b32"]),
    ("Tree 9 × 10 (budget 60, EAGLE-3)", ["eagle3_s9_k10_b60_adaptive_eagle3_baseline",
                                          "eagle3_s9_k10_b60_eagle3_ref"]),
]
BENCHES = ["humaneval", "alpaca"]


def load(folders):
    """{(config, bench, batch): speedup}, first folder wins."""
    out = {}
    for folder in folders:
        with open(os.path.join(folder, "summary.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["speedup"]:
                    out.setdefault((r["config"], r["bench"], int(r["batch_size"])), float(r["speedup"]))
    return out


def curve(data, names):
    pts = []
    for bs in sorted({k[2] for k in data}):
        vals = []
        for bench in BENCHES:
            v = next((data[(n, bench, bs)] for n in names if (n, bench, bs) in data), None)
            vals.append(v)
        if all(v is not None for v in vals):
            pts.append((bs, math.exp(sum(math.log(v) for v in vals) / len(vals))))
    return pts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_trees import GRID, INK, INK_2, SERIES, SURFACE

    data = load(a.folders)
    curves = [(lab, curve(data, names)) for lab, names in SHAPES]

    base = os.path.splitext(a.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shape", "batch_size", "speedup_geomean_humaneval_alpaca"])
        for lab, pts in curves:
            for bs, s in pts:
                w.writerow([lab, bs, round(s, 3)])

    fig, ax = plt.subplots(figsize=(6.4, 4.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axhline(1.0, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1.0, 1.0, "plain decoding", fontsize=8, color=INK_2, va="bottom", ha="left")
    ends = []
    for i, (lab, pts) in enumerate(curves):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=SERIES[i], linewidth=2, marker="o", markersize=4)
        ends.append([ys[-1], xs[-1], lab, SERIES[i]])
    ends.sort(key=lambda e: -e[0])               # dodge end labels that would overlap
    for j in range(1, len(ends)):
        ends[j][0] = min(ends[j][0], ends[j - 1][0] - 0.13)
    for y, x, lab, c in ends:
        ax.text(x * 1.08, y, lab, color=c, fontsize=8, va="center")
    ax.set_xscale("log", base=2)
    xt = sorted({bs for _, pts in curves for bs, _ in pts})
    ax.set_xticks(xt, [str(x) for x in xt])
    ax.set_xlim(0.85, xt[-1] * 6)
    ax.set_ylim(0, None)
    ax.set_xlabel("batch size (concurrent requests)", fontsize=9, color=INK_2)
    ax.set_ylabel("speedup over plain decoding", fontsize=9, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.set_title("Bigger trees lose their edge as the batch grows\n"
                 "(SGLang, H200; geometric mean of HumanEval and Alpaca)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    from figsave import save
    save(fig, a.out, dpi=200, facecolor=SURFACE)
    print("wrote", a.out, "and its .pdf, .svg, .csv")
    for lab, pts in curves:
        print(f"  {lab:34s} " + "  ".join(f"bs{bs}:{s:.2f}" for bs, s in pts))


if __name__ == "__main__":
    main()
