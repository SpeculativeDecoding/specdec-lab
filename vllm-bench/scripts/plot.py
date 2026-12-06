#!/usr/bin/env python
"""Figures for EAGLE-3 vs DFlash on vLLM, from summarize.py's CSVs.

  python scripts/plot.py results/<run> [--out-dir results/<run>/figures]

  speedup_vs_batch.png     speedup over plain decoding vs batch size, one panel per bench
                           (each method at its best k for that batch size, labelled)
  tau_vs_k.png             accepted length tau vs draft tokens k at batch 1
  draft_ms_vs_k.png        drafting time per step vs k at batch 1 (the paper's Figure 3 in vLLM),
                           with one target forward of plain decoding as a reference line
  step_parts_vs_batch.png  draft / verify / other ms per step vs batch size at k = --k
  per_position.png         P(draft position i accepted) at batch 1, k = --k
  (with no k run by both methods and no --k, these two draw every k of each method; the
  shorter k of a method has hollow markers)

Colour follows the method in every figure (validated default palette, dataviz skill): EAGLE-3
blue, DFlash orange; plain decoding is a neutral reference line. Markers differ too (circle /
square), so identity never rests on colour alone; the CSVs are the table view.
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {"eagle3": "#2a78d6", "dflash": "#eb6834"}
MARKER = {"eagle3": "o", "dflash": "s"}
NAME = {"eagle3": "EAGLE-3", "dflash": "DFlash"}
INK, INK_2, GRID, SURFACE, REF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8a8984"


def num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def style(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if ax.get_xscale() == "linear":
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(xlabel, color=INK_2, fontsize=8)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=8)


def panels(n):
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False, facecolor=SURFACE)
    flat = [a for row in axes for a in row]
    for a in flat[n:]:
        a.set_visible(False)
    return fig, flat


def finish(fig, path, title):
    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    handles, labels = [], []
    for ax in fig.axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.95), frameon=False,
                   fontsize=8, ncol=len(labels))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def batch_axis(ax):
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def line(ax, xs, ys, method, **kw):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pts:
        return
    kw = {"label": NAME[method], "markersize": 5, "linewidth": 2, **kw}
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[method], marker=MARKER[method], **kw)


def series(ks, k_common):
    """(method, k, plot kwargs) for the figures drawn at one k: k_common if both methods ran it,
    else every k of each method, labelled, the shorter ones with hollow markers."""
    if k_common:
        return [(m, k_common, {}) for m in COLOR]
    out = []
    for m in COLOR:
        top = max(ks[m] or {0})
        for k in sorted(ks[m]):
            kw = {"label": f"{NAME[m]} k = {k}"}
            if k != top:
                kw.update(markerfacecolor=SURFACE, linewidth=1.2)
            out.append((m, k, kw))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--out-dir", default="")
    p.add_argument("--k", type=int, default=0, help="k for the step-parts and per-position figures "
                   "(default: the largest k run by both methods)")
    p.add_argument("--temperature", type=float, default=0.0)
    a = p.parse_args()
    out = a.out_dir or os.path.join(a.root, "figures")
    os.makedirs(out, exist_ok=True)
    rows = [r for r in read(os.path.join(a.root, "summary_mean.csv"))
            if num(r["temperature"]) == a.temperature]
    benches = sorted({r["bench"] for r in rows})
    spec = [r for r in rows if r["method"] in COLOR]
    ks = {m: {int(r["k"]) for r in spec if r["method"] == m} for m in COLOR}
    k_common = a.k or max((ks["eagle3"] & ks["dflash"]) or {0})
    at_k = series(ks, k_common)
    k_title = f"k = {k_common}" if k_common else "each method's k"

    # 1. speedup vs batch size, best k per (method, bench, batch)
    best = {}
    for r in spec:
        key = (r["method"], r["bench"], int(r["batch_size"]))
        if num(r["speedup"]) is not None and (key not in best or num(r["speedup"]) > num(best[key]["speedup"])):
            best[key] = r
    fig, axes = panels(len(benches))
    for ax, b in zip(axes, benches):
        for m in COLOR:
            pts = sorted((bs, r) for (mm, bb, bs), r in best.items() if mm == m and bb == b)
            line(ax, [bs for bs, _ in pts], [num(r["speedup"]) for _, r in pts], m)
            if pts:  # label only the ends with the chosen k
                for bs, r in (pts[0], pts[-1]):
                    ax.annotate(f"k={r['k']}", (bs, num(r["speedup"])), textcoords="offset points",
                                xytext=(4, 4), fontsize=7, color=INK_2)
        ax.axhline(1.0, color=REF, linewidth=1, linestyle="--")
        batch_axis(ax)
        ax.set_title(b, color=INK, fontsize=9, loc="left")
        style(ax, "batch size (concurrent requests)", "speedup over plain decoding (×)")
    finish(fig, os.path.join(out, "speedup_vs_batch.png"),
           "Speedup vs batch size (best k per point; dashed = plain decoding)")

    # 2. tau vs k, batch 1
    fig, axes = panels(len(benches))
    for ax, b in zip(axes, benches):
        for m in COLOR:
            pts = sorted((int(r["k"]), num(r["tau"])) for r in spec
                         if r["method"] == m and r["bench"] == b and int(r["batch_size"]) == 1)
            line(ax, [k for k, _ in pts], [t for _, t in pts], m)
        ax.set_title(b, color=INK, fontsize=9, loc="left")
        style(ax, "draft tokens per step (k)", "accepted tokens per step (τ)")
    finish(fig, os.path.join(out, "tau_vs_k.png"), "Accepted length τ vs k (batch 1)")

    # 3. draft ms vs k (mean over benches), batch 1
    fig, ax = plt.subplots(figsize=(5, 3.4), facecolor=SURFACE)
    for m in COLOR:
        by_k = defaultdict(list)
        for r in spec:
            if r["method"] == m and int(r["batch_size"]) == 1 and num(r["draft_ms"]) is not None:
                by_k[int(r["k"])].append(num(r["draft_ms"]))
        xs = sorted(by_k)
        line(ax, xs, [sum(by_k[k]) / len(by_k[k]) for k in xs], m)
    ar_fwd = [num(r["verify_ms"]) for r in rows if r["method"] == "ar" and int(r["batch_size"]) == 1
              and num(r["verify_ms"]) is not None]
    if ar_fwd:
        ax.axhline(sum(ar_fwd) / len(ar_fwd), color=REF, linewidth=1, linestyle="--")
        ax.annotate("one target forward (plain decoding)", (ax.get_xlim()[0], sum(ar_fwd) / len(ar_fwd)),
                    textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK_2)
    style(ax, "draft tokens per step (k)", "drafting time per step (ms, GPU)")
    finish(fig, os.path.join(out, "draft_ms_vs_k.png"), "Drafting cost vs k (batch 1, mean over benches)")

    # 4. draft / verify / other per step vs batch size at k_common (mean over benches)
    parts = [("draft_ms", "draft"), ("verify_ms", "verify (target forward)"), ("other_ms", "other")]
    fig, axes = panels(len(parts))
    for ax, (col, title) in zip(axes, parts):
        for m, k, kw in at_k:
            by_bs = defaultdict(list)
            for r in spec:
                if r["method"] == m and int(r["k"]) == k and num(r[col]) is not None:
                    by_bs[int(r["batch_size"])].append(num(r[col]))
            xs = sorted(by_bs)
            line(ax, xs, [sum(by_bs[x]) / len(by_bs[x]) for x in xs], m, **kw)
        if col == "verify_ms":
            by_bs = defaultdict(list)
            for r in rows:
                if r["method"] == "ar" and num(r["verify_ms"]) is not None:
                    by_bs[int(r["batch_size"])].append(num(r["verify_ms"]))
            xs = sorted(by_bs)
            if xs:
                ax.plot(xs, [sum(by_bs[x]) / len(by_bs[x]) for x in xs], color=REF, linestyle="--",
                        linewidth=1, label="plain decoding forward")
        batch_axis(ax)
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        style(ax, "batch size", "ms per step")
    finish(fig, os.path.join(out, "step_parts_vs_batch.png"),
           f"Where one decode step's time goes ({k_title}, mean over benches)")

    # 5. per-position acceptance at batch 1, k_common
    pos_path = os.path.join(a.root, "per_position.csv")
    if os.path.exists(pos_path):
        pr = [r for r in read(pos_path) if int(r["batch_size"]) == 1
              and num(r["temperature"]) == a.temperature]
        fig, axes = panels(len(benches))
        for ax, b in zip(axes, benches):
            for m, k, kw in at_k:
                by = defaultdict(list)
                for r in pr:
                    if (r["method"] == m and int(r["k"]) == k and r["bench"] == b
                            and num(r["pos_rate"]) is not None):
                        by[int(r["position"])].append(num(r["pos_rate"]))
                xs = sorted(by)
                line(ax, xs, [sum(by[x]) / len(by[x]) for x in xs], m, **kw)
            ax.set_ylim(0, 1.02)
            ax.set_title(b, color=INK, fontsize=9, loc="left")
            style(ax, "draft position", "P(position accepted)")
        finish(fig, os.path.join(out, "per_position.png"),
               f"Acceptance by draft position (batch 1, {k_title})")


if __name__ == "__main__":
    main()
