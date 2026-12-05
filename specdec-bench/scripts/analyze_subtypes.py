#!/usr/bin/env python
"""Does splitting a workload into sub-types find questions that want a different tree?

Groupings use only the prompt, so a real selector could apply them before generating:
  - sub-types from the text: QA by question word, GSM8K by the number of calculation steps in the
    reference solution, HumanEval and Sum by prompt length (tertiles), MT-Bench by category;
  - k-means clusters of sentence embeddings, k = 2..5 (scripts/embed_questions.py).

For every grouping, on the modelled decode time of analyze_per_question.py (Path B, batch 1):
  in-sample   each group gets the shape that is fastest on that group, chosen after the fact
              (an upper bound; with ~10-25 questions per group it also fits noise);
  null        the same for random groups of the same sizes (1,000 shuffles): mean and 95th
              percentile. A grouping that carries information beats the null's 95th percentile;
  held-out    leave-one-out: every question runs the shape that is fastest on the *other*
              questions of its group, against the shape fastest on all other questions. This is
              what a sub-type selector would actually gain.

  python scripts/analyze_subtypes.py results/template_sweep_*_h200 \\
      results/depth_grid_humaneval_gsm8k_mt_bench_h200 results/width_grid_humaneval_gsm8k_mt_bench_h200 \\
      --data-dir EAGLE/eagle/data --clusters results/figures/question_clusters.csv \\
      --out results/figures/subtypes.csv --fig results/figures/subtypes.png
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_per_question import BASE, BENCH_NAMES, ORDER, cost_matrix, load, mt_bench_category  # noqa: E402

QA_WORDS = {"who": "who", "who's": "who", "whose": "who", "when": "when", "where": "where",
            "what": "what / which", "which": "what / which"}


def questions(data_dir, bench):
    out = {}
    with open(os.path.join(data_dir, bench, "question.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                out[str(q["question_id"])] = q
    return out


def tertiles(values):
    """{key: 'short' | 'medium' | 'long'} by rank, three near-equal groups."""
    order = sorted(values, key=lambda k: (values[k], k))
    n = len(order)
    names = ["short", "medium", "long"]
    return {k: names[min(2, i * 3 // n)] for i, k in enumerate(order)}


def text_subtypes(bench, qs, data_dir):
    """(name, {qid_turn: group}) for the workload's sub-types, or None."""
    if bench == "mt_bench":
        return "category", {q: mt_bench_category(q) for q in qs}
    rec = questions(data_dir, bench)
    qid = lambda q: q.split(":")[1]
    if bench == "qa":
        def word(q):
            w = rec[qid(q)]["turns"][0].split()[0].lower()
            return QA_WORDS.get(w, "other")
        return "question word", {q: word(q) for q in qs}
    if bench == "gsm8k":
        def steps(q):
            n = len(re.findall(r"<<", rec[qid(q)]["reference"][0]))
            return "≤ 2 steps" if n <= 2 else ("3 steps" if n == 3 else "≥ 4 steps")
        return "solution steps", {q: steps(q) for q in qs}
    if bench in ("humaneval", "sum"):
        return "prompt length", tertiles({q: len(rec[qid(q)]["turns"][0]) for q in qs})
    return None


def evaluate(L, w, lab, rng, shuffles=1000):
    """In-sample, null and held-out gains of one grouping over the best single shape."""
    lab = np.asarray(lab)
    groups = sorted(set(lab.tolist()))
    tot = (w[:, None] * L)
    single_total = tot.sum(0).min()

    def in_sample(lb):
        return single_total / sum(tot[lb == g].sum(0).min() for g in groups)

    ins = in_sample(lab)
    null = np.array([in_sample(rng.permutation(lab)) for _ in range(shuffles)])
    # held-out: leave question i out when choosing the shape it runs
    all_sum = tot.sum(0)
    grp_sum = {g: tot[lab == g].sum(0) for g in groups}
    base_t = grp_t = 0.0
    for i in range(len(lab)):
        base_t += tot[i, (all_sum - tot[i]).argmin()]
        rest = grp_sum[lab[i]] - tot[i]
        grp_t += tot[i, rest.argmin()] if (lab == lab[i]).sum() > 1 else tot[i, (all_sum - tot[i]).argmin()]
    return {"in_sample": ins, "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
            "p_value": float((null >= ins - 1e-12).mean()), "held_out": base_t / grp_t}


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_trees import GRID, INK, INK_2, SERIES, SURFACE

    benches = [b for b in ORDER if any(r["bench"] == b for r in summary)]
    fig, axes = plt.subplots(1, len(benches), figsize=(3.0 * len(benches), 3.2), sharex=True,
                             squeeze=False, facecolor=SURFACE)
    for ax, b in zip(axes[0], benches):
        rows = [r for r in summary if r["bench"] == b]
        ys = np.arange(len(rows))[::-1]
        for y, r in zip(ys, rows):
            ax.plot([(r["null_mean"] - 1) * 100, (r["null_p95"] - 1) * 100], [y, y], color=GRID,
                    linewidth=5, solid_capstyle="round", zorder=1)
            ax.scatter((r["in_sample"] - 1) * 100, y, s=28, facecolor=SURFACE, edgecolor=SERIES[0],
                       linewidth=1.4, zorder=3, label="chosen after the fact")
            ax.scatter((r["held_out"] - 1) * 100, y, s=28, color=SERIES[1], marker="D", zorder=3,
                       label="held-out selector")
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_yticks(ys, [r["grouping"] for r in rows], fontsize=8, color=INK_2)
        ax.set_title(BENCH_NAMES.get(b, b), fontsize=10, color=INK, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8, length=0)
        ax.set_xlabel("speed vs best single tree (%)", fontsize=8, color=INK_2)
    h, l = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h = h[:2] + [Line2D([], [], color=GRID, linewidth=5)]
    l = l[:2] + ["random groups of the same sizes (mean to 95th percentile)"]
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("One tree per sub-type or embedding cluster: gain over one tree per workload",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    from figsave import save
    save(fig, path, dpi=160, facecolor=SURFACE)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--data-dir", required=True, help="EAGLE/eagle/data (holds <bench>/question.jsonl)")
    p.add_argument("--clusters", help="CSV from embed_questions.py")
    p.add_argument("--base", default=BASE)
    p.add_argument("--min-shapes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="CSV: one row per grouping and one per group")
    p.add_argument("--fig")
    a = p.parse_args()
    data = load(a.folders)
    clusters = defaultdict(dict)
    if a.clusters:
        for r in csv.DictReader(open(a.clusters)):
            clusters[(r["bench"], int(r["k"]))][r["qid_turn"]] = f'c{r["cluster"]}'
    rng = np.random.default_rng(a.seed)
    summary, detail = [], []
    for bench in [b for b in ORDER if len(data.get(b, {})) >= a.min_shapes]:
        m = cost_matrix(bench, data[bench], a.base)
        qs, cfgs, L, w, b = m["qs"], m["cfgs"], m["L"], m["w"], m["b"]
        groupings = []
        st = text_subtypes(bench, qs, a.data_dir)
        if st:
            groupings.append(st)
        for k in (2, 3, 4, 5):
            if (bench, k) in clusters:
                lab = clusters[(bench, k)]
                missing = [q for q in qs if q not in lab]
                if missing:
                    raise SystemExit(f"{bench}: {len(missing)} questions without a cluster, e.g. {missing[0]}")
                groupings.append((f"{k} clusters", lab))
        single = int((w[:, None] * L).sum(0).argmin())
        print(f"\n{bench}: {len(qs)} turns x {len(cfgs)} shapes, best single {cfgs[single]}")
        for name, lab in groupings:
            labels = [lab[q] for q in qs]
            r = evaluate(L, w, labels, rng)
            summary.append({"bench": bench, "grouping": name, "groups": len(set(labels)), **r})
            print(f"  {name:15s} in-sample {(r['in_sample'] - 1) * 100:+.1f}%  null mean "
                  f"{(r['null_mean'] - 1) * 100:+.1f}% p95 {(r['null_p95'] - 1) * 100:+.1f}% "
                  f"(p = {r['p_value']:.2f})  held-out {(r['held_out'] - 1) * 100:+.1f}%")
            if not name.endswith("clusters"):
                lab_arr = np.array(labels)
                for g in sorted(set(labels)):
                    mk = lab_arr == g
                    t = (w[mk, None] * L[mk]).sum(0)
                    k = int(t.argmin())
                    tau = m["N"][mk, b].sum() / m["V"][mk, b].sum()
                    detail.append({"bench": bench, "grouping": name, "group": g, "turns": int(mk.sum()),
                                   "tau_base": round(float(tau), 2), "best": cfgs[k],
                                   "vs_single": round(float(t[single] / t[k]), 4)})
                    print(f"    {g:14s} n={mk.sum():3d} tau(8x10) {tau:.2f}  best {cfgs[k]:22s} "
                          f"+{(t[single] / t[k] - 1) * 100:.1f}% on its group")
    if a.out:
        keys = ["bench", "grouping", "groups", "group", "turns", "tau_base", "best", "vs_single",
                "in_sample", "null_mean", "null_p95", "p_value", "held_out"]
        with open(a.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys, restval="")
            wr.writeheader()
            for r in summary:
                wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
            wr.writerows(detail)
        print("\nwrote", a.out)
    if a.fig and summary:
        plot(summary, a.fig)


if __name__ == "__main__":
    main()
