#!/usr/bin/env python
"""Would choosing the tree shape per question (or per sub-type) beat one shape per workload?

For every workload, all fixed trees run on the same questions (Path B, batch 1) are compared
question by question:

  1. Cost model. Fit  wall time = a x verify steps + b x draft passes + c  over every
     (question, shape) pair. a is one target pass over the tree, b one draft pass, c the prefill.
     Shapes are then compared on modelled decode time per token, (a V + b D) / tokens, which has
     no timing noise: at T = 0 the step counts are deterministic.
  2. Best single shape: the lowest total time over all questions.
  3. Per-question oracle: every question gets its own best shape, chosen after the fact. This is
     an upper bound on any per-question selector (clustering, a classifier on the prompt): a real
     selector must choose before seeing the answer, and the bound still contains the luck of
     picking the best of many shapes on one short response.
  4. Per-group oracle (--groups mt_bench, the default for MT-Bench): one shape per category.

  python scripts/analyze_per_question.py results/template_sweep_*_h200 \\
      results/depth_grid_humaneval_gsm8k_mt_bench_h200 results/width_grid_humaneval_gsm8k_mt_bench_h200 \\
      --out results/figures/per_question.csv --fig results/figures/per_question_gain.png

A workload is analysed over the shapes of all folders given that contain it; a shape present in
two folders is read from the first. Mixing folders is safe for the modelled numbers when the
jobs ran on the same GPU type (a and b are refitted per workload and printed).
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

BASE = "eagle3_s9_k10_b60"
MT_CATEGORIES = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
BENCH_NAMES = {"humaneval": "HumanEval", "gsm8k": "GSM8K", "mt_bench": "MT-Bench", "alpaca": "Alpaca",
               "sum": "Sum", "qa": "QA"}
ORDER = ["humaneval", "gsm8k", "mt_bench", "alpaca", "sum", "qa"]


def mt_bench_category(qid_turn):
    """MT-Bench question ids 81-160 come in blocks of ten per category."""
    return MT_CATEGORIES[(int(qid_turn.split(":")[1]) - 81) // 10]


def load(folders):
    """{bench: {config: {qid_turn: row}}} for fixed-tree runs (EAGLE-3 D x K and templates)."""
    out = {}
    for folder in folders:
        for f in sorted(glob.glob(os.path.join(folder, "*", "*.jsonl"))):
            cfg = os.path.basename(os.path.dirname(f))
            if not cfg.startswith(("eagle3_", "tmpl_")):
                continue
            rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
            rows = [r for r in rows if "_meta" not in r and r.get("mode") == "spec"]
            if rows:
                out.setdefault(rows[0]["bench"], {}).setdefault(cfg, {r["qid_turn"]: r for r in rows})
    return out


def cost_matrix(bench, runs, base=BASE):
    """Fit the cost model on every (question, shape) pair of one workload.

    Returns a dict with qs (questions), cfgs (shapes), L[q, s] (modelled decode seconds per
    token), w[q] (tokens of q under the base shape, the weight of q), b (index of the base
    shape), and the fit (coef, r2, T, pred, N, V)."""
    cfgs = sorted(runs)
    if base not in cfgs:
        raise SystemExit(f"{bench}: baseline {base} not among {cfgs}")
    qs = sorted(set.intersection(*[set(runs[c]) for c in cfgs]))
    col = lambda k: np.array([[runs[c][q][k] for c in cfgs] for q in qs], float)
    T, N, V, D = col("wall_time"), col("new_tokens"), col("verify_steps"), col("draft_forwards")
    X = np.stack([V.ravel(), D.ravel(), np.ones(V.size)], 1)
    with np.errstate(all="ignore"):
        coef, *_ = np.linalg.lstsq(X, T.ravel(), rcond=None)
        pred = (X @ coef).reshape(T.shape)
    r2 = 1 - ((T - pred) ** 2).sum() / ((T - T.mean()) ** 2).sum()
    b = cfgs.index(base)
    return {"qs": qs, "cfgs": cfgs, "L": (coef[0] * V + coef[1] * D) / N, "w": N[:, b], "b": b,
            "coef": coef, "r2": r2, "T": T, "pred": pred, "N": N, "V": V}


def analyse(bench, runs, base=BASE, groups=None):
    m = cost_matrix(bench, runs, base)
    qs, cfgs, L, w, b = m["qs"], m["cfgs"], m["L"], m["w"], m["b"]
    coef, r2, T, pred, N, V = m["coef"], m["r2"], m["T"], m["pred"], m["N"], m["V"]
    total = (w[:, None] * L).sum(0)
    single = int(total.argmin())
    own = L.argmin(1)
    gain = L[:, single] / L.min(1)               # speed of own best shape / best single shape
    res = {"bench": bench, "turns": len(qs), "shapes": len(cfgs),
           "verify_ms": coef[0] * 1e3, "draft_pass_ms": coef[1] * 1e3, "prefill_ms": coef[2] * 1e3,
           "r2": r2, "median_abs_err": float(np.median(np.abs(T - pred) / T)),
           "best_single": cfgs[single], "best_single_vs_base": total[b] / total[single],
           "oracle_vs_single": total[single] / (w * L.min(1)).sum(),
           "share_gain_5": float((gain > 1.05).mean()), "share_gain_10": float((gain > 1.10).mean()),
           "distinct_winners": len(set(own.tolist())), "gain": gain, "groups": []}
    per_q = [{"bench": bench, "qid_turn": q, "tokens": int(w[i]),
              "tau_base": round(N[i, b] / V[i, b], 3), "best_shape": cfgs[own[i]],
              "gain_vs_best_single": round(float(gain[i]), 4),
              "gain_vs_base": round(float(L[i, b] / L[i].min()), 4)} for i, q in enumerate(qs)]
    if groups:
        lab = np.array([groups(q) for q in qs])
        gsum = 0.0
        for g in sorted(set(lab.tolist())):
            m = lab == g
            t = (w[m, None] * L[m]).sum(0)
            k = int(t.argmin())
            gsum += t[k]
            res["groups"].append({"group": g, "turns": int(m.sum()),
                                  "tau_base": N[m, b].sum() / V[m, b].sum(), "best": cfgs[k],
                                  "vs_single": t[single] / t[k], "vs_base": t[b] / t[k]})
        res["group_oracle_vs_single"] = total[single] / gsum
        for row, g in zip(per_q, lab):
            row["group"] = g
    return res, per_q


def plot(results, path):
    """Small multiples: how many questions gain how much from their own best shape."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_trees import GRID, INK, INK_2, SERIES, SURFACE, label

    n = len(results)
    ncol = min(3, n)
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False,
                             sharex=True, sharey=True, facecolor=SURFACE)
    hi = 40.0                                   # gains above 40% are counted in the last bar
    bins = np.arange(0, hi + 2.5, 2.5)
    for ax, r in zip(axes.ravel(), results):
        g = np.clip((r["gain"] - 1) * 100, 0, hi - 0.01)
        ax.hist(g, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=0.8)
        ax.set_facecolor(SURFACE)
        ax.set_title(f'{BENCH_NAMES.get(r["bench"], r["bench"])}: all questions together '
                     f'+{(r["oracle_vs_single"] - 1) * 100:.1f}%',
                     fontsize=10, color=INK, loc="left")
        ax.text(0.98, 0.94, f'best single tree: {label(r["best_single"])}\n'
                            f'{r["share_gain_10"] * 100:.0f}% of questions gain over 10%',
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK_2)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8, length=0, labelbottom=True)
        ax.set_xticks([0, 10, 20, 30, 40], ["0", "10", "20", "30", "40+"])
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes.ravel()[:n]:
        ax.set_xlabel("speed gain from the question's own best tree (%)", fontsize=9, color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("questions", fontsize=9, color=INK_2)
    fig.suptitle("Choosing the tree per question: gain over the workload's best single tree "
                 "(upper bound, modelled time)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    from figsave import save
    save(fig, path, dpi=160, facecolor=SURFACE)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--base", default=BASE, help="reference tree (default EAGLE-3 8 x 10)")
    p.add_argument("--benches", default="", help="comma-separated; default: every workload found")
    p.add_argument("--min-shapes", type=int, default=5, help="skip workloads with fewer shapes")
    p.add_argument("--out", help="per-question CSV")
    p.add_argument("--fig", help="histogram PNG")
    a = p.parse_args()
    data = load(a.folders)
    benches = a.benches.split(",") if a.benches else [b for b in ORDER if b in data] + \
        sorted(b for b in data if b not in ORDER)
    results, per_q = [], []
    for bench in benches:
        if len(data.get(bench, {})) < a.min_shapes:
            print(f"{bench}: {len(data.get(bench, {}))} shapes, skipped")
            continue
        r, rows = analyse(bench, data[bench], a.base,
                          groups=mt_bench_category if bench == "mt_bench" else None)
        results.append(r)
        per_q += rows
        print(f'\n{bench}: {r["turns"]} turns x {r["shapes"]} shapes')
        print(f'  cost model: verify {r["verify_ms"]:.1f} ms, draft pass {r["draft_pass_ms"]:.2f} ms, '
              f'prefill {r["prefill_ms"]:.0f} ms; R2 {r["r2"]:.4f}, median error '
              f'{r["median_abs_err"] * 100:.1f}%')
        print(f'  best single shape {r["best_single"]}: {r["best_single_vs_base"]:.3f}x of {a.base}')
        print(f'  per-question oracle: {r["oracle_vs_single"]:.3f}x of the best single shape '
              f'({r["distinct_winners"]} different winners); questions gaining over 5% / 10%: '
              f'{r["share_gain_5"] * 100:.0f}% / {r["share_gain_10"] * 100:.0f}%')
        for g in r["groups"]:
            print(f'    {g["group"]:11s} n={g["turns"]:3d} tau {g["tau_base"]:.2f}  best {g["best"]:22s} '
                  f'{g["vs_single"]:.3f}x of best single')
        if r["groups"]:
            print(f'  per-group oracle: {r["group_oracle_vs_single"]:.3f}x of the best single shape')
    if a.out and per_q:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        keys = ["bench", "qid_turn", "group", "tokens", "tau_base", "best_shape",
                "gain_vs_best_single", "gain_vs_base"]
        with open(a.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys, restval="")
            wr.writeheader()
            wr.writerows(per_q)
        print("\nwrote", a.out)
    if a.fig and results:
        plot(results, a.fig)


if __name__ == "__main__":
    main()
