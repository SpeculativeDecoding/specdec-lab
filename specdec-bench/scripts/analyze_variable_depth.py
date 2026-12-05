#!/usr/bin/env python
"""Would a tree whose depth changes from step to step beat one fixed depth? (reviewer idea 2)

Replays the step logs of the deepest logged tree (12 x 10, s = 13 draft passes, at most 13
accepted drafts per step; runs made with --step-log) under other depth policies.

Model. A step that starts at output position p accepted a drafts and then took the target's own
token. From such a step we know, for every position p + j inside it (j = 0..a), how many of the
following drafted tokens the drafter had right: r(p + j) = a - j (r = 0 at the target's own
token). A step with s draft passes starting at p accepts min(r(p), s) drafts, emits that many
plus one, and costs  A + B x s  (the cost model of analyze_per_question.py: A = one target pass
over the tree, B = one draft pass; s = 0 is a plain decoding step). Replaying s = 13 reproduces
the logged run exactly. A shallower tree with the same 60-node budget is wider, so this model
under-counts what it accepts: replayed at 9 passes it gives a tau 5-16% below the logged 8 x 10
run (printed as the model check), and its best fixed depth is deeper than the measured one.
Policies are compared with each other inside the model, so the bias applies to all of them.
The per-step bound is also given against the real speed of the logged fixed trees (8 x 10,
5 x 16, 12 x 10; modelled time from their own step counts), which does not use the replay.
Steps whose accepted path reached a leaf of the 12 x 10 tree (35-47%, many on branches shorter
than 13) are cut there, though the drafter might have gone on; this also under-counts, most for
the deepest policies.

Policies, all compared on tokens per second against the best fixed depth:
  fixed s         one depth for the whole workload (best of s = 1..13);
  previous step   s chosen from the previous step's accepted length (6 buckets);
  position        s chosen from the position in the response (6 buckets: 0-31, 32-63, ...,
                  512+), the "hard while planning, easy later" idea;
  per question    the best fixed s for each response, chosen after the fact;
  per step        every step gets s = r(p), its exact accepted length: no wasted draft passes and
                  nothing left behind. An upper bound on any variable-depth policy.
The two realisable policies are fitted on the 30% calibration split (the same hash split as
specdec/data.py) and scored on the other 70%; fixed s is fitted on the same split.

  python scripts/analyze_variable_depth.py results/step_log_*_h200 \\
      --out results/figures/variable_depth.csv --fig results/figures/variable_depth.png
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_per_question import BENCH_NAMES, ORDER  # noqa: E402

BASE_CFG = "eagle3_s13_k10_b60"
CHECK_CFGS = {"eagle3_s9_k10_b60": 9, "eagle3_s6_k16_b60": 6}
S_MAX = 13
PREV_EDGES = [0, 3, 6, 9, 12]          # buckets of the previous step's accepted length; first step own bucket
POS_EDGES = [32, 64, 128, 256, 512]    # buckets of the output position


def calib(bench, qid, frac=0.3):
    h = hashlib.sha256(f"{bench}:{qid}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF < frac


def read(folders, cfg):
    out = {}
    for folder in folders:
        for f in sorted(glob.glob(os.path.join(folder, cfg, "*.jsonl"))):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line) if line.strip() else {}
                if r.get("mode") == "spec" and r.get("step_log"):
                    out.setdefault(r["bench"], []).append(r)
    return out


def run_lengths(step_log):
    """r[p] for every output position p of the response."""
    r = []
    for s in step_log:
        a = s[0]
        r += list(range(a, -1, -1))    # a, a-1, ..., 0 (0 = the target's own token)
    return np.asarray(r)


def replay(r, policy, A, B):
    """(tokens, seconds, steps) of one response under policy(prev_accepted, position) -> s."""
    p, tok, sec, steps, prev = 0, 0, 0.0, 0, None
    n = len(r)
    while p < n:
        s = policy(prev, p)
        acc = min(int(r[p]), s)
        tok += acc + 1
        sec += A + B * s
        steps += 1
        p += acc + 1
        prev = acc
    return tok, sec, steps


def bucket(x, edges):
    return int(np.searchsorted(edges, x, side="right"))


def table_policy(kind, table):
    if kind == "prev":
        return lambda prev, p: table[0 if prev is None else 1 + bucket(prev, PREV_EDGES)]
    return lambda prev, p: table[bucket(p, POS_EDGES)]


def rate(rs, policy, A, B):
    t = s = 0.0
    for r in rs:
        a, b, _ = replay(r, policy, A, B)
        t += a
        s += b
    return t / s


def fit_table(kind, rs, A, B, s0, sweeps=3):
    """Coordinate ascent over the buckets of a policy table, starting from fixed s0."""
    n = (len(PREV_EDGES) + 2) if kind == "prev" else (len(POS_EDGES) + 1)
    table = [s0] * n
    best = rate(rs, table_policy(kind, table), A, B)
    for _ in range(sweeps):
        changed = False
        for i in range(n):
            for s in range(0, S_MAX + 1):
                if s == table[i]:
                    continue
                trial = table[:i] + [s] + table[i + 1:]
                v = rate(rs, table_policy(kind, trial), A, B)
                if v > best + 1e-12:
                    best, table, changed = v, trial, True
        if not changed:
            break
    return table


def best_fixed(rs, A, B):
    rates = {s: rate(rs, lambda prev, p, s=s: s, A, B) for s in range(0, S_MAX + 1)}
    s = max(rates, key=rates.get)
    return s, rates


def per_step_oracle(rs, A, B):
    """Tokens per second when every step drafts exactly as many tokens as it will accept."""
    return sum(len(r) for r in rs) / sum(A + B * int(r[p]) for r in rs for p in _starts(r))


def _starts(r):
    """Step starts when every step takes exactly r(p) drafts: the oracle's trajectory."""
    p, out = 0, []
    while p < len(r):
        out.append(p)
        p += int(r[p]) + 1
    return out


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_trees import GRID, INK, INK_2, SERIES, SURFACE

    names = [("prev_test", "previous step (held out)"), ("pos_test", "position in response (held out)"),
             ("per_question", "per question, after the fact"), ("per_step", "per step, clairvoyant")]
    colors = [SERIES[1], SERIES[2] if len(SERIES) > 2 else SERIES[1], INK_2, SERIES[0]]
    benches = [r["bench"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 3.2), facecolor=SURFACE)
    x = np.arange(len(benches))
    wbar = 0.2
    for i, ((key, label), c) in enumerate(zip(names, colors)):
        ys = [(r[key] - 1) * 100 for r in rows]
        ax.bar(x + (i - 1.5) * wbar, ys, wbar * 0.92, color=c, label=label)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, [BENCH_NAMES.get(b, b) for b in benches], fontsize=9, color=INK)
    ax.set_ylabel("speed vs best fixed depth (%)", fontsize=9, color=INK_2)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Changing the tree depth inside a response (replayed 12 × 10 step logs, modelled time)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    from figsave import save
    save(fig, path, dpi=160, facecolor=SURFACE)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--verify-ms", type=float, default=23.2, help="A: one target pass over the tree")
    p.add_argument("--draft-ms", type=float, default=1.32, help="B: one draft pass")
    p.add_argument("--out")
    p.add_argument("--fig")
    a = p.parse_args()
    A, B = a.verify_ms / 1e3, a.draft_ms / 1e3
    base = read(a.folders, BASE_CFG)
    checks = {cfg: read(a.folders, cfg) for cfg in CHECK_CFGS}
    out = []
    for bench in [b for b in ORDER if b in base]:
        rows = base[bench]
        rs = [run_lengths(r["step_log"]) for r in rows]
        cal = [r for r, row in zip(rs, rows) if calib(bench, row["question_id"])]
        tst = [r for r, row in zip(rs, rows) if not calib(bench, row["question_id"])]
        s_all, rates_all = best_fixed(rs, A, B)
        fixed = rates_all[s_all]
        # model check: replayed tau of fixed s vs the logged runs of that depth
        chk = []
        for cfg, s in CHECK_CFGS.items():
            logged = checks[cfg].get(bench, [])
            if logged:
                t_log = sum(r["new_tokens"] for r in logged) / sum(r["verify_steps"] for r in logged)
                tk = st = 0
                for r in rs:
                    x, _, n = replay(r, lambda prev, p, s=s: s, A, B)
                    tk, st = tk + x, st + n
                chk.append(f"s={s}: replayed tau {tk / st:.2f} vs logged {t_log:.2f}")
        # held-out policies
        s_cal, _ = best_fixed(cal, A, B)
        fixed_test = rate(tst, lambda prev, p: s_cal, A, B)
        res = {"bench": bench, "responses": len(rs), "calib": len(cal), "best_fixed_s": s_all,
               "replayed_tau_13": None}
        for kind in ("prev", "pos"):
            table = fit_table(kind, cal, A, B, s_cal)
            res[f"{kind}_table"] = " ".join(map(str, table))
            res[f"{kind}_test"] = rate(tst, table_policy(kind, table), A, B) / fixed_test
            res[f"{kind}_in_sample"] = rate(rs, table_policy(kind, fit_table(kind, rs, A, B, s_all)), A, B) / fixed
        # after-the-fact bounds
        pq_t = pq_s = 0.0
        for r in rs:
            best = max(range(0, S_MAX + 1), key=lambda s: (lambda x: x[0] / x[1])(replay(r, lambda pv, pp, s=s: s, A, B)))
            x, y, _ = replay(r, lambda pv, pp: best, A, B)
            pq_t, pq_s = pq_t + x, pq_s + y
        res["per_question"] = (pq_t / pq_s) / fixed
        res["per_step"] = per_step_oracle(rs, A, B) / fixed
        logged_rates = {}
        for cfg, src in [(BASE_CFG, {bench: rows})] + [(c, checks[c]) for c in CHECK_CFGS]:
            lr = src.get(bench, [])
            if lr:
                logged_rates[cfg] = sum(r["new_tokens"] for r in lr) / sum(
                    A * r["verify_steps"] + B * r["draft_forwards"] for r in lr)
        best_logged = max(logged_rates, key=logged_rates.get)
        res["best_logged"] = best_logged
        res["per_step_vs_logged"] = per_step_oracle(rs, A, B) / logged_rates[best_logged]
        tk = st = 0
        for r in rs:
            x, _, n = replay(r, lambda prev, p: S_MAX, A, B)
            tk, st = tk + x, st + n
        res["replayed_tau_13"] = tk / st
        out.append(res)
        print(f"\n{BENCH_NAMES.get(bench, bench)}: {len(rs)} responses ({len(cal)} calibration); "
              f"best fixed s = {s_all} ({', '.join(f's={s} {rates_all[s] / fixed:.3f}' for s in (5, 7, 9, 11, 13))})")
        print("  model check: " + "; ".join(chk))
        print(f"  previous-step policy {res['prev_table']}: held-out {(res['prev_test'] - 1) * 100:+.1f}%, "
              f"in-sample {(res['prev_in_sample'] - 1) * 100:+.1f}%")
        print(f"  position policy      {res['pos_table']}: held-out {(res['pos_test'] - 1) * 100:+.1f}%, "
              f"in-sample {(res['pos_in_sample'] - 1) * 100:+.1f}%")
        print(f"  per-question bound {(res['per_question'] - 1) * 100:+.1f}%, per-step clairvoyant bound "
              f"{(res['per_step'] - 1) * 100:+.1f}% (vs logged {res['best_logged']}: "
              f"{(res['per_step_vs_logged'] - 1) * 100:+.1f}%)")
    if a.out:
        keys = ["bench", "responses", "calib", "best_fixed_s", "replayed_tau_13", "prev_table", "prev_test",
                "prev_in_sample", "pos_table", "pos_test", "pos_in_sample", "per_question", "per_step",
                "best_logged", "per_step_vs_logged"]
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in out:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print("\nwrote", a.out)
    if a.fig and out:
        plot(out, a.fig)


if __name__ == "__main__":
    main()
