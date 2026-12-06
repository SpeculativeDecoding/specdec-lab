#!/usr/bin/env python
"""Sensitivity of the best tree to the cost ratio b/a (report, Section 5.2).

Eq. 1 gives decode time per token (a V + b P) / N, so only b/a decides which tree is fastest.
For each workload, a and b are fitted as in the report (analyze_per_question.cost_matrix); the
step counts V, P, N of every shape are kept as measured (acceptance held fixed) and b/a is scaled
from 0 to 8 times its fitted value. Printed per ratio: each workload's best shape, the shape that
is best for all workloads together (lowest geometric mean of time relative to each workload's
best), its worst and mean loss, and the worst loss of EAGLE-3's default 8 x 10.

  python scripts/whatif_cost_ratio.py
"""
import sys, os, re
import numpy as np
sys.path.insert(0, "scripts")
from analyze_per_question import load, cost_matrix, ORDER, BENCH_NAMES

def name(c):
    m = re.match(r"eagle3_s(\d+)_k(\d+)_b60", c); return f"{int(m[1])-1}x{m[2]}"

def run(title, folders, shapes, benches):
    data = load(folders)
    benches = [b for b in benches if b in data and all(s in data[b] for s in shapes)]
    fit = {}
    for b in benches:
        m = cost_matrix(b, {s: data[b][s] for s in shapes})
        a_, b_ = m["coef"][:2]
        idx = [m["cfgs"].index(s) for s in shapes]
        V = m["V"][:, idx].sum(0); N = m["N"][:, idx].sum(0)
        P = np.array([[data[b][s][q]["draft_forwards"] for s in shapes] for q in m["qs"]], float).sum(0)
        fit[b] = (a_, b_, V, P, N)
    print(f"\n=== {title}: {len(shapes)} shapes, workloads {', '.join(BENCH_NAMES[b] for b in benches)}")
    print("fitted b/a:", {BENCH_NAMES[b]: round(fit[b][1]/fit[b][0], 4) for b in benches})
    hdr = f"{'b/a x':>6} | " + " ".join(f"{BENCH_NAMES[b]:>9}" for b in benches) + " | common  max loss  mean loss | 8x10 max loss"
    print(hdr)
    for mult in [0, 0.125, 0.25, 0.5, 1, 2, 4, 8]:
        T = {}
        for b in benches:
            a_, b_, V, P, N = fit[b]
            T[b] = (a_ * V + mult * b_ * P) / N        # modelled decode time per token, per shape
        best = {b: int(T[b].argmin()) for b in benches}
        logsum = sum(np.log(T[b] / T[b].min()) for b in benches)
        common = int(logsum.argmin())
        loss = [T[b][common] / T[b].min() - 1 for b in benches]
        d = shapes.index("eagle3_s9_k10_b60")
        loss_def = [T[b][d] / T[b].min() - 1 for b in benches]
        print(f"{mult:>6} | " + " ".join(f"{name(shapes[best[b]]):>9}" for b in benches)
              + f" | {name(shapes[common]):>6}  {100*max(loss):6.1f}%  {100*np.mean(loss):6.1f}%"
              + f"   | {100*max(loss_def):6.1f}%")

DG = ["results/depth_grid_humaneval_gsm8k_mt_bench_h200", "results/depth_grid_alpaca_sum_qa_h200"]
depth = [f"eagle3_s{s}_k10_b60" for s in (2, 3, 5, 7, 9, 13, 21)]
run("Depth grid (width 10)", DG, depth, ORDER)
DX = [f"results/dxw80_sweep_{b}_h200" for b in ("humaneval", "gsm8k", "sum", "qa")]
dxw = ["eagle3_s2_k80_b60", "eagle3_s3_k40_b60", "eagle3_s5_k20_b60", "eagle3_s6_k16_b60", "eagle3_s9_k10_b60",
       "eagle3_s11_k8_b60", "eagle3_s17_k5_b60", "eagle3_s21_k4_b60", "eagle3_s41_k2_b60"]
run("D*K = 80 sweep", DX, dxw, ORDER)
