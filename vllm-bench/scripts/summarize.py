#!/usr/bin/env python
"""Results folder -> summary tables for EAGLE-3 vs DFlash on vLLM.

  python scripts/summarize.py results/<run> [--out-dir results/<run>]

Writes, next to the results:
  summary.csv         one row per (method, bench, batch, temperature, repeat): throughput,
                      speedup over plain decoding, acceptance (tau, rate, full-block fraction),
                      client latencies (TTFT, TPOT, step), and the step decomposition
                      draft / verify / other from the timing plugin, with the speedup that
                      eq. 1 of the DFlash paper predicts from them
  summary_mean.csv    the same averaged over repeats, with the std of throughput and speedup
  per_position.csv    acceptance rate at every draft position (pos_rate) and conditional on the
                      previous position being accepted (cond_rate)

Speedup pairs every run with plain decoding (`ar`) of the same bench, batch size, temperature
and repeat (any repeat when that one is missing), on the same GPU.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

import specdec_vllm  # noqa: E402,F401
from specdec_vllm.client import read_run  # noqa: E402
from specdec_vllm.metrics import decompose, latency_summary, timing_summary  # noqa: E402
from specdec_vllm.timing_plugin import read_timing  # noqa: E402

COLS = ["server", "method", "k", "bench", "batch_size", "temperature", "repeat", "gpu", "n_turns",
        "errors", "throughput_tok_s", "speedup", "tau", "tau_request", "acceptance_rate",
        "full_accept_frac", "ttft_p50_ms", "tpot_p50_ms", "tpot_mean_ms", "step_p50_ms",
        "step_mean_ms", "e2e_p50_ms", "tokens_per_chunk_mean", "draft_ms", "draft_ms_per_token",
        "verify_ms", "rejection_ms", "other_ms", "draft_frac", "verify_frac",
        "verify_vs_ar_forward", "draft_vs_ar_forward", "ar_forward_ms", "per_token_ms_model",
        "predicted_speedup", "n_decode_steps_timed"]


def r4(x):
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    return round(float(x), 4) if isinstance(x, (int, float)) else x


def load_runs(root):
    runs, timing_cache = [], {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*__bs*__T*__r*.jsonl"), recursive=True)):
        meta, summary, rows = read_run(path)
        if not meta or meta.get("path") != "vllm":
            continue
        server_dir = os.path.dirname(path)
        events = []
        if meta.get("timing_dir"):
            tdir = os.path.join(server_dir, meta["timing_dir"])
            if tdir not in timing_cache:
                timing_cache[tdir] = read_timing(tdir)
            events = timing_cache[tdir]
        w0, w1 = summary.get("window_wall", [0, 0])
        runs.append({"path": path, "meta": meta, "summary": summary, "rows": rows,
                     "timing": timing_summary(events, w0, w1) if events else {}})
    return runs


def row_for(run):
    m, s = run["meta"], run["summary"]
    meth = m["server"]["method"]
    bs = m["batch_size"]
    tps = s.get("throughput_full_occupancy") if bs > 1 else None
    tps = tps or s.get("throughput_all")
    lat = latency_summary(run["rows"])
    ps, rq = s.get("prom_spec") or {}, s.get("request_spec") or {}
    t = run["timing"]
    row = {"server": m["server"]["name"], "method": meth["method"], "k": meth["k"],
           "bench": m["bench"], "batch_size": bs, "temperature": m["temperature"],
           "repeat": m.get("repeat", 0), "gpu": m.get("gpu"), "n_turns": len(run["rows"]),
           "errors": s.get("n_errors", 0), "throughput_tok_s": tps,
           "tau": ps.get("tau"), "tau_request": rq.get("tau"),
           "acceptance_rate": ps.get("acceptance_rate"), "full_accept_frac": rq.get("full_accept_frac"),
           **lat,
           "draft_ms": t.get("draft_ms_mean"), "verify_ms": t.get("target_forward_ms_mean"),
           "rejection_ms": t.get("rejection_ms_mean"),
           "n_decode_steps_timed": t.get("target_forward_n")}
    if row["draft_ms"] is not None and meth["k"]:
        row["draft_ms_per_token"] = row["draft_ms"] / meth["k"]
    return row, ps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--out-dir", default="")
    a = p.parse_args()
    out_dir = a.out_dir or a.root
    runs = load_runs(a.root)
    if not runs:
        sys.exit(f"no vLLM run files under {a.root}")

    rows, per_pos = [], []
    for run in runs:
        row, ps = row_for(run)
        rows.append(row)
        for i, (pr, cr) in enumerate(zip(ps.get("pos_rate", []), ps.get("cond_rate", []))):
            per_pos.append({"server": row["server"], "method": row["method"], "k": row["k"],
                            "bench": row["bench"], "batch_size": row["batch_size"],
                            "temperature": row["temperature"], "repeat": row["repeat"],
                            "position": i + 1, "pos_rate": r4(pr), "cond_rate": r4(cr)})

    # plain-decoding references: same bench / batch / temperature, same repeat when present
    ar = {}
    for r in rows:
        if r["method"] == "ar":
            ar[(r["bench"], r["batch_size"], r["temperature"], r["repeat"])] = r
            ar.setdefault((r["bench"], r["batch_size"], r["temperature"], None), r)
    for r in rows:
        ref = ar.get((r["bench"], r["batch_size"], r["temperature"], r["repeat"])) or \
            ar.get((r["bench"], r["batch_size"], r["temperature"], None))
        if ref is None:
            continue
        if ref["gpu"] and r["gpu"] and ref["gpu"] != r["gpu"]:
            print(f"WARNING: {r['server']} {r['bench']} on {r['gpu']} vs plain decoding on {ref['gpu']}")
        if r["throughput_tok_s"] and ref["throughput_tok_s"]:
            r["speedup"] = r["throughput_tok_s"] / ref["throughput_tok_s"]
        r["ar_forward_ms"] = ref.get("verify_ms")       # target forward of one token per sequence
        if r["method"] != "ar" and r["draft_ms"] is not None and r["verify_ms"] is not None:
            ar_tok = ref.get("tpot_mean_ms")
            d = decompose(r["draft_ms"], r["verify_ms"], r["step_mean_ms"], r["tau"] or float("nan"),
                          ar_tok if ar_tok else float("nan"))
            r.update({"other_ms": d["other_ms"], "draft_frac": d["draft_frac"],
                      "verify_frac": d["verify_frac"], "per_token_ms_model": d["per_token_ms"],
                      "predicted_speedup": d["predicted_speedup"]})
            if r["ar_forward_ms"]:
                r["verify_vs_ar_forward"] = r["verify_ms"] / r["ar_forward_ms"]
                r["draft_vs_ar_forward"] = r["draft_ms"] / r["ar_forward_ms"]

    rows.sort(key=lambda r: (r["bench"], r["batch_size"], r["temperature"], r["method"], r["k"], r["repeat"]))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r4(r.get(c)) for c in COLS})

    groups = defaultdict(list)
    for r in rows:
        groups[(r["server"], r["bench"], r["batch_size"], r["temperature"])].append(r)
    mean_cols = [c for c in COLS if c not in ("repeat", "gpu")] + ["n_repeats", "throughput_std", "speedup_std"]
    with open(os.path.join(out_dir, "summary_mean.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mean_cols)
        w.writeheader()
        for (server, bench, bs, T), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], kv[0][0])):
            out = {"server": server, "method": rs[0]["method"], "k": rs[0]["k"], "bench": bench,
                   "batch_size": bs, "temperature": T, "n_repeats": len(rs)}
            for c in mean_cols:
                if c in out or c in ("n_repeats", "throughput_std", "speedup_std"):
                    continue
                xs = [r.get(c) for r in rs if isinstance(r.get(c), (int, float)) and not
                      (isinstance(r.get(c), float) and math.isnan(r.get(c)))]
                out[c] = r4(float(np.mean(xs))) if xs else None
            for c, src in (("throughput_std", "throughput_tok_s"), ("speedup_std", "speedup")):
                xs = [r[src] for r in rs if r.get(src) is not None]
                out[c] = r4(float(np.std(xs, ddof=1))) if len(xs) > 1 else None
            w.writerow(out)

    with open(os.path.join(out_dir, "per_position.csv"), "w", newline="") as f:
        cols = ["server", "method", "k", "bench", "batch_size", "temperature", "repeat",
                "position", "pos_rate", "cond_rate"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(per_pos)
    print(f"wrote {len(rows)} rows -> {out_dir}/summary.csv, summary_mean.csv, per_position.csv")
    for r in rows:
        if r["method"] == "ar":
            continue
        print(f"{r['bench']:10s} bs={r['batch_size']:<3d} T={r['temperature']:g} {r['server']:12s} "
              f"x{(r.get('speedup') or float('nan')):.2f}  tau={(r['tau'] or float('nan')):.2f}  "
              f"draft={(r['draft_ms'] or float('nan')):.2f}ms verify={(r['verify_ms'] or float('nan')):.2f}ms "
              f"step={r['step_mean_ms']:.2f}ms")


if __name__ == "__main__":
    main()
