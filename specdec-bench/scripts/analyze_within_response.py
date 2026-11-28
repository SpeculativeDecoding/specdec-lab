#!/usr/bin/env python
"""How much does predictability change inside one response, and is the change predictable?

Reads Path B run files and works on one number per verification step:

  accepted   accepted draft tokens of the step      (runs made with --step-log)
  depth      depth of the tree TALON built          (adaptive runs; `tree_shapes`)

For each workload it prints
  * where the variance of that number lies: between questions or inside a response
    (the inside share includes plain step-to-step noise, so read it with the next line);
  * the correlation between consecutive steps: near 0 means a step says little about the next,
    so a tree chosen from recent history has little to work with;
  * the mean over each fifth of the response (does it get easier or harder?);
  * with --step-log data: why steps stop. "leaf" = the accepted path reached the end of the tree
    (a deeper tree could have gone on); otherwise the target's token was missing among the
    children offered (a wider tree, or a better drafter, was needed);
  * for MT-Bench, the mean per category.

  python scripts/analyze_within_response.py results/talon_shapes_*            # TALON depth
  python scripts/analyze_within_response.py results/step_log_qa_h200 --metric accepted \\
      --html results/figures/steps_qa.html --html-questions 12

--html writes the responses with every token shaded by the accepted length of its step (darker =
longer), one block per step; steps that ended at a leaf are underlined.
"""
import argparse
import csv
import glob
import html
import json
import os

import numpy as np

MT_CATEGORIES = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
ORDER = ["humaneval", "gsm8k", "mt_bench", "alpaca", "sum", "qa"]
# sequential blue ramp, light to dark (dataviz skill default palette's first hue)
RAMP = ["#e6f0fb", "#c6dcf5", "#9dc3ee", "#6fa6e5", "#4489db", "#2a78d6", "#1c5fb0", "#134684"]


def read(folders, config=""):
    """{(config, bench): [row, ...]} for speculative rows."""
    out = {}
    for folder in folders:
        for f in sorted(glob.glob(os.path.join(folder, "**", "*.jsonl"), recursive=True)):
            cfg = os.path.basename(os.path.dirname(f))
            if config and cfg != config:
                continue
            for line in open(f, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if "_meta" in r or r.get("mode") != "spec":
                    continue
                out.setdefault((cfg, r["bench"]), []).append(r)
    return out


def series(row, metric):
    if metric == "accepted":
        return [s[0] for s in row.get("step_log") or []]
    return [s[0] for s in row.get("tree_shapes") or []]


def describe(seqs):
    """seqs: one array per response. Variance split, lag-1 correlation, profile over fifths."""
    seqs = [np.asarray(s, float) for s in seqs if len(s) >= 10]
    if not seqs:
        return None
    allv = np.concatenate(seqs)
    gm = allv.mean()
    between = sum(len(s) * (s.mean() - gm) ** 2 for s in seqs)
    within = sum(((s - s.mean()) ** 2).sum() for s in seqs)
    lag = [np.corrcoef(s[:-1], s[1:])[0, 1] for s in seqs if s[:-1].std() > 0 and s[1:].std() > 0]
    fifths = np.mean([[c.mean() for c in np.array_split(s, 5)] for s in seqs], 0)
    return {"responses": len(seqs), "steps": len(allv), "mean": gm, "sd": allv.std(),
            "within_share": within / (within + between) if within + between else float("nan"),
            "lag1": float(np.mean(lag)) if lag else float("nan"), "fifths": fifths.tolist()}


def stop_reasons(rows):
    """Share of steps that ended at a leaf, and mean children offered at the other stops."""
    steps = [s for r in rows for s in r.get("step_log") or []]
    if not steps:
        return None
    leaf = [s for s in steps if s[0] >= s[1]]
    miss = [s for s in steps if s[0] < s[1]]
    return {"leaf_share": len(leaf) / len(steps),
            "miss_children": float(np.mean([s[2] for s in miss])) if miss else float("nan"),
            "miss_at_root": sum(1 for s in miss if s[0] == 0) / len(steps)}


def write_html(path, groups, n_questions):
    """Responses with tokens shaded by their step's accepted length."""
    css = ("body{font:14px/1.9 -apple-system,Segoe UI,sans-serif;max-width:60em;margin:2em auto;"
           "padding:0 1em;color:#0b0b0b;background:#fcfcfb}h2{font-size:15px;margin-top:2em}"
           "h3{font-size:13px;color:#52514e;font-weight:500}"
           "p{white-space:pre-wrap;font-family:ui-monospace,Menlo,monospace;font-size:12.5px}"
           "span{padding:2px 0;margin-right:2px;border-radius:2px}.leaf{border-bottom:2px solid #0b0b0b}"
           ".k span{padding:2px 6px}")
    parts = [f"<!doctype html><meta charset='utf-8'><title>Accepted length per step</title><style>{css}</style>",
             "<h1 style='font-size:18px'>Accepted length per verification step</h1>",
             "<p class='k' style='font-family:inherit;white-space:normal'>Each block is one step: "
             "the root token and the drafts accepted after it. Accepted drafts: "]
    for i, c in enumerate(RAMP):
        fg = "#fff" if i >= 4 else "#0b0b0b"
        parts.append(f"<span style='background:{c};color:{fg}'>{i}{'+' if i == len(RAMP) - 1 else ''}</span>")
    parts.append(" &nbsp; <span class='leaf'>underlined</span> = the accepted path reached the "
                 "end of the tree.</p>")
    for (cfg, bench), rows in groups:
        parts.append(f"<h2>{html.escape(bench)} · {html.escape(cfg)}</h2>")
        shown = 0
        for r in rows:
            pieces, steps = r.get("output_pieces"), r.get("step_log")
            if not pieces or not steps:
                continue
            if shown >= n_questions:
                break
            shown += 1
            parts.append(f"<h3>question {r['question_id']}, turn {r['turn']}: "
                         f"{r['new_tokens']} tokens in {len(steps)} steps</h3><p>")
            i = 0
            for a, n, _ in steps:
                chunk = pieces[i:i + a + 1]
                i += a + 1
                if not chunk:
                    break
                k = min(a, len(RAMP) - 1)
                fg = "#fff" if k >= 4 else "#0b0b0b"
                cls = " class='leaf'" if a >= n else ""
                parts.append(f"<span{cls} style='background:{RAMP[k]};color:{fg}' "
                             f"title='{a} accepted of {n} on the path'>"
                             f"{html.escape(''.join(chunk))}</span>")
            parts.append("</p>")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--metric", choices=["depth", "accepted"], default="depth")
    p.add_argument("--config", default="", help="only this run folder name, e.g. eagle3_s9_k10_b60")
    p.add_argument("--out", help="CSV of the table")
    p.add_argument("--html", help="write shaded responses (needs --step-log runs)")
    p.add_argument("--html-questions", type=int, default=10)
    a = p.parse_args()
    data = read(a.folders, a.config)
    keys = sorted(data, key=lambda k: (k[0], ORDER.index(k[1]) if k[1] in ORDER else 99))
    table, pooled = [], {}
    name = "accepted drafts" if a.metric == "accepted" else "TALON tree depth"
    print(f"{name} per verification step\n")
    for cfg, bench in keys:
        rows = data[(cfg, bench)]
        seqs = [series(r, a.metric) for r in rows]
        d = describe(seqs)
        if d is None:
            continue
        pooled.setdefault(cfg, []).append((bench, [np.asarray(s, float) for s in seqs if len(s) >= 10]))
        line = (f'{cfg} {bench:10s} steps {d["steps"]:6d}  mean {d["mean"]:.2f} sd {d["sd"]:.2f}  '
                f'inside a response {d["within_share"] * 100:3.0f}% of variance  '
                f'lag-1 corr {d["lag1"]:+.2f}  by fifth {" ".join(f"{x:.1f}" for x in d["fifths"])}')
        row = {"config": cfg, "bench": bench, "group": "", **{k: d[k] for k in
               ("responses", "steps", "mean", "sd", "within_share", "lag1")},
               **{f"fifth_{i + 1}": x for i, x in enumerate(d["fifths"])}}
        sr = stop_reasons(rows)
        if sr:
            line += (f'  stops at a leaf {sr["leaf_share"] * 100:.0f}%, children offered at other '
                     f'stops {sr["miss_children"]:.1f}, nothing accepted {sr["miss_at_root"] * 100:.0f}%')
            row.update(sr)
        print(line)
        table.append(row)
        if bench == "mt_bench":
            cats = {}
            for r, s in zip(rows, seqs):
                cats.setdefault(MT_CATEGORIES[(int(r["question_id"]) - 81) // 10], []).extend(s)
            for c in MT_CATEGORIES:
                if cats.get(c):
                    v = np.asarray(cats[c], float)
                    print(f"    {c:11s} steps {len(v):5d}  mean {v.mean():.2f}")
                    table.append({"config": cfg, "bench": bench, "group": c, "steps": len(v),
                                  "mean": v.mean(), "sd": v.std()})
    for cfg, parts in pooled.items():
        if len(parts) < 2:
            continue
        allv = np.concatenate([s for _, ss in parts for s in ss])
        gm = allv.mean()
        bw = sum(sum(len(s) for s in ss) * (np.concatenate(ss).mean() - gm) ** 2 for _, ss in parts)
        bq = sum(len(s) * (s.mean() - np.concatenate(ss).mean()) ** 2 for _, ss in parts for s in ss)
        wi = sum(((s - s.mean()) ** 2).sum() for _, ss in parts for s in ss)
        t = bw + bq + wi
        print(f"\n{cfg}, {len(parts)} workloads pooled: between workloads {bw / t * 100:.0f}%, between "
              f"questions of a workload {bq / t * 100:.0f}%, inside a response {wi / t * 100:.0f}%")
    if a.out and table:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        cols = []
        for r in table:
            cols += [k for k in r if k not in cols]
        with open(a.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols, restval="")
            wr.writeheader()
            wr.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                          for r in table])
        print("wrote", a.out)
    if a.html:
        write_html(a.html, [(k, data[k]) for k in keys], a.html_questions)


if __name__ == "__main__":
    main()
