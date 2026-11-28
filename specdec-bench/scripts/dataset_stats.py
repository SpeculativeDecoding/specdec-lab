#!/usr/bin/env python
"""Basic statistics of the six workloads, from the plain-decoding rows of Path B runs.

Prompt length is in target-model tokens and includes the chat template and system prompt;
answer length is what plain greedy decoding produced (cut at 1,024 new tokens).

  python scripts/dataset_stats.py results/depth_grid_*_h200 --out results/figures/dataset_stats.csv
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

ORDER = ["humaneval", "gsm8k", "mt_bench", "alpaca", "sum", "qa"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--out")
    a = p.parse_args()
    by = {}
    for folder in a.folders:
        for f in sorted(glob.glob(os.path.join(folder, "*", "*__ar__*.jsonl"))):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                if "_meta" not in r:
                    by.setdefault(r["bench"], {}).setdefault(r["qid_turn"], r)
    rows = []
    for b in [x for x in ORDER if x in by] + sorted(x for x in by if x not in ORDER):
        rs = list(by[b].values())
        pt = [r["prompt_tokens"] for r in rs]
        ot = [r["output_tokens"] for r in rs]
        words = [len(r["text"].split()) for r in rs]
        rows.append({"bench": b, "questions": len({r["question_id"] for r in rs}), "turns": len(rs),
                     "prompt_tokens_mean": round(st.mean(pt), 1), "prompt_tokens_median": st.median(pt),
                     "prompt_tokens_max": max(pt), "prompt_tokens_total": sum(pt),
                     "answer_tokens_mean": round(st.mean(ot), 1), "answer_tokens_median": st.median(ot),
                     "answer_tokens_total": sum(ot), "answer_words_total": sum(words),
                     "answers_at_limit": sum(1 for r in rs if r["new_tokens"] >= a.max_new_tokens)})
    cols = list(rows[0])
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
