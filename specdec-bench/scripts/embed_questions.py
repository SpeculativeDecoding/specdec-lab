#!/usr/bin/env python
"""Cluster each workload's questions by sentence embedding (input to analyze_subtypes.py).

Each turn is embedded from the prompt text only (for MT-Bench turn 2, both user turns joined),
with sentence-transformers/all-MiniLM-L6-v2, and clustered with k-means for k = 2..5 within its
workload. Nothing about the answer or the draft tree is used, so a cluster is something a
selector could compute before generating.

  pip install sentence-transformers scikit-learn
  python scripts/embed_questions.py --data-dir EAGLE/eagle/data --out results/figures/question_clusters.csv
"""
import argparse
import csv
import json
import os

import numpy as np

BENCHES = ["humaneval", "gsm8k", "mt_bench", "alpaca", "sum", "qa"]


def turns(data_dir, bench):
    """[(qid_turn, text)] in the qid_turn format of the result files (bench:question_id:turn)."""
    out = []
    with open(os.path.join(data_dir, bench, "question.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                for t in range(len(q["turns"])):
                    out.append((f'{bench}:{q["question_id"]}:{t}', "\n\n".join(q["turns"][:t + 1])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="EAGLE/eagle/data (holds <bench>/question.jsonl)")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--ks", default="2,3,4,5")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    model = SentenceTransformer(a.model)
    rows = []
    for bench in BENCHES:
        items = turns(a.data_dir, bench)
        emb = model.encode([t for _, t in items], normalize_embeddings=True, show_progress_bar=False)
        for k in [int(x) for x in a.ks.split(",")]:
            lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(np.asarray(emb))
            rows += [{"bench": bench, "qid_turn": q, "k": k, "cluster": int(c)}
                     for (q, _), c in zip(items, lab)]
            sizes = np.bincount(lab, minlength=k).tolist()
            print(f"{bench}: k={k} cluster sizes {sizes}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bench", "qid_turn", "k", "cluster"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
