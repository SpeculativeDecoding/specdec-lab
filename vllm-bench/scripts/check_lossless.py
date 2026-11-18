#!/usr/bin/env python
"""At T = 0, does EAGLE-3 / DFlash on vLLM produce the same tokens as plain decoding?

  python scripts/check_lossless.py results/<run>/dflash_k9/qa__bs1__T0__r0.jsonl \
                                   results/<run>/ar/qa__bs1__T0__r0.jsonl

Compares token ids when both files have them (the client asks for return_token_ids), text
otherwise. Exact equality is expected for most turns but not guaranteed: bf16 kernels reduce in a
different order when the target scores k + 1 positions than when it scores one, so near-tied
logits can flip. At batch size > 1 batch composition also changes the kernels. A mismatch rate
well above a few percent points to a bug, not to numerics.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import specdec_vllm  # noqa: E402,F401
from specdec_vllm.client import read_run  # noqa: E402


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(spec_rows, ar_rows):
    A = {r["qid_turn"]: r for r in spec_rows}
    B = {r["qid_turn"]: r for r in ar_rows}
    keys = sorted(set(A) & set(B), key=str)
    use_ids = bool(keys) and all("output_ids" in A[k] and "output_ids" in B[k] for k in keys)
    field = "output_ids" if use_ids else "text"
    same, mism = 0, []
    for k in keys:
        a, b = A[k][field], B[k][field]
        if a == b:
            same += 1
        else:
            mism.append((k, first_divergence(a, b), len(a), len(b)))
    first = [k for k in keys if k.endswith(":0")]
    same_first = sum(A[k][field] == B[k][field] for k in first)
    return {"n": len(keys), "same": same, "mismatches": mism, "unit": "tokens" if use_ids else "chars",
            "first_turns": len(first), "same_first_turns": same_first,
            "only_one_side": len(set(A) ^ set(B))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec_jsonl")
    p.add_argument("ar_jsonl")
    p.add_argument("--show", type=int, default=5)
    a = p.parse_args()
    _, _, sd = read_run(a.spec_jsonl)
    _, _, ar = read_run(a.ar_jsonl)
    r = compare(sd, ar)
    if not r["n"]:
        sys.exit("no common prompts")
    print(f"compared {r['n']} turns by {r['unit']}: {r['same']} identical "
          f"({100 * r['same'] / r['n']:.1f}%), {len(r['mismatches'])} differ")
    if r["first_turns"] != r["n"]:
        print(f"first turns only (later turns inherit earlier divergence): "
              f"{r['same_first_turns']}/{r['first_turns']} identical")
    for k, pos, la, lb in r["mismatches"][: a.show]:
        print(f"  {k}: first difference at {r['unit']} {pos} (lengths {la} vs {lb})")
    if r["only_one_side"]:
        print(f"note: {r['only_one_side']} turns present in only one file")


if __name__ == "__main__":
    main()
