#!/usr/bin/env python
"""Run plain decoding, EAGLE-3 and DFlash on vLLM over benches x batch sizes x temperatures.

One `vllm serve` per method (and k); each server runs every bench, batch size, temperature and
repeat. Per run it writes <out>/<method>/<bench>__bs<b>__T<t>__r<rep>.jsonl:
  line 1   {"_meta": ..., "_summary": ...}   the summary holds the Prometheus acceptance diff
                                             (prom_spec), the per-request aggregate
                                             (request_spec) and the wall-clock window of the run
  then     one line per turn (text, ids, ttft, chunk intervals, per-request spec metrics)
and the timing plugin writes <out>/<method>/timing/timing_<pid>.jsonl for the whole server life;
scripts/summarize.py cuts it to each run's window.

  python scripts/run_sweep.py --config configs/smoke.yaml --data-dir ~/EAGLE/eagle/data --out-dir results/smoke
  python scripts/run_sweep.py --config configs/llama31_eagle3_vs_dflash.yaml ... --dry-run
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import yaml  # noqa: E402

import specdec_vllm  # noqa: E402,F401  (puts specdec-bench on sys.path)
from specdec.data import BENCHES, load_questions, select  # noqa: E402
from specdec_vllm.client import get_metrics_text, run_load, write_run  # noqa: E402
from specdec_vllm.configs import expand_servers  # noqa: E402
from specdec_vllm.metrics import aggregate_request_metrics, parse_prometheus, prom_diff, spec_summary  # noqa: E402
from specdec_vllm.server import Server, tail  # noqa: E402


def run_name(bench, bs, T, rep):
    return f"{bench}__bs{bs}__T{T:g}__r{rep}.jsonl"


def gpu_name():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                        "--format=csv,noheader"], text=True).strip().splitlines()[0]
    except Exception:
        return None


def server_version(base_url):
    import requests
    try:
        return requests.get(base_url + "/version", timeout=10).json().get("version")
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--data-dir", required=True, help="EAGLE/eagle/data (the six question files)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--benches", default="", help="override run.benches, comma-separated")
    p.add_argument("--only", default="", help="run only these method names, comma-separated")
    p.add_argument("--port", type=int, default=0, help="override server.port")
    p.add_argument("--dry-run", action="store_true", help="print the server commands and exit")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.port:
        cfg.setdefault("server", {})["port"] = args.port
    run = cfg.get("run", {})
    benches = args.benches.split(",") if args.benches else run.get("benches", list(BENCHES))
    batch_sizes = [int(b) for b in run.get("batch_sizes", [1])]
    temps = [float(t) for t in run.get("temperatures", [0.0])]
    repeats = int(run.get("repeats", 1))
    subset, limit = run.get("subset", "all"), int(run.get("limit", 0))
    max_turns, max_new = int(run.get("max_turns", 0)), int(run.get("max_new_tokens", 1024))
    repeat_for_bs = {int(k): int(v) for k, v in (run.get("repeat_prompts_for_batch") or {}).items()}
    warmup_q = int(run.get("warmup_questions", 4))

    servers = expand_servers(cfg)
    if args.only:
        keep = set(args.only.split(","))
        servers = [s for s in servers if s.name in keep]
    for s in servers:
        if max(batch_sizes) > s.max_num_seqs:
            sys.exit(f"{s.name}: batch size {max(batch_sizes)} > max_num_seqs {s.max_num_seqs}")
        print(s.name, ":", " ".join(s.command()), flush=True)
    if args.dry_run:
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(servers[0].model)
    questions = {b: select(load_questions(args.data_dir, b), subset, limit) for b in benches}
    gpu = gpu_name()

    for s in servers:
        out = os.path.join(args.out_dir, s.name)
        todo = [(b, bs, T, r) for b in benches for bs in batch_sizes for T in temps for r in range(repeats)
                if not (args.skip_existing and os.path.exists(os.path.join(out, run_name(b, bs, T, r))))]
        if not todo:
            continue
        try:
            with Server(s, out) as srv:
                # warm-up: CUDA graphs, allocator, compile caches; discarded
                run_load(srv.base_url, tok, questions[benches[0]][:warmup_q], min(4, max(batch_sizes)),
                         model=s.model, max_new_tokens=128, max_turns=1)
                timing = srv.verify_timing()
                version = server_version(srv.base_url)
                print(f"[{s.name}] vllm {version}, timing {timing}", flush=True)
                for bench, bs, T, rep in todo:
                    qs = questions[bench] * repeat_for_bs.get(bs, 1)
                    before = parse_prometheus(get_metrics_text(srv.base_url))
                    res = run_load(srv.base_url, tok, qs, bs, model=s.model, max_new_tokens=max_new,
                                   temperature=T, max_turns=max_turns)
                    after = parse_prometheus(get_metrics_text(srv.base_url))
                    sm = res["summary"]
                    sm["prom_spec"] = spec_summary(prom_diff(before, after), s.method.k)
                    sm["request_spec"] = aggregate_request_metrics(res["rows"], s.method.k)
                    meta = {"path": "vllm", "server": s.to_dict(), "bench": bench, "batch_size": bs,
                            "temperature": T, "repeat": rep, "subset": subset, "limit": limit,
                            "max_turns": max_turns, "max_new_tokens": max_new,
                            "prompt_repeats": repeat_for_bs.get(bs, 1), "gpu": gpu,
                            "vllm_version": version, "timing": timing,
                            "timing_dir": "timing" if s.timing else None}
                    write_run(os.path.join(out, run_name(bench, bs, T, rep)), meta, res)
                    ps = sm["prom_spec"]
                    print(f"[{s.name}] {bench} bs={bs} T={T:g} r={rep}: {sm['throughput_all']:.1f} tok/s"
                          f", tau={ps.get('tau', float('nan')):.2f}, errors={sm['n_errors']}", flush=True)
                    if sm["n_errors"]:
                        print(json.dumps(sm["errors"], indent=1))
                # a short pause, then a tiny request, so the plugin's background thread flushes
                time.sleep(1.0)
                run_load(srv.base_url, tok, questions[benches[0]][:1], 1, model=s.model,
                         max_new_tokens=8, max_turns=1)
                time.sleep(1.0)
        except Exception as e:
            print(f"WARNING: {s.name} failed: {e!r}; last server log lines:", file=sys.stderr)
            sys.stderr.writelines(tail(os.path.join(out, "server.log")))
            continue


if __name__ == "__main__":
    main()
