# vllm-bench: DFlash vs EAGLE-3 on vLLM

Measures speedup, acceptance (τ, per-position, histogram), latency (TTFT, TPOT, step), and the
**draft / verify split of every decode step** for plain decoding, EAGLE-3 and DFlash on
Llama-3.1-8B-Instruct in vLLM. The study design is in [PLAN.md](PLAN.md).

It reuses `../specdec-bench/specdec/data.py` for the six benchmarks and the exact EAGLE chat
formatting, so prompts are token-identical to the SGLang and EAGLE-repo runs.

## Run on CHTC (H200)

```bash
cd vllm-bench
cat > chtc/.env <<EOF
CHTC_USER=<you>
HF_TOKEN=<token with Llama-3.1 access>
EOF
bash chtc/upload_and_submit.sh CONFIG=configs/smoke.yaml RUN=vllm_smoke
# then E1:
bash chtc/upload_and_submit.sh CONFIG=configs/llama31_eagle3_vs_dflash.yaml RUN=vllm_e1_h200
```

The job runs the sweep, `summarize.py` and `plot.py`. Collect results the same way as for
specdec-bench (`condor_transfer_data`, then rsync excluding `server.log`).

## Run on any GPU machine with vLLM installed

```bash
pip install -e vllm-bench --no-build-isolation       # registers the timing plugin (vllm.general_plugins)
python vllm-bench/scripts/run_sweep.py --config vllm-bench/configs/smoke.yaml \
    --data-dir <EAGLE>/eagle/data --out-dir vllm-bench/results/smoke
python vllm-bench/scripts/summarize.py vllm-bench/results/smoke
python vllm-bench/scripts/plot.py vllm-bench/results/smoke
python vllm-bench/scripts/check_lossless.py \
    vllm-bench/results/smoke/dflash_k9/humaneval__bs1__T0__r0.jsonl \
    vllm-bench/results/smoke/ar/humaneval__bs1__T0__r0.jsonl
```

Useful options:
- `--dry-run` prints every `vllm serve` command without running anything.
- `--only dflash_k9,ar` runs only the named methods.
- `--benches qa,sum` overrides the benches in the config.
- `--skip-existing` resumes a sweep.

## Outputs

`results/<run>/<method>/`
- `<bench>__bs<b>__T<t>__r<rep>.jsonl` holds the meta and summary (Prometheus acceptance diff,
  per-request aggregate, time window), then one line per turn.
- `timing/` holds the plugin's CUDA-event records and `timing_marker.jsonl` (which hooks fired).
- `server.log` is the server's own log.

`results/<run>/`
- `summary.csv`, `summary_mean.csv`, `per_position.csv`
- `figures/*.png`

## Tests (no GPU needed)

```bash
cd vllm-bench && python -m unittest discover -s tests
```

## Status

E0, E1 and E2 have run on one H200 on CHTC (vLLM 0.34.0, Llama-3.1-8B-Instruct, T = 0). Tables,
figures and caveats are in [results/README.md](results/README.md).

| Experiment (PLAN.md) | Folder | State | Result |
| --- | --- | --- | --- |
| E0 smoke test | `results/vllm_smoke/` | done | All three servers start, every timing hook fires, and τ from Prometheus matches the per-request τ. The ≥ 90% identical-output criterion is not met: plain decoding itself is not reproducible in bf16 (see the caveats in results/README.md). |
| E0 plugin overhead | `results/vllm_overhead_h200/` | done | The timing plugin costs 0.2% of throughput where outputs are identical. |
| E1 matched-k sweep, batch 1 | `results/vllm_e1_h200/` | done | Best DFlash (k = 9 on every benchmark) over best EAGLE-3 chain: 0.97–1.12×, faster on five of six benchmarks. The gain comes from drafting cost (1.05 ms at any k; EAGLE-3 takes 0.30 ms at k = 1 plus 0.245 ms per extra token), not from higher acceptance. |
| E2 batch curve, batch 1–32 | `results/vllm_e2_h200/` | done | DFlash k = 9 is fastest at batch 1–8 (3.07× → 2.74×). At batch 32 the shortest draft, EAGLE-3 k = 3, is fastest (1.88×, vs 1.56× for DFlash k = 9). |
| E3 variance, 3 repeats | – | not run | Every configuration has one run. The overhead run repeats 20 E1 questions and differs from E1 by 0.2–2.2%. |
| E4 sampling, T = 1 | – | not run | |
| E5 extensions | – | not run | |

`configs/repeats_temperature.yaml` (E3 and E4) still uses EAGLE-3 k = 5. E1's best EAGLE-3 k is 7
on four of six benchmarks, so change it before running E3 or E4.

The code is also tested without a GPU (see Tests above): configs, the streaming client against a
fake server, Prometheus parsing, the timing plugin on fake classes, and summarize / plot / the lossless check end to end.

The vLLM-internal hook names in `timing_plugin.py` follow the v0.34.0 source, whose model runner
lives in `vllm/v1/worker/gpu/`: the speculators' `propose`, the target CUDA-graph manager's
`run_fullgraph` / `run_pw_graph`, `RejectionSampler.__call__` and `GPUModelRunner.execute_model`.
The names of earlier versions are kept as candidates. If a name changes again, set
`SPECDEC_VLLM_EXTRA_HOOKS` instead of editing the code.
