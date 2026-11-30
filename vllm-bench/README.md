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

Everything except vLLM itself has been tested locally: configs, the streaming client against a
fake server, Prometheus parsing, the timing plugin on fake classes, and summarize / plot / the
lossless check end to end. **Nothing has run on a GPU yet.** Experiment E0 in PLAN.md is that
first run.

The vLLM-internal hook names in `timing_plugin.py` follow the v0.34.0 source, whose model runner
lives in `vllm/v1/worker/gpu/`: the speculators' `propose`, the target CUDA-graph manager's
`run_fullgraph` / `run_pw_graph`, `RejectionSampler.__call__` and `GPUModelRunner.execute_model`.
The names of earlier versions are kept as candidates. If a name changes again, set
`SPECDEC_VLLM_EXTRA_HOOKS` instead of editing the code.
