# EAGLE-3 speculative decoding on Llama-3.1-8B-Instruct

Harness for the "Should draft tree shape depend on the workload?" project. The findings are in
[results/README.md](results/README.md); this file covers how the measurements are made. Code paths:

| Path | Engine | Batch sizes | Use it for |
| --- | --- | --- | --- |
| A | SGLang (pinned tag) | 1, 8, 32 | Every throughput claim; the matched-budget sweep; SGLang auto and adaptive baselines |
| B | Official EAGLE repo (pinned commit) | 1 | Tree-shape experiments: EAGLE-3 fixed trees, TALON (adaptive trees), fixed-width templates; plain-decoding baseline from the same model object; losslessness checks |

Target `meta-llama/Llama-3.1-8B-Instruct` (gated: accept the licence on Hugging Face and run `huggingface-cli login`).
Drafters: `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (official, used by Path B) and
`lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B` (the pair SGLang's own CI tests, used by Path A).

## What was verified, and against what

Every model-facing call and CLI flag in this repo was checked against source, and `tests/` re-checks it:

- **EAGLE repo** `SafeAILab/EAGLE@cb7e0841` (19 Feb 2026): `EaModel.from_pretrained`, `eagenerate`, `naivegenerate` signatures and return values; tree construction in `cnets.py` and `cnets1.py`; token accounting in `utils.py`; the system prompt (copied verbatim, checked by AST).
- **SGLang** `v0.5.22` (CUDA 13) and `v0.5.19` (last CUDA 12 release): every server flag the launcher emits, tree semantics in `eagle_utils.py`, the topk=1 rule and Llama auto-defaults in `speculative_hook.py`, `meta_info` fields in `tokenizer_manager.py`, and `step_time_dict`.
- **transformers**: EAGLE's model code imports `transformers.utils.LossKwargs` (via `modeling_qwen3_kv.py`, loaded even for Llama). It exists in 4.53.3 and is gone in 4.54.0, so the EAGLE environment pins `transformers==4.53.3`. EAGLE's own `requirements.txt` (`>=4.53.1`) would install a version where `import EaModel` fails.

## Tree parameters: one vocabulary for both engines

| This repo / SGLang | EAGLE repo | Meaning |
| --- | --- | --- |
| `steps` (`--speculative-num-steps`) | `depth = steps - 1` | tree depth in draft layers |
| `topk` (`--speculative-eagle-topk`) | `top_k` | children per parent and parents kept per layer |
| `budget` (`--speculative-num-draft-tokens`) | `total_token` | verified nodes **including** the root |

Candidate pool = `topk + (steps-1)*topk^2`; a config is valid only if `budget - 1 <= pool`
(otherwise `torch.topk` fails). With `topk=1`, SGLang forces `budget = steps + 1`.
`TreeConfig.validate()` enforces both. The EAGLE repo's eval default (`total_token=60, depth=5, top_k=10`)
is `steps=6, topk=10, budget=60` here; adaptive tree's EAGLE-3 baseline (K=10, D=8) is `steps=9`. SGLang's auto choice for Llama is `(5, 4, 8)`.

## Setup

```bash
git clone <this repo> specdec-bench && cd specdec-bench
nvidia-smi                       # note the "CUDA Version" (driver) in the top-right
bash envs/setup_eagle_env.sh     # Path B -> .venv-eagle, clones EAGLE at the pinned commit
SGLANG_TAG=v0.5.22 bash envs/setup_sglang_env.sh   # Path A; use v0.5.19 on a CUDA 12 driver
export EAGLE_DATA=$PWD/third_party/EAGLE/eagle/data   # the six question files (80 questions each)
```

Use separate environments: SGLang v0.5.22 needs torch 2.14.1 and transformers 5.19; the EAGLE repo needs torch 2.6.0 and transformers 4.53.3.

## Smoke tests

```bash
# Path B: one prompt, EAGLE-3 vs plain decoding, prints tau and speedup
source .venv-eagle/bin/activate
python scripts/quickstart_eagle3.py

# Path A: serve with EAGLE-3 and send one request
source .venv-sglang/bin/activate
bash scripts/quickstart_sglang.sh
```

Expect identical outputs at T=0 (fp16 near-ties can occasionally flip a token) and `tau` around 5-7 for this pair at budget 60 (adaptive tree reports 5.4-7.1 MAT across the six benchmarks).

## Running experiments

```bash
# Path B, batch 1: a tree on all six benchmarks, plus AR on the same model load
python scripts/run_eagle.py --data-dir $EAGLE_DATA --bench all --with-ar \
    --steps 6 --topk 10 --budget 60 --out-dir results/eagle/s6_k10_b60 --eagle-repo third_party/EAGLE
python scripts/check_lossless.py results/eagle/s6_k10_b60/mt_bench__s6_k10_b60__T0.jsonl \
                                 results/eagle/s6_k10_b60/mt_bench__ar__T0.jsonl

# Path A: smoke config first (2 servers, 10 questions), then the full sweep (21 servers)
python scripts/run_sglang_sweep.py --config configs/smoke.yaml --data-dir $EAGLE_DATA --out-dir results/smoke
python scripts/run_sglang_sweep.py --config configs/sweep_eagle3_llama31.yaml --data-dir $EAGLE_DATA \
    --out-dir results/sglang --skip-existing
python scripts/run_sglang_sweep.py --config configs/sweep_eagle3_llama31.yaml --data-dir x --out-dir x --dry-run  # print commands

# One CSV with throughput, tau, speedup vs AR (and a bootstrap CI at batch 1)
python scripts/summarize.py results/ --out results/summary.csv
```

`--subset calib|test` (Path B) or `run.subset` (Path A) selects the frozen 30/70 split (hash of bench + question id).

## Adaptive tree (adaptive draft trees)

`specdec/adaptive.py` implements adaptive tree (Liu et al., arXiv 2601.07353, Algorithm 2) as a drop-in
replacement for EAGLE-3's tree builder `ea_layer.topK_genrate`; verification is unchanged, so
decoding stays lossless. Path B only (the paper evaluates batch size 1; SGLang has no hook for it).

- Budget `N` counts the root (Algorithm 2 starts with `T = {x_t}`), so `N` equals EAGLE `total_token` / SGLang `num_draft_tokens`.
- Layer 0: forced top-K children of the root (K = 10). Layers d >= 1: keep every child whose
  cumulative probability is at least `mu * m_d`, where `m_d` is the best candidate in the layer
  (mu = 0.03); the budget check (keep the top `N - |T|`) applies at every layer, and every kept
  node is expanded next. The loop ends exactly when `|T| = N`.
- Children of each parent are pre-filtered to its top `min(N - |T|, vocab)` before gating, which
  provably returns the same tree as scanning the full vocabulary (argument in the module docstring).
- Context pass, positions, hidden routing, draft-to-target token map and the tree-attention mask
  update are the same operations as EAGLE's builder (pinned by tests against `cnets.py`).

```bash
python scripts/quickstart_adaptive.py                        # one prompt: plain vs EAGLE-3 vs adaptive tree
python scripts/run_eagle.py --data-dir $EAGLE_DATA --bench all --adaptive --budget 60 --mu 0.03 \
    --root-k 10 --out-dir results/eagle/adaptive_n60_mu0.03_k10
EAGLE_DATA=$EAGLE_DATA bash scripts/run_adaptive_suite.sh    # paper setting + N and mu ablations
```

The paper's EAGLE-3 baseline is K=10, D=8, N=60. Its Algorithm 1 runs D+1 = 9 draft layers, which
is EAGLE-repo `depth=8`, i.e. `--steps 9 --topk 10 --budget 60` here (labelled
`adaptive_eagle3_baseline` in the plan grid).

Both static and adaptive tree runs now record `draft_forwards`, `delta` (draft passes per verify pass,
adaptive tree's draft efficiency; it includes the tree built right after prefill), `mean_tree_depth` and
`mean_tree_nodes` per turn; `summarize.py` adds `delta` and `mean_tree_depth` columns.

Verification done without a GPU: an independent full-vocabulary reference of Algorithm 2 must
produce the identical tree (same nodes, same order) on 380+ random configurations; a fake EAGLE-3
draft layer reconstructs every node's path only from the attention mask and KV it is given and
checks hidden routing and positions; outputs are compared with a literal port of EAGLE's
retrieve-index code; 14 deliberately injected bugs (wrong anchor, missing root top-K, broken mask inheritance, polluted draft cache, ...) are all caught. When torch is installed, the same
tests also run on `TorchOps`, so run `python -m unittest tests.test_adaptive -v` in `.venv-eagle`
before the first real run.

## Measurement definitions

- `tau` = generated tokens / verify passes, bonus token included (EAGLE `new_token/(idx+1)`, SGLang `spec_accept_length`).
- Throughput = output tokens (cut at the first stop token) / wall seconds. Path A reports two values: over the whole run, and over the window where all `b` slots were busy (`throughput_full_occupancy`, used by `summarize.py`). It also records SGLang's own per-step decode time for that batch size (`server_step_time`).
- Batch size `b` = at most `b` conversations in flight; MT-Bench turns run in order with the previous answer fed back, as in EAGLE's script.
- Radix (prefix) cache is disabled so repeated prompts at `b=32` are not served from cache.

## Two traps in the official EAGLE code that this harness avoids

1. The KV cache is allocated once, on the first `eagenerate`/`naivegenerate` call, using that call's `max_length`, and then reused. The runner always passes the same `max_length` (4096), large enough for CNN/DM prompts plus 1,024 new tokens.
2. The official eval script never passes `max_new_tokens`, so it silently stops at 512. The runner passes it explicitly to both speculative and AR generation.

## Tests

```bash
python -m unittest discover -s tests -v      # no GPU or torch needed
EAGLE_REPO=third_party/EAGLE SGLANG_REPO=third_party/sglang python -m unittest discover -s tests
```

Logic tests use fakes with the real call signatures (a mock HTTP server stands in for SGLang). Source-pin tests read the EAGLE and SGLang checkouts and fail if a flag, signature, tree rule or response field the harness depends on changes; run them after any version bump.
