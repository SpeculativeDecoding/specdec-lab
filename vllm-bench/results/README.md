# DFlash vs EAGLE-3 on vLLM: results

All runs: vLLM 0.34.0 (`vllm/vllm-openai:v0.34.0`), one NVIDIA H200 on CHTC, Llama-3.1-8B-Instruct
in bf16, greedy decoding (T = 0), FLASH_ATTN for the target, no prefix caching. EAGLE-3 drafter
`yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (a chain of k drafts, no tree); DFlash drafter
`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` (one parallel pass for a block of k drafts, k ≤ 9).
Speedup is throughput over plain decoding on the same server settings. τ is accepted tokens per
verification step, from vLLM's Prometheus counters (identical to the per-request metrics in every
row). Draft and verify times are GPU times from CUDA events (`specdec_vllm/timing_plugin.py`),
pure-decode steps only.

| Folder | What |
| --- | --- |
| `vllm_smoke/` | E0: plain decoding, EAGLE-3 k = 5, DFlash k = 9; 5 questions of HumanEval and MT-Bench, batch 1 and 4, 256 new tokens |
| `vllm_e1_h200/` | E1: plain decoding, EAGLE-3 k ∈ {1, 2, 3, 4, 5, 7, 9}, DFlash k ∈ {3, 5, 7, 9}; all six benchmarks (80 questions, MT-Bench both turns), batch 1, up to 1,024 new tokens |
| `vllm_e2_h200/` | E2: plain decoding, EAGLE-3 k ∈ {3, 7}, DFlash k ∈ {5, 9}; all six benchmarks, batch 1, 2, 4, 8, 16, 32 (batch 16 and 32 send each prompt twice to keep the batch full), up to 1,024 new tokens. Per-turn outputs are gzipped |
| `vllm_overhead_h200/` | E0 overhead check: E1 settings with the timing plugin off, 20 questions of HumanEval and MT-Bench, plain decoding, EAGLE-3 k = 5, DFlash k = 9 |

## E1: matched-k sweep at batch 1

Speedup over plain decoding (plain decoding: 197–200 tok/s on every benchmark) / τ:

| Method | HumanEval | GSM8K | MT-Bench | Alpaca | Sum | QA |
| --- | --- | --- | --- | --- | --- | --- |
| EAGLE-3 k = 1 | 1.74 / 1.88 | 1.69 / 1.84 | 1.69 / 1.83 | 1.69 / 1.83 | 1.63 / 1.77 | 1.62 / 1.76 |
| EAGLE-3 k = 2 | 2.32 / 2.63 | 2.20 / 2.51 | 2.19 / 2.49 | 2.22 / 2.52 | 2.05 / 2.35 | 2.08 / 2.36 |
| EAGLE-3 k = 3 | 2.74 / 3.26 | 2.52 / 3.03 | 2.52 / 3.01 | 2.55 / 3.06 | 2.28 / 2.75 | 2.33 / 2.79 |
| EAGLE-3 k = 4 | 2.91 / 3.64 | 2.71 / 3.42 | 2.73 / 3.42 | 2.74 / 3.44 | 2.42 / 3.07 | 2.40 / 3.02 |
| EAGLE-3 k = 5 | 3.09 / 4.04 | 2.82 / 3.73 | 2.86 / 3.74 | 2.87 / 3.76 | **2.47** / 3.27 | 2.46 / 3.24 |
| EAGLE-3 k = 7 | 3.48 / 4.91 | **2.89** / 4.12 | **2.93** / 4.13 | **3.02** / 4.28 | 2.46 / 3.52 | **2.54** / 3.61 |
| EAGLE-3 k = 9 | **3.50** / 5.31 | 2.82 / 4.33 | 2.89 / 4.37 | 2.98 / 4.54 | 2.37 / 3.63 | 2.45 / 3.73 |
| DFlash k = 3 | 2.63 / 3.27 | 2.47 / 3.08 | 2.39 / 2.97 | 2.31 / 2.87 | 2.23 / 2.81 | 2.15 / 2.68 |
| DFlash k = 5 | 3.31 / 4.14 | 2.91 / 3.66 | 2.80 / 3.49 | 2.69 / 3.36 | 2.55 / 3.23 | 2.48 / 3.10 |
| DFlash k = 7 | 3.69 / 4.66 | 3.10 / 3.95 | 2.98 / 3.75 | 2.81 / 3.55 | 2.66 / 3.41 | 2.60 / 3.28 |
| DFlash k = 9 | **3.93** / 4.97 | **3.18** / 4.04 | **3.09** / 3.89 | **2.93** / 3.69 | **2.73** / 3.49 | **2.68** / 3.37 |
| **Best DFlash / best EAGLE-3** | **1.12** | **1.10** | **1.05** | **0.97** | **1.11** | **1.05** |

Bold: each method's best k per benchmark. Figures: `vllm_e1_h200/figures/` (`tau_vs_k.png`,
`draft_ms_vs_k.png`, `per_position.png`).

- **DFlash is faster on five of six workloads, by 5–12%**, and 3% slower on Alpaca. The gain is
  largest on code (HumanEval), math and summaries.
- **Drafting cost is the whole story.** Per step, EAGLE-3 drafts in 0.30 ms at k = 1 plus about
  0.245 ms per extra token (2.26 ms at k = 9); DFlash takes 1.05–1.08 ms at every k. They cross at
  k ≈ 4. Verification costs 4.65–4.73 ms for both (one plain-decoding forward is 4.64 ms), so
  checking 10 tokens instead of 1 costs only 2% more.
- **DFlash does not accept more tokens.** At equal k its τ is equal to or lower than EAGLE-3's:
  within 2% at k = 3 on most workloads, 4–19% lower at k = 9 (Alpaca 3.69 vs 4.54). The paper's
  second argument, that a deeper parallel drafter reaches a longer τ, does not hold for this Llama
  drafter against vLLM's EAGLE-3.
- **The gap is smaller than PLAN.md expected.** The plan, from the paper's Llama-3.1-8B numbers
  (SGLang, B200), expected DFlash to beat EAGLE-3 by about 1.2–1.5× at batch 1; here it is
  0.97–1.12×. EAGLE-3's chain in vLLM is relatively strong (2.5–3.5×), and DFlash's acceptance
  advantage does not appear.
- **At equal k, the step-time advantage wins from k = 5 up.** At k = 9 EAGLE-3's step is 20%
  longer (7.35 vs 6.13 ms) and DFlash's τ is 4–19% lower, so DFlash is 7–15% faster everywhere
  except Alpaca (−2%). At k = 3 EAGLE-3's step is 4% shorter and DFlash is 2–10% slower.
- **The best k barely depends on the workload.** DFlash's best k is the largest it supports (9)
  on every benchmark. EAGLE-3's is 7 on four workloads, 9 on HumanEval and 5 on Sum, and every
  k from 5 to 9 is within 5% of its best except on HumanEval. This matches the tree results
  in `specdec-bench`: the workload moves the optimum a little, and the curve is flat near it.

## E2: batch-size curve

Each method at its best k from E1 and one shorter k. Speedup over plain decoding at the same batch
size, mean over the six benchmarks (per benchmark: `vllm_e2_h200/summary_mean.csv`):

| Batch | Plain decoding (tok/s) | EAGLE-3 k = 3 | EAGLE-3 k = 7 | DFlash k = 5 | DFlash k = 9 |
| --- | --- | --- | --- | --- | --- |
| 1 | 199 | 2.49× | 2.84× | 2.78× | **3.07×** |
| 8 | 1,491 | 2.31× | 2.60× | 2.53× | **2.74×** |
| 16 | 2,755 | 2.18× | 2.31× | **2.32×** | 2.28× |
| 32 | 4,933 | **1.88×** | 1.74× | 1.80× | 1.56× |

Fastest configuration per benchmark:

| Benchmark | Batch 1–8 | Batch 16 | Batch 32 |
| --- | --- | --- | --- |
| HumanEval | DFlash k = 9 | DFlash k = 9 | DFlash k = 5 (2.22×) |
| GSM8K | DFlash k = 9 | DFlash k = 5 | EAGLE-3 k = 3 (1.90×) |
| MT-Bench | DFlash k = 9 | EAGLE-3 k = 7 | EAGLE-3 k = 3 (1.95×) |
| Alpaca | EAGLE-3 k = 7 | EAGLE-3 k = 7 | EAGLE-3 k = 3 (2.03×) |
| Sum | DFlash k = 9 | DFlash k = 5 | EAGLE-3 k = 3 (1.54×) |
| QA | DFlash k = 9 | DFlash k = 5 | EAGLE-3 k = 3 (1.76×) |

GPU time per decode step (ms, mean over benchmarks; `figures/step_parts_vs_batch.png`):

| Configuration | Draft, batch 1 → 32 | Verify, batch 1 → 32 | Whole step, batch 1 → 32 | τ (batch 1 / 32) |
| --- | --- | --- | --- | --- |
| Plain decoding | – | 4.64 → 5.34 | 4.96 → 6.35 | 1 |
| EAGLE-3 k = 3 | 0.80 → 0.93 | 4.66 → 5.82 | 5.81 → 9.62 | 2.98 / 2.97 |
| EAGLE-3 k = 7 | 1.77 → 2.11 | 4.71 → 7.14 | 6.83 → 13.91 | 4.02 / 4.04 |
| DFlash k = 5 | 1.05 → 1.36 | 4.68 → 6.53 | 6.08 → 11.75 | 3.50 / 3.50 |
| DFlash k = 9 | 1.05 → 1.78 | 4.74 → 8.45 | 6.17 → 15.21 | 3.92 / 3.96 |

- **Batch size, not the workload, decides the draft length.** DFlash with its longest block wins
  at batch 1–8 on five of six workloads (Alpaca: EAGLE-3 k = 7). From batch 16 the shorter drafts
  catch up, and at batch 32 the shortest draft, EAGLE-3 k = 3, is fastest on four workloads.
  DFlash k = 9 drops from 3.07× to 1.56×, EAGLE-3 k = 3 only from 2.49× to 1.88×.
- **Acceptance does not change with batch size** (τ within 0.06 of its batch-1 value for every
  configuration). The whole loss is cost: verifying k + 1 tokens per sequence is nearly free at
  batch 1 (2% above one plain forward) but at batch 32 a 10-token verification costs 8.45 ms,
  1.6 times a plain forward, as the GPU stops being memory-bound.
- **DFlash's drafting advantage shrinks under load.** Its one-pass block cost 1.05 ms at batch 1
  and 1.78 ms at batch 32 for k = 9 (+70%), while EAGLE-3's chain grows by only 16–19%. The time
  outside drafting and verification (scheduling, sampling and bookkeeping) also grows from about
  0.35 ms to 2.9–5.0 ms per step at batch 32, more for longer drafts.
- **Every configuration still beats plain decoding at batch 32** (1.29–2.22×), unlike the
  60-token trees in SGLang (0.58× at batch 32). Chains of 3–9 tokens add little verification work.
- This repeats the SGLang result of `specdec-bench` (finding 7 in the root README) with a second
  engine and a second, parallel drafter.

## Plugin overhead

Same 20 questions, timing plugin on (E1) vs off (`vllm_overhead_h200/`), tok/s:

| Method | HumanEval off / on | MT-Bench off / on | Identical outputs |
| --- | --- | --- | --- |
| Plain decoding | 200.9 / 199.9 (−0.5%) | 200.9 / 200.3 (−0.3%) | 5/20, 4/20 |
| EAGLE-3 k = 5 | 644.4 / 641.0 (−0.5%) | 512.4 / 501.0 (−2.2%) | 8/20, 3/20 |
| DFlash k = 9 | 846.1 / 844.3 (−0.2%) | 495.9 / 494.8 (−0.2%) | 20/20, 20/20 |

Where both runs produced the same tokens (DFlash), the plugin costs 0.2%. The −2.2% for EAGLE-3 on
MT-Bench comes with 17 of 20 outputs differing between the runs, so the work done differs too.

## Caveats

- **Outputs are not token-identical to plain decoding, and plain decoding is not reproducible
  either.** In the smoke test 40–60% of turns match plain decoding, and plain decoding matches only
  60% of turns between batch 1 and batch 4. Repeating plain decoding with identical settings (E1 vs
  the overhead run) matches 4–5 of 20 turns. First differences fall on the same tokens for every
  method (e.g. HumanEval q3 at token 61, MT-Bench q81 at token 63): bf16 near-ties in the target,
  not an error of speculative decoding. The planned E0 criterion (≥ 90% identical) is not met for
  this reason. Different outputs also change the work, so speeds of single questions are noisy;
  the aggregate over 80 questions is what is compared.
- **EAGLE-3 runs as a chain here** (vLLM's EAGLE-3 has no tree), so this is not the same EAGLE-3
  configuration as the 8 × 10 tree of the `specdec-bench` experiments, and vLLM's plain decoding
  (200 tok/s) is about 4.4× faster than the Hugging Face baseline there (45 tok/s). Compare
  speedups within one engine only.
- E2's per-turn outputs are gzipped (`*.jsonl.gz`, 50 MB).
- One run per configuration. The plain-decoding baseline varies by less than 1.5% across
  benchmarks, and the trends in k are smooth, but differences under about 2% are within noise.
- The raw timing files (one record per hooked call, 347 MB for E1, 296 MB for E2) are not in the repository;
  `scripts/summarize.py` reduced them to `summary.csv`, `summary_mean.csv` and `per_position.csv`
  in each run folder, which hold every number above.
