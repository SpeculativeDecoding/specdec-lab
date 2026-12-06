# Plan: DFlash vs EAGLE-3 speculative decoding on vLLM

**Question:** on the same target model, GPU and engine, how much faster is DFlash than EAGLE-3,
and *where* does the difference come from: more accepted tokens per step, cheaper drafting, or
both? And how does the answer change with batch size?

The DFlash paper (Chen, Liang, Liu, ICML 2026, arXiv 2602.06036) attributes the gain to two
things. This study measures each one separately in vLLM:

1. **Parallel drafting.** EAGLE-3 drafts k tokens with k sequential draft passes, so
   T_draft = k × t_step. DFlash drafts a block of k tokens in one forward pass, so T_draft ≈
   constant in k (paper Fig. 3).
2. **KV injection.** DFlash feeds target hidden states into every draft layer's K/V, not just
   the input. That lets a deeper (5-layer) drafter reach a longer accepted length τ (paper §5.5.5).

Per-token latency (paper eq. 1): **L = (T_draft + T_verify) / τ**, and speedup = L_AR / L.
Everything below is designed to measure the three terms, τ, T_draft and T_verify, directly
rather than infer them from end-to-end speed.

---

## 1. What to expect (from the paper)

| Setting (paper) | EAGLE-3 | DFlash |
| --- | --- | --- |
| Qwen3-8B, Transformers, T = 0, avg of 7 tasks (Table 1) | 1.76× (tree 16), 2.02× (tree 60) | 4.86×, τ = 6.49 |
| **Llama-3.1-8B, SGLang, B200, concurrency 1** (Table 5) | 1.5–2.0× (10 tokens), 1.8–2.0× (60) | 2.2–2.8×, block 10 |
| Llama-3.1-8B, SGLang, concurrency 32 (Table 5) | 0.9–1.2× (10), 0.5–0.6× (60) | 1.4–1.8× |
| Qwen3.5-9B, **vLLM**, concurrency 1 → 32 (Table 12) | — | 3.0–4.6× → 1.3–2.1× |

**Our target is Llama-3.1-8B**, the same as in specdec-bench. On Llama, the paper's gap over
EAGLE-3 is much smaller than the headline 2.5× (which is on Qwen3). The realistic expectation
is that DFlash beats EAGLE-3 by roughly 1.2–1.5× at batch 1, with a gap that persists at high
batch. The Llama DFlash drafter uses block size 10 and was trained on the same data as EAGLE-3
(UltraChat + ShareGPT), so this is a fair head-to-head.

Two differences from the paper:
- **vLLM's EAGLE-3 drafts a chain, not a tree.** It verifies k + 1 tokens, not a 60-node tree. The
  60-node tree results are in specdec-bench (Path A/B) for reference.
- **The paper's Llama numbers are from SGLang on a B200;** we run vLLM on an H200.

---

## 2. Setup and fairness controls

| Item | Value | Why |
| --- | --- | --- |
| Target | `meta-llama/Llama-3.1-8B-Instruct` | Same as specdec-bench; a DFlash drafter exists |
| EAGLE-3 drafter | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` | Same as Path B |
| DFlash drafter | `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` (block 10 → k ≤ 9) | Official z-lab release |
| Engine | vLLM 0.34.0, official image `vllm/vllm-openai:v0.34.0` | One pinned version for every run |
| GPU | CHTC H200, one GPU, no MIG | Same GPU type as Path A |
| dtype | bf16 for every server, plain decoding included | DFlash drafters ship in bf16 |
| Attention | `--attention-backend FLASH_ATTN` for every server | DFlash's drafter needs non-causal attention; pinning the target's backend for all methods keeps T_verify comparable |
| Prefix cache | off | Repeated prompts must not hit the cache |
| CUDA graphs, max_num_seqs = 32, max_num_batched_tokens = 32768 | identical for every server | Same capture sizes and scheduling |
| Prompts | the six EAGLE question files, exact EAGLE chat formatting (`specdec/data.py`) | Identical token ids to Path A/B |
| Decoding | greedy (T = 0), up to 1,024 new tokens; T = 1 in E4 | As in specdec-bench |
| Speedup baseline | plain decoding (`ar`) on the same GPU type, same bench, batch and temperature | |

**The matched comparison is equal k.** At equal k, both methods verify k + 1 tokens per
sequence per step, so T_verify is the same. Any difference comes only from drafting cost and
draft quality.

---

## 3. Metrics: definitions and where each one comes from

| Metric | Definition | Source |
| --- | --- | --- |
| **Throughput** | Output tokens ÷ wall time. At batch > 1, only the window when all b slots are busy | Client (`client.py`) |
| **Speedup** | Throughput ÷ plain decoding's throughput on the same prompts | `summarize.py` |
| **τ (accepted length)** | 1 + accepted ÷ drafts (bonus token included; the paper's τ) | Prometheus counters, diffed over each run |
| **Acceptance rate** | Accepted draft tokens ÷ drafted tokens | Prometheus |
| **Per-position acceptance** | P(position i accepted), and P(i accepted \| i − 1 accepted) | `vllm:spec_decode_num_accepted_tokens_per_pos` |
| **Acceptance histogram, full-block fraction** | Steps that accepted exactly j drafts; share of steps accepting all k | Per-request metrics (`--per-request-spec-decode-metrics detailed`) |
| **TTFT, TPOT, end-to-end latency** | Time to first token; (e2e − TTFT) ÷ (tokens − 1); request latency, p50/p90 | Client, streamed responses |
| **Step time** | Wall time between streamed chunks. One chunk is one engine step's accepted tokens | Client |
| **Draft latency T_draft** | GPU time of the drafter's `propose()` per decode step, plus per draft token (÷ k) | **Timing plugin** |
| **Verify latency T_verify** | GPU time of the target forward on pure-decode steps (k + 1 positions per sequence) | **Timing plugin** |
| **Rejection time** | GPU time of the rejection sampler | Timing plugin |
| **Other** | Step time − T_draft − T_verify (sampling, scheduling, host gaps) | `summarize.py` |
| **Cost ratios** | T_verify ÷ plain-decoding forward (verification overhead); T_draft ÷ plain-decoding forward | `summarize.py` |
| **Model check** | Predicted speedup = L_AR ÷ (step time ÷ τ), compared with the measured speedup | `summarize.py` |
| **Losslessness** | Share of turns identical to plain decoding at T = 0 | `check_lossless.py` |

vLLM reports acceptance but not draft or verify time, so the **timing plugin**
(`specdec_vllm/timing_plugin.py`) adds it. It is a `vllm.general_plugins` entry point that wraps
the proposer's `propose()`, `GPUModelRunner._model_forward`, `RejectionSampler.forward` and
`execute_model` with CUDA events:
- **No GPU syncs on the hot path:** a background thread resolves the events.
- **Pure-decode steps only:** each step is tagged from its `SchedulerOutput`, so prefill and
  mixed batches are left out.
- **CUDA graph capture is skipped.**
- **Safety check:** it writes a marker file saying which hooks fired. The sweep refuses to report
  latencies if the draft or target hook never fired.

---

## 4. What is implemented (`vllm-bench/`)

| File | Role |
| --- | --- |
| `specdec_vllm/configs.py` | `MethodSpec` (ar / eagle3 / dflash, k) → `--speculative-config`; `ServerSpec`, holding every server flag shared across methods |
| `specdec_vllm/server.py` | Starts `vllm serve`, waits for `/health`, verifies the timing hooks, shuts down cleanly |
| `specdec_vllm/client.py` | Closed-loop streaming load generator (batch = conversations in flight), multi-turn, records chunk timings, token ids and per-request spec metrics |
| `specdec_vllm/metrics.py` | Prometheus parsing and diff, τ / acceptance / per-position rates, latency percentiles, eq. 1 decomposition |
| `specdec_vllm/timing_plugin.py` | CUDA-event draft / verify / rejection timing inside vLLM |
| `scripts/run_sweep.py` | Config → one server per method → every bench × batch × temperature × repeat |
| `scripts/summarize.py` | `summary.csv`, `summary_mean.csv` (over repeats, with std), `per_position.csv` |
| `scripts/plot.py` | Speedup vs batch, τ vs k, draft ms vs k, step parts vs batch, per-position acceptance |
| `scripts/check_lossless.py` | Token-for-token comparison with plain decoding |
| `chtc/` | `job_vllm.sub` / `job_vllm.sh` / `upload_and_submit.sh` (H200, vLLM container, plugin registered via dist-info) |
| `configs/` | `smoke`, `llama31_eagle3_vs_dflash` (E1), `batch_curve` (E2), `repeats_temperature` (E3/E4) |
| `tests/` | 17 tests: fake streaming server, fake vLLM classes for the plugin, end-to-end summarize / plot |

---

## 5. Experiments

**E0. Smoke and sanity (≈ 20 min; `configs/smoke.yaml`)**
- **Pass criteria:**
  - all three servers start;
  - the marker shows `draft` and `target_forward` fired;
  - τ from Prometheus matches τ from the per-request metrics;
  - `check_lossless` reports ≥ 90% identical turns at T = 0 on the first turn.
- **Plugin overhead:** rerun one config with `timing: false` and confirm throughput changes by < 2%.
- **If a hook is missing** (the vLLM version renamed a method), set `SPECDEC_VLLM_EXTRA_HOOKS`
  (see `timing_plugin.py`) rather than editing code.

**E1. Matched-k sweep at batch 1, six benches (≈ 5–6 GPU-hours; `llama31_eagle3_vs_dflash.yaml`)**
- **Runs:** EAGLE-3 k ∈ {1, 2, 3, 4, 5, 7, 9}, DFlash k ∈ {3, 5, 7, 9}, plus plain decoding.
- **Answers:**
  - **Q1:** τ vs k for each method. Expect EAGLE-3 to saturate (per-position rate decays fast)
    while DFlash keeps gaining.
  - **Q2:** T_draft vs k. Expect EAGLE-3 to grow linearly and DFlash to stay roughly flat. This is
    the paper's Fig. 3, measured in vLLM.
  - **Q3:** each method's best k per bench, and the best DFlash vs best EAGLE-3 speedup per bench.
    This is the headline number.
  - **Q4:** at equal k, how much of the gap comes from τ and how much from T_draft. From eq. 1:
    hold T_verify fixed and swap one term at a time.

**E2. Batch curve (≈ 6–8 GPU-hours; `batch_curve.yaml`)**
- **Runs:** each method at its E1 best k plus one longer k, at batch 1, 2, 4, 8, 16, 32.
- **Answers:**
  - **Q5:** where each method's speedup falls below 1×.
  - Whether DFlash's long block (k = 9) has to shrink under load, as the paper suggests (§5.5.4).
- **Plot:** T_verify ÷ plain-decoding forward vs batch, the verification overhead that erodes
  speculative decoding as the GPU becomes compute-bound.

**E3. Variance (part of `repeats_temperature.yaml`)**
- **Runs:** 3 repeats of the best configs at batch 1 and 8.
- **Decision rule:** a difference counts only if it exceeds run-to-run spread. Use the
  `throughput_std` / `speedup_std` columns.

**E4. Sampling, T = 1 (same config)**
- The paper reports DFlash dropping from 4.9× to 4.1× on Qwen3 at T = 1. Check whether the
  ranking holds on Llama in vLLM.

**E5. Optional extensions, after E1–E4**
- **Qwen3-8B** with `z-lab/Qwen3-8B-DFlash-b16` (block 16, k ≤ 15) vs `AngelSlim/Qwen3-8B_eagle3`,
  to reproduce the paper's headline on vLLM. This needs one code change: pass
  `enable_thinking=False` to the chat template in the client, since the paper disables thinking.
- **Cross-engine check:** the same Llama pair at batch 1 against specdec-bench's SGLang (Path A)
  EAGLE-3 chain results. A large engine gap would be a finding in itself.
- **Other drafters vLLM ships:** P-EAGLE (parallel EAGLE) and DSpark make natural third arms,
  since both also draft in parallel.

---

## 6. Deliverables and how to read them

1. **Headline table:** per bench, the speedup of best-k EAGLE-3 and best-k DFlash over plain
   decoding, the DFlash ÷ EAGLE-3 ratio, and τ for each, at batch 1 and 32.
2. **Step anatomy at batch 1 (one stacked row per method):** T_draft, T_verify and other per step,
   ÷ τ = ms per token. This shows *why* DFlash is faster.
3. **Figures:** τ vs k, draft ms vs k, per-position acceptance, speedup vs batch, step parts vs
   batch (`scripts/plot.py`).
4. **Model check:** predicted vs measured speedup. A gap above about 10% means part of the step
   isn't accounted for; investigate before drawing conclusions.
5. **Losslessness table:** identical-turn rate for each method.

---

## 7. Risks and how they are handled

| Risk | Mitigation |
| --- | --- |
| vLLM renamed an internal method, so a timing hook never fires | The marker file plus `verify_timing()` stop the run; fix with `SPECDEC_VLLM_EXTRA_HOOKS` |
| Async scheduling overlaps CPU and GPU work | CUDA events measure GPU-timeline spans, and the client's step time is the ground truth; "other" absorbs the rest |
| Draft and verify run on different streams in some vLLM version | Then the parts would overlap and draft + verify > step. The model check flags this |
| DFlash needs a non-causal attention backend | Pin `FLASH_ATTN`; if the drafter rejects it, set `draft_attention_backend` in the method entry |
| The `vllm/vllm-openai:v0.34.0` tag differs or the image needs a newer driver | Check the tag before the first submit; H200 nodes have CUDA 13.1 |
| bf16 near-ties make outputs differ from plain decoding | Expected at a few percent; inspect if well above |
| EAGLE-3 in vLLM is a chain, not a tree | Stated in every table; tree results come from specdec-bench |

---

## 8. Order of work

Status as of 5 Dec 2026: steps 1, 2 and 4 are done, and step 3 is done for E2 only. Results are in
[results/README.md](results/README.md).

1. ~~Run E0 on CHTC and fix any hook-name or flag drift.~~ Done (`vllm_smoke`, `vllm_overhead_h200`).
2. ~~Run E1, then `summarize.py` and `plot.py`. Pick each method's best k.~~ Done (`vllm_e1_h200`).
3. Update the `ks` in `batch_curve.yaml` and `repeats_temperature.yaml`, then run E2, E3 and E4.
   E2 is done (`vllm_e2_h200`). E3 and E4 have not run, and `repeats_temperature.yaml` still has
   EAGLE-3 k = 5 (E1's best is k = 7 on four of six benchmarks).
4. ~~Write up the headline table and the step anatomy.~~ Done in results/README.md.
5. Then E5 if there is time. Not started.
