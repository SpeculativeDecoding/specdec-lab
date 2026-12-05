## Speculative Decoding Project Lab

Should the shape of a speculative-decoding draft tree depend on the workload?

### Research question
Under a fixed budget of draft tokens verified per step (N = 60), does the best draft-tree shape
(depth × width) depend on the workload, on the individual question, or on the batch size?

### Related work
EAGLE (ICML'24), EAGLE-3 (NeurIPS'25), TALON (arXiv 2601.07353, 2026), PRISM (MLSys'26), DFlash (ICML'26, arXiv 2602.06036)

### Setup
- **Target model:** Llama-3.1-8B-Instruct, greedy decoding (T = 0), up to 1,024 new tokens.
- **Drafter:** EAGLE-3 (`yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`).
- **Workloads (80 questions each):** HumanEval (code), GSM8K (math), MT-Bench (dialogue),
  Alpaca (instructions), CNN/DailyMail (summaries), Natural Questions (QA).
- **Engines:** the official EAGLE repository at batch size 1 (tree-shape experiments), SGLang
  at batch sizes 1 to 32 (throughput under load), and vLLM 0.34 (DFlash vs EAGLE-3, bf16).
- **Hardware:** one NVIDIA H200 per run.

### Methods compared
- **EAGLE-3:** one fixed tree, depth 8 × width 10, for every workload.
- **TALON:** an adaptive tree rebuilt at every step from the drafter's confidence (our
  implementation of the paper's algorithm).
- **Per-workload fixed tree ("Ours"):** the best fixed tree for each workload, chosen on a frozen
  30% calibration split and scored on the other 70%.
- **Fixed shapes:** depth and width grids, depth × width = 80 from 1 × 80 to 40 × 2, and templates
  with exact widths per depth.
- **DFlash vs EAGLE-3 chain (vLLM):** a parallel block drafter
  (`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`) against EAGLE-3 drafting one token per pass, at
  matched draft lengths k from 1 to 9, with draft and verify time measured by CUDA events.

### Metrics
- **Speedup:** throughput (tokens/s) over plain greedy decoding on the same GPU.
- **τ:** tokens accepted per verification step.
- **δ:** draft passes per verification step.
- **Losslessness:** share of outputs identical to plain decoding.

### Findings
1. **Workload barely changes the best tree at batch size 1.** EAGLE-3's 8 × 10 is the best fixed
   tree for code, math, dialogue and instructions. Summaries and QA prefer a slightly shallower
   tree, worth 4–5%.

   | Workload | EAGLE-3 vs plain decoding | TALON vs EAGLE-3 | Per-workload tree vs EAGLE-3 |
   | --- | --- | --- | --- |
   | HumanEval | 4.42× | 0.99 | 1.00 (8 × 10) |
   | GSM8K | 3.93× | 1.01 | 1.00 (8 × 10) |
   | MT-Bench | 4.06× | 1.01 | 1.00 (8 × 10) |
   | Alpaca | 4.32× | 0.99 | 1.00 (8 × 10) |
   | Sum | 3.41× | 1.04 | 1.04 (6 × 10) |
   | QA | 3.32× | 1.07 | 1.05 (6 × 10) |

2. **Adaptive trees reshape by workload without a speed gain.** TALON builds deeper trees on code
   and wider ones on QA, but ties EAGLE-3 on four workloads and gains 4–7% on two, the same as a
   fixed tree chosen offline.
3. **Extreme shapes lose 15–60%.** Deeper trees accept more tokens per step (τ rises with depth),
   but every level costs a draft pass, so speed peaks at depth 6–8.
4. **A two-term cost model explains the speeds.** Time ≈ 23.2 ms × verification steps + 1.32 ms ×
   draft passes fits every run at batch size 1 with R² above 0.99.
5. **Choosing the tree per question would not help much either.** Giving every question its own
   best tree after the fact, an upper bound on any selector, gains 1.5% (HumanEval) to 7.2% (QA)
   over the workload's best single tree. Sub-types (question word, solution steps, category) and
   embedding clusters of the prompt differ in acceptance but not in their best tree: chosen on
   held-out questions, one tree per group gains about 1% on MT-Bench and nothing elsewhere.
6. **Predictability varies mostly within a response, not between workloads.** Of the variance in
   accepted tokens per step, 85% is inside a response, 12% between questions and 3% between
   workloads. Consecutive steps are nearly uncorrelated (−0.06 to +0.14), so a tree chosen from
   recent steps has little to exploit. Replaying the step logs, a tree with exactly the right depth
   at every step would be 18–23% faster, but depth chosen from the previous step or from the
   position in the response gains −2% to +3% on held-out questions.
7. **Batch size, not workload, decides the shape.** In SGLang a 60-token tree is 2.67× faster than
   plain decoding at batch 1, 1.45× at batch 8 and 0.58× at batch 32, where a 3-token chain is
   best (1.81×). vLLM shows the same with chains: the longest drafts win at batch 1–8 and the
   shortest (EAGLE-3, 3 tokens) at batch 32 on four of six workloads, because verification grows from 4.7 to 8.5 ms per step
   for 10 tokens while acceptance stays the same.
8. **A parallel drafter beats a sequential one through drafting cost, not acceptance.** On vLLM,
   DFlash (one forward pass drafts a block of up to 9 tokens) is 5–12% faster than EAGLE-3's
   chain on five of six workloads and 3% slower on Alpaca. Its drafting time is flat in the draft
   length (about 1.06 ms per step), while EAGLE-3's grows by 0.245 ms per token; at equal draft
   length DFlash accepts the same or fewer tokens.
9. **Decoding stays lossless.** Every output that differs from plain decoding traces to an fp16
   near-tie in the target model.

### Repository
- [`specdec-bench/results/README.md`](specdec-bench/results/README.md): all results, tables and caveats.
- [`specdec-bench/results/figures/`](specdec-bench/results/figures): figures (`specdec-bench/scripts/make_figures.sh` regenerates them, with PDF and SVG copies).
- [`specdec-bench/README.md`](specdec-bench/README.md): the measurement harness and how to run it.
