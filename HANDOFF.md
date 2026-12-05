# Handoff: specdec-lab (CS 769 project), state as of 28 Nov 2026

Paste this file into the new Claude session as the first message. It records what has been done,
where everything is, how to run things, and what is still open.

## 1. Project

**Question:** under a fixed budget of draft tokens verified per step (N = 60), should the shape of
the speculative-decoding draft tree (depth × width) depend on the workload or the batch size?

- **Target model:** `meta-llama/Llama-3.1-8B-Instruct`.
- **Drafters:** EAGLE-3. Path B uses `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`; Path A uses
  `lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B`.
- **Decoding:** greedy (T = 0), up to 1,024 new tokens.
- **Workloads:** 6 workloads, 80 questions each: HumanEval (code), GSM8K (math), MT-Bench (dialogue,
  2 turns), Alpaca (instructions), Sum (CNN/DailyMail), QA (Natural Questions).
- **Methods compared:**
  - **EAGLE-3:** a fixed tree, depth 8 × width 10, budget 60.
  - **TALON** (arXiv 2601.07353): an adaptive tree built per step. Our implementation is in
    `specdec/adaptive.py`; we have only read the paper's abstract.
  - **"Ours":** a fixed tree chosen per workload offline, picked on the frozen 30% calibration
    split and scored on the 70% test split.
- **Metrics:**
  - speedup over plain greedy decoding (`ar` = autoregressive: the target model alone, one
    token per pass);
  - τ = tokens accepted per verification step;
  - δ = draft passes per step;
  - tree depth.
- **Team:** Nabanita Bag (user, git `nabanitabag`), Hemanjali Gasada, Junyeol Ryu (git `gajagajago`,
  "June"). The proposal is in `proposal.md` at the repo root.

## 2. Repo

- **Repo:** https://github.com/SpeculativeDecoding/specdec-lab; the code is in `specdec-bench/`.
- **Everything of Nabanita's is on `main`** (merge commit `33bf130`, 28 Nov 2026), and work
  continues directly on `main`. Her earlier feature and results branches were merged and deleted.
- **Teammate branches, not merged (Hemanjali):**
  - `dflash`: 2 commits ahead of `main`. Adds `vllm-bench/`, a DFlash vs EAGLE-3 study on vLLM
    (plan, code, 17 tests). Nothing in it has run on a GPU, and vLLM's EAGLE-3 is a chain, so it has
    no tree shape. `PLAN.md` and `PLAN-DFLASH.md` there are identical, and `vllm-bench.zip`
    duplicates the folder.
  - `test_adaptive_batchsz`: 2 commits from 24 Oct, 47 commits behind `main`.
- **User preference:** never add a Claude co-author line or "Generated with Claude Code" to commits
  or PRs; only the user appears as author. This is saved in Claude memory as `no-claude-attribution`.
- **`gh` is not installed.** PRs, when wanted, are opened from the browser.
- **Results are committed normally.** Git does not ignore `results/`. The root `.gitignore` covers
  secrets (`.env`), Python caches, virtual environments, `server.log`, `*.partial` checkpoints,
  Condor logs, archives, model weights and local tool state; `server.log` must never be committed.

**Key code:**
- `scripts/run_eagle.py`: Path B (official EAGLE repo, batch 1). Options include `--steps`
  (= depth + 1), `--topk` (width), `--budget`, `--adaptive --mu --root-k --adaptive-max-depth
  --adaptive-fill`, `--template`, `--save-trees N`, `--step-log`, `--with-ar` and `--warmup`
  (default 1).
- `specdec/eagle_runner.py`: timing and per-turn records. Each row has `mean_layer_nodes` (mean
  width at each depth), `tree_shapes` for TALON runs (every tree: depth, widest layer, most nodes
  expanded in a layer, most children of a node), and with `--step-log` a `step_log` and
  `output_pieces` (section 7).
- `specdec/adaptive.py`: TALON (`AdaptiveConfig`) and fixed templates (`TemplateConfig`,
  `profile_widths`: `down` / `flat` / `up` / `diamond` at a chosen depth).
- **Suites (one CHTC job per workload):** `run_adaptive_suite.sh`, `run_depth_grid.sh`,
  `run_width_grid.sh`, `run_depth_sweep.sh` (depth x width = 80), `run_talon_depthcap.sh`,
  `run_template_sweep.sh`, `run_repeat.sh`, `run_diagnose.sh`, `run_talon_shapes.sh`,
  `run_step_log.sh`.
- `scripts/run_sglang_sweep.py`, `specdec/sglang_launcher.py`: Path A (SGLang v0.5.22), with modes
  `ar`, `spec`, `auto`, `adaptive` and `talon`.
- `specdec/sglang_talon_plugin.py`: TALON-S, our port of TALON's rules into SGLang.
- **Analysis:**
  - `summarize.py` (`summary.csv` per results folder);
  - `compare_vs_eagle3.py` (the headline table, with a paired bootstrap);
  - `check_lossless.py`, `diagnose_mismatch.py`;
  - `analyze_talon_shapes.py` (how many TALON trees fit SGLang's tree);
  - `analyze_per_question.py`, `analyze_within_response.py` (section 7);
  - `plot_trees.py`, `plot_depth_tau_speed.py`, `plot_dxw80.py`, `plot_eagle_widths.py`.
- **Configs:** `configs/sweep_eagle3_llama31.yaml` (Path A, 21 shapes),
  `configs/batch_curve_2_4_16.yaml`, `configs/talon_vs_eagle3_bs8.yaml`,
  `configs/talon_vs_eagle3_bs1_32.yaml`.
- **Tests:** `python3 -m unittest discover -s tests` from `specdec-bench/`. 82 pass and 10 are
  skipped (they need a GPU or the EAGLE repo). The system `python3` has numpy and matplotlib.

## 3. Running on CHTC

- **Login:** `ssh chtc` (an alias in the user's SSH config). Logging in needs Duo; the connection is
  then reused for 24 hours. Non-interactive calls use `ssh -o BatchMode=yes chtc …`; when that
  fails with "Permission denied" or a timeout, the user must run `ssh chtc` again (on the UW network
  or VPN).
- **Submitting** (from `specdec-bench/`): `bash chtc/upload_and_submit.sh KEY=VALUE …`. It packages
  the repo, uploads it and runs `condor_submit -spool`.
  - **Path B** (`chtc/job_adaptive.sub`, PyTorch 2.6 cu124 container):
    `BENCHES=gsm8k RUN=<folder> SUITE=scripts/<script>.sh GPU=H200`. `GPU` is a pattern matched
    against the device name.
  - **Path A** (`chtc/job_sglang.sub`, official `lmsysorg/sglang:v0.5.22` image, H200 only):
    `SUB=job_sglang.sub CONFIG=configs/<x>.yaml BENCHES=a,b RUN=<folder>`.
- **Collecting results:**
  1. `ssh chtc 'cd ~/specdec-bench/chtc && condor_transfer_data <id>'`; the files land in
     `~/specdec-bench/chtc/<RUN>`.
  2. Copy them locally:
     `rsync -a --exclude server.log -e "ssh -o BatchMode=yes" chtc:specdec-bench/chtc/<RUN> results/`.
  3. Run `summarize.py`, then commit the folder.
- **Problems already solved, already in the scripts:**
  - **No root in the container:** git is installed with conda.
  - **`TEMP` collides with the sampling temperature:** Condor sets `TEMP` to the scratch folder, so
    the job runs with `TEMP=0`.
  - **Blackwell GPUs unsupported:** the pinned torch can't run on them, so jobs require compute
    capability 8.0–9.0 and no MIG slices.
  - **SGLang context-length error:** SGLang needs `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`,
    because the SGLang EAGLE-3 drafter declares 2,048 positions.
  - **Port clashes:** each job picks its own free port.
  - **Plugin registration:** the TALON-S plugin is registered through a hand-written dist-info
    folder on `PYTHONPATH`, with no pip install.
- **CHTC limits:**
  - `condor_history` hangs, so use `condor_q`.
  - `condor_ssh_to_job` is disabled.
  - Results are returned only when a job exits, so killing a running job loses its work.
  - CHTC A100s have CUDA 12.8 drivers, so Path A (SGLang 0.5.22) needs H200s with CUDA 13.1.

## 4. Results (all on `main` under `specdec-bench/results/`; findings in `results/README.md`)

**Headline (Path B, H200, batch 1, test split, relative to EAGLE-3 8 × 10;
`results/summary_vs_eagle3.csv`):**

| Workload | EAGLE-3 vs plain | TALON vs EAGLE-3 | Ours (chosen tree) vs EAGLE-3 |
| --- | --- | --- | --- |
| HumanEval | 4.42× | 0.99 | 8 × 10: 1.00 |
| GSM8K | 3.93× | 1.01 | 8 × 10: 1.00 |
| MT-Bench | 4.06× | 1.01 | 8 × 10: 1.00 |
| Alpaca | 4.32× | 0.99 | 8 × 10: 1.00 |
| Sum | 3.41× | 1.04 | 6 × 10: 1.04 |
| QA | 3.32× | 1.07 | 6 × 10: 1.05 |

- **Workload barely changes the best shape at batch 1.** EAGLE-3's 8 × 10 is best for code, math,
  dialogue and instructions. Sum and QA prefer slightly shallower and wider trees (about +4–5%).
  June's A100 sweep (`depth_sum_qa_humaneval_gsm8k_a100/`) confirms this within about 0.03.
- **Extreme shapes lose 15–60%:** 1 × 80, 2 × 40, 20 × 4 and 40 × 2.
- **TALON vs EAGLE-3:** TALON ties EAGLE-3 or is 4–7% faster (QA, Sum). Its τ is lower on 5 of 6
  workloads, but it runs fewer draft passes. This is a partial reproduction of the paper, not a
  refutation; the README has a section on this.
- **τ and speed disagree:** τ rises with depth, but speed peaks around depth 6–8, because every
  layer costs a draft pass.
- **Batch size dominates (Path A, SGLang):**
  - 60-token trees: 2.7–2.9× at batch 1, about 1.0× at batch 16, about 0.6× at batch 32.
  - A 7-deep chain is best or tied at every batch size. The batch-size curve is in
    `sglang_bscurve_humaneval_alpaca_h200/`.
- **TALON-S** (our SGLang port) is 5–8% slower than EAGLE-3 at batch 1, 2, 4, 8, 16 and 32. SGLang
  always runs every draft pass, so TALON can't save work there.
- **Correctness:** every answer that differs from plain decoding was diagnosed
  (`diagnose_mismatch_h200/`). All are fp16 near-ties (logits within 0.25, or a stop token one
  position earlier) or, on MT-Bench, a second turn inheriting a first-turn difference.
- **Repeats:** the headline configurations were run three times (`repeat2_*`, `repeat3_*`). τ is
  identical across runs and speed varies by 2–3%. The QA and Sum gains hold in all three runs
  (TALON +8% to +10% on QA, +3% to +6% on Sum; 6 × 10 +4% to +6% on both); gains elsewhere are
  within run-to-run variance. In run 3 on HumanEval, GSM8K and MT-Bench, EAGLE-3 and plain decoding
  were about 7% slower than in every other run.
- **Templates** (`template_sweep_{humaneval,gsm8k,qa,sum}_h200/`, 24 exact-width shapes): no
  template beats EAGLE-3 8 × 10. The best reach 0.95 (HumanEval, flat 8), 0.97 (GSM8K, diamond 8),
  0.96 (QA, flat 8) and 0.99 (Sum, flat 5); the worst are 0.65–0.76. These numbers are from
  `summary.csv`; `results/README.md` has no section on them yet.
- **TALON tree shapes** (`talon_shapes_*`): only 25–32% of TALON's trees fit SGLang's fixed tree,
  mostly because of width (README section 10).

**Results folders:**
- **Path B:**
  - `adaptive_three_bench/` (Colab A100), `chtc_h200/`, `chtc_l40s/`;
  - `depth_grid_*_h200/`, `dxw80_sweep_*_h200/`, `width_grid_humaneval_gsm8k_mt_bench_h200/`;
  - June's `depth_sum_qa_humaneval_gsm8k_a100/`;
  - `talon_depthcap_v2_*_h200/`, June's `talon_depthcap_june_a100/`, `template_sweep_*_h200/`, `repeat{2,3}_*_h200/`, `diagnose_mismatch_h200/`,
    `talon_shapes_*`.
- **Path A:** `sglang_h200/` (21 shapes × batch 1/8/32), `sglang_talon_bs8_h200/`,
  `sglang_talon_bs8_A100/` (teammate), `sglang_talon_bs1_32_h200/`,
  `sglang_bscurve_humaneval_alpaca_h200/`.

## 5. Midterm deck

A private Claude artifact in the user's account (ask the user for the link): 12 slides with
speaker notes.

- **Covered:** the question, related work, setup, progress, Path B results (tree depth, speed,
  budget and μ), Path A batch size, the matched-budget grid, challenges and deviations, next steps.
- **Not yet in the deck:** the headline vs-EAGLE-3 table, the τ tables, the depth × width = 80
  sweep, the TALON depth-cap results, and everything in sections 4 (repeats, templates) and 7.
- **Agreed framing:** focus on Path B with EAGLE-3 vs TALON vs Ours. Keep one Path A slide on batch
  size. Next steps: other model sizes.

## 6. Done: TALON depth-cap experiment (H200, Path B)

**Question:** if TALON is held to the depth of EAGLE-3's best fixed tree for each workload, does it
beat that tree, and what width does it choose at each depth? EAGLE-3's best trees are 8 × 10 for
GSM8K and HumanEval and 5 × 16 for QA and Sum. The reverse was also run: TALON with root width 16
and no depth cap.

**Code:**
- `scripts/run_talon_depthcap.sh`, one CHTC job per workload.
- **Recorded widths:** every run now records `mean_layer_nodes`, the verified tree's mean width at
  each depth (index 0 = root).
- **`--adaptive-fill`** (`AdaptiveConfig.fill`): when the cap stops TALON under budget, the leftover
  tokens go to the best unused candidates of the layers already built. The tree then verifies all
  60 tokens with no extra draft pass.
- **Run names** include the cap and fill: `_d<cap>`, `_fill`.

**Important detail:** EAGLE-3 "depth D" (`--steps D+1`) builds **D + 1 layers** below the root. The
first runs capped TALON at D, one layer short; the corrected v2 runs cap at 9 and 6 layers.

**Results folders** (all on `main`):
- `talon_depthcap_v2_{gsm8k,humaneval,qa,sum}_h200/`: the corrected runs (jobs 12363269–72).

**Speed relative to EAGLE-3's best tree (same job):**

| Workload | TALON | Capped | Capped + fill | Root 16 | Root 16 capped | Root 16 capped + fill |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 1.01 | 1.00 | 1.01 | – | – | – |
| HumanEval | 0.99 | 0.99 | 0.98 | – | – | – |
| QA | 1.04 | 0.97 | 0.99 | 1.02 | 0.98 | 0.96 |
| Sum | 0.97 | 0.98 | 0.98 | 1.02 | 0.99 | 0.97 |

**Findings:**
- **Everything is within noise of EAGLE-3's best fixed tree.** Repeat runs of the same
  configuration differ by 2–3%.
- **Capping never helps:** capped TALON lands at 0.96–1.00. Capped trees verify only 50–57 of 60
  tokens.
- **Fill barely changes τ** (GSM8K 6.03 → 6.04, QA 4.77 → 4.86): the extra leaves are rarely
  accepted.
- **TALON's edge comes from depth beyond EAGLE-3's.** On HumanEval it puts about 6.6 of 60 nodes
  below depth 9, down to depth 21.
- **The two methods build opposite shapes:**
  - EAGLE-3 keeps 3–6 nodes at depth 1 and widens with depth (e.g. HumanEval 2.8 → 8.5).
  - TALON keeps 10 (or 16) at depth 1 and narrows.
- **TALON reshapes by workload, but without a speed gain:** narrow middle layers (5–6) and a deep
  tail on code; wide middle layers (10–12) and a short tail on QA and Sum. It doesn't beat a
  per-workload fixed tree.
- The full width-by-depth table is in `results/README.md` under "TALON held to EAGLE-3's best
  depth".

## 7. Reviewer feedback and the analyses that answer it (28 Nov 2026)

**Feedback received on the midterm:**
1. A null result (the best tree is the same across tasks) is fine for the final report; look for
   an additional story, and visualise drafted sequences.
2. Would variable trees inside one sequence help, e.g. hard while planning code and easy after?
3. Split each workload into sub-types (extraction vs multi-hop QA); look at the per-question
   spread with a histogram, or cluster questions by embedding.

**What the existing data says** (no new GPU runs; scripts and outputs are on `main`):

- **Cost model** (`analyze_per_question.py`): wall time = 23.2 ms × verify steps + 1.32 ms × draft
  passes + prefill fits every (question, shape) pair at batch 1 with R² above 0.99 and a median
  error of 1–2%. Speed is therefore predictable from step counts, which are deterministic at T = 0.
- **Per-question upper bound** (idea 3): every question gets its own best fixed shape, chosen
  after the fact. Gain over the workload's best single shape:

  | Workload | Shapes | Best single shape | Per-question bound | Questions gaining over 10% |
  | --- | --- | --- | --- | --- |
  | HumanEval | 44 | 8 × 10 | +1.5% | 0% |
  | GSM8K | 44 | 6 × 10 | +3.0% | 6% |
  | MT-Bench | 13 | 8 × 10 | +3.1% | 12% |
  | Sum | 33 | 5 × 16 | +2.0% | 1% |
  | QA | 33 | 5 × 16 | +7.2% | 16% |

  No hidden cluster with large gains exists; QA is the only workload with real spread. Outputs:
  `results/figures/per_question_gain.png` (histograms) and `per_question.csv`.
- **MT-Bench categories:** TALON's mean depth is 8.8 for coding and extraction, 7.5 for math and
  5.6 for roleplay, so sub-types do differ. One shape per category still gains only 1.2%.
- **Within a response** (idea 2; `analyze_within_response.py` on `talon_shapes_*`): 76% of the
  variance of TALON's per-step depth is inside a response, 17% between questions and 7% between
  workloads. The inside share includes step-to-step noise. Consecutive steps correlate only
  0.05–0.24, and depth is flat across the response. On HumanEval it falls from 9.7 in the first
  fifth to 7.2 in the last, the opposite of the "hard first, easy later" guess. Output:
  `results/figures/within_response_talon_depth.csv`. Depth is only a proxy for predictability.

**Per-step logging** (`run_eagle.py --step-log`, off by default):
- Each verification step records `[accepted drafts, drafts on the accepted path, children offered
  where it stopped]`. Accepted = path length means the tree was too shallow; otherwise the target's
  token was not among the children.
- `analyze_within_response.py --metric accepted --html out.html` gives the same statistics on
  accepted length, the share of steps that stop at a leaf, and responses with tokens shaded by
  their step's accepted length.
- The hook wraps EAGLE's `evaluate_posterior`; its signature was written from memory and is
  tested only against a fake model. A missing function fails at load; a recording failure leaves
  `step_log_error` in the row and generation continues.
- The drafter's rank of the missed token is not logged (the hook sees only the finished tree).

**Step-log runs, all six workloads** (`results/step_log_<bench>_h200/`, jobs 12681497 and
12681513–12681517, H200; write-up in `results/README.md`, "Per step"):
- **The hook works.** Every row of all four configurations has a `step_log`, with no
  `step_log_error`; accepted lengths plus one per step add up to `new_tokens` in every row.
- **Logging costs nothing measurable:** on QA 8 × 10 ran at 153.7 tok/s against 148.7–156.1
  unlogged, with identical τ.
- **Consecutive steps are independent:** lag-1 correlation of accepted length is −0.06 to +0.14
  for every workload and configuration. Pooled, 83–88% of its variance is inside a response,
  9–14% between questions and 3–4% between workloads.
- **Little drift across a response.** Only HumanEval moves (8 × 10: 6.9 accepted drafts per step in
  the first fifth, 5.5 in the middle, 6.2 in the last).
- **Why steps stop (8 × 10):** 40–56% end at a leaf of the tree; the rest miss with 3–5 children
  offered. 5 × 16: 53–74% leaf stops; 12 × 10: 35–47%.
- **Steps that accept nothing** follow the workload, not the shape: 2–4% (Alpaca, GSM8K) to 9–10%
  (QA).
- Outputs: `results/figures/within_response_accepted.csv`, `results/figures/steps_qa.html` and
  `steps_humaneval.html` (responses shaded by accepted length).

**dflash on vLLM 0.34.0: smoke test passed (job 12687365, H200, 29 Nov 2026).**
Three fixes were needed. They are in a local checkout of `origin/dflash` only, not yet pushed:
- `chtc/job_vllm.sub`: `docker_override_entrypoint = true`. CHTC runs the image with Docker, whose
  entrypoint `vllm serve` otherwise takes the job script as an argument.
- `specdec_vllm/timing_plugin.py`: vLLM 0.34 has a new model runner (`vllm/v1/worker/gpu/`), so
  every old hook name was missing. New hooks: the speculators' `propose`
  (`TargetDependentARSpeculator`, `DFlashSpeculator`), the target CUDA-graph manager's
  `run_fullgraph` / `run_pw_graph` (not counted inside a draft call), `RejectionSampler.__call__`
  and `GPUModelRunner.execute_model`.
- The same plugin then crashed EAGLE-3 and DFlash during start-up graph capture
  (`cudaErrorStreamCaptureUnsupported`): its background thread queried CUDA events while another
  thread was capturing. It now times nothing before the first real request and during dummy runs,
  and pauses around vLLM's capture methods. Tests: 19 pass. `chtc/job_vllm.sh` also installs
  matplotlib for the plots.

Smoke results (5 questions, 256 new tokens, T = 0):

| Method | HumanEval bs 1 | HumanEval bs 4 | MT-Bench bs 1 | MT-Bench bs 4 |
| --- | --- | --- | --- | --- |
| Plain decoding (tok/s) | 199.7 | 772.3 | 199.3 | 774.4 |
| EAGLE-3 k = 5 (speedup, τ) | 3.21×, 4.21 | 2.90×, 4.07 | 2.66×, 3.46 | 2.60×, 3.45 |
| DFlash k = 9 (speedup, τ) | 4.52×, 5.86 | 4.30×, 6.18 | 2.44×, 3.06 | 2.46×, 3.15 |

- Draft time per step: EAGLE-3 k = 5 1.27 ms, DFlash k = 9 1.05 ms; target verify 4.7 ms. DFlash
  drafts 9 tokens in less time than EAGLE-3 drafts 5, as the paper claims.
- DFlash wins on code and loses on dialogue: on MT-Bench τ is 3.06 at k = 9 against EAGLE-3's
  3.46 at k = 5 (per-draft acceptance 0.23 vs 0.49; not directly comparable across k). Five
  questions only; E1 settles it.
- E0 criteria: servers start, `draft` and `target_forward` fire, τ from Prometheus equals τ from
  per-request metrics. **Losslessness fails the planned ≥ 90%:** 40–60% of turns are identical to
  plain decoding. Plain decoding itself matches only 60% between batch 1 and batch 4, and the first
  differences fall on the same tokens across methods (HumanEval q3 at token 61, MT-Bench q81 at 63,
  q84 at 100): bf16 near-ties in the target, not a speculative-decoding error. The criterion was
  too strict for bf16 vLLM; report it as a caveat.

**E1 matched-k sweep: done (job 12689566, 1.5 h on one H200; overhead check job 12689567).**
Results and write-up are in the dflash checkout only: `vllm-bench/results/vllm_e1_h200/`,
`vllm_overhead_h200/`, `vllm_smoke/` and `vllm-bench/results/README.md`. Also new there:
`configs/overhead_no_timing.yaml`. The raw timing files are 347 MB of the 391 MB in E1; leave
them out of git (or compress them) when this lands on `main`.

| Workload | Best EAGLE-3 (k, speedup) | Best DFlash (k, speedup) | DFlash / EAGLE-3 |
| --- | --- | --- | --- |
| HumanEval | 9, 3.50× | 9, 3.93× | 1.12 |
| GSM8K | 7, 2.89× | 9, 3.18× | 1.10 |
| MT-Bench | 7, 2.93× | 9, 3.09× | 1.05 |
| Alpaca | 7, 3.02× | 9, 2.93× | 0.97 |
| Sum | 5, 2.47× | 9, 2.73× | 1.11 |
| QA | 7, 2.54× | 9, 2.68× | 1.05 |

- DFlash's gain is all drafting cost: EAGLE-3 drafts in 0.30 ms + 0.245 ms per extra token, DFlash
  in about 1.06 ms at every k (they cross at k ≈ 4). Verification is 4.65–4.73 ms for both.
- DFlash does not accept more: at equal k its τ is equal or 4–19% lower than EAGLE-3's.
- The best k barely moves with the workload (DFlash always 9, EAGLE-3 5–9 and flat near the peak),
  the same pattern as the tree experiments.
- Plugin overhead 0.2–0.5% where outputs match between runs.
- Plain decoding in vLLM bf16 is not reproducible token for token (4–5 of 20 turns identical
  between two identical runs), so the E0 losslessness criterion cannot be met; caveat, not a bug.

**E2 batch curve: done (job 12691238, H200; 180 runs, no errors).** On `origin/dflash` with the
smoke, E1 and overhead results (`vllm-bench/results/`, write-up in its `README.md`; raw timing files
are git-ignored, E2's per-turn outputs gzipped). `scripts/plot.py` now draws every k of each method
when the two methods share no k.
- Mean over benchmarks, speedup at batch 1 / 8 / 16 / 32: EAGLE-3 k3 2.49 / 2.31 / 2.18 / 1.88,
  EAGLE-3 k7 2.84 / 2.60 / 2.31 / 1.74, DFlash k5 2.78 / 2.53 / 2.32 / 1.80, DFlash k9 3.07 / 2.74 /
  2.28 / 1.56.
- DFlash k9 wins at batch 1–8 on five workloads (Alpaca: EAGLE-3 k7); EAGLE-3 k3 wins at batch 32
  on four (HumanEval: DFlash k5).
- τ does not move with batch size; verification of 10 tokens goes 4.74 → 8.45 ms (plain forward
  4.64 → 5.34), DFlash's draft 1.05 → 1.78 ms, EAGLE-3 k7's 1.77 → 2.11 ms. Time outside draft and
  verify grows to 2.9–5.0 ms per step at batch 32.
- Not merged into `main` yet (the user's call).

**Reviewer ideas, final analyses (2 Dec 2026; no GPU; `specdec-bench/results/README.md`, section
"Would a finer-grained choice of tree help?"):**
- Idea 3, sub-types: `scripts/analyze_subtypes.py` (+ `embed_questions.py`, all-MiniLM-L6-v2
  k-means; needs the EAGLE question files, `eagle/data/<bench>/question.jsonl`). Sub-types and
  clusters differ in τ but not in best tree; held out, one tree per group gains about 1% on
  MT-Bench (beats random groups, p < 0.01) and nothing elsewhere; QA's groups are no better than
  random and lose up to 3.4% held out. `figures/subtypes.{csv,png}`.
- Idea 2, variable depth: `scripts/analyze_variable_depth.py` replays the 12 × 10 step logs. A
  clairvoyant per-step depth is 18–23% faster than the best logged fixed tree; depth from the
  previous step or the position in the response gains −1.9% to +2.8% held out. The replay is
  biased towards deep trees (τ 5–16% low at 9 drafts), stated in the README.
  `figures/variable_depth.{csv,png}`.
- Idea 1, visualisation: `scripts/plot_steps.py` writes `figures/steps_examples.png` (one
  HumanEval and one MT-Bench response shaded by accepted length), the print version of the HTML.
- `analyze_per_question.py` now exposes `cost_matrix()`; its output is unchanged.

**Dataset statistics** for the report's Data section: `scripts/dataset_stats.py` writes
`results/figures/dataset_stats.csv` (prompt and answer lengths per workload). The longest Sum
prompt is 1,557 tokens, so prompt plus answer can pass the 2,048 positions SGLang's drafter
declares (the open Path A caveat).

**Poster (2 Dec 2026):** `poster/poster.html` (40 × 30 in landscape) and `poster/poster.pdf`, printed
with headless Chrome (command at the top of the HTML). Its charts are poster-size redraws
(`scripts/poster_figures.py`, plus `plot_steps.py --font-size 18 --no-key --tight`) in
`results/figures/poster/`; the DFlash chart reads `vllm-bench/results` from the `dflash` branch (pass
`VLLM_RESULTS`). An editable copy is a private Claude Design canvas in the user's account (ask for
the link). New report figures: `cost_model_h200.png` (`plot_cost_model.py`) and `batch_curve_h200.png`
(`plot_batch_curve.py`). `scripts/make_figures.sh` regenerates every figure as PNG + PDF + SVG
(`figsave.py`); the existing PNGs were checked pixel-identical after the change.

## 8. Open items and ideas

- **Deadline: 7 Dec 2026.** CS 769 needs an 8-page report and a final poster before then. The
  report starts once the dflash comparison and the reviewer ideas are addressed. The root
  `README.md` is the short academic summary to build both from.
- **Report rubric (25 pts; ACL template, written directly in Overleaf, 8 pages plus appendix):**
  abstract 2, public code repository 1, research questions 2 (fewer than three), related work 2,
  data 4 (basic statistics), approach 5, results 8 (progress since the midterm, careful treatment
  of the midterm feedback, sound claims; negative results are fine with analysis), conclusion 1.
  Penalties: −1 without a contributions section (including AI use), −1 if the PDF fails
  aclpubcheck, −5 without an edit-access Overleaf link showing version history.
- **Not done yet:**
  - a `results/README.md` section for the template sweep;
  - the EAGLE-1 drafter and PRISM;
  - T > 0 (sampling);
  - other model sizes;
  - checking whether Sum prompts exceed 2,048 tokens in Path A.
- **Framing for the final report:** workload barely changes the best tree at batch 1, even per
  question; a two-number cost model explains why; batch size is what changes the answer (Path A).
  The `dflash` study fits as "what happens when depth is nearly free": DFlash drafts its whole
  block in one pass, wins by 5–12% at batch 1 through drafting cost alone, and loses that edge at
  batch 16–32 like the deep trees do. The reviewer ideas close as: per question, per sub-type and
  per step, the room exists only for a clairvoyant selector.
- **Direction ideas (most promising first):**
  1. extend the cost model to batch size (verification cost grows with batch), so it predicts the
     best shape under load;
  2. a drafter-side hook for the rank of the missed token, for a Sequoia-style optimal tree (the
     per-step bound from the step logs is done: `analyze_variable_depth.py`);
  3. a bandit shape picker, evaluated offline by replaying the per-question logs (the per-question
     bound above caps what it can gain);
  4. load- or batch-size-adaptive trees in SGLang;
  5. checks under T > 0, EAGLE-1 or a 70B target.
- **Literature to check before claiming novelty:** Sequoia, SpecDec++, batch-level draft-token
  selection work (possibly called "TETRIS").
