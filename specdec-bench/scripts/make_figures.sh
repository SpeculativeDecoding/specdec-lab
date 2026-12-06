#!/usr/bin/env bash
# Regenerate every figure in results/figures/ (PNG, plus PDF and SVG copies) from committed results.
# Run from specdec-bench/. The sub-type figure needs the EAGLE question files:
#   EAGLE_DATA=path/to/EAGLE/eagle/data VLLM_RESULTS=path/to/vllm-bench/results bash scripts/make_figures.sh
set -euo pipefail
cd "$(dirname "$0")/.."
F=results/figures
PB="results/template_sweep_humaneval_h200 results/template_sweep_gsm8k_h200 results/template_sweep_qa_h200 \
    results/template_sweep_sum_h200 results/depth_grid_humaneval_gsm8k_mt_bench_h200 \
    results/width_grid_humaneval_gsm8k_mt_bench_h200"

# Path B (EAGLE code base, batch 1)
python3 scripts/plot_depth_tau_speed.py results/depth_grid_humaneval_gsm8k_mt_bench_h200 \
    --bench humaneval --out $F/depth_tau_vs_speed_humaneval_h200.png
python3 scripts/plot_dxw80.py results/dxw80_sweep_{humaneval,gsm8k,sum,qa}_h200 --out $F/dxw80_speed_h200.png
python3 scripts/plot_trees.py trees results/template_sweep_humaneval_h200 --bench humaneval \
    --configs eagle3_s9_k10_b60 tmpl_flat8_b10_eall eagle3_s5_k20_b60 eagle3_s17_k5_b60 --step 1 \
    --out $F/trees_humaneval_examples_h200.png
for set in "humaneval gsm8k:widths_dxw80_realised_humaneval_gsm8k_h200" \
           "humaneval gsm8k qa sum:widths_dxw80_realised_all_h200"; do
    benches=${set%%:*}; out=${set##*:}; folders=""
    for b in $benches; do folders="$folders results/template_sweep_${b}_h200"; done
    python3 scripts/plot_trees.py widths $folders --out $F/$out.png \
        --configs eagle3_s2_k80_b60 eagle3_s5_k20_b60 eagle3_s9_k10_b60 eagle3_s17_k5_b60 eagle3_s41_k2_b60
done
python3 scripts/plot_trees.py widths results/talon_depthcap_v2_{humaneval,gsm8k,qa,sum}_h200 \
    --configs eagle3_s9_k10_b60 adaptive_n60_mu0.03_k10 eagle3_s6_k16_b60 --out $F/widths_eagle_vs_talon_h200.png
python3 scripts/plot_eagle_widths.py $F/widths_eagle_vs_talon_h200.csv --benches humaneval,qa \
    --out $F/eagle3_widths_humaneval_qa_h200.png
python3 scripts/plot_cost_model.py $PB --out $F/cost_model_h200.png
python3 scripts/analyze_per_question.py $PB --out $F/per_question.csv --fig $F/per_question_gain.png
if [ -n "${EAGLE_DATA:-}" ]; then
    python3 scripts/analyze_subtypes.py $PB --data-dir "$EAGLE_DATA" --clusters $F/question_clusters.csv \
        --out $F/subtypes.csv --fig $F/subtypes.png
else
    echo "EAGLE_DATA not set: skipping subtypes.png"
fi
python3 scripts/analyze_variable_depth.py results/step_log_*_h200 --out $F/variable_depth.csv --fig $F/variable_depth.png
python3 scripts/plot_steps.py results/step_log_humaneval_h200 results/step_log_mt_bench_h200 \
    --config eagle3_s9_k10_b60 --show humaneval:23:0 mt_bench:84:0 --out $F/steps_examples.png

# Path A (SGLang, batch 1 to 32)
python3 scripts/plot_batch_curve.py results/sglang_h200 results/sglang_bscurve_humaneval_alpaca_h200 \
    --out $F/batch_curve_h200.png

# vLLM (DFlash vs EAGLE-3 chain): VLLM_RESULTS = the dflash branch's vllm-bench/results.
if [ -n "${VLLM_RESULTS:-}" ]; then
    python3 scripts/plot_dflash.py "$VLLM_RESULTS" --out $F/dflash_vllm_h200.png
else
    echo "VLLM_RESULTS not set: skipping dflash_vllm_h200.png"
fi

# Report (ACL, ../report/figures): the same data at printed size; reads the CSVs written above.
python3 scripts/report_figures.py --out ../report/figures

# Poster (40 x 30 in): the same data at printed size. VLLM_RESULTS = the dflash branch's vllm-bench/results.
python3 scripts/poster_figures.py ${VLLM_RESULTS:+--vllm-results "$VLLM_RESULTS"} --out $F/poster
