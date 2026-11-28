#!/usr/bin/env bash
# Path B (EAGLE repo, batch 1): rerun the main trees with --step-log, so every verification step
# records its accepted length and why it stopped (scripts/analyze_within_response.py reads it).
#
#   EAGLE_DATA=third_party/EAGLE/eagle/data BENCHES=qa bash scripts/run_step_log.sh [results/step_log]
#
# Per workload: EAGLE-3 8 x 10 with plain decoding, EAGLE-3 5 x 16, a deep tree (12 x 10) and
# TALON. Step logging reads the candidate paths on the CPU once per step, so compare these runs'
# speed with the unlogged runs before using it.
# A run that fails is reported and skipped. Safe to re-run: finished outputs are skipped.
set -euo pipefail
OUT=${1:-results/step_log}
DATA=${EAGLE_DATA:?set EAGLE_DATA to EAGLE/eagle/data}
TEMP=${TEMP:-0}
BENCHES=${BENCHES:-humaneval,gsm8k,mt_bench,alpaca,sum,qa}
MU=${MU:-0.03}
WARMUP=${WARMUP:-1}
FAILED=()

run() {  # bench, out-subdir, run_eagle.py tree arguments...
  local B=$1 SUB=$2; shift 2
  python scripts/run_eagle.py --data-dir "$DATA" --bench "$B" --temperature "$TEMP" \
      --max-new-tokens 1024 --warmup "$WARMUP" --skip-existing --step-log "$@" --out-dir "$OUT/$SUB" \
    || { echo "WARNING: $B $SUB failed, continuing" >&2; FAILED+=("$B/$SUB"); }
}

for B in ${BENCHES//,/ }; do
  run "$B" eagle3_s9_k10_b60 --with-ar --steps 9 --topk 10 --budget 60
  run "$B" eagle3_s6_k16_b60 --steps 6 --topk 16 --budget 60
  run "$B" eagle3_s13_k10_b60 --steps 13 --topk 10 --budget 60
  run "$B" "adaptive_n60_mu${MU}_k10" --adaptive --budget 60 --mu "$MU" --root-k 10
done

python scripts/summarize.py "$OUT" --out "$OUT/summary.csv"
echo "done: $OUT/summary.csv"
[ ${#FAILED[@]} -eq 0 ] || echo "failed runs: ${FAILED[*]}"
