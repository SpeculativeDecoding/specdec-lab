#!/usr/bin/env bash
# Package specdec-bench + vllm-bench, upload, and submit job_vllm.sub. Extra KEY=VALUE arguments go
# to condor_submit, e.g.  bash chtc/upload_and_submit.sh CONFIG=configs/smoke.yaml RUN=vllm_smoke
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
[ -f "$HERE/.env" ] || { echo "Create vllm-bench/chtc/.env with CHTC_USER and HF_TOKEN first." >&2; exit 1; }
set -a; source "$HERE/.env"; set +a
: "${CHTC_USER:?Set CHTC_USER in chtc/.env}"
REMOTE="${CHTC_USER}@${CHTC_HOST:-ap2001.chtc.wisc.edu}"
STAGE=$(mktemp -d); ARCHIVE="$STAGE/specdec-lab.tar.gz"
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/specdec-lab"
cp -a "$REPO/specdec-bench" "$REPO/vllm-bench" "$STAGE/specdec-lab/"
rm -rf "$STAGE"/specdec-lab/*/{results,third_party,.venv-*,chtc/.env,chtc/logs} \
       "$STAGE"/specdec-lab/specdec-bench/.git
tar -czf "$ARCHIVE" -C "$STAGE" specdec-lab
ssh "$REMOTE" "mkdir -p ~/vllm-bench/chtc/logs"
scp "$ARCHIVE" "$REMOTE:~/vllm-bench/chtc/specdec-lab.tar.gz"
rsync -av --exclude='.env' --exclude='logs/' "$HERE/" "$REMOTE:~/vllm-bench/chtc/"
scp "$HERE/.env" "$REMOTE:~/vllm-bench/chtc/.env"
ssh -t "$REMOTE" "cd ~/vllm-bench/chtc && trap 'rm -f .env specdec-lab.tar.gz' EXIT && condor_submit -spool $* job_vllm.sub"
