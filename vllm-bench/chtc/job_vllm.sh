#!/usr/bin/env bash
# vLLM on CHTC: run scripts/run_sweep.py inside the official vLLM container.
# Arguments (set in job_vllm.sub): config file, comma-separated benchmarks, results folder name.
set -euo pipefail

source .env
: "${HF_TOKEN:?Set HF_TOKEN in .env with access to Llama-3.1-8B-Instruct}"

CONFIG=${1:-configs/smoke.yaml}
BENCHES=${2:-}
RUN=${3:-vllm_smoke}
EAGLE_COMMIT=cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b   # same pin as specdec-bench (question files)

SCRATCH=${_CONDOR_SCRATCH_DIR:-$PWD}
SUBMIT_DIR=$PWD
OUTPUT_DIR="$SUBMIT_DIR/results/$RUN"
export HOME="$SCRATCH/home" HF_HOME="$SCRATCH/huggingface" HF_TOKEN
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HOME" "$HF_HOME" "$SCRATCH/work" "$OUTPUT_DIR"

( while true; do printf '[heartbeat] %s alive\n' "$(date -u '+%FT%TZ')"; sleep 300; done ) &
HEARTBEAT_PID=$!
finish_job() {
	local status=$?
	trap - EXIT
	kill "$HEARTBEAT_PID" 2>/dev/null || true
	local src="$SCRATCH/work/specdec-lab/vllm-bench/results/$RUN"
	[ -d "$src" ] && cp -a "$src/." "$OUTPUT_DIR/" || echo "WARNING: no results to copy" >&2
	exit "$status"
}
trap finish_job EXIT

cd "$SCRATCH/work"
cp "$SUBMIT_DIR/specdec-lab.tar.gz" . && tar -xzf specdec-lab.tar.gz && rm specdec-lab.tar.gz
cd specdec-lab/vllm-bench

echo "Fetching EAGLE question files @ $EAGLE_COMMIT"
mkdir -p third_party
python3 - "$EAGLE_COMMIT" <<'PY'
import io, sys, tarfile, urllib.request
c = sys.argv[1]
data = urllib.request.urlopen(f"https://github.com/SafeAILab/EAGLE/archive/{c}.tar.gz", timeout=300).read()
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    try:
        t.extractall("third_party", filter="data")
    except TypeError:
        t.extractall("third_party")
PY
mv "third_party/EAGLE-$EAGLE_COMMIT" third_party/EAGLE
DATA="$PWD/third_party/EAGLE/eagle/data"

python3 -c "import yaml" 2>/dev/null || python3 -m pip install -q --user pyyaml
python3 -c "import matplotlib" 2>/dev/null || python3 -m pip install -q --user matplotlib || echo "WARNING: no matplotlib, plots skipped" >&2

# Free port per job, optional bench override; every other setting comes from the config.
python3 - "$CONFIG" "$BENCHES" > "$SCRATCH/sweep.yaml" <<'PY'
import socket, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
if sys.argv[2]:
    cfg.setdefault("run", {})["benches"] = sys.argv[2].split(",")
s = socket.socket(); s.bind(("127.0.0.1", 0))
cfg.setdefault("server", {})["port"] = s.getsockname()[1]; s.close()
yaml.safe_dump(cfg, sys.stdout, sort_keys=False)
PY

echo "Downloading models"
python3 - "$SCRATCH/sweep.yaml" <<'PY'
import sys, yaml
from huggingface_hub import snapshot_download
sys.path.insert(0, ".")
from specdec_vllm.configs import expand_servers
servers = expand_servers(yaml.safe_load(open(sys.argv[1])))
repos = [servers[0].model] + sorted({s.method.draft for s in servers if s.method.is_spec})
for r in repos:
    print(r, "->", snapshot_download(r, ignore_patterns=["original/*", "*.pth"]), flush=True)
PY

# Register the timing plugin without pip: a dist-info with the vllm.general_plugins entry point,
# plus this folder, on PYTHONPATH. vLLM loads general plugins in every process it starts.
PLUGIN_DIR="$SCRATCH/pylib/specdec_vllm-0.1.0.dist-info"
mkdir -p "$PLUGIN_DIR"
printf 'Metadata-Version: 2.1\nName: specdec-vllm\nVersion: 0.1.0\n' > "$PLUGIN_DIR/METADATA"
printf '[vllm.general_plugins]\nspecdec_timing = specdec_vllm.timing_plugin:register\n' > "$PLUGIN_DIR/entry_points.txt"
export PYTHONPATH="$PWD:$PWD/../specdec-bench:$SCRATCH/pylib${PYTHONPATH:+:$PYTHONPATH}"
python3 -c "from importlib.metadata import entry_points as e; print('vllm plugins:', [x.value for x in e(group='vllm.general_plugins')])"

nvidia-smi
python3 -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
python3 scripts/run_sweep.py --config "$SCRATCH/sweep.yaml" --data-dir "$DATA" \
	--out-dir "results/$RUN" --skip-existing
python3 scripts/summarize.py "results/$RUN"
python3 scripts/plot.py "results/$RUN" || echo "WARNING: plotting failed" >&2
echo "done: results/$RUN"
