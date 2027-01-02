#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LC_ALL=C LANG=C PYTHONUNBUFFERED=1 PYTHONUTF8=1
export SC_HOME=/marimo/marco
export PATH="$SC_HOME/bin:$PATH"
export RCLONE_CONFIG=/marimo/secrets/rclone.conf
[[ ${2:-} == spair && ( ${3:-} == e0-e4-01 || ${3:-} == fields-paired-02 || ${3:-} == anchor-quality-01 || ${3:-} == anchor-repair-01 ) ]] || { echo 'Expected all|tail spair anchor-repair-01 (old runs require their pinned commit)'; exit 2; }
export SC_RUN_ID="$3"
if [[ "$1" == all || "$1" == tail ]]; then
    exec python3 tools/launch.py "$@"
fi
[[ "$1" == worker ]] || exit 2
trap 'echo "Worker failed on line $LINENO. Inspect the error above. Paste the same block to retry." >&2' ERR
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" XFORMERS_DISABLED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
echo "MARCO SPair $3 | $(git rev-parse HEAD)"
python3 tools/bootstrap.py
python3 -m tools.storage restore
if [[ -f "$SC_HOME/runs/spair/$3/DONE.json" ]]; then
    echo "Already verified. Results: kltnbackup:KLTNRUNS/marco/runs/spair/$3/summary.json"
    exit 0
fi
python3 -c 'import torch, torchvision; assert torch.cuda.is_available(), "GPU required"; print("GPU",torch.cuda.get_device_name(),torch.__version__,torchvision.__version__)'
pkg="$PWD/.venv-molab"
if [[ ! -f "$pkg/ready" ]]; then
    echo 'Installing dependencies. Keeping system CUDA torch and torchvision.'
    python3 -m venv --system-site-packages --without-pip "$pkg" || uv venv --system-site-packages --python "$(command -v python3)" "$pkg"
    if python3 -m pip --version >/dev/null 2>&1; then
        python3 -m pip --python "$pkg/bin/python" install --disable-pip-version-check --no-cache-dir -q --ignore-installed --no-deps -r tools/requirements.txt
    else
        uv pip install --python "$pkg/bin/python" --no-deps -r tools/requirements.txt
    fi
    "$pkg/bin/python" -c 'import torch, torchvision, scipy, timm, torch_kmeans, einops, omegaconf, tools.run_audit; assert torch.cuda.is_available()'
    touch "$pkg/ready"
fi
"$pkg/bin/python" -m tools.storage prepare
if [[ "$3" == anchor-quality-01 || "$3" == anchor-repair-01 ]]; then
    "$pkg/bin/python" -m tools.train_quality
elif [[ "$3" == fields-paired-02 ]]; then
    "$pkg/bin/python" -m tools.train_fields
else
    "$pkg/bin/python" -m tools.run_audit
fi
echo 'Completed and verified on Google Drive.'
