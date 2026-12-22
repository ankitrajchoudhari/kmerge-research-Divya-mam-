#!/usr/bin/env bash
# One-time setup on a Linux GPU server. Everything stays inside the folder that holds this repository.
# usage: bash ksplit/server/setup.sh
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd); work=$(dirname "$repo")
export PIP_CACHE_DIR=$work/cache/pip TMPDIR=$work/tmp
mkdir -p "$work/tmp" "$work/sources" "$PIP_CACHE_DIR"
df -h "$work" | tail -1
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv
[ -d "$work/env" ] || python3 -m venv "$work/env" || { echo "python3-venv is missing: use  conda create -p $work/env python=3.12  and run this again"; exit 1; }
"$work/env/bin/python" -m pip install -q --upgrade pip
"$work/env/bin/python" -m pip install -q torch transformers==5.20.* peft==0.21.* accelerate sentencepiece sacremoses pandas pyarrow scipy matplotlib tqdm
"$work/env/bin/python" - <<'EOF'
import peft, torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__, "| GPU", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch does not see the GPU: send the driver version shown above"
EOF
echo "setup done"
