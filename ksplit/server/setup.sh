#!/usr/bin/env bash
# One-time setup on a Linux GPU server. Everything stays inside the folder that holds this repository.
# usage: bash ksplit/server/setup.sh
# The CUDA 12.6 build of torch also runs on 525-series drivers; set TORCH_INDEX for another build.
# To save space, BASE_PY=/path/to/python reuses the torch of an existing environment. That environment is only read:
# everything new goes into the env folder here.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd); work=$(dirname "$repo")
export PIP_NO_CACHE_DIR=1 TMPDIR=$work/tmp
free=$(df -BG --output=avail "$work" | tail -1 | tr -dc 0-9)
echo "free space here: ${free} GB"
need=25; [ -z "${BASE_PY:-}" ] || need=9
[ "$free" -ge $need ] || { echo "at least $need GB are needed; nothing was installed"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv
mkdir -p "$work/tmp" "$work/sources"
[ -d "$work/env" ] || "${BASE_PY:-python3}" -m venv ${BASE_PY:+--system-site-packages} "$work/env" || { echo "python3-venv is missing: use  conda create -p $work/env python=3.12  and run this again"; exit 1; }
"$work/env/bin/python" -m pip install -q --upgrade pip
[ -n "${BASE_PY:-}" ] || "$work/env/bin/python" -m pip install -q torch --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
"$work/env/bin/python" -m pip install -q transformers==5.20.* peft==0.21.* accelerate sentencepiece sacremoses pandas pyarrow scipy matplotlib tqdm
"$work/env/bin/python" - <<'EOF'
import peft, torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__, "| GPU", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch does not see the GPU: send the driver version shown above"
EOF
echo "setup done"
