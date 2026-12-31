#!/usr/bin/env bash
# usage: bash ksplit/server/run.sh check|qwen|all|more|last|unequal|colors|tables|llama_day|v063 [processes on the GPU]
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd); work=$(dirname "$repo")
case ${1:-} in check) list=server_check;; qwen) list=server_qwen;; all) list=server;; more) list=server_more;; last) list=server_last;; unequal) list=server_unequal;; colors) list=server_colors;; tables) list=server_tables;; llama_day) list=server_llama_day;; v063) list=server_v063;; *) echo "usage: run.sh check|qwen|all|more|last|unequal|colors|tables|llama_day|v063 [processes]"; exit 1;; esac
export HF_HOME=$work/cache/hf TMPDIR=$work/tmp KM_WORK=$work/results KM_SOURCES=$work/sources_clean
export KM_GPUS=${KM_GPUS:-0} KM_PER_GPU=${2:-1} KM_DTYPE=fp16 PYTHONUNBUFFERED=1
free=$(df -BG --output=avail "$work" | tail -1 | tr -dc 0-9)
[ "$free" -ge 4 ] || { echo "only ${free} GB free on this disk; not starting"; exit 1; }
mkdir -p "$KM_WORK" "$KM_SOURCES" "$TMPDIR"
used=$(nvidia-smi -i "$KM_GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt 3000 ] && [ -z "${KM_FORCE:-}" ]; then echo "GPU $KM_GPUS is in use ($used MB). Wait until it is free."; exit 1; fi
# only the trained adapters and the task data are taken over: every score is computed again on this GPU
for src in $("$work/env/bin/python" -c "import json;print(*sorted({g['input'] for g in json.load(open('$repo/ksplit/tools/controls_jobs/$list.json'))}))"); do
  found=$(find "$work/sources/$src" -type d -name kmerge_real 2>/dev/null | head -1)
  [ -n "$found" ] || { echo "missing: copy the output of $src to $work/sources/$src"; exit 1; }
  mkdir -p "$KM_SOURCES/$src/kmerge_real"
  for d in adapters data; do [ -e "$KM_SOURCES/$src/kmerge_real/$d" ] || ln -s "$found/$d" "$KM_SOURCES/$src/kmerge_real/$d"; done
done
"$work/env/bin/python" - "$repo/ksplit/notebooks/kmerge_ksplit.ipynb" "$work/bench.py" <<'EOF'
import json, sys
cells = ["".join(c["source"]).rstrip() for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"]
open(sys.argv[2], "w").write("\n\n\n".join(cells[:-1]) + "\n")
EOF
cd "$work"
exec "$work/env/bin/python" "$repo/ksplit/tools/run_controls.py" "$work/bench.py" "$repo/ksplit/tools/controls_jobs/$list.json" 1000
