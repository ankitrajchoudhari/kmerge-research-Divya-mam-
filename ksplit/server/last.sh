#!/usr/bin/env bash
# One command for a whole list: starts it, says how far it is, and packs results_<list>.zip at the end (KM_LIST, default last).
# A group that stops early is started again by itself, one at a time. usage: KM_GPUS=1 KM_LIST=unequal bash ksplit/server/last.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(cd "$here/../../.." && pwd); cd "$work"
export KM_GPUS=${KM_GPUS:-1} LIST=${KM_LIST:-last}
left() { env/bin/python - <<'PY'
import json, os
print(*[g["name"] for g in json.load(open(f"repo/ksplit/tools/controls_jobs/server_{os.environ['LIST']}.json")) if not os.path.exists(f"results/parts/{g['name']}/finished")])
PY
}
total() { grep -c '"name"' "repo/ksplit/tools/controls_jobs/server_$LIST.json"; }
pack() { env/bin/python - <<'PY'
import json, os, zipfile
from pathlib import Path
root, name = Path("results/parts"), os.environ["LIST"]
with zipfile.ZipFile(f"results_{name}.part", "w", zipfile.ZIP_DEFLATED) as z:
    for g in json.load(open(f"repo/ksplit/tools/controls_jobs/server_{os.environ['LIST']}.json")):
        for f in sorted((root / g["name"]).rglob("*")):
            if f.is_file() and f.suffix not in (".pt", ".safetensors") and "/data/" not in f.as_posix() and (name != "last" or not f.name.startswith("predictions")):
                z.write(f, f.relative_to(root.parent))
Path(f"results_{name}.part").replace(f"results_{name}.zip")
PY
}
if [ "${1:-}" = go ]; then
  for n in 2 1 1; do
    [ -n "$(left)" ] || break
    bash "$here/run.sh" "$LIST" "$n" || true
    sleep "${KM_PAUSE:-60}"
  done
  pack; [ -z "$(left)" ] && echo "LAST RUN COMPLETE" || echo "LAST RUN ENDED, MISSING: $(left)"
  exit 0
fi
if pgrep -u "$(id -u)" -f "$here/last.sh go" > /dev/null || pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then
  echo "STILL RUNNING. Groups not finished: $(left | wc -w) of $(total). Come back later and run the same line."; exit 0
fi
[ -n "$(left)" ] || { pack; echo "ALL RUNS FINISHED. results_$LIST.zip is ready."; exit 0; }
free=$(df -BG --output=avail "$work" | tail -1 | tr -dc 0-9)
[ "$free" -ge 20 ] || { echo "STOP: only $free GB free, 20 GB needed"; exit 1; }
setsid nohup bash "$here/last.sh" go >> run_$LIST.log 2>&1 < /dev/null &
sleep "${KM_WAIT:-60}"
if ! pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then tail -15 run_$LIST.log; echo "LAST RUN DID NOT START: send the lines above"; exit 1; fi
echo "LAST RUN STARTED: $(total) groups. You can close this window."
