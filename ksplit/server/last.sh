#!/usr/bin/env bash
# The last list. One command for everything: starts it, says how far it is, and packs results_last.zip at the end.
# A group that stops early is started again by itself, one at a time. usage: KM_GPUS=1 bash ksplit/server/last.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(cd "$here/../../.." && pwd); cd "$work"
export KM_GPUS=${KM_GPUS:-1}
left() { env/bin/python - <<'PY'
import json, os
print(*[g["name"] for g in json.load(open("repo/ksplit/tools/controls_jobs/server_last.json")) if not os.path.exists(f"results/parts/{g['name']}/finished")])
PY
}
pack() { env/bin/python - <<'PY'
import json, zipfile
from pathlib import Path
root = Path("results/parts")
with zipfile.ZipFile("results_last.part", "w", zipfile.ZIP_DEFLATED) as z:
    for g in json.load(open("repo/ksplit/tools/controls_jobs/server_last.json")):
        for f in sorted((root / g["name"]).rglob("*")):
            if f.is_file() and f.suffix not in (".pt", ".safetensors") and "/data/" not in f.as_posix() and not f.name.startswith("predictions"):
                z.write(f, f.relative_to(root.parent))
Path("results_last.part").replace("results_last.zip")
PY
}
if [ "${1:-}" = go ]; then
  for n in 2 1 1; do
    [ -n "$(left)" ] || break
    bash "$here/run.sh" last "$n" || true
    sleep "${KM_PAUSE:-60}"
  done
  pack; [ -z "$(left)" ] && echo "LAST RUN COMPLETE" || echo "LAST RUN ENDED, MISSING: $(left)"
  exit 0
fi
if pgrep -u "$(id -u)" -f "$here/last.sh go" > /dev/null || pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then
  echo "STILL RUNNING. Groups not finished: $(left | wc -w) of 15. Come back later and run the same line."; exit 0
fi
[ -n "$(left)" ] || { pack; echo "ALL RUNS FINISHED. results_last.zip is ready."; exit 0; }
free=$(df -BG --output=avail "$work" | tail -1 | tr -dc 0-9)
[ "$free" -ge 20 ] || { echo "STOP: only $free GB free, 20 GB needed"; exit 1; }
setsid nohup bash "$here/last.sh" go >> run_last.log 2>&1 < /dev/null &
sleep "${KM_WAIT:-60}"
if ! pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then tail -15 run_last.log; echo "LAST RUN DID NOT START: send the lines above"; exit 1; fi
echo "LAST RUN STARTED: 15 groups. You can close this window."
