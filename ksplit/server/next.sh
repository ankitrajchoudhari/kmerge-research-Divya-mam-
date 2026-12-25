#!/usr/bin/env bash
# Run it when the full run is over: packs the results into results.zip and starts the second list in the background.
# The generated texts stay on the server. While a run is going it only says so. usage: KM_GPUS=1 bash ksplit/server/next.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(cd "$here/../../.." && pwd); cd "$work"
export KM_GPUS=${KM_GPUS:-1}
left() { env/bin/python - "repo/ksplit/tools/controls_jobs/$1.json" <<'PY'
import json, os, sys
print(*[g["name"] for g in json.load(open(sys.argv[1])) if not os.path.exists(f"results/parts/{g['name']}/finished")])
PY
}
if pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then
  echo "STILL RUNNING. Not finished yet: $(left server) $([ ! -d results/parts/rules4_s0 ] || left server_more)"; echo "Come back later and run the same line."; exit 0
fi
env/bin/python - <<'PY'
import re, zipfile
from pathlib import Path
root = Path("results/parts")
with zipfile.ZipFile("results.part", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix not in (".pt", ".safetensors") and not f.name.startswith("predictions"):
            z.write(f, f.relative_to(root.parent))
Path("results.part").replace("results.zip")
bad = [f"{p.parent.name}: {l[:150]}" for p in root.glob("*/log.txt") for l in p.read_text(errors="replace").splitlines()
       if re.search("FAILED|not started|Traceback|OutOfMemory", l)]
print(f"results.zip is ready, {Path('results.zip').stat().st_size / 1e6:.1f} MB. Problems: {len(bad)}")
print("\n".join(bad[:8]))
PY
first=$(left server); second=$(left server_more)
[ -z "$first" ] || { echo "STOP: the first run ended early. Missing: $first"; tail -5 run.log; exit 1; }
[ -n "$second" ] || { echo "ALL RUNS FINISHED. Nothing is left to run."; exit 0; }
setsid nohup bash "$here/run.sh" more "${KM_TWO:-2}" >> run_more.log 2>&1 < /dev/null &
sleep "${KM_WAIT:-45}"
if ! pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then tail -15 run_more.log; echo "SECOND RUN DID NOT START: send the lines above"; exit 1; fi
echo "FIRST RUN FINISHED. SECOND RUN STARTED. You can close this window."
