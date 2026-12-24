#!/usr/bin/env bash
# Check run, then the full list in the background if the check gives the known score.
# usage: KM_GPUS=1 bash ksplit/server/auto.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(cd "$here/../../.." && pwd); cd "$work"
if pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then echo "a run is already going: bash repo/ksplit/server/status.sh"; exit 1; fi
count() { { find "$1" -name '*.pt' 2>/dev/null || true; } | wc -l; }
n=$(count sources/kmerge-ksplit-i-c)
[ "$n" -eq 48 ] || { echo "Qwen adapters: $n of 48. Copy them again first."; exit 1; }
l=$(count sources/kmerge-ksplit-i-l)
list=qwen; [ "$l" -ne 36 ] || list=all
echo "adapters complete (Qwen 48, Llama $l). Check run on GPU ${KM_GPUS:-0}, please wait ..."
start=$(date +%s)
bash "$here/run.sh" check > check.log 2>&1 || { tail -30 check.log; echo "CHECK FAILED: send the lines above"; exit 1; }
mean=$(env/bin/python - <<'EOF'
import glob
import pandas as pd
d = pd.concat(pd.read_csv(f) for f in glob.glob("results/parts/check_s0/**/control_results.csv", recursive=True))
d = d[(d.method == "o_o") & (d.r_slot == 4) & (d.order == "random")]
print(round(100 * d.nscore.mean(), 2) if len(d) == 12 else "nan")
EOF
)
echo "check took $(( ($(date +%s) - start) / 60 )) min, mean $mean (Kaggle: 94.33)"
if ! awk -v m="$mean" -v a="${KM_LOW:-93.3}" -v b="${KM_HIGH:-95.3}" 'BEGIN { exit !(m + 0 >= a && m + 0 <= b) }'; then
  tail -15 check.log; echo "CHECK IS OFF: the full run was not started. Send the lines above."; exit 1
fi
setsid nohup bash "$here/run.sh" $list > run.log 2>&1 < /dev/null &
sleep "${KM_WAIT:-45}"
if ! pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null && ! grep -q "all groups done" run.log; then tail -20 run.log; echo "FULL RUN DID NOT START: send the lines above"; exit 1; fi
echo "CHECK PASSED. FULL RUN STARTED ($list). You can close this window."
