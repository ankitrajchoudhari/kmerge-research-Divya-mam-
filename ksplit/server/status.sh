#!/usr/bin/env bash
# Shows how far the full run is. usage: bash ksplit/server/status.sh
work=$(cd "$(dirname "$0")/../../.." && pwd); cd "$work" || exit 1
[ -d results/parts ] || { echo "nothing has run yet"; exit; }
if pgrep -u "$(id -u)" -f "$work/bench.py" > /dev/null; then echo "RUNNING"; else echo "NOT RUNNING"; fi
total=$(grep -c '"name"' repo/ksplit/tools/controls_jobs/server$( [ -d results/parts/llama_s0 ] || echo _qwen ).json)
echo "finished groups: $(ls results/parts/*/finished 2>/dev/null | grep -vc check_) of $total"
grep -hE "mean .* worst" results/parts/*/log.txt | grep -v "o_o .*r=4 " | tail -12
echo "problems: $(grep -hE 'FAILED|not started|Traceback' results/parts/*/log.txt | sort -u | head -5)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; df -h "$work" | tail -1
