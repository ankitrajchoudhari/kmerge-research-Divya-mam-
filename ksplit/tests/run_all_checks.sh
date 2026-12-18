#!/usr/bin/env bash
# CPU checks of the cleaned notebook against the notebook that produced the paper's runs.
# usage: run_all_checks.sh ORIGINAL_CELLS CLEANED_NOTEBOOK WORK_DIR
set -euo pipefail
original=$1; cleaned=$2; work=$3
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python}
mkdir -p "$work"
[ -d "$work/tiny-qwen" ] || $py "$here/make_tiny_model.py" "$work/tiny-qwen"

echo "== 1. slot-level comparison (every slot type, ranks 32/8/4, slots of 1-12 tasks)"
$py "$here/compare_slots.py" "$original" "$cleaned" "$work/tiny-qwen" "$work/slots" | tail -3

echo "== 2. original notebook, all cells, CPU test mode"
$py "$here/run_cells.py" "$original" "$work/original" "$work/tiny-qwen" > "$work/original.log" 2>&1
echo "== 3. cleaned notebook, all cells, same adapters"
mkdir -p "$work/cleaned"
cp -r "$work/original/adapters" "$work/original/data" "$work/cleaned/"
$py "$here/run_cells.py" "$cleaned" "$work/cleaned" "$work/tiny-qwen" > "$work/cleaned.log" 2>&1
run=$(basename "$(dirname "$(ls "$work"/original/*/stream_results.csv)")")
$py "$here/compare_runs.py" "$work/original/$run" "$work/cleaned/$run"

echo "== 4. training is reproducible: cleaned notebook trains the adapters twice from scratch"
for k in 1 2; do
  $py "$here/run_cells.py" "$cleaned" "$work/fresh$k" "$work/tiny-qwen" 6 > "$work/fresh$k.log" 2>&1
done
$py - "$work/fresh1/adapters" "$work/fresh2/adapters" <<'EOF'
import sys, glob, os, torch
a, b = sys.argv[1:3]
files = sorted(glob.glob(os.path.join(a, "*", "*.pt")))
worst = 0.0
for f in files:
    x, y = torch.load(f), torch.load(f.replace(a, b))
    worst = max(worst, max(float((x[k] - y[k]).abs().max()) for k in x))
print(f"adapters compared: {len(files)} | largest absolute difference: {worst:.3e}")
sys.exit(1 if worst > 0 or not files else 0)
EOF
echo "all checks passed"
