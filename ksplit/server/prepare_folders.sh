#!/usr/bin/env bash
# Makes the folders the adapters are copied into. usage: bash ksplit/server/prepare_folders.sh
set -euo pipefail
work=$(dirname "$(cd "$(dirname "$0")/../.." && pwd)")
for run in kmerge-ksplit-i-c kmerge-ksplit-i-l; do mkdir -p "$work/sources/$run/kmerge_real/adapters" "$work/sources/$run/kmerge_real/data"; done
echo "$work/sources is ready"; df -h "$work" | tail -1
