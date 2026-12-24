#!/usr/bin/env bash
# Downloads the trained adapters to the server and starts the check and the full run.
# usage: KM_GPUS=1 bash ksplit/server/fetch.sh LIST      LIST: file or address with lines  name <tab> bytes <tab> address
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=$(cd "$here/../../.." && pwd); cd "$work"; mkdir -p sources tmp
list=tmp/files.tsv; trap 'rm -f "$list"' EXIT
case $1 in http*) curl -fsSL "$1" -o "$list" || { echo "STOP: the file list could not be opened (the link may have expired)"; exit 1; };; *) cp "$1" "$list";; esac
total=$(wc -l < "$list"); need=$(awk -F'\t' '{s += $2} END {printf "%d", s / 1e9 + 15}' "$list")
free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
[ "$free" -ge "$need" ] || { echo "STOP: $free GB free, $need GB needed"; exit 1; }
one() {
  IFS=$'\t' read -r name bytes url <<< "$1"; out=sources/$name
  case $name in /*|*..*) echo "bad name"; return 1;; esac
  [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$bytes" ] && return 0
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 4 --retry-delay 3 "$url" -o "$out.part" && [ "$(stat -c %s "$out.part")" = "$bytes" ] && mv "$out.part" "$out"
}
export -f one
echo "downloading $total files ..."
tr '\n' '\0' < "$list" | xargs -0 -P 4 -I{} bash -c 'one "$1"' _ {} || true
ok=0; while IFS=$'\t' read -r name bytes _; do [ -f "sources/$name" ] && [ "$(stat -c %s "sources/$name")" = "$bytes" ] && ok=$((ok + 1)); done < "$list"
echo "$ok of $total files complete"
[ "$ok" -eq "$total" ] || { echo "STOP: run the same line again, finished files are kept"; exit 1; }
[ -n "${KM_ONLY_FETCH:-}" ] || bash "$here/auto.sh"
