#!/usr/bin/env bash
# Smoke target of the reproduction package: regenerate the simulated data sets and check them bit for bit.
#   paper/tools/smoke_data.sh <new out dir> <python>
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?out dir}"; PY="${2:?python}"
[ -e "$OUT" ] && { echo "REFUSED: $OUT already exists (use a new directory)"; exit 2; }
echo "### host $(hostname) · $(lscpu | sed -n 's/^Model name:\s*//p') · $(date -Is)"
t0=$(date +%s)
"$HERE/data/regenerate_simulated.sh" "$OUT" "$PY" || { echo "REGENERATION FAILED"; exit 3; }
echo "### regeneration wall: $(( $(date +%s) - t0 )) s"
"$PY" "$HERE/checks/check_data.py" "$OUT"
