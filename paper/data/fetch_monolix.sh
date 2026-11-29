#!/usr/bin/env bash
# Monolix demonstration data (theophylline, warfarin, tobramycin; Table 1B and Table 4). They come with
# Monolix and have NO written redistribution licence, so they are not in this package. Put YOUR copies,
# in the form the campaign read, in one directory, and this script checks each SHA-256:
#   theophylline.csv, warfarin.csv, tobramycin.csv, theophylline_monolix_demo.txt
# warfarin.csv is the Monolix 2024R1 warfarin_data.csv without the first of each duplicated concentration of
# subject 9 (4 rows); tobramycin.csv is the Monolix tutorial file without its TINF column
# (paper/README.md, Data). The demo theophylline (the Table 1 row, 12/120) is converted from the .txt here.
#   paper/data/fetch_monolix.sh <dir with your copies> <out dir> [python]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; IN="${1:?your copies}"; OUT="${2:?out}"; PY="${3:-python3}"
mkdir -p "$OUT"
"$PY" - "$HERE/data/EXPECTED_SHA256.json" "$IN" <<'PY'
import hashlib, json, sys
from pathlib import Path
exp, d = json.load(open(sys.argv[1]))["fetched"]["monolix_demos"]["files"], Path(sys.argv[2])
bad = [n for n, s in exp.items() if not (d / n).is_file() or hashlib.sha256((d / n).read_bytes()).hexdigest() != s]
if bad: sys.exit(f"REFUSED: missing or different from the campaign's inputs: {bad}")
print("OK: the four Monolix files are the campaign's")
PY
cp "$IN/theophylline.csv" "$IN/warfarin.csv" "$IN/tobramycin.csv" "$OUT/"
"$PY" "$HERE/data/convert_theophylline_demo.py" "$IN/theophylline_monolix_demo.txt" "$OUT/theophylline_demo.csv"
