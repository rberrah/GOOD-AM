#!/usr/bin/env bash
# APOD (external benchmark, Table 1A). APOD has NO written redistribution licence: its files are not
# in this package. This script fetches them from APOD's own repository at the pinned commit, checks
# every file's SHA-256, prepares them with the article's apod_prepare.py (snapshot v1.6.8_59bed89c),
# and checks the prepared files' SHA-256 against the campaign's inputs.
#   paper/data/fetch_apod.sh <out dir> [python]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; OUT="${1:?out dir}"; PY="${2:-python3}"
URL=https://gitlab.inria.fr/compo/papers/APOD_paper.git; COMMIT=d7ca99bcdeefd36544b81d28fe0e4717172f3352
SRC="$OUT/APOD_paper"
[ -d "$SRC/.git" ] || git clone --quiet "$URL" "$SRC"
git -C "$SRC" checkout --quiet "$COMMIT"
"$PY" - "$HERE/data/EXPECTED_SHA256.json" "$SRC" "$OUT/prepared" "$HERE/snapshots/v1.6.8_59bed89c" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
exp, src, out, snap = json.load(open(sys.argv[1]))["fetched"], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = src / exp["apod_source"]["dir"]
bad = [n for n, s in exp["apod_source"]["files"].items() if h(d / n) != s]
if bad: sys.exit(f"REFUSED: APOD source files differ from the pinned ones: {bad}")
subprocess.run([sys.executable, str(snap / "scripts/pillar_b/apod_prepare.py"), "--apod", str(src), "--out", str(out)], check=True)
bad = [n for n, s in exp["apod_prepared"]["files"].items() if h(out / n) != s]
if bad: sys.exit(f"REFUSED: prepared files differ from the campaign inputs: {bad}")
print(f"OK: {len(exp['apod_prepared']['files'])} APOD inputs identical to the campaign's, in {out}")
PY
