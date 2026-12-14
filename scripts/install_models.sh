#!/usr/bin/env bash
# Install the three GOOD AM model files into engine/artifacts/ and check their SHA-256.
#   scripts/install_models.sh             # from models/ in this clone (the files are in git)
#   scripts/install_models.sh /some/dir   # from another directory
# A file is looked for at <dir>/<path from models/MODELS.json> and then at <dir>/<file name>.
# A file whose SHA-256 differs from models/MODELS.json is REFUSED (not copied); exit code 1.
# Safe to run again: an installed file whose SHA-256 already matches is left as it is; any other
# installed file is replaced by a fresh, writable copy (the mode of a read-only source is not copied).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:-$HERE/models}"
PY="$HERE/.venv/bin/python"; [ -x "$PY" ] || PY=python3
"$PY" - "$HERE" "$SRC" <<'PYEOF'
import hashlib, json, shutil, sys
from pathlib import Path
here, src = Path(sys.argv[1]), Path(sys.argv[2])
bad = 0
for m in json.loads((here / "models" / "MODELS.json").read_text())["required"]:
    rel = Path(m["path"])
    cands = [src / rel, src / Path(*rel.parts[1:]), src / rel.name]
    f = next((c for c in cands if c.is_file()), None)
    if f is None:
        print(f"MISSING  {m['name']}: none of {[str(c) for c in cands]}"); bad += 1; continue
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    if digest != m["sha256"]:
        print(f"REFUSED  {f}: sha256 {digest} != published {m['sha256']}"); bad += 1; continue
    dst = here / "engine" / m["path"]
    if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest() == m["sha256"]:
        print(f"OK       {m['name']}: already installed at {dst}"); continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copyfile(f, dst)
    print(f"OK       {m['name']} -> {dst}")
sys.exit(1 if bad else 0)
PYEOF
