#!/usr/bin/env bash
# GOOD AM installer: Python environment, Julia 1.10, the engine's Julia packages, model files.
#
#   ./install.sh                         # everything, in this directory, including the three
#                                        # model files from models/ (SHA-256 checked)
#   GOODAM_MODELS_DIR=/path ./install.sh # take the model files from /path instead of models/
#   ./install.sh --selftest              # also run the SAEM kernel's own test suite (~3 min)
#
# Optional environment:
#   GOODAM_JULIA=/path/to/julia   use this Julia 1.10 instead of finding or downloading one
#   JULIA_DEPOT_PATH=/path        where Julia packages go (default: ./.julia_depot, self-contained)
#   GOODAM_INSTALL_PREFIX="srun ..."  run the heavy Julia install steps through this prefix (SLURM
#                                 clusters: package precompilation must not run on a login node)
#   GOODAM_LAUNCH_PREFIX="srun ..."   recorded in goodam.env: every model run will be started
#                                 through this prefix (e.g. on a compute node)
# Research use only (clinical_use=false).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
SELFTEST=0; [ "${1:-}" = "--selftest" ] && SELFTEST=1
JULIA_VERSION=1.10.9
DEPOT="${JULIA_DEPOT_PATH:-$HERE/.julia_depot}"
PREFIX="${GOODAM_INSTALL_PREFIX:-}"
say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# ── 1. Python ────────────────────────────────────────────────────────────────────────────────
say "1/4 Python environment (.venv)"
PY=""
for c in "${GOODAM_PYTHON_BIN:-}" "$HERE/.venv/bin/python" python3.10 python3.11 python3.12 python3; do
  [ -n "$c" ] || continue
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)'; then
    PY=$(command -v "$c"); break
  fi
done
[ -n "$PY" ] || die "Python 3.10, 3.11 or 3.12 is required (set GOODAM_PYTHON_BIN to its path)."
echo "    using $PY ($("$PY" --version 2>&1))"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
.venv/bin/python -c 'import streamlit, pandas, xgboost, sklearn, joblib; print("    python packages OK (xgboost", xgboost.__version__, ")")'

# ── 2. Julia 1.10 ────────────────────────────────────────────────────────────────────────────
say "2/4 Julia 1.10"
JL=""
is_110() { "$1" --startup-file=no -e 'exit(VERSION.major == 1 && VERSION.minor == 10 ? 0 : 1)' >/dev/null 2>&1; }
for c in "${GOODAM_JULIA:-}" "$HERE/.julia_bin/julia-$JULIA_VERSION/bin/julia" "$(command -v julia || true)"; do
  [ -n "$c" ] && [ -x "$c" ] && is_110 "$c" && { JL="$c"; break; }
done
if [ -z "$JL" ] && command -v juliaup >/dev/null 2>&1; then
  echo "    juliaup found: adding the 1.10 channel"
  juliaup add 1.10 >/dev/null 2>&1 || true
  c=$(ls -d "$HOME"/.julia/juliaup/julia-1.10.*/bin/julia 2>/dev/null | sort -V | tail -1 || true)
  [ -n "$c" ] && is_110 "$c" && JL="$c"
fi
if [ -z "$JL" ]; then
  echo "    downloading the official Julia $JULIA_VERSION binaries into .julia_bin/ (not tested on macOS)"
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)  URL="https://julialang-s3.julialang.org/bin/linux/x64/1.10/julia-$JULIA_VERSION-linux-x86_64.tar.gz" ;;
    Linux-aarch64) URL="https://julialang-s3.julialang.org/bin/linux/aarch64/1.10/julia-$JULIA_VERSION-linux-aarch64.tar.gz" ;;
    Darwin-arm64)  URL="https://julialang-s3.julialang.org/bin/mac/aarch64/1.10/julia-$JULIA_VERSION-macaarch64.tar.gz" ;;
    Darwin-x86_64) URL="https://julialang-s3.julialang.org/bin/mac/x64/1.10/julia-$JULIA_VERSION-mac64.tar.gz" ;;
    *) die "No Julia download known for $(uname -s)-$(uname -m). Install Julia 1.10 and set GOODAM_JULIA." ;;
  esac
  mkdir -p .julia_bin
  curl -fsSL "$URL" -o .julia_bin/julia.tar.gz || die "Download failed: $URL"
  tar -xzf .julia_bin/julia.tar.gz -C .julia_bin && rm -f .julia_bin/julia.tar.gz
  JL="$HERE/.julia_bin/julia-$JULIA_VERSION/bin/julia"
  is_110 "$JL" || die "The downloaded Julia does not run: $JL"
fi
echo "    using $JL"

# ── 3. Engine packages ───────────────────────────────────────────────────────────────────────
say "3/4 Engine packages (first time: a few minutes; precompilation)"
mkdir -p "$DEPOT"
# The SAEM kernel (engine/engines/saem_ude_julia) uses only Julia's standard library and is
# `include`d by the pillar code: only the pillar project has packages to install.
# shellcheck disable=SC2086
env JULIA_DEPOT_PATH="$DEPOT" $PREFIX "$JL" --project="$HERE/engine/pillars/pillar_B_appjp/julia" \
    "$HERE/scripts/instantiate_julia.jl" | grep -E 'GOODAM_JULIA_OK|ERROR|error' || die "Julia package installation failed."

cat > goodam.env <<EOF
# Written by install.sh on $(date -Is). Read by the interface and run_ui.sh.
GOODAM_JULIA=$JL
JULIA_DEPOT_PATH=$DEPOT
GOODAM_LAUNCH_PREFIX=${GOODAM_LAUNCH_PREFIX:-}
EOF

# ── 4. Model files ───────────────────────────────────────────────────────────────────────────
say "4/4 Model files"
scripts/install_models.sh "${GOODAM_MODELS_DIR:-$HERE/models}" \
  || echo "    (some model files could not be installed: see above)"
.venv/bin/python - <<'PYEOF'
import sys
sys.path.insert(0, "app")
import goodam_core as gc
# install_models.sh has printed one line per file; repeat only what the interface would refuse.
rows = gc.check_models()
bad = [r for r in rows if not (r["present"] and r["sha256_ok"])]
for r in bad:
    print(f"    {'MISSING' if not r['present'] else 'ALTERED'}  {r['name']:30s} {r['path']}")
if bad:
    print("\n    The interface will REFUSE to run until these files are in place: run scripts/install_models.sh"
          "\n    (it installs them from models/ and checks each SHA-256; README, 'Model files').")
else:
    print(f"    interface check: {len(rows)}/{len(rows)} model files in place, SHA-256 OK")
PYEOF

if [ "$SELFTEST" = 1 ]; then
  say "Self-test: the SAEM kernel's test suite"
  # shellcheck disable=SC2086
  env JULIA_DEPOT_PATH="$DEPOT" $PREFIX "$JL" --project="$HERE/engine/pillars/pillar_B_appjp/julia" \
      "$HERE/engine/engines/saem_ude_julia/test/runtests.jl" | tail -5
fi
say "Done. Start the interface with ./run_ui.sh"
