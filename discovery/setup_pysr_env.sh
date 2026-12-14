#!/usr/bin/env bash
# Environment of the symbolic discovery layer, pinned to the versions used in the article.
#   discovery/setup_pysr_env.sh <venv dir> [python3.10]
# 1. a Python 3.10 environment with the pinned packages (requirements-pysr.lock.txt, PySR 1.5.10);
# 2. PySR's Julia environment set to the pinned Project/Manifest (pysr_julia_env/), instantiated once,
#    in the Julia depot recorded by ./install.sh (goodam.env).
# On a shared cluster, run it on a compute node (it compiles packages).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"
V="${1:?usage: discovery/setup_pysr_env.sh <venv dir> [python3.10]}"; PY="${2:-python3.10}"
"$PY" -m venv "$V"
"$V/bin/pip" install --quiet -r "$HERE/requirements-pysr.lock.txt"
mkdir -p "$V/julia_env"
cp "$HERE/pysr_julia_env/Project.toml" "$HERE/pysr_julia_env/Manifest.toml" "$V/julia_env/"
J_ENV="$(sed -n 's/^GOODAM_JULIA=//p' "$ROOT/goodam.env" 2>/dev/null | tail -1 || true)"
[ -x "$J_ENV" ] || J_ENV=""
J="${JULIA:-${J_ENV:-$(command -v julia)}}"
D_ENV="$(sed -n 's/^JULIA_DEPOT_PATH=//p' "$ROOT/goodam.env" 2>/dev/null | tail -1 || true)"
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-${D_ENV:-$ROOT/.julia_depot}}"
"$J" --project="$V/julia_env" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
cmp -s "$V/julia_env/Manifest.toml" "$HERE/pysr_julia_env/Manifest.toml" \
  || { echo "Refused: the Manifest changed during instantiation"; exit 3; }
echo "Done. Use: PYTHON_JULIAPKG_EXE=$J PYTHON_JULIAPKG_OFFLINE=yes JULIA_DEPOT_PATH=$JULIA_DEPOT_PATH $V/bin/python ..."
