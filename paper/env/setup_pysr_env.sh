#!/usr/bin/env bash
# The discovery layer's environment (NOT TESTED as a script; it rebuilds what the article used).
#   paper/env/setup_pysr_env.sh <venv dir> [python3.10]
# 1. a Python 3.10 venv with the exact packages of the thesis' .venv_pysr (requirements-pysr.lock.txt);
# 2. PySR's Julia environment set to the pinned Project/Manifest (SymbolicRegression 1.11.3, Julia 1.10.9),
#    instantiated once. Then juliapkg is told to stay offline: on 2026-11-11 it rewrote the Manifest
#    in the middle of a run, which the ablation launcher refuses after the fact.
# Run step 2 on a compute node on a shared cluster (it compiles packages).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; V="${1:?venv dir}"; PY="${2:-python3.10}"
"$PY" -m venv "$V"
"$V/bin/pip" install --quiet -r "$HERE/requirements-pysr.lock.txt"
mkdir -p "$V/julia_env"
cp "$HERE/../snapshots/pysr_env_39686332/docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Project.toml" \
   "$HERE/../snapshots/pysr_env_39686332/docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Manifest.toml" "$V/julia_env/"
# Julia: $JULIA, else the one ../../install.sh recorded in goodam.env, else julia on PATH.
J_ENV="$(sed -n 's/^GOODAM_JULIA=//p' "$HERE/../../goodam.env" 2>/dev/null | tail -1 || true)"
[ -x "$J_ENV" ] || J_ENV=""
J="${JULIA:-${J_ENV:-$(command -v julia)}}"
# The Julia depot: the SAME rule as ../run/common.sh ($JULIA_DEPOT_PATH, else goodam.env, else <repo>/.julia_depot).
# The runners export that depot; instantiating anywhere else leaves PythonCall and SymbolicRegression
# where the runners never look, and every discovery step then dies on "Package PythonCall ... is required".
D_ENV="$(sed -n 's/^JULIA_DEPOT_PATH=//p' "$HERE/../../goodam.env" 2>/dev/null | tail -1 || true)"
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-${D_ENV:-$(cd "$HERE/../.." && pwd)/.julia_depot}}"
echo "Julia depot: $JULIA_DEPOT_PATH"
"$J" --project="$V/julia_env" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
cmp "$V/julia_env/Manifest.toml" "$HERE/../snapshots/pysr_env_39686332/docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Manifest.toml" \
  || { echo "REFUSED: the Manifest changed during instantiation"; exit 3; }
echo "Use: PY_PYSR=$V/bin/python PYTHON_JULIAPKG_EXE=$J PYTHON_JULIAPKG_OFFLINE=yes"
