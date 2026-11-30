# Sourced by the runners. Settings come from the environment (see paper/README.md, "Setting up"):
#   JULIA        Julia 1.10.9 binary  (default: GOODAM_JULIA in <repo>/goodam.env, written by
#                ../install.sh; then julia on PATH)
#   PY_MAIN      Python with the GOOD AM requirements      (default: <repo>/.venv/bin/python)
#   PY_PYSR      Python of the discovery layer (pysr 1.5.10, paper/env/requirements-pysr.lock.txt)
#   JULIA_DEPOT_PATH   where the engine's Julia packages are installed (default: the one recorded in
#                <repo>/goodam.env, then <repo>/.julia_depot)
#   WORK         where outputs go                          (default: <repo>/paper/work)
set -uo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$PAPER/.." && pwd)"
SNAP="$PAPER/snapshots"
envkey() { sed -n "s/^$1=//p" "$REPO/goodam.env" 2>/dev/null | tail -1; }  # a key written by install.sh
_jl_env="$(envkey GOODAM_JULIA)"; [ -x "$_jl_env" ] || _jl_env=""
JULIA="${JULIA:-${_jl_env:-$(command -v julia || true)}}"
PY_MAIN="${PY_MAIN:-$REPO/.venv/bin/python}"
PY_PYSR="${PY_PYSR:-}"
_depot_env="$(envkey JULIA_DEPOT_PATH)"
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-${_depot_env:-$REPO/.julia_depot}}"
WORK="${WORK:-$PAPER/work}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
need() { [ -n "${!1:-}" ] && [ -x "${!1}" ] || { echo "REFUSED: set $1 (see paper/README.md)"; exit 2; }; }
cpu_model() { lscpu 2>/dev/null | sed -n 's/^Model name:\s*//p'; }
stamp() { echo "### $(basename "$0") · $(hostname) · $(cpu_model) · $(date -Is)"; }
# The discovery layer's numbers are reproduced bit for bit only on the CPU type of the article
# (Intel Xeon Silver 4214R); on AMD Milan the network and PySR are deterministic but differ (map §7).
warn_cpu() { case "$(cpu_model)" in *4214R*) : ;; *) echo "WARNING: CPU '$(cpu_model)' is not the Intel Xeon 4214R of the article; discovery results may differ (paper/README.md, Architecture)";; esac; }
# The campaign engine needs the three model files of GOOD AM (models/MODELS.json).
link_models() {  # snapshot dir
  for m in pillar_b_structural_xgb/corpus_v1/proposeur_v1_9543f2fa.joblib pillar_b_adjudicator/repair_policy_v8.joblib \
           pillar_b_adjudicator/adjudicator_julia_kb.joblib; do
    [ -f "$REPO/engine/artifacts/$m" ] || { echo "REFUSED: model file missing: engine/artifacts/$m (run scripts/install_models.sh)"; exit 4; }
    mkdir -p "$1/artifacts/$(dirname "$m")"; ln -sfn "$REPO/engine/artifacts/$m" "$1/artifacts/$m"
  done
}
