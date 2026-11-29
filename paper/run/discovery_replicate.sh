#!/usr/bin/env bash
# One F1 or F4 replicate through the discovery layer: phase A (base fit + EBE export), [F4: library
# reference R2], network + PySR, re-insertion. Same command sequence as the submitted
# _chk/v167/f1_n120.sbatch and _chk/v168/f4_n120.sbatch (paper/launchers/submitted/).
#   paper/run/discovery_replicate.sh <snapshot> <data dir> <results root> <replicate, e.g. F1b_r01>
source "$(dirname "$0")/common.sh"
S="$SNAP/${1:?snapshot}"; D="${2:?data dir}"; R="${3:?results root}"; NOM="${4:?replicate}"
need JULIA; need PY_PYSR; stamp; warn_cpu
"$PY_PYSR" -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUSED: pysr must be 1.5.10"; exit 23; }
cd "$S" || exit 9
export PKDT_B_REPO_RACINE="$S" PYTHONPATH=src PYTHON_JULIAPKG_EXE="$JULIA"
O="$R/$NOM"; JEU="$D/$NOM.csv"
"$JULIA" -t 4 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f1_phase_a.jl "$JEU" "$O" || { echo "phase A failed"; exit 1; }
case "$NOM" in F4*)
  [ -f "$O/reference_bibliotheque/REF_BIBLIOTHEQUE_CL.json" ] || \
    "$JULIA" -t 4 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f3_ref_bibliotheque.jl "$O" CL WT,PMA 2026 "$O/reference_bibliotheque" || { echo "R2 failed"; exit 1; } ;;
esac
"$PY_PYSR" scripts/pillar_b/run_f1_discovery.py "$NOM" --root "$R" --f1-dir "$D" || { echo "discovery failed"; exit 1; }
scripts/pillar_b/f1_phase_c.sh "$O" || { echo "phase C failed"; exit 1; }
echo "EXIT=0"
