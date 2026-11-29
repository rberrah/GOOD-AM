#!/bin/bash
# F1 à la variabilité voulue : phase A, découverte, réinsertion, un jeu après l'autre. Reprenable.
# Critères : docs/pillar_b_measurements/PREENREGISTREMENT_f1_iiv_corrigee_2026-11-06.json
#SBATCH --job-name=f1_iiv
#SBATCH --partition=cpu
#SBATCH --exclude=yaga-[1-15],on-[2-3],node-[1-7]
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-11
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/f1_iiv_%A_%a.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
W=${GOODAM_NFS_SCRATCH}/_chk/wt_portes_ae591924
ATTENDU=ae5919241b7589a966d388e857d0d4ff23bcc07e
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU"; exit 20; }
R=$M/artifacts/pillar_b_f1_iiv_ae591924
D=$M/data/sim_f1_iiv
J=${GOODAM_SCRATCH}/opt/julia-1.10.9/bin/julia
PY=$W/.venv_pysr/bin/python
"$PY" -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; exit 23; }
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W PYTHONPATH=src PYTHON_JULIAPKG_EXE=$J OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mapfile -t JEUX < <(ls "$D"/F1*_r*.csv | sort)
rc=0
for ((k=SLURM_ARRAY_TASK_ID; k<${#JEUX[@]}; k+=12)); do
  JEU=${JEUX[$k]}; NOM=$(basename "$JEU" .csv); O=$R/$NOM
  echo "##### $NOM · $(hostname) · $(date -Is) · commit $LU"
  $J -t 4 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f1_phase_a.jl "$JEU" "$O" 2>&1 | grep -vE "^(│|└|┌)" | tail -6
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "⛔ phase A $NOM"; rc=1; continue; }
  "$PY" scripts/pillar_b/run_f1_discovery.py "$NOM" --root "$R" --f1-dir "$D" || { echo "⛔ découverte $NOM"; rc=1; continue; }
  scripts/pillar_b/f1_phase_c.sh "$O" 2>&1 | tail -2
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "⛔ phase C $NOM"; rc=1; }
done
echo "EXIT=$rc"
exit $rc
