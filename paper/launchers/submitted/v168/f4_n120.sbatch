#!/bin/bash
# F4 à 120 sujets : phase A, référence par paire (R2), découverte, réinsertion. Reprenable.
# Critères : docs/pillar_b_measurements/PREENREGISTREMENT_v168_m7_et_F4_2026-11-08.json
#SBATCH --job-name=f4_n120
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-9
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v168/logs_f4/f4_n120_%A_%a.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v168_3e4cffc4
ATTENDU=d180ebc1171c2576bf9aa8c01f891abfbcae3721
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU"; exit 20; }
R=$M/artifacts/pillar_b_f4_n120_d180ebc1
D=$M/data/sim_f4_n120
J=${GOODAM_SCRATCH}/opt/julia-1.10.9/bin/julia
PY=$W/.venv_pysr/bin/python
"$PY" -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; exit 23; }
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W PYTHONPATH=src PYTHON_JULIAPKG_EXE=$J OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mapfile -t JEUX < <(ls "$D"/F4*_r*.csv | sort)
echo "### ${#JEUX[@]} jeux · tâche $SLURM_ARRAY_TASK_ID · $(hostname) · commit $LU"
rc=0
for ((k=SLURM_ARRAY_TASK_ID; k<${#JEUX[@]}; k+=10)); do
  JEU=${JEUX[$k]}; NOM=$(basename "$JEU" .csv); O=$R/$NOM
  echo "##### $NOM · $(date -Is)"
  $J -t 4 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f1_phase_a.jl "$JEU" "$O" 2>&1 | grep -vE "^(│|└|┌)" | tail -6
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "⛔ phase A $NOM"; rc=1; continue; }
  if [ ! -f "$O/reference_bibliotheque/REF_BIBLIOTHEQUE_CL.json" ]; then
    $J -t 4 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f3_ref_bibliotheque.jl "$O" CL WT,PMA 2026 "$O/reference_bibliotheque" 2>&1 | grep -E "^R1 =|^R2 =|REFUS|ERROR" | tail -3
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "⛔ référence R2 $NOM"; rc=1; }
  fi
  "$PY" scripts/pillar_b/run_f1_discovery.py "$NOM" --root "$R" --f1-dir "$D" || { echo "⛔ découverte $NOM"; rc=1; continue; }
  scripts/pillar_b/f1_phase_c.sh "$O" 2>&1 | tail -2
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "⛔ phase C $NOM"; rc=1; }
done
echo "EXIT=$rc"
exit $rc
