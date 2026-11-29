#!/bin/bash
# BRAS (i) DU NUL PERMUTÉ : la couche TELLE QUELLE sur les covariables permutées.
# Critères écrits AVANT dans docs/pillar_b_measurements/PREENREGISTREMENT_nul_covariables_permutees_2026-11-05.json
# (découverte dans <= 1/20 par scénario ; bras (ii) si moins de 10 répliques atteignent la réinsertion).
# Sur `cpu` avec l'exclusion : n'occupe pas gold (demande d'O). La découverte est reprenable — une
# sortie déjà écrite est sautée — donc une préemption coûte du temps, pas des résultats.
#SBATCH --job-name=f1_perm_dec
#SBATCH --partition=cpu
#SBATCH --exclude=yaga-[1-15],on-[2-3],node-[1-7]
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/f1_perm_dec3_%A_%a.log
set -uo pipefail
W=${GOODAM_NFS_SCRATCH}/_chk/wt_portes_ae591924
ATTENDU=ae5919241b7589a966d388e857d0d4ff23bcc07e
GITDIR=$(sed -n 's/^gitdir: //p' "$W/.git" 2>/dev/null)
LU=$(cat "$GITDIR/HEAD" 2>/dev/null)
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU et non $ATTENDU"; echo "EXIT=20"; exit 20; }
RACINE_ABS=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis/artifacts/pillar_b_f1_iiv_permute_ae591924
[ -r "$RACINE_ABS/PERMUTATION_BILAN.json" ] || { echo "REFUS : racine permutée absente ou sans bilan"; echo "EXIT=21"; exit 21; }
N=$(ls -d "$RACINE_ABS"/F1[ab]_r* 2>/dev/null | wc -l)
[ "$N" -eq 40 ] || { echo "REFUS : $N répliques permutées au lieu de 40"; echo "EXIT=22"; exit 22; }
echo "### bras (i) nul permuté · tâche ${SLURM_ARRAY_TASK_ID}/4 · $(hostname) · $(date -Is) · commit $LU · $N répliques"
cd "$W" || { echo "EXIT=9"; exit 9; }
.venv_pysr/bin/python -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; echo EXIT=23; exit 23; }
ARBRE="$W" RACINE="$RACINE_ABS" JEUX_DIR=${GOODAM_NFS_SCRATCH}/_chk/v167/jeux_f1ab_iiv \
  bash scripts/slurm/nn_pysr_f1_array.sbatch
rc=$?
echo "### fin $(date -Is) · rc=$rc"
echo "EXIT=$rc"
exit $rc
