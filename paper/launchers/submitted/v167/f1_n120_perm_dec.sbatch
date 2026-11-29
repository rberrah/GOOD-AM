#!/bin/bash
# Nul permuté à 120 sujets, couche telle quelle. Critère : PREENREGISTREMENT_f1_n120_et_penalite_2026-11-07.json
#SBATCH --job-name=f1n120_perm_dec
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/logs_n120/perm_dec_%A_%a.log
set -uo pipefail
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v167_ff096a8d
ATTENDU=ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU"; exit 20; }
R=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis/artifacts/pillar_b_f1_n120_permute_ff096a8d
N=$(ls -d "$R"/F1[ab]_r* | wc -l); [ "$N" -eq 40 ] || { echo "REFUS : $N répliques"; exit 22; }
cd "$W" || exit 9
.venv_pysr/bin/python -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; exit 23; }
ARBRE="$W" RACINE="$R" JEUX_DIR=${GOODAM_NFS_SCRATCH}/_chk/v167/jeux_f1ab_n120 bash scripts/slurm/nn_pysr_f1_array.sbatch
rc=$?
echo "EXIT=$rc"
exit $rc
