#!/bin/bash
# Nul permuté à 120 sujets, porte du réseau levée sur les répliques qu'elle arrête. Sans critère.
#SBATCH --job-name=f1n120_perm_force
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/logs_n120/perm_force_%A_%a.log
set -uo pipefail
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v167_ff096a8d
ATTENDU=ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU"; exit 20; }
R=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis/artifacts/pillar_b_f1_n120_permute_ff096a8d
cd "$W" || exit 9
source .venv_pysr/bin/activate || exit 23
export PYTHON_JULIAPKG_EXE=${GOODAM_NFS_SCRATCH}/opt/julia-1.10.9/bin/julia PYTHONPATH=src
.venv_pysr/bin/python -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; exit 23; }
python ${GOODAM_NFS_SCRATCH}/_chk/v167/f1_permute_force.py "$R" "${R}_porte_levee" ${GOODAM_NFS_SCRATCH}/_chk/v167/jeux_f1ab_n120 "$SLURM_ARRAY_TASK_ID" 4
rc=$?
echo "EXIT=$rc"
exit $rc
