#!/bin/bash
# BRAS (ii) DU NUL PERMUTÉ : découverte avec la porte du réseau levée, sur les répliques arrêtées là.
#SBATCH --job-name=f1_perm_force
#SBATCH --partition=cpu
#SBATCH --exclude=yaga-[1-15],on-[2-3],node-[1-7]
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/f1_perm_force3_%A_%a.log
set -uo pipefail
W=${GOODAM_NFS_SCRATCH}/_chk/wt_portes_ae591924
ATTENDU=ae5919241b7589a966d388e857d0d4ff23bcc07e
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU"; exit 20; }
R=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis/artifacts/pillar_b_f1_iiv_permute_ae591924
cd "$W" || exit 9
source .venv_pysr/bin/activate
export PYTHON_JULIAPKG_EXE=${GOODAM_NFS_SCRATCH}/opt/julia-1.10.9/bin/julia
export PYTHONPATH=src
.venv_pysr/bin/python -c "import importlib.metadata as m,sys;v=m.version('pysr');print('pysr',v);sys.exit(v!='1.5.10')" || { echo "REFUS env"; exit 23; }
python ${GOODAM_NFS_SCRATCH}/_chk/v167/f1_permute_force.py "$R" "${R}_porte_levee" ${GOODAM_NFS_SCRATCH}/_chk/v167/jeux_f1ab_iiv "$SLURM_ARRAY_TASK_ID" 4
rc=$?
echo "EXIT=$rc"
exit $rc
