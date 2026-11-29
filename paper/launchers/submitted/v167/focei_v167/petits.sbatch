#!/bin/bash
#SBATCH --job-name=focei_v167_petits
#SBATCH --partition=cpu
#SBATCH --exclude=yaga-[1-15],on-[2-3],node-[1-7]
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167/petits_%j.log
# Fidelite sur le gel v1.6.6 : nlmixr2 FOCEi evalue a nos parametres, puis reajuste depuis eux.
# clinical_use=false · research_poc_only=true
set -u
E=${GOODAM_SCRATCH}/conda_envs/nlmixr2
export PATH=$E/bin:$PATH CXX=x86_64-conda-linux-gnu-c++ CC=x86_64-conda-linux-gnu-cc
export OUT_ROOT=${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167
cd ${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167/code || exit 1
PKDT_RACINE=${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167/code $E/bin/Rscript ${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167/code/scripts/pillar_b/equivalence_focei_deux_jeux.R
rc=$?
echo "CODE $rc"
exit $rc
