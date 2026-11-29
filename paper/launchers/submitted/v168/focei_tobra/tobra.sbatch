#!/bin/bash
#SBATCH --job-name=focei_v168_tobra
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v168/focei_tobra/tobra_%j.log
# Fidélité FOCEi du modèle final tobramycine v1.6.8 (2cmt_iv, CRCL->CL, WT->V1) : témoin à nos paramètres, puis réajustement.
# clinical_use=false · research_poc_only=true
set -u
E=${GOODAM_SCRATCH}/conda_envs/nlmixr2
export PATH=$E/bin:$PATH CXX=x86_64-conda-linux-gnu-c++ CC=x86_64-conda-linux-gnu-cc
export OUT_ROOT=${GOODAM_NFS_SCRATCH}/_chk/v168/focei_tobra
cd ${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167/code || exit 1
PKDT_RACINE=${GOODAM_NFS_SCRATCH}/_chk/v167/focei_v167/code $E/bin/Rscript scripts/pillar_b/equivalence_focei_tobra_v168.R
rc=$?
echo "CODE $rc"
exit $rc
