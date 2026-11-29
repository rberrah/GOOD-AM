#!/bin/bash
# Réserve 2 de la relecture externe : référence à DEUX effets (R2) sur les covariables agissantes de F1.
# Pré-enregistrement : docs/pillar_b_measurements/PREENREGISTREMENT_revue_externe_v168_2026-11-10.json (9e03b82d), clé A.
# Script existant, non modifié : scripts/pillar_b/f3_ref_bibliotheque.jl du worktree ff096a8d (moteur de F1).
#SBATCH --job-name=pb_f1_paire
#SBATCH --partition=gold-umr1248-rtx6000
# 11/11 : basculé de cpu à gold par scontrol (cpu : ReqNodeNotAvail sur yaga-[1-19] pendant toute la nuit, aucun démarrage)
#SBATCH --constraint=cpu_intel_4214r
# (cpu et non gold : gold met en file derrière d autres couloirs ; f3_ref_bibliotheque est reprenable ajustement par ajustement, une préemption coûte au plus un ajustement)
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-59%12
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/paper_b/logs/f1_paire_%A_%a.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v167_ff096a8d
ATTENDU=ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur $LU"; exit 20; }
J=${GOODAM_SCRATCH}/opt/julia-1.10.9/bin/julia
SRC=$M/artifacts/pillar_b_f1_n120_ff096a8d
OUT=$M/artifacts/pillar_b_f1_n120_paire_ff096a8d
SC=(F1b F1d F1e); CIB=(V CL CL); COV=("WT,HT_M,SEX" "WT,HT_M" "WT,HT_M,SEX")
i=$SLURM_ARRAY_TASK_ID; s=$((i/20)); r=$(printf '%02d' $((i%20+1)))
NOM=${SC[$s]}_r$r
[ -s "$SRC/$NOM/model_state.json" ] || { echo "REFUS : état absent $SRC/$NOM"; exit 22; }
mkdir -p "$OUT/$NOM"
if [ -s "$OUT/$NOM/REF_BIBLIOTHEQUE_${CIB[$s]}.json" ]; then echo "déjà rendu : $NOM"; exit 0; fi
echo "### $NOM · cible ${CIB[$s]} · covariables ${COV[$s]} · $(hostname) · commit $LU · $(date -Is)"
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$J -t 2 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f3_ref_bibliotheque.jl \
   "$SRC/$NOM" "${CIB[$s]}" "${COV[$s]}" 2026 "$OUT/$NOM" > "$OUT/$NOM/f3_ref.log" 2>&1
rc=$?
grep -E "^R1 =|^R2|écrit|ERROR|exception" "$OUT/$NOM/f3_ref.log" | tail -5
echo "EXIT=$rc · $(date -Is)"
exit $rc
