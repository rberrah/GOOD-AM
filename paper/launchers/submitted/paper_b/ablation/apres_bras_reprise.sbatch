#!/bin/bash
# Après un tableau de bras : transfert r -> r+1, réinsertion des transferts, notation au critère publié.
# Exporter ARM et FAM comme pour bras.sbatch. Scripts et moteur : ceux du worktree publié de la famille.
#SBATCH --job-name=pb_abl_apres_reprise
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/paper_b/ablation/logs/apres_%x_%j.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
case "${FAM:-}" in
  F1) WENG=${GOODAM_NFS_SCRATCH}/_chk/wt_v167_ff096a8d; DATA=$M/data/sim_f1_n120; TR=F1b,F1bp,F1d,F1e ;;
  F4) WENG=${GOODAM_NFS_SCRATCH}/_chk/wt_f4_d180ebc1; DATA=$M/data/sim_f4_n120; TR=F4a,F4b ;;
  *) echo "REFUS : FAM"; exit 2 ;;
esac
case "${ARM:-}" in ridge|modes) : ;; *) echo "REFUS : ARM"; exit 2 ;; esac
R=$M/artifacts/pillar_b_${FAM,,}_n120_ablation_${ARM}_cfb49c19
PY=$M/.venv/bin/python
cd "$WENG" || exit 9
export PKDT_B_REPO_RACINE=$WENG PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "### transferts $FAM $ARM · $(hostname) · moteur $(cat "$(sed -n 's/^gitdir: //p' "$WENG/.git")/HEAD") · $(date -Is)"
"$PY" ${GOODAM_NFS_SCRATCH}/_chk/paper_b/ablation/transferts_source_absente.py --root "$R" --f1-dir "$DATA" --scenarios "$TR" || { echo "EXIT=3"; exit 3; }
for sc in ${TR//,/ }; do ls -d "$R/${sc}"_r*; done | xargs -P 4 -I{} bash -c 'scripts/pillar_b/f1_phase_c.sh "$1" --transfer 2>&1 | tail -1' _ {}
"$PY" scripts/pillar_b/score_f1.py --f1-dir "$DATA" --disc-root "$R" --seuil-decouverte 6 \
  --out "$M/docs/pillar_b_measurements/ablation_${ARM}_${FAM,,}_notation_seuil6_cfb49c19.json"
rc=$?
echo "EXIT=$rc · $(date -Is)"
exit $rc
