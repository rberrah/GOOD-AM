#!/bin/bash
# Après un tableau de bras : transfert r -> r+1, réinsertion des transferts, notation au critère publié.
# Exporter ARM et FAM comme pour bras.sbatch. Scripts et moteur : ceux du worktree publié de la famille.
# Copie dans le dépôt (12/11) de _chk/paper_b/ablation/apres_bras.sbatch ; les transferts passent par
# transferts_source_absente.py (comme la reprise 1752171 de modes F1) ; cas F1N60 en plus : son moteur
# ae591924 n'a pas --seuil-decouverte, la notation passe par le scoreur de ff096a8d (témoin : il rend au
# seuil 10 la notation publiée à 60 sujets, 0 réplicat discordant), aux seuils 6 et 10.
#SBATCH --job-name=pb_abl_apres
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/apres_%x_%j.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
case "${FAM:-}" in
  F1) WENG=/nfs/scratch/berrap03/_chk/wt_v167_ff096a8d; DATA=$M/data/sim_f1_n120; TR=F1b,F1bp,F1d,F1e ;;
  F4) WENG=/nfs/scratch/berrap03/_chk/wt_f4_d180ebc1; DATA=$M/data/sim_f4_n120; TR=F4a,F4b ;;
  F1N60) WENG=/nfs/scratch/berrap03/_chk/wt_campagne_v16_ae591924; DATA=$M/data/sim_f1_iiv; TR=F1b,F1bp,F1d,F1e
      R=$M/artifacts/pillar_b_f1_n60_ablation_${ARM}_cfb49c19; SCOREUR=/nfs/scratch/berrap03/_chk/wt_v167_ff096a8d ;;
  *) echo "REFUS : FAM"; exit 2 ;;
esac
case "${ARM:-}" in ridge|modes) : ;; *) echo "REFUS : ARM"; exit 2 ;; esac
R=${R:-$M/artifacts/pillar_b_${FAM,,}_n120_ablation_${ARM}_cfb49c19}
SCOREUR=${SCOREUR:-$WENG}
PY=$M/.venv/bin/python
cd "$WENG" || exit 9
export PKDT_B_REPO_RACINE=$WENG PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "### transferts $FAM $ARM · $(hostname) · moteur $(cat "$(sed -n 's/^gitdir: //p' "$WENG/.git")/HEAD") · $(date -Is)"
"$PY" $M/scripts/pillar_b/ablation_reseau/transferts_source_absente.py --root "$R" --f1-dir "$DATA" --scenarios "$TR" || { echo "EXIT=3"; exit 3; }
for sc in ${TR//,/ }; do ls -d "$R/${sc}"_r*; done | xargs -P 4 -I{} bash -c 'scripts/pillar_b/f1_phase_c.sh "$1" --transfer 2>&1 | tail -1' _ {}
cd "$SCOREUR" || exit 9
rc=0
for s in 6 $([ "$FAM" = F1N60 ] && echo 10); do
  PYTHONPATH=src "$PY" scripts/pillar_b/score_f1.py --f1-dir "$DATA" --disc-root "$R" --seuil-decouverte $s \
    --out "$M/docs/pillar_b_measurements/ablation_${ARM}_${FAM,,}_notation_seuil${s}_cfb49c19.json" || rc=$?
done
echo "EXIT=$rc · $(date -Is)"
exit $rc
