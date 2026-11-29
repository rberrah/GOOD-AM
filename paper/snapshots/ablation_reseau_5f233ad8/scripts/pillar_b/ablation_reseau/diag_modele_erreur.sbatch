#!/bin/bash
# Règle 1 d'O (12/11) : le modèle d'erreur effectivement ajusté par REF_FIXED et par l'expression (F1b_r01),
# lu sur le point employé ; chaque ajustement recopié est témoin au bit de sa valeur publiée. Moteur ff096a8d.
#SBATCH --job-name=pb_diag_err
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/diag_err_%j.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
W=/nfs/scratch/berrap03/_chk/wt_v167_ff096a8d
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7 ] || { echo "REFUS : moteur sur $LU"; exit 20; }
echo "### $(hostname) · $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) · moteur $LU · $(date -Is)"
export PKDT_B_REPO_RACINE=$W OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/scratch/berrap03/opt/julia-1.10.9/bin/julia -t 2 --project=$W/pillars/pillar_B_appjp/julia \
  $M/scripts/pillar_b/ablation_reseau/diag_modele_erreur.jl $M/docs/pillar_b_measurements/paire_appariee_modele_erreur_F1b_r01_2026-11-12.json
rc=$?; echo "EXIT=$rc · $(date -Is)"; exit $rc
