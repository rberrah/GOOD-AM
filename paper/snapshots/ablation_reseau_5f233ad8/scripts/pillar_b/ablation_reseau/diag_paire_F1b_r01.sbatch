#!/bin/bash
# Diagnostic (0) du comparateur apparié (PREENREGISTREMENT_paire_appariee_diag_2026-11-12.json) : sur F1b_r01
# (cible V), rejouer, chacun par SON script et SES options, les trois ajustements dont l'article compare les BIC :
#   RA  la référence publiée REF_FIXED_V      — scripts/pillar_b/f1_phase_a.jl (A1 et A2 sautés : S0 et EBE copiés)
#   RB  R1 et R2 du comparateur à deux effets — scripts/pillar_b/f3_ref_bibliotheque.jl (WT,HT_M,SEX, graine 2026)
#   RC  la réinsertion de l'expression retenue (cand_8) — scripts/pillar_b/reinsert_discovered.jl
# Aucun code de thèse modifié ; moteur ff096a8d (celui de F1). Lecture : diag_comparer.py.
#SBATCH --job-name=pb_diag_paire
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/diag_paire_%j.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
W=/nfs/scratch/berrap03/_chk/wt_v167_ff096a8d
ATTENDU=ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7
LU=$(cat "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : moteur sur $LU"; exit 20; }
J=/scratch/berrap03/opt/julia-1.10.9/bin/julia
NOM=F1b_r01
SRC=$M/artifacts/pillar_b_f1_n120_ff096a8d/$NOM
D=$M/artifacts/pillar_b_f1_n120_diag_paire_ff096a8d
for x in RA RB RC; do [ -e "$D/$x/$NOM" ] && { echo "REFUS : $D/$x/$NOM existe déjà (rejeu non frais)"; exit 24; }; done
mkdir -p "$D/RA/$NOM" "$D/RB/$NOM" "$D/RC/$NOM" || exit 24
cp "$SRC/model_state.json" "$SRC/M3_ebe.json" "$SRC/M3_ebe_patient.csv" "$D/RA/$NOM/" || exit 25
rsync -a --exclude 'cand_*' --exclude 'transfer_*' --exclude 'TRANSFER_SOURCE_*' "$SRC/" "$D/RC/$NOM/" || exit 25
mkdir -p "$D/RC/$NOM/cand_8" && cp "$SRC/cand_8/NNPYSR_V.json" "$SRC/cand_8/NNPYSR_Z_V.csv" "$D/RC/$NOM/cand_8/" || exit 25
echo "### diagnostic $NOM · $(hostname) · $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) · moteur $LU · $(date -Is)"
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
echo "== RA : f1_phase_a.jl"
$J -t 2 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f1_phase_a.jl "$M/data/sim_f1_n120/$NOM.csv" "$D/RA/$NOM" > "$D/RA/$NOM/phase_a.log" 2>&1 || rc=31
tail -3 "$D/RA/$NOM/phase_a.log"
echo "== RB : f3_ref_bibliotheque.jl"
$J -t 2 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/f3_ref_bibliotheque.jl "$SRC" V "WT,HT_M,SEX" 2026 "$D/RB/$NOM" > "$D/RB/$NOM/f3_ref.log" 2>&1 || rc=32
grep -E "^R1 =|^R2" "$D/RB/$NOM/f3_ref.log" | tail -3
echo "== RC : reinsert_discovered.jl"
$J -t 2 --project=pillars/pillar_B_appjp/julia scripts/pillar_b/reinsert_discovered.jl "$D/RC/$NOM" V "$D/RC/$NOM/cand_8" > "$D/RC/$NOM/reinsertion.log" 2>&1 || rc=33
grep -E "ΔBIC|RETENUE|ÉCARTÉE|REFUS" "$D/RC/$NOM/reinsertion.log" | tail -3
echo "EXIT=$rc · $(date -Is)"
exit $rc
