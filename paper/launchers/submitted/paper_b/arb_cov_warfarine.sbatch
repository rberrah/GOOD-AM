#!/bin/bash
# Réserve 3 de la relecture externe : décisions de covariables de la warfarine proches du seuil, rejugées par nlmixr2.
# Pré-enregistrement : docs/pillar_b_measurements/PREENREGISTREMENT_revue_externe_v168_2026-11-10.json (9e03b82d), clé C.
# Équivalent hors dépôt de scripts/slurm/arbitrage_covariables.sbatch (dont le `case` ne connaît pas la warfarine) :
# mêmes scripts R, copiés dans un instantané, même ordre (témoin du port, init NCA, arbitrage). Aucun code de thèse modifié.
#SBATCH --job-name=pb_arb_warf
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/paper_b/logs/arb_warf_%A_%a.log
set -u
R=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
E=${GOODAM_SCRATCH}/conda_envs/nlmixr2
S=${GOODAM_NFS_SCRATCH}/_chk/paper_b/arb_cov
export PATH=$E/bin:$PATH
export CXX=x86_64-conda-linux-gnu-c++ CC=x86_64-conda-linux-gnu-cc
cd $R || exit 1
CSV=$R/pillars/pillar_B_appjp/data/monolix_bench/warfarin.csv
STRUCTURE=1cmt_lag_Ffix
EFFETS_B="WT->V,WT->CL"
case ${SLURM_ARRAY_TASK_ID:-0} in
  0) BRAS=C1_age_cl; EFFETS_REF="WT->V,WT->CL,AGE->CL" ;;
  1) BRAS=C2_wt_cl;  EFFETS_REF="WT->V" ;;
esac
TAG=${BRAS}_${SLURM_ARRAY_JOB_ID:-local}
echo "═══ arbitrage covariables · warfarine $BRAS · job ${SLURM_JOB_ID:-local} · $(hostname -s) · $(date '+%F %T')"
HEAD_REF=$(cat .git/HEAD 2>/dev/null)
case "$HEAD_REF" in "ref: "*) echo "    HEAD au lancement : $(cat ".git/${HEAD_REF#ref: }" 2>/dev/null)" ;; *) echo "    HEAD : $HEAD_REF" ;; esac
CODE="$S/code_$TAG"
mkdir -p "$CODE/scripts/pillar_b"
FICHIERS="nlmixr2_catalogue.R nlmixr2_covariables.R nlmixr2_multistart.R arbitrage_covariables.R regle_dispersion.R dump_auto_init.jl temoin_covariables_port.R"
for f in $FICHIERS; do cp "scripts/pillar_b/$f" "$CODE/scripts/pillar_b/$f" || exit 1; done
for d in artifacts pillars data docs .venv; do [ -e "$CODE/$d" ] || ln -s "$R/$d" "$CODE/$d" || exit 1; done
for f in $FICHIERS; do echo "      $(sha256sum "$CODE/scripts/pillar_b/$f" | cut -c1-16)  $f"; done
echo "─── 1/3 témoin du port de la transformation"
PKDT_RACINE="$CODE" $E/bin/Rscript "$CODE/scripts/pillar_b/temoin_covariables_port.R"
rc=$?; echo "─── témoin du port · code $rc"
[ "$rc" -ne 0 ] && { echo "⛔ ARRÊT : le port ne reproduit pas les références du moteur."; exit "$rc"; }
echo "─── 2/3 init du moteur (NCA)"
mkdir -p "$S/inits"; INIT="$S/inits/warfarin_$TAG.json"
${GOODAM_SCRATCH}/opt/julia-1.10.9/bin/julia --project=pillars/pillar_B_appjp/julia "$CODE/scripts/pillar_b/dump_auto_init.jl" "$CSV" "$INIT" mg
[ $? -ne 0 ] && { echo "   ⚠️ init refusée : ce côté partira de la seule init du manifeste"; rm -f "$INIT"; }
echo "─── 3/3 arbitrage"
MANIFESTE=$R/artifacts/pillar_b_campagne_v168_3e4cffc4/monolix_warfarin/PIPE_V2_B_MODEL_MANIFEST.json
PKDT_RACINE="$CODE" $E/bin/Rscript "$CODE/scripts/pillar_b/arbitrage_covariables.R" \
  --csv "$CSV" --structure "$STRUCTURE" --effets-b "$EFFETS_B" --effets-ref "$EFFETS_REF" \
  --manifeste "$MANIFESTE" --init-nca "$INIT" \
  --dossier "$S/departs_$TAG" --sortie "$S/ARBITRAGE_COV_warfarine_$TAG.json"
rc=$?
echo "########## ARBITRAGE TERMINÉ · $BRAS · code $rc"
exit "$rc"
