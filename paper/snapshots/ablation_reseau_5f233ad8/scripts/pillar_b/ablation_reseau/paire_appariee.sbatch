#!/bin/bash
# Comparateur apparié, étape (a) (PREENREGISTREMENT_paire_appariee_2026-11-12.json). Une tâche = un réplicat :
# réinsertion de l'expression RETENUE (notation publiée) dans une copie fraîche du jeu, avec `--references`
# sur les covariables agissantes, par le script étendu (branche paire/references-appariees : 75e1f547 sur
# ff096a8d pour F1, a63abbde sur d180ebc1 pour F4 ; le script est identique dans les deux, relu par Pilier B).
#   tâches 0-79  : F1b, F1bp, F1d, F1e (20 chacun)     tâches 80-119 : F4a, F4b
#   SANS_OPTION=1 : témoin du chemin par défaut — F1b_r01 réinséré SANS `--references` (à lancer avec --array=0)
#SBATCH --job-name=pb_paire_app
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/paire_%x_%A_%a.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 80 ]; then
  SC=(F1b F1bp F1d F1e); NOM=${SC[$((i/20))]}_r$(printf '%02d' $((i%20+1)))
  W=/nfs/scratch/berrap03/_chk/wt_paire_ff096a8d; ATTENDU=75e1f547314b9b40783688a3057c2980e300dd92
  SRCR=$M/artifacts/pillar_b_f1_n120_ff096a8d; DATA=$M/data/sim_f1_n120
  NOTE=$M/docs/pillar_b_measurements/f1_n120_notation_seuil6_ff096a8d.json; FAM=f1
else
  SC=(F4a F4b); NOM=${SC[$(((i-80)/20))]}_r$(printf '%02d' $(((i-80)%20+1)))
  W=/nfs/scratch/berrap03/_chk/wt_paire_d180ebc1; ATTENDU=a63abbde
  SRCR=$M/artifacts/pillar_b_f4_n120_d180ebc1; DATA=$M/data/sim_f4_n120
  NOTE=$M/docs/pillar_b_measurements/f4_n120_notation_seuil6_d180ebc1.json; FAM=f4
fi
REF=$(sed -n 's/^ref: //p' "$(sed -n 's/^gitdir: //p' "$W/.git")/HEAD")
LU=$(cat "$M/.git/$REF" 2>/dev/null)
case "$LU" in "$ATTENDU"*) : ;; *) echo "REFUS : worktree $W sur ${LU:-?}, attendu $ATTENDU"; exit 20 ;; esac
SRC=$SRCR/$NOM
[ -s "$SRC/model_state.json" ] || { echo "REFUS : état publié absent $SRC"; exit 22; }
read -r P COVS CAND < <("$M/.venv/bin/python" - "$NOTE" "$DATA/${NOM}_truth.json" "$NOM" <<'EOF'
import json, sys
note, truth, nom = sys.argv[1:4]
t = json.load(open(truth))
r = [x for x in json.load(open(note))["replicates"] if x["dataset"] == nom][0]["targets"][0]
print(t["cible"], ",".join(t["covariables_agissantes"]), r["best_candidate"])
EOF
)
[ -n "${CAND:-}" ] && [ "$CAND" != None ] || { echo "REFUS : pas de candidate retenue pour $NOM"; exit 23; }
if [ "${SANS_OPTION:-0}" = 1 ]; then
  DST=$M/artifacts/pillar_b_paire_appariee_temoin_defaut/$NOM; OPT=()
else
  DST=$M/artifacts/pillar_b_paire_appariee_$FAM/$NOM; OPT=(--references "$COVS")
fi
[ -e "$DST" ] && { echo "REFUS : $DST existe déjà (rejeu non frais)"; exit 24; }
mkdir -p "$DST/cand_$CAND" || exit 24
rsync -a --exclude 'cand_*' --exclude 'transfer_*' --exclude 'TRANSFER_SOURCE_*' "$SRC/" "$DST/" || exit 25
cp "$SRC/cand_$CAND/NNPYSR_$P.json" "$SRC/cand_$CAND/NNPYSR_Z_$P.csv" "$DST/cand_$CAND/" || exit 25
echo "### $NOM · cible $P · agissantes $COVS · candidate $CAND · option ${OPT[*]:-aucune} · $(hostname) · $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) · script $LU · $(date -Is)"
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/scratch/berrap03/opt/julia-1.10.9/bin/julia -t 2 --project=pillars/pillar_B_appjp/julia \
  scripts/pillar_b/reinsert_discovered.jl "$DST" "$P" "$DST/cand_$CAND" "${OPT[@]}" > "$DST/reinsertion.log" 2>&1
rc=$?
grep -E "ΔBIC =|ajustement\(s\) pour R1|R2 : R1|écrit" "$DST/reinsertion.log" | tail -5
echo "EXIT=$rc · $(date -Is)"
exit $rc
