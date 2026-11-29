#!/bin/bash
# Bras de l'ablation (PREENREGISTREMENT_ablation_reseau_2026-11-11.json, 3429f363). Une tâche = un jeu.
# Copie dans le dépôt (12/11) du lanceur _chk/paper_b/ablation/bras.sbatch qui a produit 3e611db6, avec le
# seul cas F1N60 en plus (PREENREGISTREMENT_utilite_reseau_2026-11-12.json : F1 à 60 sujets, moteur ae591924).
# Exporter ARM (ridge|modes) et FAM (F1|F4|F1N60). Découverte par le code cfb49c19 (worktree wt_ablation_surface,
# PYTHONPATH de ce worktree) ; réinsertion par le moteur publié de la famille (ff096a8d pour F1, d180ebc1 pour F4).
# Entrées COPIÉES de la campagne publiée (témoin T3 par sha256). Reprenable : une découverte ou un verdict écrits
# sont sautés.
#SBATCH --job-name=pb_abl_bras
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/bras_%x_%A_%a.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
WT=/nfs/scratch/berrap03/_chk/wt_ablation_surface
ATTENDU=cfb49c19387e54792719f3ce3e51ce0743560ba1
LU=$(cat "$M/.git/$(sed -n 's/^ref: //p' "$(sed -n 's/^gitdir: //p' "$WT/.git")/HEAD")" 2>/dev/null)
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur ${LU:-?}"; exit 20; }
case "${ARM:-}" in ridge|modes) : ;; *) echo "REFUS : ARM=${ARM:-} (ridge|modes)"; exit 2 ;; esac
case "${FAM:-}" in
  F1) SC=(F1a F1b F1bp F1c F1d F1e); WENG=/nfs/scratch/berrap03/_chk/wt_v167_ff096a8d; ENG=ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7
      SRCR=$M/artifacts/pillar_b_f1_n120_ff096a8d; DATA=$M/data/sim_f1_n120 ;;
  F4) SC=(F4a F4b); WENG=/nfs/scratch/berrap03/_chk/wt_f4_d180ebc1; ENG=d180ebc1171c2576bf9aa8c01f891abfbcae3721
      SRCR=$M/artifacts/pillar_b_f4_n120_d180ebc1; DATA=$M/data/sim_f4_n120 ;;
  F1N60) SC=(F1a F1b F1bp F1c F1d F1e); WENG=/nfs/scratch/berrap03/_chk/wt_campagne_v16_ae591924; ENG=ae5919241b7589a966d388e857d0d4ff23bcc07e
      SRCR=$M/artifacts/pillar_b_f1_iiv_ae591924; DATA=$M/data/sim_f1_iiv; DSTR=$M/artifacts/pillar_b_f1_n60_ablation_${ARM}_cfb49c19 ;;
  *) echo "REFUS : FAM=${FAM:-} (F1|F4|F1N60)"; exit 2 ;;
esac
LE=$(cat "$(sed -n 's/^gitdir: //p' "$WENG/.git")/HEAD")
[ "$LE" = "$ENG" ] || { echo "REFUS : moteur sur $LE, attendu $ENG"; exit 21; }
J=/scratch/berrap03/opt/julia-1.10.9/bin/julia
PY=$M/.venv_pysr/bin/python
$M/scripts/slurm/garde_env_pysr.sh || exit $?
i=$SLURM_ARRAY_TASK_ID; NOM=${SC[$((i/20))]}_r$(printf '%02d' $((i%20+1)))
DSTR=${DSTR:-$M/artifacts/pillar_b_${FAM,,}_n120_ablation_${ARM}_cfb49c19}
SRC=$SRCR/$NOM; DST=$DSTR/$NOM
[ -s "$SRC/model_state.json" ] || { echo "REFUS : état publié absent $SRC"; exit 22; }
mkdir -p "$DST" || exit 24
rsync -a --exclude 'NNPYSR_CANDIDATES_*' --exclude 'NNPYSR_ZALL_*' --exclude 'cand_*' --exclude 'transfer_*' \
      --exclude 'TRANSFER_SOURCE_*' --exclude 'reference_bibliotheque' --ignore-existing "$SRC/" "$DST/" || exit 25
for f in model_state.json M3_ebe.json M3_ebe_patient.csv $(cd "$SRC" && ls REF_FIXED_*.json); do
  [ "$(sha256sum < "$SRC/$f")" = "$(sha256sum < "$DST/$f")" ] || { echo "REFUS T3 : $f diffère de la source"; exit 27; }
done
echo "### $NOM · ARM=$ARM · $(hostname) · code $LU · moteur $LE · $(date -Is)"
cd "$WT" || exit 9
export PYTHONPATH=$WT/src PYTHON_JULIAPKG_EXE=/nfs/scratch/berrap03/opt/julia-1.10.9/bin/julia OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -c "import pkdt, pkdt.pillar_b.discovery.nn_pysr_covariates as m; print('T4 pkdt:', pkdt.__file__, '· module:', m.__file__)"
"$PY" scripts/pillar_b/run_f1_discovery.py "$NOM" --root "$DSTR" --f1-dir "$DATA" --surface "$ARM" || { echo "⛔ découverte $NOM"; echo "EXIT=28"; exit 28; }
if ! cmp -s "$M/.venv_pysr/julia_env/Manifest.toml" "$M/docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Manifest.toml"; then
  echo "⛔ REFUS APRÈS COUP : juliapkg a réécrit le Manifest pendant ce run (incident du 11/11) — résultat non comparable"; exit 31
fi
unset PYTHONPATH
cd "$WENG" || exit 9
export PKDT_B_REPO_RACINE=$WENG
scripts/pillar_b/f1_phase_c.sh "$DST" > "$DST/phase_c_${ARM}.log" 2>&1
rc=$?
tail -1 "$DST/phase_c_${ARM}.log"
echo "EXIT=$rc · $(date -Is)"
exit $rc
