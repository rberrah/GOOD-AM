#!/bin/bash
# Utilité du réseau, bras (A) « porte » (PREENREGISTREMENT_utilite_reseau_2026-11-12.json) : sur les nuls à
# 120 sujets, porte du réseau levée ET surface=modes, donc sans aucun réseau. Une tâche = un jeu.
#   tâches 0-39 : F1a/F1b permutés (entrées : artifacts/pillar_b_f1_n120_permute_ff096a8d, bras i publié)
#   tâches 40-59 : F1c, deux cibles, chacune dans SA racine (CL/, V/) : f1_phase_c.sh ne réinsère qu'un
#   paramètre par dossier de candidate (entrées : artifacts/pillar_b_f1_n120_ff096a8d)
# Découverte par le code cfb49c19 (worktree wt_ablation_surface, PYTHONPATH de ce worktree), enveloppe
# scellée par son sha256 ; réinsertion par le moteur ff096a8d. Reprenable.
#SBATCH --job-name=pb_util_nul
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --constraint=cpu_intel_4214r
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-59
#SBATCH --output=/nfs/scratch/berrap03/_chk/paper_b/ablation/logs/nul_%x_%A_%a.log
set -uo pipefail
M=/nfs/scratch/berrap03/pk-digital-twin-thesis
WT=/nfs/scratch/berrap03/_chk/wt_ablation_surface
ATTENDU=cfb49c19387e54792719f3ce3e51ce0743560ba1
WENG=/nfs/scratch/berrap03/_chk/wt_v167_ff096a8d
ENG=ff096a8d1ecd9f38e7e644c648f0db22f5bfb5b7
ENV_PY=$M/scripts/pillar_b/ablation_reseau/decouverte_porte_levee.py
SHA_ENV=ea1a3f09002e7530bb2e8292910a28f63d50e290b0488aea1af0f6d08d94b0c9
LU=$(cat "$M/.git/$(sed -n 's/^ref: //p' "$(sed -n 's/^gitdir: //p' "$WT/.git")/HEAD")" 2>/dev/null)
[ "$LU" = "$ATTENDU" ] || { echo "REFUS : worktree sur ${LU:-?}"; exit 20; }
LE=$(cat "$(sed -n 's/^gitdir: //p' "$WENG/.git")/HEAD")
[ "$LE" = "$ENG" ] || { echo "REFUS : moteur sur $LE, attendu $ENG"; exit 21; }
[ "$(sha256sum < "$ENV_PY" | cut -d' ' -f1)" = "$SHA_ENV" ] || { echo "REFUS : enveloppe modifiée depuis la pré-inscription"; exit 23; }
PY=$M/.venv_pysr/bin/python
$M/scripts/slurm/garde_env_pysr.sh || exit $?
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 40 ]; then
  SC=(F1a F1b); NOM=${SC[$((i/20))]}_r$(printf '%02d' $((i%20+1)))
  SRC=$M/artifacts/pillar_b_f1_n120_permute_ff096a8d/$NOM; DSTR=$M/artifacts/pillar_b_f1_n120_permute_porte_levee_modes_cfb49c19
else
  NOM=F1c_r$(printf '%02d' $((i-40+1)))
  SRC=$M/artifacts/pillar_b_f1_n120_ff096a8d/$NOM; DSTR=$M/artifacts/pillar_b_f1_n120_f1c_porte_levee_modes_cfb49c19
fi
[ -s "$SRC/model_state.json" ] || { echo "REFUS : état publié absent $SRC"; exit 22; }
if [ "$i" -lt 40 ]; then PAIRES=("-:$DSTR/$NOM"); else PAIRES=("CL:$DSTR/CL/$NOM" "V:$DSTR/V/$NOM"); fi
echo "### $NOM · porte levée, surface modes · $(hostname) · code $LU · moteur $LE · $(date -Is)"
rcf=0
for pr in "${PAIRES[@]}"; do
  P=${pr%%:*}; DST=${pr#*:}; OPT=(); [ "$P" = "-" ] || OPT=(--cible "$P")
  cd "$WT" || exit 9
  export PYTHONPATH=$WT/src PYTHON_JULIAPKG_EXE=/nfs/scratch/berrap03/opt/julia-1.10.9/bin/julia OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  "$PY" "$ENV_PY" "$SRC" "$DST" "$M/data/sim_f1_n120/${NOM}_truth.json" --surface modes "${OPT[@]}"
  rc=$?
  [ $rc -eq 0 ] || { echo "⛔ découverte $NOM $P, code $rc"; echo "EXIT=$rc"; exit $rc; }
  if ! cmp -s "$M/.venv_pysr/julia_env/Manifest.toml" "$M/docs/pillar_b_measurements/pysr_julia_env_2026-11-10/Manifest.toml"; then
    echo "⛔ REFUS APRÈS COUP : juliapkg a réécrit le Manifest pendant ce run — résultat non comparable"; exit 31
  fi
  unset PYTHONPATH
  cd "$WENG" || exit 9
  export PKDT_B_REPO_RACINE=$WENG
  scripts/pillar_b/f1_phase_c.sh "$DST" > "$DST/phase_c_porte_levee_modes.log" 2>&1
  rc=$?
  tail -1 "$DST/phase_c_porte_levee_modes.log"
  [ $rc -eq 0 ] || rcf=$rc
done
echo "EXIT=$rcf · $(date -Is)"
exit $rcf
