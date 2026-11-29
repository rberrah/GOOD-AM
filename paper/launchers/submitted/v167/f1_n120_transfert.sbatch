#!/bin/bash
# Transfert de F1 à la variabilité voulue, après la réinsertion, puis notation.
#SBATCH --job-name=f1_n120_tr
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v167/f1_n120_tr_%j.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v167_ff096a8d
R=$M/artifacts/pillar_b_f1_n120_ff096a8d
D=$M/data/sim_f1_n120
PY=$M/.venv/bin/python
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" scripts/pillar_b/make_f1_transfers.py --root "$R" --f1-dir "$D" --scenarios F1b,F1bp,F1d,F1e || { echo "EXIT=2"; exit 2; }
ls -d "$R"/F1b_r* "$R"/F1bp_r* "$R"/F1d_r* "$R"/F1e_r* | xargs -P 4 -I{} bash -c 'scripts/pillar_b/f1_phase_c.sh "$1" --transfer 2>&1 | tail -1' _ {}
ls -d "$R"/F1*_r* | grep -v '/F1c_' | xargs -n1 basename | xargs -P 4 -I{} "$PY" scripts/pillar_b/f1_oracle.py --racine "$R" --jeux-dir "$D" --jeu {} > /dev/null 2>&1
"$PY" scripts/pillar_b/score_f1.py --f1-dir "$D" --disc-root "$R" --seuil-decouverte 6 --out "$M/docs/pillar_b_measurements/f1_n120_notation_seuil6_ff096a8d.json"
rc=$?
"$PY" scripts/pillar_b/score_f1.py --f1-dir "$D" --disc-root "$R" --seuil-decouverte 10 --out "$M/docs/pillar_b_measurements/f1_n120_notation_seuil10_ff096a8d.json"
echo "EXIT=$rc"
exit $rc
