#!/bin/bash
# F4 : transfert r -> r+1, oracle, notation. Après f4_n120.
#SBATCH --job-name=f4_n120_transfert
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v168/logs_f4/f4_n120_transfert_%j.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v168_3e4cffc4
R=$M/artifacts/pillar_b_f4_n120_d180ebc1
D=$M/data/sim_f4_n120
PY=$M/.venv/bin/python
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" scripts/pillar_b/make_f1_transfers.py --root "$R" --f1-dir "$D" --scenarios F4a,F4b || { echo "EXIT=2"; exit 2; }
ls -d "$R"/F4a_r* "$R"/F4b_r* | xargs -P 4 -I{} bash -c 'scripts/pillar_b/f1_phase_c.sh "$1" --transfer 2>&1 | tail -1' _ {}
ls -d "$R"/F4*_r* | xargs -n1 basename | xargs -P 4 -I{} "$PY" scripts/pillar_b/f1_oracle.py --racine "$R" --jeux-dir "$D" --jeu {} > /dev/null 2>&1
"$PY" scripts/pillar_b/score_f1.py --f1-dir "$D" --disc-root "$R" --seuil-decouverte 6 --out "$M/docs/pillar_b_measurements/f4_n120_notation_seuil6_d180ebc1.json"
rc=$?
echo "EXIT=$rc"
exit $rc
