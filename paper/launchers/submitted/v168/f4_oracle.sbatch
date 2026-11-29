#!/bin/bash
# F4 : oracle (qualification), puis re-notation. Commit 65a94e1c.
#SBATCH --job-name=f4_oracle
#SBATCH --partition=gold-umr1248-rtx6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=${GOODAM_NFS_SCRATCH}/_chk/v168/logs_f4/f4_oracle_%j.log
set -uo pipefail
M=${GOODAM_NFS_SCRATCH}/pk-digital-twin-thesis
W=${GOODAM_NFS_SCRATCH}/_chk/wt_v168_3e4cffc4
R=$M/artifacts/pillar_b_f4_n120_d180ebc1
D=$M/data/sim_f4_n120
PY=$M/.venv/bin/python
cd "$W" || exit 9
export PKDT_B_REPO_RACINE=$W PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ls -d "$R"/F4*_r* | xargs -n1 basename | xargs -P 4 -I{} "$PY" scripts/pillar_b/f1_oracle.py --racine "$R" --jeux-dir "$D" --jeu {}
n=$(ls "$R"/F4*_r*/oracle/NNPYSR_REINSERTION_CL.json 2>/dev/null | wc -l)
echo "oracles écrits : $n / 40"
"$PY" scripts/pillar_b/score_f1.py --f1-dir "$D" --disc-root "$R" --seuil-decouverte 6 --out "$M/docs/pillar_b_measurements/f4_n120_notation_seuil6_d180ebc1.json" > /dev/null
rc=$?
[ "$n" -eq 40 ] || rc=3
echo "EXIT=$rc"
exit $rc
