#!/usr/bin/env bash
# After all replicates of a family: transfers r -> r+1, oracle, scoring at the amended (6) and original
# (10) discovery thresholds. Same sequence as _chk/v167/f1_n120_transfert.sbatch and
# _chk/v168/f4_n120_transfert.sbatch (+ f4_oracle.sbatch, run with the oracle of 97f6b4b6).
#   paper/run/transfer_and_score.sh <snapshot> <data dir> <results root> <scenarios,comma> <out prefix> [oracle snapshot]
source "$(dirname "$0")/common.sh"
S="$SNAP/${1:?snapshot}"; D="${2:?}"; R="${3:?}"; SCEN="${4:?}"; OUTP="${5:?}"; ORA="${6:-}"
need PY_MAIN; stamp
cd "$S" || exit 9
export PKDT_B_REPO_RACINE="$S" PYTHONPATH=src
"$PY_MAIN" scripts/pillar_b/make_f1_transfers.py --root "$R" --f1-dir "$D" --scenarios "$SCEN" || exit 2
for s in ${SCEN//,/ }; do ls -d "$R/${s}"_r* ; done | xargs -P 4 -I{} bash -c 'scripts/pillar_b/f1_phase_c.sh "$1" --transfer 2>&1 | tail -1' _ {}
ORACLE="$S/scripts/pillar_b/f1_oracle.py"; [ -n "$ORA" ] && ORACLE="$SNAP/$ORA/scripts/pillar_b/f1_oracle.py"
ls -d "$R"/F*_r* | grep -v '/F1c_' | xargs -n1 basename | xargs -P 4 -I{} "$PY_MAIN" "$ORACLE" --racine "$R" --jeux-dir "$D" --jeu {} > /dev/null 2>&1
"$PY_MAIN" scripts/pillar_b/score_f1.py --f1-dir "$D" --disc-root "$R" --seuil-decouverte 6 --out "${OUTP}_seuil6.json"
"$PY_MAIN" scripts/pillar_b/score_f1.py --f1-dir "$D" --disc-root "$R" --seuil-decouverte 10 --out "${OUTP}_seuil10.json"
