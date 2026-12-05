#!/usr/bin/env bash
# One replicate of the network ablation (Supplementary S4.10, draft Table 2B; raw modes or ridge): same steps as the submitted
# _chk/paper_b/ablation/bras.sbatch. Inputs are the published F1/F4 replicate states (copied, NN outputs
# excluded, checked by sha256); discovery by the ablation code (snapshot ablation_274bb338, option
# --surface); re-insertion by the family's engine (v1.6.7 for F1, f4 snapshot for F4).
#   paper/run/ablation_arm.sh <ridge|modes> <F1|F4> <replicate> <source results root> <data dir> <dest root>
source "$(dirname "$0")/common.sh"
ARM="${1:?}"; FAM="${2:?}"; NOM="${3:?}"; SRCR="${4:?}"; D="${5:?}"; DSTR="${6:?}"
need JULIA; need PY_PYSR; stamp; warn_cpu
case "$ARM" in ridge|modes) : ;; *) echo "ARM must be ridge|modes"; exit 2;; esac
case "$FAM" in F1) WENG="$SNAP/v1.6.7_a4bce596";; F4) WENG="$SNAP/f4_ee0c5ebf";; *) echo "FAM must be F1|F4"; exit 2;; esac
SRC="$SRCR/$NOM"; DST="$DSTR/$NOM"
[ -s "$SRC/model_state.json" ] || { echo "REFUSED: source state absent $SRC"; exit 22; }
mkdir -p "$DST"
rsync -a --exclude 'NNPYSR_CANDIDATES_*' --exclude 'NNPYSR_ZALL_*' --exclude 'cand_*' --exclude 'transfer_*' \
      --exclude 'TRANSFER_SOURCE_*' --exclude 'reference_bibliotheque' --ignore-existing "$SRC/" "$DST/" || exit 25
for f in model_state.json M3_ebe.json M3_ebe_patient.csv $(cd "$SRC" && ls REF_FIXED_*.json); do
  [ "$(sha256sum < "$SRC/$f")" = "$(sha256sum < "$DST/$f")" ] || { echo "REFUSED: $f differs from source"; exit 27; }
done
cd "$SNAP/ablation_274bb338" || exit 9
PYTHONPATH="$SNAP/ablation_274bb338/src" PYTHON_JULIAPKG_EXE="$JULIA" \
  "$PY_PYSR" scripts/pillar_b/run_f1_discovery.py "$NOM" --root "$DSTR" --f1-dir "$D" --surface "$ARM" || exit 28
cd "$WENG" || exit 9
PKDT_B_REPO_RACINE="$WENG" scripts/pillar_b/f1_phase_c.sh "$DST" > "$DST/phase_c_${ARM}.log" 2>&1
rc=$?; tail -1 "$DST/phase_c_${ARM}.log"; echo "EXIT=$rc"; exit $rc
